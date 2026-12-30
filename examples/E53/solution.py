"""Per-step metrics and failure recovery for Hugging Face Trainer.

Register the callback with Trainer. Use "with callback.protect(trainer):"
around trainer.train() to also catch failures outside callback dispatch.
Snapshots favour exact recovery over speed: keep an independent CPU copy
of the latest completed update, write it only on failure, then re-raise.
"""

import copy
import json
import random
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from transformers import TrainerCallback, TrainerState


def _freeze(value):
    """Copy even CPU tensors. Both model and optimizer expose live storage."""
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        result = copy.copy(value)  # preserve OrderedDict model metadata
        for key, item in value.items():
            result[key] = _freeze(item)
        return result
    if isinstance(value, (tuple, list)):
        return type(value)(_freeze(item) for item in value)
    return copy.deepcopy(value)


def _parallel(model):
    if isinstance(model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
        model = model.module
    if dist.is_available() and dist.is_initialized():
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        if isinstance(model, FSDP):
            return model, FSDP
    return model, None


def _full_state(model, fsdp, *, saving):
    if fsdp is None:
        return nullcontext()
    from torch.distributed.fsdp import (
        FullOptimStateDictConfig, FullStateDictConfig, StateDictType,
    )
    # Saving needs participation from every rank, even though only rank 0 writes.
    return fsdp.state_dict_type(
        model, StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=saving),
        FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=saving),
    )


def _random_state(distributed):
    name, keys, position, has_gauss, cached = np.random.get_state()
    # A list in the NumPy tuple supports both weights_only=True and np.set_state.
    rng = {"python": random.getstate(),
           "numpy": (name, keys.tolist(), position, has_gauss, cached),
           "cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda_all"] = torch.cuda.get_rng_state_all()
        rng["cuda"] = rng["cuda_all"] if distributed else torch.cuda.get_rng_state()
    return rng


@dataclass
class _Snapshot:
    state: dict
    weights: Optional[dict]
    random_states: list
    optimizer: Optional[dict]
    scheduler: Optional[dict]
    scaler: Optional[dict]
    kind: str


@dataclass
class StepMetrics:
    """Metrics for a single training step"""
    step: int
    tokens_per_sec: float
    step_time_ms: float
    peak_memory_mb: float
    timestamp: float


class MonitoringCallback(TrainerCallback):
    """
    Callback to monitor training performance and save checkpoints on failure.

    Tracks:
    - Throughput (tokens/s)
    - GPU memory peak
    - Step execution time

    Automatically saves checkpoint on exception.
    """

    def __init__(self, save_dir: str):
        """
        Args:
            save_dir: Directory to save checkpoints and metrics
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Metrics storage
        self.step_metrics: List[StepMetrics] = []

        # Timing tracking
        self.step_start_time: Optional[float] = None
        self.last_good_step: int = 0
        self._last_snapshot = None

        # Trainer reference for checkpoint saving
        self.trainer = None
        self._components = {}

        # Device tracking
        self.device = None

    def on_init_end(self, args, state, control, **kwargs):
        """Initialize device tracking"""
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            torch.cuda.reset_peak_memory_stats()
        else:
            self.device = torch.device("cpu")

    def on_train_begin(self, args, state, control, **kwargs):
        # Make a genuine baseline available if the first forward pass fails.
        self._last_snapshot = None
        self.last_good_step = state.global_step
        self._components = {}
        self._last_snapshot = self._snapshot(state, kwargs, "train_begin")
        return control

    @contextmanager
    def protect(self, trainer):
        """Guard trainer.train(), including the interval between callback events."""
        self.trainer = trainer
        try:
            yield trainer
        except (Exception, KeyboardInterrupt) as error:
            self._handle_failure(error, trainer.args, trainer.state, trainer.model)
            raise
        finally:
            self.trainer = None

    def _handle_failure(self, error, args, state, model):
        try:
            self._save_last_good_checkpoint(args, state, model)
        except (Exception, KeyboardInterrupt) as failure:
            if hasattr(error, "add_note"):
                error.add_note(f"Checkpoint write failed: {failure}")

    def on_step_begin(self, args, state, control, **kwargs):
        """Mark step start time and reset memory stats"""
        self.step_start_time = time.perf_counter()

        # Reset GPU memory peak tracking
        if self.device and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def on_step_end(self, args, state, control, **kwargs):
        """
        Record metrics after step completion.
        Wrapped in try-except to save checkpoint on failure.
        """
        try:
            # Calculate step time
            if self.step_start_time is None:
                return control

            step_time = time.perf_counter() - self.step_start_time
            step_time_ms = step_time * 1000

            # Get peak memory
            peak_memory_mb = self._get_peak_memory()

            # Calculate tokens processed
            tokens_per_sec = self._calculate_throughput(
                state=state,
                step_time=step_time,
                **kwargs
            )

            # Store metrics
            metrics = StepMetrics(
                step=state.global_step,
                tokens_per_sec=tokens_per_sec,
                step_time_ms=step_time_ms,
                peak_memory_mb=peak_memory_mb,
                timestamp=time.time()
            )
            snapshot = self._snapshot(state, kwargs, "last_completed")
            self.step_metrics.append(metrics)
            if state.global_step % 100 == 0 and state.is_world_process_zero:
                try:
                    self._save_metrics()
                except (Exception, KeyboardInterrupt):
                    self.step_metrics.pop()
                    raise
            self.last_good_step = state.global_step
            self._last_snapshot = snapshot
        except (Exception, KeyboardInterrupt) as error:
            if self.trainer is None:  # otherwise the outer guard writes once
                self._handle_failure(error, args, state, kwargs.get("model"))
            raise
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            try:
                self._save_metrics()
            except (Exception, KeyboardInterrupt) as error:
                if self.trainer is None:
                    self._handle_failure(error, args, state, kwargs.get("model"))
                raise
        return control

    def _get_peak_memory(self) -> float:
        """Get peak GPU memory in MB"""
        if self.device and self.device.type == "cuda":
            peak_memory_bytes = torch.cuda.max_memory_allocated(self.device)
            return peak_memory_bytes / (1024 ** 2)  # Convert to MB
        return 0.0

    def _calculate_throughput(
        self,
        state: TrainerState,
        step_time: float,
        **kwargs
    ) -> float:
        """
        Calculate tokens/second throughput.

        Attempts to get token count from:
        1. Current batch inputs
        2. Training args (batch_size * max_length)
        """
        try:
            # Try to get from current batch
            if 'inputs' in kwargs and kwargs['inputs'] is not None:
                batch = kwargs['inputs']
                if isinstance(batch, dict) and 'input_ids' in batch:
                    num_tokens = batch['input_ids'].numel()
                    return num_tokens / step_time

            # Fallback: estimate from args if available
            # This is less accurate but works as fallback
            if hasattr(state, 'train_batch_size'):
                # Assume some reasonable sequence length
                # Better to log warning that we're estimating
                estimated_tokens = state.train_batch_size * 512  # Conservative estimate
                return estimated_tokens / step_time

        except Exception:
            pass

        # If we can't calculate, return 0
        return 0.0

    def _save_metrics(self):
        """Save metrics history to JSON file"""
        metrics_file = self.save_dir / "metrics_history.json"

        metrics_data = [asdict(m) for m in self.step_metrics]

        with open(metrics_file, 'w') as f:
            json.dump(metrics_data, f, indent=2)

    def _snapshot(self, state, kwargs, kind):
        for name in ("model", "optimizer", "lr_scheduler", "scaler"):
            if name in kwargs:
                self._components[name] = kwargs[name]
        if self.trainer is not None:
            accelerator = getattr(self.trainer, "accelerator", None)
            self._components["scaler"] = getattr(accelerator, "scaler", None)
        if self._components.get("model") is None:
            return None
        return self._capture(state, kind=kind, **self._components)

    @staticmethod
    def _capture(state, model, optimizer=None, lr_scheduler=None, scaler=None,
                 kind="diagnostic_current_state"):
        model, fsdp = _parallel(model)
        main = state.is_world_process_zero
        diagnostic = kind == "diagnostic_current_state"
        # No emergency collectives: a peer may already have exited.
        if diagnostic and fsdp is not None:
            raise RuntimeError("No completed FSDP snapshot is available")
        distributed = (not diagnostic and dist.is_available() and dist.is_initialized()
                       and dist.get_world_size() > 1)
        rng = _random_state(distributed)
        if diagnostic:
            # Preserve the original human-readable diagnostic schema.
            rng["numpy"] = dict(zip(
                ("generator", "keys", "position", "has_gauss", "cached"), rng["numpy"]))
        random_states = [rng]
        if distributed:
            random_states = [None] * dist.get_world_size() if main else None
            dist.gather_object(rng, random_states, dst=0)
        if not main and fsdp is None:
            return None

        with _full_state(model, fsdp, saving=True):
            weights = model.state_dict() if model is not None else None
            opt = None
            if optimizer is not None:
                opt = (fsdp.optim_state_dict(model, optimizer) if fsdp
                       else optimizer.state_dict())
            if not main:
                return None
            if model is not None and not isinstance(weights, dict):
                raise TypeError("state_dict must be a mapping")
            weights, opt = _freeze(weights), _freeze(opt)

        info = asdict(state) if is_dataclass(state) else copy.deepcopy(state.to_dict())
        if not isinstance(info, dict):
            info = {}
        info["global_step"] = state.global_step
        scheduler = _freeze(lr_scheduler.state_dict()) if lr_scheduler is not None else None
        scale = _freeze(scaler.state_dict()) if scaler is not None else None
        return _Snapshot(info, weights, random_states, opt, scheduler, scale, kind)

    def _save_last_good_checkpoint(self, args, state: TrainerState, model):
        """Write only frozen values. Publish metadata last as a completion marker."""
        if not state.is_world_process_zero:
            return
        snap = self._last_snapshot or self._capture(state, model)
        root = self.save_dir / f"last_good_checkpoint_step_{self.last_good_step}"
        root.mkdir(parents=True, exist_ok=True)
        marker = root / "metadata.json"
        marker.unlink(missing_ok=True)
        for name, value in (("pytorch_model.bin", snap.weights), ("optimizer.pt", snap.optimizer),
                            ("scheduler.pt", snap.scheduler), ("scaler.pt", snap.scaler)):
            if value is not None:
                torch.save(value, root / name)
            else:
                (root / name).unlink(missing_ok=True)
        (root / "trainer_state.json").write_text(json.dumps(snap.state, indent=2), encoding="utf-8")
        torch.save(snap.random_states[0], root / "rng_state.pth")
        if len(snap.random_states) > 1:
            for rank, rng in enumerate(snap.random_states):
                torch.save(rng, root / f"rng_state_{rank}.pth")
        metadata = {
            "last_good_step": self.last_good_step,
            "captured_step": snap.state["global_step"],
            "snapshot_kind": snap.kind,
            "world_size": len(snap.random_states),
            "resumable": (snap.kind != "diagnostic_current_state" and
                          snap.weights is not None and snap.optimizer is not None),
            "saved_at": time.time(),
            "reason": "exception_during_training",
        }
        marker.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def restore_checkpoint(self, checkpoint_dir, model, optimizer, lr_scheduler=None, *, scaler=None):
        """Restore an update boundary and return its TrainerState for a manual loop.

        Rebuild matching objects first. All distributed ranks call this method.
        The caller remains responsible for positioning its data iterator.
        """
        root = Path(checkpoint_dir)
        meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        if not meta["resumable"]:
            raise ValueError("Checkpoint lacks a completed model/optimizer snapshot")
        distributed = dist.is_available() and dist.is_initialized()
        size = dist.get_world_size() if distributed else 1
        if size != meta["world_size"]:
            raise ValueError("World size does not match the checkpoint")
        for component, filename in ((lr_scheduler, "scheduler.pt"), (scaler, "scaler.pt")):
            if (component is not None) != (root / filename).is_file():
                raise ValueError(f"Supply a matching component for {filename}")

        def load(name):
            return torch.load(root / name, map_location="cpu", weights_only=True)

        state = TrainerState.load_from_json(str(root / "trainer_state.json"))
        if not state.global_step == meta["last_good_step"] == meta.get("captured_step"):
            raise ValueError("Trainer state does not match checkpoint step")
        if distributed:
            state.is_world_process_zero = dist.get_rank() == 0
        rng = load(f"rng_state_{dist.get_rank()}.pth" if size > 1 else "rng_state.pth")
        model, fsdp = _parallel(model)
        with _full_state(model, fsdp, saving=False):
            model.load_state_dict(load("pytorch_model.bin"))
            opt = load("optimizer.pt")
            if fsdp:
                opt = fsdp.optim_state_dict_to_load(model, optimizer, opt)
            optimizer.load_state_dict(opt)
        optimizer.zero_grad(set_to_none=True)
        if lr_scheduler is not None:
            lr_scheduler.load_state_dict(load("scheduler.pt"))
        if scaler is not None:
            scaler.load_state_dict(load("scaler.pt"))
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["cpu"])
        if "cuda_all" in rng and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda_all"])
        self.on_train_begin(None, state, None, model=model, optimizer=optimizer,
                            lr_scheduler=lr_scheduler, scaler=scaler)
        return state

    def get_metrics(self) -> Dict:
        """
        Return aggregated metrics summary.

        Returns:
            Dictionary containing:
            - avg_tokens_per_sec: Average throughput
            - peak_memory_mb: Maximum memory usage
            - avg_step_time_ms: Average step time
            - total_steps: Number of steps tracked
            - step_history: List of all step metrics
        """
        if not self.step_metrics:
            return {
                'avg_tokens_per_sec': 0.0,
                'peak_memory_mb': 0.0,
                'avg_step_time_ms': 0.0,
                'total_steps': 0,
                'step_history': []
            }

        # Calculate aggregates
        valid_throughputs = [m.tokens_per_sec for m in self.step_metrics if m.tokens_per_sec > 0]

        return {
            'avg_tokens_per_sec': sum(valid_throughputs) / len(valid_throughputs) if valid_throughputs else 0.0,
            'peak_memory_mb': max(m.peak_memory_mb for m in self.step_metrics),
            'avg_step_time_ms': sum(m.step_time_ms for m in self.step_metrics) / len(self.step_metrics),
            'total_steps': len(self.step_metrics),
            'step_history': [asdict(m) for m in self.step_metrics]
        }


class EnhancedMonitoringCallback(MonitoringCallback):
    """
    Enhanced version with additional features:
    - Moving average smoothing
    - Alert thresholds
    - CPU support
    """

    def __init__(
        self,
        save_dir: str,
        window_size: int = 10,
        memory_threshold_mb: Optional[float] = None,
        throughput_threshold: Optional[float] = None
    ):
        """
        Args:
            save_dir: Directory to save checkpoints and metrics
            window_size: Window for moving average calculation
            memory_threshold_mb: Alert if memory exceeds this (MB)
            throughput_threshold: Alert if throughput drops below this (tokens/s)
        """
        super().__init__(save_dir)
        self.window_size = window_size
        self.memory_threshold_mb = memory_threshold_mb
        self.throughput_threshold = throughput_threshold
        self.alerts: List[Dict] = []

    def on_step_end(self, args, state, control, **kwargs):
        """Enhanced step end with alerting"""
        control = super().on_step_end(args, state, control, **kwargs)

        # Check thresholds
        if self.step_metrics:
            latest = self.step_metrics[-1]

            # Memory alert
            if (self.memory_threshold_mb and
                latest.peak_memory_mb > self.memory_threshold_mb):
                alert = {
                    'step': latest.step,
                    'type': 'memory_threshold_exceeded',
                    'value': latest.peak_memory_mb,
                    'threshold': self.memory_threshold_mb
                }
                self.alerts.append(alert)

            # Throughput alert
            if (self.throughput_threshold and
                latest.tokens_per_sec > 0 and
                latest.tokens_per_sec < self.throughput_threshold):
                alert = {
                    'step': latest.step,
                    'type': 'throughput_below_threshold',
                    'value': latest.tokens_per_sec,
                    'threshold': self.throughput_threshold
                }
                self.alerts.append(alert)

        return control

    def get_metrics(self) -> Dict:
        """Enhanced metrics with moving averages"""
        base_metrics = super().get_metrics()

        # Add moving averages
        if len(self.step_metrics) >= self.window_size:
            recent_metrics = self.step_metrics[-self.window_size:]
            valid_throughputs = [m.tokens_per_sec for m in recent_metrics if m.tokens_per_sec > 0]

            base_metrics['moving_avg_tokens_per_sec'] = (
                sum(valid_throughputs) / len(valid_throughputs) if valid_throughputs else 0.0
            )
            base_metrics['moving_avg_step_time_ms'] = (
                sum(m.step_time_ms for m in recent_metrics) / len(recent_metrics)
            )

        # Add alerts
        base_metrics['alerts'] = self.alerts

        return base_metrics
