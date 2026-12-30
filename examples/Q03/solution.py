"""
Checkpoint loading and placement experiments.

This module provides robust checkpoint loading with automatic format detection,
dtype/device mapping, and comprehensive reporting.
"""

import json
import hashlib
import time
import warnings
from pathlib import Path
from typing import Dict, Any, Optional, Union, List, Tuple
from collections import defaultdict

import torch
import numpy as np


def load_checkpoint(
    checkpoint_path: Union[str, Path],
    dtype: Optional[Union[str, torch.dtype]] = None,
    device_map: Optional[Union[str, Dict[str, Union[str, int]]]] = None,
    strict: bool = True,
    lazy_load: bool = False,
    *, max_memory: Optional[Dict[str, int]] = None
) -> Dict[str, Any]:
    """
    Auto-discover and load model checkpoint with dtype/device mapping.

    Args:
        checkpoint_path: Path to checkpoint directory or file
        dtype: Target dtype for tensors
        device_map: Device mapping strategy or dict
        strict: Whether to raise error on missing/unexpected tensors
        lazy_load: Read ordinary Safetensors checkpoints key by key.
        max_memory: Byte budgets for balanced Safetensors placement.
            Keep the checkpoint immutable while using the returned mapping.

    Returns:
        Dictionary containing state_dict, metadata, and detailed report
    """
    start_time = time.time()
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")

    # Parse dtype
    target_dtype = _parse_dtype(dtype)

    # Initialize loader
    loader = CheckpointLoader(
        checkpoint_path=checkpoint_path,
        target_dtype=target_dtype,
        device_map=device_map,
        strict=strict,
        lazy_load=lazy_load
    )

    # Discover files
    discovered_files = loader.discover_files()

    if device_map == "balanced":
        if not strict:
            raise ValueError("balanced loading requires strict checking")
        state_dict = _load_balanced(loader, discovered_files, max_memory)
    else:
        if max_memory is not None:
            raise ValueError("max_memory requires balanced placement")
        state_dict = loader.load_state_dict()

    # Build metadata and report
    loading_time = time.time() - start_time
    metadata = loader.build_metadata(discovered_files)
    report = loader.build_report(discovered_files, loading_time)

    return {
        "state_dict": state_dict,
        "metadata": metadata,
        "report": report
    }


class CheckpointLoader:
    """Handles checkpoint discovery and loading operations."""

    def __init__(
        self,
        checkpoint_path: Path,
        target_dtype: Optional[torch.dtype],
        device_map: Optional[Union[str, Dict[str, Union[str, int]]]],
        strict: bool,
        lazy_load: bool
    ):
        self.checkpoint_path = checkpoint_path
        self.target_dtype = target_dtype
        self.device_map = device_map
        self.strict = strict
        self.lazy_load = lazy_load

        self.warnings_list: List[str] = []
        self.errors_list: List[str] = []
        self.tensor_info: Dict[str, Dict[str, Any]] = {}
        self.file_checksums: Dict[str, str] = {}

    def discover_files(self) -> Dict[str, Any]:
        """
        Discover checkpoint files and parse index if present.

        Returns:
            Dict with discovered files, format, and index info
        """
        if self.checkpoint_path.is_file():
            return self._discover_single_file()
        elif self.checkpoint_path.is_dir():
            return self._discover_directory()
        else:
            raise ValueError(f"Invalid checkpoint path: {self.checkpoint_path}")

    def _discover_single_file(self) -> Dict[str, Any]:
        """Handle single checkpoint file."""
        file_path = self.checkpoint_path

        if file_path.suffix == ".safetensors":
            checkpoint_format = "safetensors"
        elif file_path.suffix == ".bin":
            checkpoint_format = "pytorch"
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

        return {
            "format": checkpoint_format,
            "files": [file_path],
            "index_file": None,
            "weight_map": None,
            "is_sharded": False
        }

    def _discover_directory(self) -> Dict[str, Any]:
        """Discover files in checkpoint directory."""
        # Look for index files first
        index_patterns = [
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
            "model.safetensors.index.json",
        ]

        index_file = None
        for pattern in index_patterns:
            potential_index = self.checkpoint_path / pattern
            if potential_index.exists():
                index_file = potential_index
                break

        # If index file exists, it's a sharded checkpoint
        if index_file:
            return self._parse_sharded_checkpoint(index_file)

        # Otherwise, discover files directly
        safetensor_files = sorted(self.checkpoint_path.glob("*.safetensors"))
        bin_files = sorted(self.checkpoint_path.glob("*.bin"))

        safetensor_files = [f for f in safetensor_files if not f.name.startswith(".")]
        bin_files = [f for f in bin_files if not f.name.startswith(".")]
        # Filter out index files
        bin_files = [f for f in bin_files if not f.name.endswith(".index.json")]

        if safetensor_files and bin_files:
            self.warnings_list.append(
                "Mixed safetensors and bin files detected. Prioritizing safetensors."
            )
            checkpoint_format = "safetensors"
            files = safetensor_files
        elif safetensor_files:
            checkpoint_format = "safetensors"
            files = safetensor_files
        elif bin_files:
            checkpoint_format = "pytorch"
            files = bin_files
        else:
            raise FileNotFoundError(
                f"No checkpoint files found in {self.checkpoint_path}"
            )

        return {
            "format": checkpoint_format,
            "files": files,
            "index_file": None,
            "weight_map": None,
            "is_sharded": len(files) > 1
        }

    def _parse_sharded_checkpoint(self, index_file: Path) -> Dict[str, Any]:
        """Parse sharded checkpoint index file."""
        try:
            with open(index_file, "r") as f:
                index_data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse index file {index_file}: {e}")

        if not isinstance(index_data, dict):
            raise ValueError("index must be a dictionary")
        weight_map = index_data.get("weight_map", {})
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid index file: missing weight_map in {index_file}")

        if any(not isinstance(v, str) or not v.strip()
               for pair in weight_map.items() for v in pair):
            raise ValueError("expected nonempty string names")
        if len({Path(v).suffix for v in weight_map.values()}) != 1:
            raise ValueError("mixed shard formats")
        # Determine format from file extensions
        unique_files = sorted(set(weight_map.values()))
        if not unique_files:
            raise ValueError(f"No files referenced in index {index_file}")

        first_file = unique_files[0]
        if first_file.endswith(".safetensors"):
            checkpoint_format = "safetensors"
        elif first_file.endswith(".bin"):
            checkpoint_format = "pytorch"
        else:
            raise ValueError(f"Unknown file format in index: {first_file}")

        # Resolve file paths
        files = []
        for filename in unique_files:
            file_path = self.checkpoint_path / filename
            if not file_path.resolve().is_relative_to(self.checkpoint_path.resolve()):
                raise ValueError("shard outside checkpoint directory")
            if not file_path.exists():
                error_msg = f"File referenced in index not found: {filename}"
                if self.strict:
                    raise FileNotFoundError(error_msg)
                else:
                    self.errors_list.append(error_msg)
            else:
                files.append(file_path)

        if not files:
            raise FileNotFoundError(
                f"None of the files referenced in {index_file} were found"
            )

        return {
            "format": checkpoint_format,
            "files": files,
            "index_file": index_file,
            "weight_map": weight_map,
            "is_sharded": True
        }

    def load_state_dict(self) -> Dict[str, torch.Tensor]:
        """Load state dictionary from discovered files."""
        discovered = self.discover_files()
        checkpoint_format = discovered["format"]
        files = discovered["files"]
        weight_map = discovered.get("weight_map")

        state_dict = {}

        if checkpoint_format == "safetensors":
            state_dict = self._load_safetensors(files, weight_map)
        elif checkpoint_format == "pytorch":
            state_dict = self._load_pytorch(files, weight_map)
        else:
            raise ValueError(f"Unknown checkpoint format: {checkpoint_format}")

        if weight_map:
            missing = sorted(set(weight_map) - set(state_dict))
            if missing:
                message = f"Missing indexed tensors: {missing}"
                if self.strict:
                    raise RuntimeError(message)
                self.errors_list.append(message)
        # Apply dtype conversion and device mapping
        state_dict = self._apply_transformations(state_dict)

        return state_dict

    def _accept(self, key, file_path, weight_map, loaded):
        if weight_map is not None:
            expected = weight_map.get(key)
            if expected is None or (self.checkpoint_path / expected).resolve() != file_path.resolve():
                message = f"Index mismatch for {key} in {file_path.name}, expected {expected}"
                if self.strict:
                    raise ValueError(message)
                self.errors_list.append(message)
                return False
        if key in loaded:
            message = f"Duplicate tensor {key} in {file_path.name}"
            if self.strict:
                raise ValueError(message)
            self.errors_list.append(message)
            return False
        return True

    def _load_safetensors(
        self,
        files: List[Path],
        weight_map: Optional[Dict[str, str]]
    ) -> Dict[str, torch.Tensor]:
        """Load safetensors files."""
        try:
            from safetensors import safe_open
            from safetensors.torch import load_file
        except ImportError:
            raise ImportError(
                "safetensors library is required. Install with: pip install safetensors"
            )

        state_dict = {}

        for file_path in files:
            try:
                # Compute checksum
                self.file_checksums[self._source_name(file_path)] = self._compute_checksum(file_path)

                # Load with memory mapping for efficiency
                if self.lazy_load:
                    # For lazy loading, we use safe_open
                    with safe_open(file_path, framework="pt", device="cpu") as f:
                        for key in f.keys():
                            tensor = f.get_tensor(key)
                            if not self._accept(key, file_path, weight_map, state_dict):
                                continue
                            state_dict[key] = tensor
                            self._record_tensor_info(key, tensor, self._source_name(file_path))
                else:
                    # Regular loading
                    loaded = load_file(str(file_path))
                    for key, tensor in loaded.items():
                        if not self._accept(key, file_path, weight_map, state_dict):
                            continue
                        state_dict[key] = tensor
                        self._record_tensor_info(key, tensor, self._source_name(file_path))

            except Exception as e:
                error_msg = f"Failed to load {file_path.name}: {str(e)}"
                if self.strict:
                    raise RuntimeError(error_msg)
                else:
                    self.errors_list.append(error_msg)

        return state_dict

    def _load_pytorch(
        self,
        files: List[Path],
        weight_map: Optional[Dict[str, str]]
    ) -> Dict[str, torch.Tensor]:
        """Load PyTorch bin files."""
        state_dict = {}

        for file_path in files:
            try:
                # Compute checksum
                self.file_checksums[self._source_name(file_path)] = self._compute_checksum(file_path)

                # Load with weights_only=True for security
                try:
                    loaded = torch.load(
                        file_path,
                        map_location="cpu",
                        weights_only=True
                    )
                except TypeError as exc:
                    raise RuntimeError("A weights_only-compatible torch build is required") from exc

                # Handle different checkpoint structures
                if isinstance(loaded, dict):
                    # Check if it's wrapped in a "state_dict" key
                    if "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
                        loaded = loaded["state_dict"]

                    for key, tensor in loaded.items():
                        if isinstance(tensor, torch.Tensor):
                            if not self._accept(key, file_path, weight_map, state_dict):
                                continue
                            state_dict[key] = tensor
                            self._record_tensor_info(key, tensor, self._source_name(file_path))
                        else:
                            self.warnings_list.append(
                                f"Skipping non-tensor key: {key} (type: {type(tensor)})"
                            )
                else:
                    raise ValueError(f"Unexpected checkpoint structure in {file_path.name}")

            except Exception as e:
                error_msg = f"Failed to load {file_path.name}: {str(e)}"
                if self.strict:
                    raise RuntimeError(error_msg)
                else:
                    self.errors_list.append(error_msg)

        return state_dict

    def _apply_transformations(
        self,
        state_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Apply dtype conversion and device mapping."""
        transformed = {}

        for key, tensor in state_dict.items():
            # Apply dtype conversion
            if self.target_dtype is not None and tensor.dtype != self.target_dtype:
                try:
                    tensor = tensor.to(dtype=self.target_dtype)
                except Exception as e:
                    self.warnings_list.append(
                        f"Failed to convert {key} to {self.target_dtype}: {e}"
                    )

            # Apply device mapping
            device = self._get_device_for_tensor(key)
            if device is not None:
                try:
                    tensor = tensor.to(device=device)
                except Exception as e:
                    self.warnings_list.append(
                        f"Failed to move {key} to {device}: {e}"
                    )

            transformed[key] = tensor

            # Update tensor info with final dtype and device
            if key in self.tensor_info:
                self.tensor_info[key]["dtype"] = str(tensor.dtype).replace("torch.", "")
                self.tensor_info[key]["device"] = str(tensor.device)
                self.tensor_info[key]["element_size"] = tensor.element_size()

        return transformed

    def _get_device_for_tensor(self, tensor_name: str) -> Optional[torch.device]:
        """Determine device for a tensor based on device_map."""
        if self.device_map is None:
            return None

        if isinstance(self.device_map, str):
            if self.device_map == "auto":
                # Simple auto strategy: use cuda if available, else cpu
                return torch.device("cuda" if torch.cuda.is_available() else "cpu")
            elif self.device_map == "cpu":
                return torch.device("cpu")
            elif self.device_map.startswith("cuda"):
                return torch.device(self.device_map)
            else:
                raise ValueError(f"Unknown device_map strategy: {self.device_map}")

        elif isinstance(self.device_map, dict):
            # Check for exact match
            if tensor_name in self.device_map:
                device_spec = self.device_map[tensor_name]
                return self._parse_device(device_spec)

            # Check for prefix match (e.g., "layer.0" matches "layer.0.weight")
            for prefix, device_spec in self.device_map.items():
                if tensor_name.startswith(prefix):
                    return self._parse_device(device_spec)

            # No match found
            return None

        else:
            raise TypeError(f"Invalid device_map type: {type(self.device_map)}")

    def _parse_device(self, device_spec: Union[str, int]) -> torch.device:
        """Parse device specification."""
        if isinstance(device_spec, int):
            return torch.device(f"cuda:{device_spec}")
        elif isinstance(device_spec, str):
            return torch.device(device_spec)
        else:
            raise TypeError(f"Invalid device specification: {device_spec}")

    def _record_tensor_info(
        self,
        tensor_name: str,
        tensor: torch.Tensor,
        source_file: str
    ):
        """Record information about a loaded tensor."""
        self.tensor_info[tensor_name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "device": str(tensor.device),
            "source_file": source_file,
            "element_size": tensor.element_size(),
            "num_params": tensor.numel()
        }

    def _source_name(self, path: Path) -> str:
        if path == self.checkpoint_path:
            return path.name
        return path.relative_to(self.checkpoint_path).as_posix()

    def _compute_checksum(self, file_path: Path) -> str:
        """Compute SHA256 checksum of a file."""
        sha256_hash = hashlib.sha256()

        # Read file in chunks for memory efficiency
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)

        return f"sha256:{sha256_hash.hexdigest()}"

    def build_metadata(self, discovered: Dict[str, Any]) -> Dict[str, Any]:
        """Build metadata dictionary."""
        # Count dtypes and devices
        dtype_counts = defaultdict(int)
        device_counts = defaultdict(int)
        total_params = 0

        for info in self.tensor_info.values():
            dtype_counts[info["dtype"]] += 1
            device_counts[info["device"]] += 1
            total_params += info["num_params"]

        # Estimate memory footprint
        memory_bytes = 0
        for tensor_name, info in self.tensor_info.items():
            memory_bytes += info["num_params"] * info["element_size"]

        memory_mb = memory_bytes / (1024 * 1024)

        return {
            "checkpoint_format": discovered["format"],
            "num_files": len(discovered["files"]),
            "num_tensors": len(self.tensor_info),
            "total_params": total_params,
            "memory_footprint_mb": round(memory_mb, 2),
            "discovered_files": [self._source_name(f) for f in discovered["files"]],
            "index_file": discovered["index_file"].name if discovered["index_file"] else None,
            "dtypes": dict(dtype_counts),
            "devices": dict(device_counts)
        }

    def build_report(
        self,
        discovered: Dict[str, Any],
        loading_time: float
    ) -> Dict[str, Any]:
        """Build detailed loading report."""
        return {
            "loading_time_sec": round(loading_time, 3),
            "file_checksums": self.file_checksums,
            "tensor_mapping": self.tensor_info,
            "warnings": self.warnings_list,
            "errors": self.errors_list
        }


def _parse_dtype(dtype: Optional[Union[str, torch.dtype]]) -> Optional[torch.dtype]:
    """Parse dtype specification to torch.dtype."""
    if dtype is None:
        return None

    if isinstance(dtype, torch.dtype):
        return dtype

    dtype_map = {
        "float32": torch.float32,
        "float": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "half": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float64": torch.float64,
        "double": torch.float64,
        "int8": torch.int8,
        "int16": torch.int16,
        "int32": torch.int32,
        "int": torch.int32,
        "int64": torch.int64,
        "long": torch.int64,
        "uint8": torch.uint8,
        "bool": torch.bool,
    }

    dtype_str = dtype.lower()
    if dtype_str in dtype_map:
        return dtype_map[dtype_str]
    else:
        raise ValueError(f"Unknown dtype: {dtype}")




from collections.abc import Mapping
from fractions import Fraction


def plan_placement(sizes, budgets):
    """Place large tensors first, minimizing projected fractional occupancy."""
    if not isinstance(budgets, dict) or not budgets or any(
        not isinstance(k, str) or not k or type(n) is not int or n < 0
        for k, n in budgets.items()
    ):
        raise ValueError("supply nonnegative byte budgets by device")
    if any(type(n) is not int or n < 0 for n in sizes.values()):
        raise ValueError("invalid tensor size")
    used = dict.fromkeys(budgets, 0)
    plan = {}
    for name in sorted(sizes, key=lambda k: (-sizes[k], k)):
        size = sizes[name]
        fits = [k for k, n in budgets.items() if n and used[k] + size <= n]
        if fits:
            target = min(fits, key=lambda k: Fraction(used[k] + size, budgets[k]))
            used[target] += size
            plan[name] = target
        else:
            plan[name] = "disk"
    return plan


class _BackedWeights(Mapping):
    """Disk entries are reopened on access. The caller controls their lifetime."""
    def __init__(self, paths, resident, dtype):
        self._paths = paths
        self._resident = resident
        self._dtype = dtype

    def __iter__(self):
        return iter(self._paths)

    def __len__(self):
        return len(self._paths)

    def __contains__(self, key):
        return key in self._paths

    def __getitem__(self, key):
        if key in self._resident:
            return self._resident[key]
        from safetensors import safe_open
        with safe_open(self._paths[key], framework="pt", device="cpu") as f:
            tensor = f.get_tensor(key)
            return tensor.to(dtype=self._dtype or tensor.dtype, copy=True)


def _load_balanced(loader, discovered, budgets):
    """Validate ownership before retaining any weight."""
    from safetensors import safe_open
    plan_placement({}, budgets)
    for target in budgets:
        try:
            device = torch.device(target)
        except (ValueError, RuntimeError, TypeError) as exc:
            raise ValueError("invalid device") from exc
        if target != "cpu" and not (device.type == "cuda" and device.index is not None
                                    and str(device) == target):
            raise ValueError("use cpu or cuda:<index> for each budget")
    if discovered["format"] != "safetensors":
        raise ValueError("on-demand access requires Safetensors")
    index = discovered.get("weight_map")
    paths, sizes = {}, {}
    for path in discovered["files"]:
        source = loader._source_name(path)
        loader.file_checksums[source] = loader._compute_checksum(path)
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():
                loader._accept(name, path, index, paths)
                tensor = f.get_tensor(name)
                dtype = loader.target_dtype or tensor.dtype
                width = torch.empty((), dtype=dtype).element_size()
                loader._record_tensor_info(name, tensor, source)
                loader.tensor_info[name].update(dtype=str(dtype).removeprefix("torch."),
                                                element_size=width)
                paths[name] = path
                sizes[name] = width * tensor.numel()
                del tensor
    if index is not None and set(index) != set(paths):
        raise RuntimeError("missing indexed tensors")
    plan = plan_placement(sizes, budgets)
    resident = {}
    table = _BackedWeights(paths, resident, loader.target_dtype)
    for key, storage in plan.items():
        if storage != "disk":
            resident[key] = table[key].to(storage)
        loader.tensor_info[key]["device"] = storage
    return table
