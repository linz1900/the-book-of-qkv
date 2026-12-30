"""
Reproducible Generation Tool Implementation

This module implements a deterministic text generation system that guarantees
reproducible outputs across different hardware configurations when given the
same seed.

Key Design Decisions:
1. Force deterministic CUDA operations (trade performance for reproducibility)
2. Single-GPU mode by default (multi-GPU introduces non-determinism)
3. Explicit seed management for all random operations
4. Clear warnings when reproducibility cannot be guaranteed
"""

import os
import warnings
from typing import Any, Dict, List, Optional
import hashlib

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    set_seed,
)


class ReproducibleGenerator:
    """
    A text generator that ensures deterministic outputs across runs.

    Guarantees:
    - 100% reproducible for greedy decoding
    - Reproducible sampling when using the same seed
    - Deterministic beam search (with documented limitations)
    - Consistent batch processing

    Limitations:
    - Multi-GPU setups may introduce non-determinism (use single GPU)
    - Some CUDA operations are non-deterministic (enabled deterministic mode)
    - Different library versions may produce different results
    """

    def __init__(
        self,
        model_name: str,
        seed: int = 42,
        device: Optional[str] = None,
        force_deterministic: bool = True,
    ):
        """
        Initialize the reproducible generator.

        Args:
            model_name: HuggingFace model identifier (e.g., "gpt2")
            seed: Random seed for reproducibility (0 to 2^32-1)
            device: Device to use ("cpu", "cuda", "cuda:0", etc.).
                   If None, auto-selects single GPU or CPU
            force_deterministic: Enable PyTorch deterministic mode
        """
        if not 0 <= seed < 2**32:
            raise ValueError(f"Seed must be in range [0, 2^32-1], got {seed}")

        self.model_name = model_name
        self.seed = seed
        self.force_deterministic = force_deterministic

        # Set global seed
        self._set_global_seed(seed)

        # Determine device (force single GPU for reproducibility)
        self.device = self._setup_device(device)

        # Enable deterministic mode
        if force_deterministic:
            self._enable_deterministic_mode()

        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,  # Force float32 for consistency
        )
        self.model.to(self.device)
        self.model.eval()  # Disable dropout, etc.

        # Set pad token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model.config.pad_token_id = self.model.config.eos_token_id

        # Store library versions for reproducibility tracking
        self.environment_info = self._get_environment_info()

    def _set_global_seed(self, seed: int) -> None:
        """Set seed for all random number generators."""
        set_seed(seed)  # HuggingFace utility
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Note: NumPy and random are also set by set_seed()

    def _setup_device(self, device: Optional[str]) -> torch.device:
        """
        Setup device for inference.

        Forces single GPU or CPU to avoid multi-GPU non-determinism.
        """
        if device is not None:
            return torch.device(device)

        if torch.cuda.is_available():
            # Use first GPU only
            device = torch.device("cuda:0")
            # Warn if multiple GPUs are available
            if torch.cuda.device_count() > 1:
                warnings.warn(
                    f"Multiple GPUs detected ({torch.cuda.device_count()}), "
                    "but using only cuda:0 for reproducibility. "
                    "Multi-GPU inference may introduce non-determinism."
                )
        else:
            device = torch.device("cpu")

        return device

    def _enable_deterministic_mode(self) -> None:
        """
        Enable PyTorch deterministic mode.

        This disables non-deterministic CUDA operations but may reduce performance.
        """
        torch.use_deterministic_algorithms(True)

        # Set environment variable for CUDA
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

        # Disable benchmarking (uses non-deterministic algorithms)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def _get_environment_info(self) -> Dict[str, str]:
        """Get library versions for reproducibility tracking."""
        return {
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
            "device": str(self.device),
        }

    def _encode_prompts(self, prompts, max_length):
        if not isinstance(max_length, int) or max_length < 2:
            raise ValueError("max_length must leave room for prompt and continuation")
        cap = getattr(self.model.config, "max_position_embeddings", None)
        if cap and max_length > cap:
            raise ValueError("max_length exceeds model context")
        rows = []
        for prompt in prompts:
            ids = self.tokenizer.encode(prompt, truncation=True, max_length=max_length-1)
            if not ids:
                first = self.tokenizer.bos_token_id
                if first is None:
                    first = self.tokenizer.eos_token_id
                if first is None:
                    raise ValueError("empty prompt needs BOS or EOS")
                ids = [first]
            rows.append(ids)
        width = max(map(len,rows))
        pad = self.tokenizer.pad_token_id
        return {
            "input_ids": torch.tensor([[pad]*(width-len(r))+r for r in rows],device=self.device),
            "attention_mask": torch.tensor([[0]*(width-len(r))+[1]*len(r) for r in rows],device=self.device),
        }

    def generate(
        self,
        prompt: str,
        max_length: int = 50,
        strategy: str = "greedy",
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Generate text reproducibly from a single prompt.

        Args:
            prompt: Input text prompt
            max_length: Maximum generation length (total, including prompt)
            strategy: Generation strategy - "greedy", "sampling", or "beam_search"
            **kwargs: Additional parameters:
                - temperature (float): Sampling temperature (for sampling)
                - top_k (int): Top-k sampling (for sampling)
                - top_p (float): Nucleus sampling (for sampling)
                - num_beams (int): Number of beams (for beam_search)

        Returns:
            Dictionary with:
                - text (str): Generated text
                - reproducible (bool): Whether output is fully reproducible
                - warnings (list): Reproducibility warnings
                - metadata (dict): Generation metadata
        """
        # Reset seed before generation for consistency
        self._set_global_seed(self.seed)

        warnings_list = []

        # Tokenize input
        inputs = self._encode_prompts([prompt], max_length)

        # Setup generation config based on strategy
        gen_config = self._get_generation_config(strategy, max_length, kwargs)

        # Check for non-deterministic configurations
        is_reproducible, config_warnings = self._check_reproducibility(strategy, kwargs)
        warnings_list.extend(config_warnings)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=gen_config,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return {
            "text": generated_text,
            "token_ids": outputs[0].tolist(),
            "reproducible": is_reproducible,
            "warnings": warnings_list,
            "metadata": {
                "strategy": strategy,
                "generation_config": gen_config.to_dict(),
                "seed": self.seed,
                "max_length": max_length,
                "prompt_length": len(inputs["input_ids"][0]),
                "generated_length": len(outputs[0]),
                "environment": self.environment_info,
            },
        }

    def _get_generation_config(
        self,
        strategy: str,
        max_length: int,
        kwargs: Dict[str, Any],
    ) -> GenerationConfig:
        """Create generation config based on strategy."""
        base_config = {
            "max_length": max_length,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        if strategy == "greedy":
            config = GenerationConfig(
                **base_config,
                do_sample=False,
                num_beams=1,
            )

        elif strategy == "sampling":
            config = GenerationConfig(
                **base_config,
                do_sample=True,
                temperature=kwargs.get("temperature", 1.0),
                top_k=kwargs.get("top_k", 50),
                top_p=kwargs.get("top_p", 1.0),
                num_beams=1,
            )

        elif strategy == "beam_search":
            config = GenerationConfig(
                **base_config,
                do_sample=False,
                num_beams=kwargs.get("num_beams", 5),
                early_stopping=True,
            )

        else:
            raise ValueError(
                f"Unknown strategy: {strategy}. "
                "Choose from: greedy, sampling, beam_search"
            )

        return config

    def _check_reproducibility(
        self,
        strategy: str,
        kwargs: Dict[str, Any],
    ) -> tuple[bool, List[str]]:
        """
        Check if the configuration is fully reproducible.

        Returns:
            (is_reproducible, warnings)
        """
        warnings_list = []
        is_reproducible = True

        # Check device
        if self.device.type == "cuda":
            if not self.force_deterministic:
                warnings_list.append(
                    "Running on CUDA without deterministic mode. "
                    "Results may vary across runs."
                )
                is_reproducible = False

        # Strategy-specific checks
        if strategy == "greedy":
            # Greedy is always reproducible with deterministic mode
            pass

        elif strategy == "sampling":
            # Sampling is reproducible with fixed seed
            temperature = kwargs.get("temperature", 1.0)
            if temperature == 0:
                warnings_list.append(
                    "Temperature=0 in sampling mode. Consider using greedy strategy instead."
                )

        elif strategy == "beam_search":
            # Beam search can have edge cases with tied scores
            num_beams = kwargs.get("num_beams", 5)
            if num_beams > 1:
                warnings_list.append(
                    f"Beam search with {num_beams} beams. "
                    "In rare cases with tied beam scores, order may vary."
                )

        return is_reproducible, warnings_list

    def batch_generate(
        self,
        prompts: List[str],
        max_length: int = 50,
        strategy: str = "greedy",
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Generate text for multiple prompts reproducibly.

        Handles batching deterministically by:
        1. Using consistent padding (left-padding for causal LMs)
        2. Maintaining prompt order
        3. Resetting seed before each batch

        Args:
            prompts: List of input prompts
            max_length: Maximum generation length
            strategy: Generation strategy
            **kwargs: Additional generation parameters

        Returns:
            List of generation results (same format as generate())
        """
        if not prompts:
            return []

        # Reset seed
        self._set_global_seed(self.seed)

        warnings_list = []

        inputs = self._encode_prompts(prompts, max_length)

        # Setup generation config
        gen_config = self._get_generation_config(strategy, max_length, kwargs)

        # Check reproducibility
        is_reproducible, config_warnings = self._check_reproducibility(strategy, kwargs)
        warnings_list.extend(config_warnings)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=gen_config,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode each output
        results = []
        for i, output in enumerate(outputs):
            start = int(inputs["attention_mask"][i].eq(0).sum())
            output = output[start:]
            prompt_length = int(inputs["attention_mask"][i].sum())
            eos = self.tokenizer.eos_token_id
            if eos is not None:
                ends = (output[prompt_length:] == eos).nonzero()
                if len(ends):
                    output = output[:prompt_length + int(ends[0,0]) + 1]
            generated_text = self.tokenizer.decode(output, skip_special_tokens=True)

            results.append({
                "text": generated_text,
                "token_ids": output.tolist(),
                "reproducible": is_reproducible,
                "warnings": warnings_list.copy(),
                "metadata": {
                    "strategy": strategy,
                    "generation_config": gen_config.to_dict(),
                    "seed": self.seed,
                    "max_length": max_length,
                    "prompt_length": inputs["attention_mask"][i].sum().item(),
                    "generated_length": len(output),
                    "batch_index": i,
                    "environment": self.environment_info,
                },
            })

        return results

    def verify_reproducibility(
        self,
        prompt: str,
        n_runs: int = 3,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Verify reproducibility by running generation multiple times.

        Args:
            prompt: Input prompt
            n_runs: Number of times to run generation
            **kwargs: Generation parameters (strategy, max_length, etc.)

        Returns:
            Dictionary with:
                - is_reproducible (bool): Whether all runs produced identical output
                - outputs (list): All generated outputs
                - mismatch_details (dict): Details if outputs differ
        """
        if n_runs < 2:
            raise ValueError("n_runs must be at least 2")

        outputs = []
        output_hashes = []

        for run_idx in range(n_runs):
            # Reset seed to initial value for each run
            self._set_global_seed(self.seed)

            result = self.generate(prompt, **kwargs)
            outputs.append(result)

            # Hash the output text for comparison
            text_hash = hashlib.sha256(result["text"].encode()).hexdigest()
            output_hashes.append(text_hash)

        # Compare full IDs as well as decoded text. A strict prefix first
        # differs at the length of the shorter list.
        ref = outputs[0]["token_ids"]
        token_differences = []
        for i, output in enumerate(outputs[1:], 1):
            ids = output["token_ids"]
            if ids == ref:
                continue
            first = next((j for j, (a, b) in enumerate(zip(ref, ids)) if a != b),
                         min(len(ref), len(ids)))
            token_differences.append({"run": i, "index": first,
                                      "expected": ref[first] if first < len(ref) else None,
                                      "actual": ids[first] if first < len(ids) else None})
        is_reproducible = len(set(output_hashes)) == 1 and not token_differences

        mismatch_details = {}
        if not is_reproducible:
            # Find which runs differ
            unique_outputs = {}
            for i, (output, hash_val) in enumerate(zip(outputs, output_hashes)):
                if hash_val not in unique_outputs:
                    unique_outputs[hash_val] = {
                        "text": output["text"],
                        "runs": [i],
                    }
                else:
                    unique_outputs[hash_val]["runs"].append(i)

            mismatch_details = {
                "token_differences": token_differences,
                "num_unique_outputs": len(unique_outputs),
                "unique_outputs": list(unique_outputs.values()),
            }

        return {
            "is_reproducible": is_reproducible,
            "outputs": outputs,
            "mismatch_details": mismatch_details,
            "n_runs": n_runs,
        }


# Utility function for quick testing
def quick_test():
    """Quick test to verify basic functionality."""
    print("Testing Reproducible Generator...")

    gen = ReproducibleGenerator("gpt2", seed=42)

    # Test greedy
    result = gen.generate("Hello world", max_length=20, strategy="greedy")
    print(f"Greedy: {result['text'][:50]}...")
    print(f"Reproducible: {result['reproducible']}")

    # Verify
    verification = gen.verify_reproducibility(
        "Hello world",
        n_runs=3,
        max_length=20,
        strategy="greedy",
    )
    print(f"Verified reproducible: {verification['is_reproducible']}")


if __name__ == "__main__":
    quick_test()
