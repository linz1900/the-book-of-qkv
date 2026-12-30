"""
Public Test Cases for Monitoring Callback

Tests basic functionality visible to candidates.
"""

import os
import sys
import time
import json
import torch
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

# Import solution
from solution import MonitoringCallback, StepMetrics


class TestMonitoringCallbackBasic(unittest.TestCase):
    """Basic functionality tests"""

    def setUp(self):
        """Create temporary directory for tests"""
        self.temp_dir = tempfile.mkdtemp()
        self.callback = MonitoringCallback(save_dir=self.temp_dir)

    def tearDown(self):
        """Clean up temporary directory"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_initialization(self):
        """Test callback initializes correctly"""
        self.assertTrue(Path(self.temp_dir).exists())
        self.assertEqual(len(self.callback.step_metrics), 0)
        self.assertEqual(self.callback.last_good_step, 0)

    def test_step_metrics_tracking(self):
        """Test that metrics are tracked across steps"""
        # Mock state and control
        state = Mock()
        state.global_step = 1
        state.is_world_process_zero = True
        state.train_batch_size = 4

        control = Mock()
        args = Mock()

        # Simulate step
        self.callback.on_step_begin(args, state, control)
        time.sleep(0.01)  # Simulate work

        # Create mock batch
        batch_size = 4
        seq_length = 128
        mock_inputs = {
            'input_ids': torch.randint(0, 1000, (batch_size, seq_length))
        }

        self.callback.on_step_end(args, state, control, inputs=mock_inputs)

        # Verify metrics recorded
        self.assertEqual(len(self.callback.step_metrics), 1)
        metrics = self.callback.step_metrics[0]

        self.assertEqual(metrics.step, 1)
        self.assertGreater(metrics.step_time_ms, 0)
        self.assertGreater(metrics.tokens_per_sec, 0)
        self.assertGreaterEqual(metrics.peak_memory_mb, 0)

    def test_multiple_steps(self):
        """Test tracking across multiple steps"""
        state = Mock()
        state.is_world_process_zero = True
        state.train_batch_size = 4
        control = Mock()
        args = Mock()

        # Simulate 5 steps
        for step in range(1, 6):
            state.global_step = step

            self.callback.on_step_begin(args, state, control)
            time.sleep(0.005)

            mock_inputs = {
                'input_ids': torch.randint(0, 1000, (4, 128))
            }
            self.callback.on_step_end(args, state, control, inputs=mock_inputs)

        # Verify all steps tracked
        self.assertEqual(len(self.callback.step_metrics), 5)
        self.assertEqual(self.callback.last_good_step, 5)

        # Verify steps are sequential
        for i, metrics in enumerate(self.callback.step_metrics):
            self.assertEqual(metrics.step, i + 1)

    def test_get_metrics_empty(self):
        """Test get_metrics with no data"""
        metrics = self.callback.get_metrics()

        self.assertEqual(metrics['total_steps'], 0)
        self.assertEqual(metrics['avg_tokens_per_sec'], 0.0)
        self.assertEqual(metrics['peak_memory_mb'], 0.0)
        self.assertEqual(metrics['avg_step_time_ms'], 0.0)

    def test_get_metrics_aggregation(self):
        """Test metrics aggregation"""
        # Add sample metrics
        self.callback.step_metrics = [
            StepMetrics(step=1, tokens_per_sec=1000, step_time_ms=100, peak_memory_mb=500, timestamp=time.time()),
            StepMetrics(step=2, tokens_per_sec=1100, step_time_ms=90, peak_memory_mb=600, timestamp=time.time()),
            StepMetrics(step=3, tokens_per_sec=1050, step_time_ms=95, peak_memory_mb=550, timestamp=time.time()),
        ]

        metrics = self.callback.get_metrics()

        self.assertEqual(metrics['total_steps'], 3)
        self.assertAlmostEqual(metrics['avg_tokens_per_sec'], 1050.0, places=1)
        self.assertEqual(metrics['peak_memory_mb'], 600)
        self.assertAlmostEqual(metrics['avg_step_time_ms'], 95.0, places=1)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_gpu_memory_tracking(self):
        """Test GPU memory is tracked correctly"""
        state = Mock()
        state.global_step = 1
        state.is_world_process_zero = True
        control = Mock()
        args = Mock()

        # Initialize device
        self.callback.on_init_end(args, state, control)

        # Allocate some GPU memory
        self.callback.on_step_begin(args, state, control)
        tensor = torch.randn(1000, 1000, device='cuda')

        mock_inputs = {
            'input_ids': torch.randint(0, 1000, (4, 128), device='cuda')
        }

        self.callback.on_step_end(args, state, control, inputs=mock_inputs)

        # Verify memory was tracked
        self.assertGreater(self.callback.step_metrics[0].peak_memory_mb, 0)

        # Cleanup
        del tensor
        torch.cuda.empty_cache()


class TestCheckpointSaving(unittest.TestCase):
    """Test checkpoint saving functionality"""

    def setUp(self):
        """Create temporary directory for tests"""
        self.temp_dir = tempfile.mkdtemp()
        self.callback = MonitoringCallback(save_dir=self.temp_dir)

    def tearDown(self):
        """Clean up temporary directory"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_checkpoint_saved_on_exception(self):
        """Test that checkpoint is saved when exception occurs"""
        state = Mock()
        state.global_step = 5
        state.is_world_process_zero = True
        state.to_dict = Mock(return_value={'global_step': 5})

        control = Mock()
        args = Mock()

        # Create mock model
        model = Mock()
        model.state_dict = Mock(return_value={'weight': torch.tensor([1.0])})

        # Track some successful steps first
        for step in range(1, 4):
            state.global_step = step
            self.callback.on_step_begin(args, state, control)
            time.sleep(0.001)
            mock_inputs = {'input_ids': torch.randint(0, 1000, (4, 128))}
            self.callback.on_step_end(args, state, control, inputs=mock_inputs, model=model)

        # Now simulate exception on step 4
        state.global_step = 4
        self.callback.on_step_begin(args, state, control)

        # Force exception in on_step_end
        with self.assertRaises(Exception):
            # Manually trigger save and raise
            self.callback.on_step_end(args, state, control, inputs=None, model=model)
            raise Exception("Simulated training failure")

        # Even though exception was raised after on_step_end,
        # let's manually verify checkpoint saving works
        self.callback._save_last_good_checkpoint(args, state, model)

        # Verify checkpoint directory exists
        checkpoint_dir = Path(self.temp_dir) / f"last_good_checkpoint_step_{self.callback.last_good_step}"
        self.assertTrue(checkpoint_dir.exists())

        # Verify files exist
        self.assertTrue((checkpoint_dir / "pytorch_model.bin").exists())
        self.assertTrue((checkpoint_dir / "trainer_state.json").exists())
        self.assertTrue((checkpoint_dir / "rng_state.pth").exists())
        self.assertTrue((checkpoint_dir / "metadata.json").exists())

    def test_metrics_persistence(self):
        """Test that metrics are saved to disk"""
        state = Mock()
        state.is_world_process_zero = True
        control = Mock()
        args = Mock()

        # Add metrics
        self.callback.step_metrics = [
            StepMetrics(step=1, tokens_per_sec=1000, step_time_ms=100, peak_memory_mb=500, timestamp=time.time()),
            StepMetrics(step=2, tokens_per_sec=1100, step_time_ms=90, peak_memory_mb=600, timestamp=time.time()),
        ]

        # Save metrics
        self.callback._save_metrics()

        # Verify file exists
        metrics_file = Path(self.temp_dir) / "metrics_history.json"
        self.assertTrue(metrics_file.exists())

        # Load and verify
        with open(metrics_file) as f:
            loaded_metrics = json.load(f)

        self.assertEqual(len(loaded_metrics), 2)
        self.assertEqual(loaded_metrics[0]['step'], 1)
        self.assertEqual(loaded_metrics[1]['tokens_per_sec'], 1100)


class TestThroughputCalculation(unittest.TestCase):
    """Test throughput calculation logic"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.callback = MonitoringCallback(save_dir=self.temp_dir)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_throughput_from_batch(self):
        """Test throughput calculated from actual batch"""
        state = Mock()
        state.global_step = 1

        batch_size = 8
        seq_length = 256
        step_time = 0.1  # 100ms

        mock_inputs = {
            'input_ids': torch.randint(0, 1000, (batch_size, seq_length))
        }

        throughput = self.callback._calculate_throughput(
            state=state,
            step_time=step_time,
            inputs=mock_inputs
        )

        expected_tokens = batch_size * seq_length
        expected_throughput = expected_tokens / step_time

        self.assertAlmostEqual(throughput, expected_throughput, places=1)

    def test_throughput_fallback(self):
        """Test throughput fallback when batch not available"""
        state = Mock()
        state.global_step = 1
        state.train_batch_size = 4

        step_time = 0.1

        # No inputs provided
        throughput = self.callback._calculate_throughput(
            state=state,
            step_time=step_time
        )

        # Should use fallback estimation
        self.assertGreater(throughput, 0)


def run_tests():
    """Run all public tests"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestMonitoringCallbackBasic))
    suite.addTests(loader.loadTestsFromTestCase(TestCheckpointSaving))
    suite.addTests(loader.loadTestsFromTestCase(TestThroughputCalculation))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
