"""
Private Evaluation Script for Monitoring Callback

Tests advanced scenarios and edge cases not visible to candidates.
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
from dataclasses import asdict

# Import solution
from solution import MonitoringCallback, EnhancedMonitoringCallback, StepMetrics


class TestDistributedTraining(unittest.TestCase):
    """Test behavior in distributed training scenarios"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_only_main_process_saves_checkpoint(self):
        """Verify only rank 0 saves checkpoints"""
        callback = MonitoringCallback(save_dir=self.temp_dir)

        state = Mock()
        state.global_step = 5
        state.is_world_process_zero = False  # Not main process
        state.to_dict = Mock(return_value={'global_step': 5})

        args = Mock()
        model = Mock()
        model.state_dict = Mock(return_value={'weight': torch.tensor([1.0])})

        # Attempt to save
        callback._save_last_good_checkpoint(args, state, model)

        # Verify no checkpoint directory created
        checkpoint_dirs = list(Path(self.temp_dir).glob("last_good_checkpoint_*"))
        self.assertEqual(len(checkpoint_dirs), 0)

    def test_all_processes_track_metrics(self):
        """Verify all processes track metrics locally"""
        callback = MonitoringCallback(save_dir=self.temp_dir)

        state = Mock()
        state.global_step = 1
        state.is_world_process_zero = False  # Not main process
        state.train_batch_size = 4

        control = Mock()
        args = Mock()

        # Simulate step
        callback.on_step_begin(args, state, control)
        time.sleep(0.01)

        mock_inputs = {'input_ids': torch.randint(0, 1000, (4, 128))}
        callback.on_step_end(args, state, control, inputs=mock_inputs)

        # Verify metrics tracked even on non-main process
        self.assertEqual(len(callback.step_metrics), 1)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_ddp_model_unwrapping(self):
        """Test that DDP wrapped models are handled correctly"""
        callback = MonitoringCallback(save_dir=self.temp_dir)

        # Create a simple model wrapped in DDP style
        inner_model = torch.nn.Linear(10, 10)

        # Mock DDP wrapper
        ddp_model = Mock()
        ddp_model.module = inner_model

        state = Mock()
        state.global_step = 1
        state.is_world_process_zero = True
        state.to_dict = Mock(return_value={'global_step': 1})

        args = Mock()

        # Save checkpoint
        callback._save_last_good_checkpoint(args, state, ddp_model)

        # Verify checkpoint saved
        checkpoint_dir = Path(self.temp_dir) / "last_good_checkpoint_step_0"
        self.assertTrue(checkpoint_dir.exists())

        # Load and verify it's the inner model's state
        loaded_state = torch.load(checkpoint_dir / "pytorch_model.bin")
        self.assertIn('weight', loaded_state)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_zero_tokens_handled(self):
        """Test handling of batches with zero tokens"""
        callback = MonitoringCallback(save_dir=self.temp_dir)

        state = Mock()
        state.global_step = 1

        # Empty batch
        mock_inputs = {'input_ids': torch.tensor([])}

        throughput = callback._calculate_throughput(
            state=state,
            step_time=0.1,
            inputs=mock_inputs
        )

        # Should not crash, return 0
        self.assertEqual(throughput, 0.0)

    def test_missing_step_begin(self):
        """Test on_step_end called without on_step_begin"""
        callback = MonitoringCallback(save_dir=self.temp_dir)

        state = Mock()
        state.global_step = 1
        state.is_world_process_zero = True
        control = Mock()
        args = Mock()

        # Call on_step_end without on_step_begin
        # Should not crash
        result = callback.on_step_end(args, state, control)
        self.assertIsNotNone(result)

    def test_variable_sequence_lengths(self):
        """Test with variable sequence lengths in batch"""
        callback = MonitoringCallback(save_dir=self.temp_dir)

        state = Mock()
        state.global_step = 1

        # Variable length sequences (padded)
        batch = {
            'input_ids': torch.randint(0, 1000, (4, 128)),
            'attention_mask': torch.tensor([
                [1]*100 + [0]*28,
                [1]*80 + [0]*48,
                [1]*120 + [0]*8,
                [1]*90 + [0]*38,
            ])
        }

        throughput = callback._calculate_throughput(
            state=state,
            step_time=0.1,
            inputs=batch
        )

        # Should count all tokens (including padding)
        self.assertGreater(throughput, 0)

    def test_rng_state_saving(self):
        """Test that RNG states are properly saved"""
        callback = MonitoringCallback(save_dir=self.temp_dir)

        state = Mock()
        state.global_step = 1
        state.is_world_process_zero = True
        state.to_dict = Mock(return_value={'global_step': 1})

        args = Mock()
        model = Mock()
        model.state_dict = Mock(return_value={})

        # Set specific RNG state
        torch.manual_seed(42)

        callback._save_last_good_checkpoint(args, state, model)

        # Load RNG state
        checkpoint_dir = Path(self.temp_dir) / "last_good_checkpoint_step_0"
        rng_state = torch.load(checkpoint_dir / "rng_state.pth")

        # Verify structure
        self.assertIn('cpu', rng_state)
        if torch.cuda.is_available():
            self.assertIn('cuda', rng_state)

    def test_concurrent_step_tracking(self):
        """Test rapid concurrent step tracking"""
        callback = MonitoringCallback(save_dir=self.temp_dir)

        state = Mock()
        state.is_world_process_zero = True
        control = Mock()
        args = Mock()

        # Simulate rapid steps
        for step in range(100):
            state.global_step = step
            callback.on_step_begin(args, state, control)
            mock_inputs = {'input_ids': torch.randint(0, 1000, (2, 64))}
            callback.on_step_end(args, state, control, inputs=mock_inputs)

        # Verify all steps tracked
        self.assertEqual(len(callback.step_metrics), 100)

        # Verify monotonic step numbers
        for i, metrics in enumerate(callback.step_metrics):
            self.assertEqual(metrics.step, i)


class TestEnhancedCallback(unittest.TestCase):
    """Test enhanced callback features"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_moving_average_calculation(self):
        """Test moving average metrics"""
        callback = EnhancedMonitoringCallback(
            save_dir=self.temp_dir,
            window_size=3
        )

        # Add metrics
        for i in range(10):
            callback.step_metrics.append(
                StepMetrics(
                    step=i,
                    tokens_per_sec=1000 + i*10,
                    step_time_ms=100 - i,
                    peak_memory_mb=500,
                    timestamp=time.time()
                )
            )

        metrics = callback.get_metrics()

        # Verify moving average exists
        self.assertIn('moving_avg_tokens_per_sec', metrics)

        # Should be average of last 3 steps: 1070, 1080, 1090
        expected_moving_avg = (1070 + 1080 + 1090) / 3
        self.assertAlmostEqual(
            metrics['moving_avg_tokens_per_sec'],
            expected_moving_avg,
            places=1
        )

    def test_memory_threshold_alert(self):
        """Test memory threshold alerting"""
        callback = EnhancedMonitoringCallback(
            save_dir=self.temp_dir,
            memory_threshold_mb=1000
        )

        state = Mock()
        state.global_step = 1
        state.is_world_process_zero = True
        control = Mock()
        args = Mock()

        # Add metrics below threshold
        callback.step_metrics.append(
            StepMetrics(
                step=1,
                tokens_per_sec=1000,
                step_time_ms=100,
                peak_memory_mb=800,
                timestamp=time.time()
            )
        )
        callback.on_step_end(args, state, control)

        # No alert yet
        self.assertEqual(len(callback.alerts), 0)

        # Add metrics above threshold
        state.global_step = 2
        callback.step_metrics.append(
            StepMetrics(
                step=2,
                tokens_per_sec=1000,
                step_time_ms=100,
                peak_memory_mb=1500,
                timestamp=time.time()
            )
        )
        callback.on_step_end(args, state, control)

        # Should have alert
        self.assertEqual(len(callback.alerts), 1)
        self.assertEqual(callback.alerts[0]['type'], 'memory_threshold_exceeded')

    def test_throughput_threshold_alert(self):
        """Test throughput threshold alerting"""
        callback = EnhancedMonitoringCallback(
            save_dir=self.temp_dir,
            throughput_threshold=500
        )

        state = Mock()
        state.global_step = 1
        state.is_world_process_zero = True
        control = Mock()
        args = Mock()

        # Add low throughput metric
        callback.step_metrics.append(
            StepMetrics(
                step=1,
                tokens_per_sec=300,  # Below threshold
                step_time_ms=100,
                peak_memory_mb=500,
                timestamp=time.time()
            )
        )
        callback.on_step_end(args, state, control)

        # Should have alert
        self.assertEqual(len(callback.alerts), 1)
        self.assertEqual(callback.alerts[0]['type'], 'throughput_below_threshold')


class TestIntegrationScenarios(unittest.TestCase):
    """Full integration test scenarios"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_full_training_simulation(self):
        """Simulate full training loop with GPU"""
        callback = MonitoringCallback(save_dir=self.temp_dir)

        state = Mock()
        state.is_world_process_zero = True
        state.train_batch_size = 8
        control = Mock()
        args = Mock()

        # Initialize
        callback.on_init_end(args, state, control)
        callback.on_train_begin(args, state, control)

        # Simulate 20 training steps
        for step in range(1, 21):
            state.global_step = step

            callback.on_step_begin(args, state, control)

            # Simulate actual GPU work
            batch = {
                'input_ids': torch.randint(0, 1000, (8, 256), device='cuda'),
                'attention_mask': torch.ones(8, 256, device='cuda')
            }

            # Dummy computation
            _ = batch['input_ids'].float().mean()

            time.sleep(0.01)

            callback.on_step_end(args, state, control, inputs=batch)

        # End training
        callback.on_train_end(args, state, control)

        # Verify results
        metrics = callback.get_metrics()
        self.assertEqual(metrics['total_steps'], 20)
        self.assertGreater(metrics['avg_tokens_per_sec'], 0)
        self.assertGreater(metrics['peak_memory_mb'], 0)

        # Verify metrics file saved
        self.assertTrue((Path(self.temp_dir) / "metrics_history.json").exists())


def run_private_tests():
    """Run all private evaluation tests"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestDistributedTraining))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestEnhancedCallback))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegrationScenarios))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Print summary
    print("\n" + "="*70)
    print("PRIVATE EVALUATION SUMMARY")
    print("="*70)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    print(f"Success rate: {(result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100:.1f}%")

    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_private_tests()
    sys.exit(0 if success else 1)
