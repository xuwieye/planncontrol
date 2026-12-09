"""Test LingBot device selection without model weights, CUDA, or a camera."""

from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'd405_handeye'))

from calib import lingbot
from calib.stitch import StitchError, StitchRunner, StitchSettings


class LingBotDeviceTests(unittest.TestCase):
    def test_default_and_manual_choices(self):
        self.assertEqual(lingbot.config.LINGBOT_DEVICE, 'cuda')
        self.assertEqual(StitchSettings.from_params().lingbot_device, 'cuda')
        for device in ('cpu', 'cuda', 'auto'):
            with self.subTest(device=device):
                settings = StitchSettings.from_params({'lingbot_device': device})
                self.assertEqual(settings.to_dict()['lingbot_device'], device)
        with self.assertRaisesRegex(StitchError, 'LingBot 推理设备无效'):
            StitchSettings.from_params({'lingbot_device': 'invalid'})

    def test_jetson_auto_and_explicit_device(self):
        runtime = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        with patch.object(lingbot, '_is_jetson', return_value=True):
            self.assertEqual(lingbot._resolve_device('auto', runtime), 'cpu')
            self.assertEqual(lingbot._resolve_device('cuda', runtime), 'cuda')
            self.assertEqual(lingbot._resolve_device('cpu', runtime), 'cpu')

    def test_other_platform_auto_checks_cuda(self):
        with patch.object(lingbot, '_is_jetson', return_value=False):
            for available, expected in ((True, 'cuda'), (False, 'cpu')):
                with self.subTest(cuda_available=available):
                    runtime = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available))
                    self.assertEqual(lingbot._resolve_device('auto', runtime), expected)

    def test_jetson_cpu_budget_preserves_cuda_and_explicit_levels(self):
        with patch.object(lingbot, '_is_jetson', return_value=True):
            self.assertEqual(lingbot._resolution_level(None, 'cpu'), 3)
            self.assertEqual(lingbot._resolution_level(None, 'cuda'), 9)
            self.assertEqual(lingbot._resolution_level(7, 'cpu'), 7)
        with patch.object(lingbot, '_is_jetson', return_value=False):
            self.assertEqual(lingbot._resolution_level(None, 'cpu'), 9)

    def test_runner_passes_device_to_sample_generation(self):
        with TemporaryDirectory(prefix='lingbot_device_') as scratch:
            samples = Path(scratch) / 'samples'
            (samples / 'scan_001').mkdir(parents=True)
            runner = StitchRunner(settings=StitchSettings(lingbot_device='cpu'),
                                  camera=None, writer=SimpleNamespace(samples_dir=samples))
            with patch.object(lingbot, 'available', return_value=(True, '')), \
                    patch.object(lingbot, 'model_loaded', return_value=True), \
                    patch.object(lingbot, 'ensure_sample', return_value={'status': 'generated'}) as ensure:
                runner.ensure_lingbot([1])
                self.assertEqual(ensure.call_args.kwargs['device'], 'cpu')
                runner.ensure_lingbot([1], device='cuda')
                self.assertEqual(ensure.call_args.kwargs['device'], 'cuda')

    def test_model_infer_uses_inference_mode(self):
        active = False

        @contextmanager
        def inference_mode():
            nonlocal active
            active = True
            try:
                yield
            finally:
                active = False

        def infer(image, *, depth_in, intrinsics, resolution_level):
            self.assertTrue(active)
            self.assertEqual(resolution_level, 3)
            return 'prediction'

        runtime = SimpleNamespace(inference_mode=inference_mode)
        with patch.dict(sys.modules, {'torch': runtime}):
            model = SimpleNamespace(infer=infer)
            self.assertEqual(lingbot._infer_depth(model, None, None, None, 3), 'prediction')
        self.assertFalse(active)


if __name__ == '__main__':
    unittest.main()
