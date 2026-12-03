import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src import detector


class SharedDetectorTests(unittest.TestCase):
    def test_detector_instances_reuse_loaded_yolo_model(self) -> None:
        detector._shared_model.cache_clear()
        factory = Mock(return_value=object())
        fake_ultralytics = SimpleNamespace(YOLO=factory)
        try:
            with patch.dict(sys.modules, {"ultralytics": fake_ultralytics}):
                detector.PersonDetector().initialize()
                detector.PersonDetector().initialize()
            self.assertEqual(factory.call_count, 1)
        finally:
            detector._shared_model.cache_clear()


if __name__ == "__main__":
    unittest.main()
