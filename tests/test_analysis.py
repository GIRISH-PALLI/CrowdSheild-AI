import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.analysis import populate_movement_signals
from src.flow import FlowSnapshot


class MovementSupplementTests(unittest.TestCase):
    def test_only_calculates_flow_for_sampled_frames(self) -> None:
        frames = [
            np.full((16, 16, 3), value, dtype=np.uint8)
            for value in range(7)
        ]
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: (
            7 if prop == cv2.CAP_PROP_FRAME_COUNT else 9.0
        )
        capture.read.side_effect = [
            *((True, frame) for frame in frames),
            (False, None),
        ]
        zeros = np.zeros(9, dtype=np.float32)
        flow = FlowSnapshot(
            speed_by_zone=zeros,
            speed_drop_by_zone=zeros,
            direction_conflict_by_zone=zeros,
            direction_dispersion_by_zone=zeros,
            flow_direction_by_zone=np.zeros((9, 2), dtype=np.float32),
            slow_zones=[],
        )
        result = SimpleNamespace(
            timestamps=[index / 9.0 for index in range(0, 7, 2)]
        )

        with (
            patch("src.analysis.cv2.VideoCapture", return_value=capture),
            patch("src.analysis.calculate_flow", return_value=flow) as calculate,
        ):
            populate_movement_signals(result, "synthetic.avi", profile="accurate")

        self.assertEqual(calculate.call_count, 4)
        self.assertIsNone(calculate.call_args_list[0].args[0])
        np.testing.assert_array_equal(
            calculate.call_args_list[1].args[0],
            cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY),
        )
        self.assertEqual(len(result.zone_flow_speed), len(result.timestamps))
        capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
