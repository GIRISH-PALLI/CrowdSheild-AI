import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.analysis import AnalysisResult
from src.precompute import (
    _load_movement_signals,
    _save_movement_signals,
    load_result,
    save_result,
)
from src.risk import RiskSnapshot


class AnalysisCacheTests(unittest.TestCase):
    def test_round_trips_incident_movement_signals(self) -> None:
        zones = 9
        result = AnalysisResult(
            frames=[np.zeros((12, 12, 3), dtype=np.uint8)],
            heatmaps=[np.zeros((12, 12, 3), dtype=np.uint8)],
            timestamps=[2.0],
            counts=[3.0],
            zone_counts=[np.arange(zones, dtype=np.float32)],
            risks=[RiskSnapshot(
                zone_risk=np.arange(zones, dtype=np.float32),
                overall_risk=8.0,
                level="Green",
                top_zone="Z9",
                why="measured flow and density signals",
                trend=0.0,
                flow_deviation=np.zeros(zones, dtype=np.float32),
                speed_surge=np.zeros(zones, dtype=np.float32),
            )],
            slow_zones=[[]],
            action_inputs=[("Green", "Z9", 8, 8.0, 2.0)],
            video_fps=25.0,
            effective_fps=4.5,
            processing_fps=1.0,
            early_warning=None,
            panic_validation=[],
            scene_boundaries=[],
            mean_flow_speed=[2.0],
            surge_signal=[0.0],
            zone_flow_speed=[np.full(zones, 2.0, dtype=np.float32)],
            zone_direction_conflict=[np.full(zones, 0.3, dtype=np.float32)],
            zone_flow_direction=[np.tile([1.0, 0.0], (zones, 1)).astype(np.float32)],
            zone_speed_drop=[np.full(zones, 0.2, dtype=np.float32)],
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "incident-cache.parquet"
            save_result(result, path, "source-hash", "config-hash", "fast", 0.0, None)
            loaded, metadata = load_result(path)

        self.assertEqual(metadata["format_version"], 1)
        np.testing.assert_allclose(loaded.zone_flow_speed[0], result.zone_flow_speed[0])
        np.testing.assert_allclose(
            loaded.zone_direction_conflict[0],
            result.zone_direction_conflict[0],
        )
        np.testing.assert_allclose(
            loaded.zone_flow_direction[0],
            result.zone_flow_direction[0],
        )
        np.testing.assert_allclose(loaded.zone_speed_drop[0], result.zone_speed_drop[0])

    def test_legacy_cache_can_load_without_movement_columns(self) -> None:
        result = AnalysisResult(
            frames=[np.zeros((12, 12, 3), dtype=np.uint8)],
            heatmaps=[np.zeros((12, 12, 3), dtype=np.uint8)],
            timestamps=[2.0],
            counts=[3.0],
            zone_counts=[np.zeros(9, dtype=np.float32)],
            risks=[RiskSnapshot(
                zone_risk=np.zeros(9, dtype=np.float32),
                overall_risk=0.0,
                level="Green",
                top_zone="Z1",
                why="measured flow and density signals",
                trend=0.0,
                flow_deviation=np.zeros(9, dtype=np.float32),
                speed_surge=np.zeros(9, dtype=np.float32),
            )],
            slow_zones=[[]],
            action_inputs=[("Green", "Z1", 0, 0.0, 2.0)],
            video_fps=25.0,
            effective_fps=4.5,
            processing_fps=1.0,
            early_warning=None,
            panic_validation=[],
            scene_boundaries=[],
            mean_flow_speed=[0.0],
            surge_signal=[0.0],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-cache.parquet"
            save_result(result, path, "source-hash", "config-hash", "fast", 0.0, None)
            loaded, _ = load_result(path)
        self.assertEqual(loaded.zone_flow_speed, [])
        self.assertEqual(loaded.zone_direction_conflict, [])
        self.assertEqual(loaded.zone_flow_direction, [])
        self.assertEqual(loaded.zone_speed_drop, [])

    def test_movement_sidecar_round_trips_without_rewriting_images(self) -> None:
        result = AnalysisResult(
            frames=[],
            heatmaps=[],
            timestamps=[2.0],
            counts=[0.0],
            zone_counts=[np.zeros(9, dtype=np.float32)],
            risks=[],
            slow_zones=[[]],
            action_inputs=[],
            video_fps=25.0,
            effective_fps=4.5,
            processing_fps=1.0,
            early_warning=None,
            panic_validation=[],
            scene_boundaries=[],
            mean_flow_speed=[0.0],
            surge_signal=[0.0],
            zone_flow_speed=[np.full(9, 2.0, dtype=np.float32)],
            zone_direction_conflict=[np.full(9, 0.3, dtype=np.float32)],
            zone_flow_direction=[np.tile([1.0, 0.0], (9, 1)).astype(np.float32)],
            zone_speed_drop=[np.full(9, 0.2, dtype=np.float32)],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "movement.parquet"
            _save_movement_signals(result, path, "source-hash", "config-hash")
            loaded = AnalysisResult(
                frames=[],
                heatmaps=[],
                timestamps=[2.0],
                counts=[0.0],
                zone_counts=[np.zeros(9, dtype=np.float32)],
                risks=[],
                slow_zones=[[]],
                action_inputs=[],
                video_fps=25.0,
                effective_fps=4.5,
                processing_fps=1.0,
                early_warning=None,
                panic_validation=[],
                scene_boundaries=[],
                mean_flow_speed=[0.0],
                surge_signal=[0.0],
            )
            _load_movement_signals(loaded, path, "source-hash", "config-hash")

        np.testing.assert_allclose(loaded.zone_flow_speed[0], result.zone_flow_speed[0])
        np.testing.assert_allclose(
            loaded.zone_direction_conflict[0],
            result.zone_direction_conflict[0],
        )
        np.testing.assert_allclose(
            loaded.zone_flow_direction[0],
            result.zone_flow_direction[0],
        )
        np.testing.assert_allclose(loaded.zone_speed_drop[0], result.zone_speed_drop[0])


if __name__ == "__main__":
    unittest.main()
