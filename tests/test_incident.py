import unittest
from types import SimpleNamespace

import numpy as np

from src import config
from src.incident import analyze_incident


def _result(
    counts: np.ndarray,
    speeds: np.ndarray,
    speed_drops: np.ndarray,
    direction_dispersion: np.ndarray,
    risks: np.ndarray,
) -> SimpleNamespace:
    return SimpleNamespace(
        timestamps=[0.0, 0.5, 1.0, 1.5],
        zone_counts=counts,
        zone_flow_speed=speeds,
        zone_speed_drop=speed_drops,
        zone_direction_conflict=direction_dispersion,
        risks=[SimpleNamespace(zone_risk=row) for row in risks],
    )


class IncidentAnalysisTests(unittest.TestCase):
    def test_findings_include_measured_times_zones_and_evidence_index(self) -> None:
        counts = np.zeros((4, 9), dtype=np.float32)
        speeds = np.full((4, 9), 4.0, dtype=np.float32)
        speed_drops = np.zeros((4, 9), dtype=np.float32)
        dispersion = np.zeros((4, 9), dtype=np.float32)
        risks = np.zeros((4, 9), dtype=np.float32)

        counts[1:3, 0] = config.MAX_ZONE_PEOPLE * 0.9
        speeds[1:3, 0] = 1.0
        speed_drops[1:3, 0] = config.SPEED_DROP_ALERT_THRESHOLD + 0.1
        dispersion[1:3, 0] = config.DIRECTION_CONFLICT_THRESHOLD + 0.1
        risks[1, 0] = 58.0
        risks[2, 0] = 74.0

        assessment = analyze_incident(
            _result(counts, speeds, speed_drops, dispersion, risks)
        )
        bottleneck = next(
            finding for finding in assessment.findings
            if finding.factor == "bottleneck_candidate"
        )

        self.assertEqual((bottleneck.start_seconds, bottleneck.end_seconds), (0.5, 1.0))
        self.assertEqual(bottleneck.zone, "Z1")
        self.assertEqual(bottleneck.peak_seconds, 1.0)
        self.assertEqual(bottleneck.evidence_index, 2)
        self.assertTrue(any("Z1" in item and "0.50–1.00s" in item for item in assessment.recommendations))

    def test_no_thresholded_signals_produces_no_fabricated_findings(self) -> None:
        counts = np.zeros((4, 9), dtype=np.float32)
        speeds = np.full((4, 9), 4.0, dtype=np.float32)
        zeros = np.zeros((4, 9), dtype=np.float32)

        assessment = analyze_incident(_result(counts, speeds, zeros, zeros, zeros))

        self.assertEqual(assessment.findings, [])
        self.assertEqual(assessment.recommendations, [])


if __name__ == "__main__":
    unittest.main()
