"""Evidence summaries derived from the sampled video-analysis signals."""

from dataclasses import dataclass

import numpy as np

from . import config
from .analysis import AnalysisResult


@dataclass(frozen=True)
class IncidentFinding:
    factor: str
    label: str
    zone: str
    start_seconds: float
    peak_seconds: float
    end_seconds: float
    sample_count: int
    peak_people: float
    peak_zone_risk: float
    minimum_flow_speed: float
    maximum_speed_drop: float
    maximum_direction_dispersion: float
    evidence_index: int


@dataclass(frozen=True)
class IncidentAssessment:
    findings: list[IncidentFinding]
    recommendations: list[str]


_FACTORS = (
    ("high_occupancy", "High zone occupancy / congestion signal"),
    ("flow_slowdown", "Flow slowdown"),
    ("mixed_direction", "Possible opposing or crossing movement"),
    ("bottleneck_candidate", "Possible bottleneck signal"),
)


def _true_runs(values: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(values.astype(np.int8), (1, 1))
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def _recommendations(findings: list[IncidentFinding]) -> list[str]:
    grouped: dict[str, list[IncidentFinding]] = {}
    for finding in findings:
        grouped.setdefault(finding.factor, []).append(finding)

    recommendations = []
    for factor, items in grouped.items():
        references = "; ".join(
            f"{item.zone} at {item.start_seconds:.2f}–{item.end_seconds:.2f}s"
            for item in items
        )
        if factor == "bottleneck_candidate":
            recommendations.append(
                f"Review possible local bottlenecks and the associated entry flow for "
                f"the observed episodes: {references}. These samples combine elevated "
                "detected counts with low measured optical-flow speed."
            )
        elif factor == "high_occupancy":
            recommendations.append(
                f"Review entry metering, local operating capacity, and clear egress "
                f"for the observed zone episodes: {references}. The video shows "
                "elevated detected counts relative to the configured per-zone limit."
            )
        elif factor == "flow_slowdown":
            recommendations.append(
                f"Review passage conditions and managed release rates for the "
                f"observed slowdown episodes: {references}. These samples show "
                "low or falling measured optical-flow speed; they do not identify the cause."
            )
        elif factor == "mixed_direction":
            recommendations.append(
                f"Review whether inbound and outbound routes cross in the observed "
                f"zones: {references}. The measured within-zone direction dispersion "
                "can indicate crossing or opposing streams, but cannot distinguish "
                "them on its own."
            )
    return recommendations


def analyze_incident(result: AnalysisResult) -> IncidentAssessment:
    """Find thresholded density and movement episodes with sample-level evidence."""
    timestamps = np.asarray(result.timestamps, dtype=np.float64)
    sample_count = len(timestamps)
    if sample_count == 0:
        raise ValueError("Incident analysis requires at least one sampled video frame.")

    zone_counts = np.asarray(result.zone_counts, dtype=np.float32)
    flow_speed = np.asarray(result.zone_flow_speed, dtype=np.float32)
    direction_dispersion = np.asarray(result.zone_direction_conflict, dtype=np.float32)
    speed_drop = np.asarray(result.zone_speed_drop, dtype=np.float32)
    zone_risk = np.asarray([risk.zone_risk for risk in result.risks], dtype=np.float32)
    expected_shape = (sample_count, config.GRID_ROWS * config.GRID_COLS)
    for name, values in (
        ("zone counts", zone_counts),
        ("flow speed", flow_speed),
        ("direction dispersion", direction_dispersion),
        ("speed drop", speed_drop),
        ("zone risk", zone_risk),
    ):
        if values.shape != expected_shape:
            raise ValueError(
                f"Incident analysis expected {name} with shape {expected_shape}, "
                f"received {values.shape}."
            )

    occupied = zone_counts > 0
    high_occupancy = (
        zone_counts / max(config.MAX_ZONE_PEOPLE, 1.0)
        >= config.DENSITY_HIGH_THRESHOLD
    )
    slow_flow = occupied & (
        flow_speed <= config.FLOW_SLOW_SPEED_PX_PER_SECOND
    )
    flow_drop = occupied & (
        speed_drop >= config.SPEED_DROP_ALERT_THRESHOLD
    )
    mixed_direction = occupied & (
        direction_dispersion >= config.DIRECTION_CONFLICT_THRESHOLD
    )
    factor_masks = {
        "high_occupancy": high_occupancy,
        "flow_slowdown": flow_drop | slow_flow,
        "mixed_direction": mixed_direction,
        "bottleneck_candidate": high_occupancy & slow_flow,
    }

    findings: list[IncidentFinding] = []
    labels = dict(_FACTORS)
    for zone_index in range(expected_shape[1]):
        zone = f"Z{zone_index + 1}"
        for factor, mask in factor_masks.items():
            for first, last in _true_runs(mask[:, zone_index]):
                local_risk = zone_risk[first:last + 1, zone_index]
                evidence_index = first + int(np.argmax(local_risk))
                findings.append(IncidentFinding(
                    factor=factor,
                    label=labels[factor],
                    zone=zone,
                    start_seconds=float(timestamps[first]),
                    peak_seconds=float(timestamps[evidence_index]),
                    end_seconds=float(timestamps[last]),
                    sample_count=last - first + 1,
                    peak_people=float(np.max(zone_counts[first:last + 1, zone_index])),
                    peak_zone_risk=float(np.max(local_risk)),
                    minimum_flow_speed=float(np.min(flow_speed[first:last + 1, zone_index])),
                    maximum_speed_drop=float(np.max(speed_drop[first:last + 1, zone_index])),
                    maximum_direction_dispersion=float(
                        np.max(direction_dispersion[first:last + 1, zone_index])
                    ),
                    evidence_index=evidence_index,
                ))

    findings.sort(key=lambda finding: (
        finding.start_seconds, finding.zone, finding.factor
    ))
    return IncidentAssessment(findings, _recommendations(findings))
