"""Compare a fast-profile cache against a saved accurate baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import config
from .precompute import cache_location, load_result, run_or_load


def _zone_matrix(frame: pd.DataFrame) -> np.ndarray:
    if "zone_risk" in frame:
        return np.asarray(frame["zone_risk"].to_list(), dtype=float)
    return np.column_stack([
        frame[f"zone_{index}_risk"].to_numpy(dtype=float)
        for index in range(1, config.GRID_ROWS * config.GRID_COLS + 1)
    ])


def _first_threshold_time(
    frame: pd.DataFrame, threshold: float, start_time: float | None = None
) -> float | None:
    mask = frame["overall_risk"].to_numpy(dtype=float) >= threshold
    if start_time is not None:
        mask &= frame["timestamp_seconds"].to_numpy(dtype=float) >= start_time
    indices = np.flatnonzero(mask)
    return None if len(indices) == 0 else float(frame["timestamp_seconds"].iloc[indices[0]])


def _flagged_zones(frame: pd.DataFrame, start_time: float, end_time: float) -> list[str]:
    times = frame["timestamp_seconds"].to_numpy(dtype=float)
    mask = (times >= start_time) & (times <= end_time)
    matrix = _zone_matrix(frame)[mask]
    return [
        f"Z{index + 1}"
        for index in range(matrix.shape[1])
        if matrix.size and np.any(matrix[:, index] >= config.RISK_LEVEL_THRESHOLDS["green"])
    ]


def compare_frames(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    panic_time: float,
) -> dict[str, object]:
    if len(baseline) != len(candidate) or not np.allclose(
        baseline["timestamp_seconds"].to_numpy(dtype=float),
        candidate["timestamp_seconds"].to_numpy(dtype=float),
        atol=1e-8,
    ):
        raise ValueError("Baseline and candidate sample timestamps do not match.")
    base_levels = baseline["risk_level"].to_numpy(dtype=str)
    candidate_levels = candidate["risk_level"].to_numpy(dtype=str)
    base_risk = baseline["overall_risk"].to_numpy(dtype=float)
    candidate_risk = candidate["overall_risk"].to_numpy(dtype=float)
    times = baseline["timestamp_seconds"].to_numpy(dtype=float)
    panic_mask = (times >= panic_time - 2.0) & (times <= panic_time + 3.0)
    if not np.any(panic_mask):
        raise ValueError(f"No samples surround the panic marker at {panic_time:g}s.")
    base_peak_index = np.flatnonzero(panic_mask)[
        np.argmax(base_risk[panic_mask])
    ]
    candidate_peak_index = np.flatnonzero(panic_mask)[
        np.argmax(candidate_risk[panic_mask])
    ]
    threshold_yellow = config.RISK_LEVEL_THRESHOLDS["green"]
    threshold_orange = config.RISK_LEVEL_THRESHOLDS["yellow"]
    first_times = {
        "first_yellow_s": _first_threshold_time(baseline, threshold_yellow),
        "first_yellow_after_panic_s": _first_threshold_time(baseline, threshold_yellow, panic_time),
        "first_orange_s": _first_threshold_time(baseline, threshold_orange),
        "first_orange_after_panic_s": _first_threshold_time(baseline, threshold_orange, panic_time),
    }
    candidate_first_times = {
        "first_yellow_s": _first_threshold_time(candidate, threshold_yellow),
        "first_yellow_after_panic_s": _first_threshold_time(candidate, threshold_yellow, panic_time),
        "first_orange_s": _first_threshold_time(candidate, threshold_orange),
        "first_orange_after_panic_s": _first_threshold_time(candidate, threshold_orange, panic_time),
    }
    base_counts = {level: int(np.count_nonzero(base_levels == level)) for level in ("Green", "Yellow", "Orange", "Red")}
    candidate_counts = {
        level: int(np.count_nonzero(candidate_levels == level))
        for level in ("Green", "Yellow", "Orange", "Red")
    }
    base_zones = _flagged_zones(baseline, float(times[0]), float(times[-1]))
    candidate_zones = _flagged_zones(candidate, float(times[0]), float(times[-1]))
    sample_step = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    disappeared = any(
        base_counts[level] > 0 and candidate_counts[level] == 0
        for level in ("Orange", "Red")
    )
    threshold_delayed = any(
        base_time is not None
        and (candidate_first_times[key] is None or candidate_first_times[key] > base_time + sample_step + 1e-9)
        for key, base_time in first_times.items()
    )
    panic_response_weakened = (
        float(candidate_risk[candidate_peak_index]) + 1e-6 < float(base_risk[base_peak_index])
        or threshold_delayed
    )
    return {
        "samples": len(baseline),
        "level_changed_samples": int(np.count_nonzero(base_levels != candidate_levels)),
        "level_changed_percent": 100.0 * float(np.mean(base_levels != candidate_levels)),
        "risk_mae": float(np.mean(np.abs(base_risk - candidate_risk))),
        "level_counts_baseline": base_counts,
        "level_counts_candidate": candidate_counts,
        "panic_window_s": [panic_time - 2.0, panic_time + 3.0],
        "panic_peak_baseline": {
            "risk": float(base_risk[base_peak_index]),
            "time_s": float(times[base_peak_index]),
        },
        "panic_peak_candidate": {
            "risk": float(candidate_risk[candidate_peak_index]),
            "time_s": float(times[candidate_peak_index]),
        },
        "first_times_baseline": first_times,
        "first_times_candidate": candidate_first_times,
        "zones_flagged_baseline": base_zones,
        "zones_flagged_candidate": candidate_zones,
        "same_zones_flagged": base_zones == candidate_zones,
        "orange_or_red_samples_disappeared": disappeared,
        "panic_response_weakened": panic_response_weakened,
        "verification_passed": not disappeared and not panic_response_weakened,
    }


def _profile_table(comparisons: dict[str, dict[str, object]]) -> str:
    lines = [
        "| Profile | Changed levels | Risk MAE | Panic peak risk (time) | First Yellow | First Orange | Zones flagged | Pass |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for profile, data in comparisons.items():
        peak = data["panic_peak_candidate"]
        first = data["first_times_candidate"]
        yellow = first["first_yellow_s"]
        orange = first["first_orange_s"]
        lines.append(
            f"| {profile} | {data['level_changed_percent']:.2f}% | {data['risk_mae']:.3f} | "
            f"{peak['risk']:.2f} ({peak['time_s']:.2f}s) | "
            f"{'n/a' if yellow is None else f'{yellow:.2f}s'} | "
            f"{'n/a' if orange is None else f'{orange:.2f}s'} | "
            f"{', '.join(data['zones_flagged_candidate']) or 'none'} | "
            f"{'yes' if data['verification_passed'] else 'no'} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify the fast analysis profile against a Parquet baseline.")
    parser.add_argument("--video", type=Path, default=config.UMN_VIDEO_PATH)
    parser.add_argument("--baseline", type=Path, default=config.OUTPUT_DIR / "baseline_0_60.parquet")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=60.0)
    parser.add_argument("--panic-time", type=float, default=19.0)
    args = parser.parse_args(argv)
    baseline = pd.read_parquet(args.baseline)
    comparisons: dict[str, dict[str, object]] = {}
    accurate_cache, _, _ = cache_location(
        args.video, "accurate", args.start, args.end
    )
    accurate_result = None
    accurate_cache_seconds = None
    if accurate_cache.exists():
        import time
        started = time.perf_counter()
        accurate_result, _ = load_result(accurate_cache)
        accurate_cache_seconds = time.perf_counter() - started
        accurate_frame = pd.DataFrame({
            "timestamp_seconds": accurate_result.timestamps,
            "overall_risk": [risk.overall_risk for risk in accurate_result.risks],
            "risk_level": [risk.level for risk in accurate_result.risks],
            "zone_risk": [risk.zone_risk.astype(float).tolist() for risk in accurate_result.risks],
        })
        comparisons["accurate"] = compare_frames(baseline, accurate_frame, args.panic_time)
    started = time.perf_counter()
    fast, fast_path, fast_cache_hit = run_or_load(
        args.video, "fast", args.start, args.end
    )
    fast_cache_load_seconds = time.perf_counter() - started if fast_cache_hit else None
    fast_frame = pd.DataFrame({
        "timestamp_seconds": fast.timestamps,
        "overall_risk": [risk.overall_risk for risk in fast.risks],
        "risk_level": [risk.level for risk in fast.risks],
        "zone_risk": [risk.zone_risk.astype(float).tolist() for risk in fast.risks],
    })
    comparisons["fast"] = compare_frames(baseline, fast_frame, args.panic_time)
    gentle_path = None
    gentle_cache_hit = None
    if not comparisons["fast"]["verification_passed"]:
        gentle, gentle_path, gentle_cache_hit = run_or_load(
            args.video,
            "fast",
            args.start,
            args.end,
            profile_overrides=config.FAST_FALLBACK_PROFILE,
        )
        gentle_frame = pd.DataFrame({
            "timestamp_seconds": gentle.timestamps,
            "overall_risk": [risk.overall_risk for risk in gentle.risks],
            "risk_level": [risk.level for risk in gentle.risks],
            "zone_risk": [risk.zone_risk.astype(float).tolist() for risk in gentle.risks],
        })
        comparisons["fast_gentle"] = compare_frames(baseline, gentle_frame, args.panic_time)
        selected = "accurate"
        selected_path = accurate_cache
        selected_cache_hit = accurate_cache.exists()
    else:
        selected = "fast"
        selected_path = fast_path
        selected_cache_hit = fast_cache_hit
    baseline_meta_table = pq.read_table(args.baseline).schema.metadata or {}
    base_metadata_raw = baseline_meta_table.get(b"crowdshield_baseline_metadata")
    baseline_meta = json.loads(base_metadata_raw.decode("utf-8")) if base_metadata_raw else {}
    report = {
        "baseline": str(args.baseline),
        "fast_cache": str(fast_path),
        "accurate_cache": str(accurate_cache),
        "selected_profile": selected,
        "selected_cache": str(selected_path),
        "selected_cache_hit": selected_cache_hit,
        "baseline_stage_timings": baseline_meta.get("stage_timings"),
        "accurate_stage_timings": None if accurate_result is None else accurate_result.stage_timings,
        "accurate_total_seconds": None if accurate_result is None else accurate_result.total_analysis_seconds,
        "accurate_cache_load_seconds": accurate_cache_seconds,
        "fast_cache_load_seconds": fast_cache_load_seconds,
        "gentle_cache": None if gentle_path is None else str(gentle_path),
        "gentle_cache_hit": gentle_cache_hit,
        "comparisons": comparisons,
        "fast_stage_timings": fast.stage_timings,
        "fast_total_seconds": fast.total_analysis_seconds,
    }
    report_path = config.OUTPUT_DIR / "profile_verification_0_60.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(_profile_table(comparisons))
    print(f"\nVerification report: {report_path}")
    print(f"Fast stage timings (seconds): {json.dumps(fast.stage_timings, sort_keys=True)}")
    print(f"Fast total analysis time: {fast.total_analysis_seconds:.3f}s")
    if accurate_result is not None:
        print(f"Accurate stage timings (seconds): {json.dumps(accurate_result.stage_timings, sort_keys=True)}")
        print(f"Accurate total analysis time: {accurate_result.total_analysis_seconds:.3f}s")
    if accurate_cache_seconds is not None:
        print(f"Accurate cache load time: {accurate_cache_seconds:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
