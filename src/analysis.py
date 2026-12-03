"""Real-video sampled analysis used by the reliable Streamlit demo."""

from dataclasses import dataclass, field
import time
from collections.abc import Sequence
from typing import Callable

import cv2
import numpy as np

from . import config
from .density import density_heatmap, draw_zone_grid, heatmap_overlay, zone_counts
from .detector import PersonDetector, annotate_frame, resize_for_inference
from .flow import calculate_flow
from .risk import (
    RiskEngine,
    RiskSnapshot,
    early_warning_lead_time,
    sustained_orange_indices,
    write_risk_log,
)


@dataclass
class AnalysisResult:
    frames: Sequence[np.ndarray]
    heatmaps: Sequence[np.ndarray]
    timestamps: list[float]
    counts: list[float]
    zone_counts: list[np.ndarray]
    risks: list[RiskSnapshot]
    slow_zones: list[list[str]]
    action_inputs: list[tuple[str, str, int, float, float]]
    video_fps: float
    effective_fps: float
    processing_fps: float
    early_warning: float | None
    panic_validation: list[dict[str, object]]
    scene_boundaries: list[float]
    mean_flow_speed: list[float]
    surge_signal: list[float]
    zone_flow_speed: list[np.ndarray] = field(default_factory=list)
    zone_direction_conflict: list[np.ndarray] = field(default_factory=list)
    zone_flow_direction: list[np.ndarray] = field(default_factory=list)
    zone_speed_drop: list[np.ndarray] = field(default_factory=list)
    stage_timings: dict[str, float] = field(default_factory=dict)
    total_analysis_seconds: float = 0.0
    profile: str = "accurate"


def _rolling(values: np.ndarray, window: int, median: bool) -> np.ndarray:
    """Smooth each sampled feature using a centered rolling statistic."""
    if len(values) == 0 or window <= 1:
        return values.astype(np.float32)
    window = min(window, len(values))
    if median and window % 2 == 0:
        window -= 1
    window = max(1, window)
    radius = window // 2
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    output = np.empty_like(values, dtype=np.float32)
    for index in range(len(values)):
        sample_window = padded[index:index + window]
        output[index] = np.median(sample_window, axis=0) if median else np.mean(sample_window, axis=0)
    return output


def _scene_index(timestamp: float) -> int:
    return sum(timestamp >= start for start in sorted(config.SCENE_STARTS_S))


def _scene_baselines(
    timestamps: list[float], speeds: np.ndarray, scene_boundaries: list[float]
) -> np.ndarray:
    baselines = np.zeros_like(speeds, dtype=np.float32)
    starts = [0.0] + scene_boundaries
    ends = scene_boundaries + [float("inf")]
    for start, end in zip(starts, ends):
        indices = [
            index for index, timestamp in enumerate(timestamps)
            if start <= timestamp < end and timestamp < start + config.FLOW_BASELINE_SECONDS
        ]
        if indices:
            baselines[indices[0]:indices[-1] + 1] = np.mean(speeds[indices], axis=0)
            later = [index for index, timestamp in enumerate(timestamps) if start <= timestamp < end]
            baselines[later[0]:later[-1] + 1] = np.mean(speeds[indices], axis=0)
    return baselines


def _panic_validation(timestamps: list[float], risks: list[RiskSnapshot]) -> list[dict[str, object]]:
    values = np.asarray([risk.overall_risk for risk in risks], dtype=np.float32)
    orange_times = [
        timestamps[index] for index in sustained_orange_indices(values.tolist())
    ]
    rows = []
    for panic_time in sorted(config.PANIC_STARTS_S):
        before = values[
            (np.asarray(timestamps) >= panic_time - 10.0)
            & (np.asarray(timestamps) < panic_time)
        ]
        after = values[
            (np.asarray(timestamps) >= panic_time)
            & (np.asarray(timestamps) < panic_time + 10.0)
        ]
        reached = "n/a"
        if any(orange_time < panic_time for orange_time in orange_times):
            reached = "before marker"
        elif any(orange_time >= panic_time for orange_time in orange_times):
            reached = "after marker"
        rows.append({
            "panic_time": panic_time,
            "mean_risk_before_10s": float(np.mean(before)) if before.size else None,
            "mean_risk_after_10s": float(np.mean(after)) if after.size else None,
            "sustained_orange": reached,
        })
    return rows


def analyze_video(
    path,
    progress: Callable[[float], None] | None = None,
    *,
    start_time: float = 0.0,
    end_time: float | None = None,
    profile: str = "accurate",
    profile_overrides: dict[str, int] | None = None,
    progress_event: Callable[[dict[str, object]], None] | None = None,
) -> AnalysisResult:
    analysis_started = time.perf_counter()
    if profile not in config.ANALYSIS_PROFILES:
        raise ValueError(f"Unknown analysis profile: {profile}")
    settings = dict(config.ANALYSIS_PROFILES[profile])
    if profile_overrides:
        settings.update(profile_overrides)
    if start_time < 0:
        raise ValueError("start_time must be non-negative.")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    video_duration = total / video_fps if total else 0.0
    end_time = video_duration if end_time is None else min(float(end_time), video_duration)
    if end_time <= start_time:
        capture.release()
        raise ValueError("end_time must be greater than start_time and within the video.")
    start_frame = min(total - 1, int(start_time * video_fps))
    end_frame = min(total, int(np.ceil(end_time * video_fps)))
    frame_limit = max(1, end_frame - start_frame)
    sample_stride = max(1, round(video_fps / config.ANALYSIS_SAMPLES_PER_SECOND))
    sample_limit = (frame_limit + sample_stride - 1) // sample_stride
    sample_seconds = sample_stride / video_fps
    flow_width = int(settings["flow_width"])
    detection_imgsz = int(settings["detection_imgsz"])
    detection_stride = settings.get("detection_stride")
    if flow_width <= 0 or detection_imgsz <= 0:
        capture.release()
        raise ValueError("Profile image widths must be positive.")
    if detection_stride is not None and int(detection_stride) <= 0:
        capture.release()
        raise ValueError("Profile detection_stride must be positive.")
    detector = PersonDetector()
    frames: list[np.ndarray] = []
    heatmaps: list[np.ndarray] = []
    timestamps: list[float] = []
    counts: list[int] = []
    all_zone_counts: list[np.ndarray] = []
    raw_speeds: list[np.ndarray] = []
    raw_conflicts: list[np.ndarray] = []
    raw_directions: list[np.ndarray] = []
    slow_zones: list[list[str]] = []
    previous_gray = None
    last_detections = []
    stage_timings = {"detection": 0.0, "density": 0.0, "flow": 0.0, "risk": 0.0}
    processing_started = time.perf_counter()
    frame_index = 0
    decode_start = max(0, start_frame - 1)
    if decode_start:
        capture.set(cv2.CAP_PROP_POS_FRAMES, decode_start)
        frame_index = decode_start

    def timed(stage: str, function: Callable, *args, **kwargs):
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            stage_timings[stage] += time.perf_counter() - started

    reported_stage: str | None = None
    reported_stage_started = analysis_started

    def report(
        stage: str,
        fraction: float,
        samples_processed: int | None = None,
        stage_fraction: float | None = None,
        determinate: bool = True,
    ) -> None:
        nonlocal reported_stage, reported_stage_started
        fraction = min(max(fraction, 0.0), 1.0)
        if progress:
            progress(fraction)
        if progress_event:
            messages = {
                "Preparing video": "Opening the video and loading or reusing detector weights.",
                "Initializing detector": "Running the detector's first inference for this analysis.",
                "Flow / detection / density": "Analyzing video frames and mapping crowd movement and zones.",
                "Risk scoring": "Scoring sampled density and movement signals.",
                "Complete": "Video analysis is complete.",
            }
            now = time.perf_counter()
            display_fraction = fraction if stage_fraction is None else min(
                max(stage_fraction, 0.0), 1.0
            )
            if stage != reported_stage:
                reported_stage = stage
                reported_stage_started = now
            stage_elapsed = now - reported_stage_started
            eta = (
                stage_elapsed * (1.0 - display_fraction) / display_fraction
                if display_fraction > 0
                else None
            )
            frames_processed = min(max(frame_index - start_frame, 0), frame_limit)
            progress_event({
                "stage": stage,
                "fraction": display_fraction,
                "determinate": determinate,
                "message": messages.get(stage, "Processing the selected video."),
                "seconds_remaining": eta if determinate else None,
                "elapsed_seconds": now - analysis_started,
                "frames_processed": frames_processed,
                "frames_total": frame_limit,
                "samples_processed": (
                    len(frames) if samples_processed is None else samples_processed
                ),
                "samples_total": sample_limit,
                "processing_fps": frames_processed / max(
                    time.perf_counter() - processing_started, 1e-6
                ),
            })

    report("Preparing video", 0.0, determinate=False)
    detector.initialize()
    first_inference = True
    while True:
        ok, raw_frame = capture.read()
        if not ok or frame_index >= end_frame:
            break
        if frame_index < start_frame:
            frame_index += 1
            continue
        frame = resize_for_inference(
            raw_frame, flow_width, allow_upscale=profile != "accurate"
        )
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = timed("flow", calculate_flow, previous_gray, gray, None, video_fps)
        previous_gray = gray
        relative_frame = frame_index - start_frame
        is_sample = relative_frame % sample_stride == 0
        should_detect = (
            is_sample
            if detection_stride is None
            else relative_frame % int(detection_stride) == 0
        )
        if should_detect:
            if first_inference:
                report(
                    "Initializing detector",
                    0.0,
                    samples_processed=len(frames),
                    stage_fraction=0.0,
                    determinate=False,
                )
            last_detections = timed(
                "detection", detector.predict, frame, imgsz=detection_imgsz
            )
            first_inference = False
        if is_sample:
            density_started = time.perf_counter()
            zones = zone_counts(last_detections, frame.shape).reshape(-1)
            timestamp = frame_index / video_fps
            frames.append(draw_zone_grid(
                annotate_frame(frame, last_detections),
                zones.reshape(config.GRID_ROWS, config.GRID_COLS),
            ))
            heatmaps.append(heatmap_overlay(frame, density_heatmap(last_detections, frame.shape)))
            timestamps.append(timestamp)
            counts.append(len(last_detections))
            all_zone_counts.append(zones)
            raw_speeds.append(flow.speed_by_zone)
            raw_conflicts.append(flow.direction_conflict_by_zone)
            raw_directions.append(flow.flow_direction_by_zone)
            slow_zones.append(flow.slow_zones)
            stage_timings["density"] += time.perf_counter() - density_started
        frame_index += 1
        if is_sample or frame_index >= end_frame:
            frame_fraction = min((frame_index - start_frame) / frame_limit, 1.0)
            report(
                "Flow / detection / density",
                0.82 * frame_fraction,
                stage_fraction=frame_fraction,
            )
    capture.release()
    if not frames:
        raise RuntimeError("The video opened but no sampled frame could be decoded.")

    zone_array = np.asarray(all_zone_counts, dtype=np.float32)
    speed_array = np.asarray(raw_speeds, dtype=np.float32)
    conflict_array = np.asarray(raw_conflicts, dtype=np.float32)
    smoothing_window = max(1, round(config.DENSITY_SMOOTHING_WINDOW_SECONDS / sample_seconds))
    flow_window = max(1, round(config.FLOW_SMOOTHING_WINDOW_SECONDS / sample_seconds))
    smoothed_counts = _rolling(zone_array, smoothing_window, median=True)
    smoothed_speeds = _rolling(speed_array, flow_window, median=False)
    smoothed_conflicts = _rolling(conflict_array, flow_window, median=False)
    direction_array = np.asarray(raw_directions, dtype=np.float32)
    smoothed_directions = np.stack([
        _rolling(direction_array[:, :, axis], flow_window, median=False)
        for axis in range(2)
    ], axis=-1)
    direction_magnitudes = np.linalg.norm(smoothed_directions, axis=2, keepdims=True)
    smoothed_directions = np.divide(
        smoothed_directions,
        direction_magnitudes,
        out=np.zeros_like(smoothed_directions),
        where=direction_magnitudes > 1e-6,
    )
    speed_drops = np.zeros_like(smoothed_speeds)
    if len(smoothed_speeds) > 1:
        speed_drops[1:] = np.clip(
            (smoothed_speeds[:-1] - smoothed_speeds[1:])
            / np.maximum(smoothed_speeds[:-1], 1.0),
            0.0,
            1.0,
        )
    acceleration = np.zeros_like(smoothed_speeds)
    dispersion_rise = np.zeros_like(smoothed_conflicts)
    if len(smoothed_speeds) > 1:
        acceleration[1:] = (smoothed_speeds[1:] - smoothed_speeds[:-1]) / sample_seconds
        dispersion_rise[1:] = smoothed_conflicts[1:] - smoothed_conflicts[:-1]
    scene_boundaries = sorted(
        start for start in config.SCENE_STARTS_S
        if timestamps[0] <= start <= timestamps[-1]
    )
    baselines = _scene_baselines(timestamps, smoothed_speeds, scene_boundaries)
    engine = RiskEngine()
    risks: list[RiskSnapshot] = []
    action_inputs: list[tuple[str, str, int, float, float]] = []
    mean_flow_speed: list[float] = []
    surge_signal: list[float] = []
    report("Risk scoring", 0.82, samples_processed=0, stage_fraction=0.0)
    for index, zones in enumerate(smoothed_counts):
        risk = timed("risk", engine.score,
            zones,
            smoothed_speeds[index],
            speed_drops[index],
            smoothed_conflicts[index],
            baselines[index],
            acceleration[index],
            dispersion_rise[index],
        )
        risks.append(risk)
        mean_flow_speed.append(float(np.mean(speed_array[index])))
        surge_signal.append(float(np.mean(risk.speed_surge)))
        maximum_zone = int(np.max(zones)) if zones.size else 0
        action_inputs.append((risk.level, risk.top_zone, maximum_zone, risk.overall_risk, timestamps[index]))
        if index % max(1, round(len(smoothed_counts) / 20)) == 0:
            report(
                "Risk scoring",
                0.82 + 0.18 * (index + 1) / len(smoothed_counts),
                samples_processed=index + 1,
                stage_fraction=(index + 1) / len(smoothed_counts),
            )
    write_risk_log([
        {
            "timestamp_seconds": timestamp,
            "overall_risk": round(risk.overall_risk, 3),
            "level": risk.level,
            "top_zone": risk.top_zone,
            "why": risk.why,
            "trend": round(risk.trend, 3),
            "zone_risk": ",".join(f"{value:.3f}" for value in risk.zone_risk),
        }
        for timestamp, risk in zip(timestamps, risks)
    ])
    elapsed = max(time.perf_counter() - processing_started, 1e-6)
    total_analysis_seconds = time.perf_counter() - analysis_started
    report("Complete", 1.0)
    return AnalysisResult(
        frames=frames,
        heatmaps=heatmaps,
        timestamps=timestamps,
        counts=[float(np.sum(zones)) for zones in smoothed_counts],
        zone_counts=[zones for zones in smoothed_counts],
        risks=risks,
        slow_zones=slow_zones,
        action_inputs=action_inputs,
        video_fps=video_fps,
        effective_fps=video_fps / sample_stride,
        processing_fps=len(frames) / elapsed,
        early_warning=early_warning_lead_time(
            [risk.overall_risk for risk in risks],
            timestamps,
            config.PANIC_STARTS_S,
        ),
        panic_validation=_panic_validation(timestamps, risks),
        scene_boundaries=scene_boundaries,
        mean_flow_speed=mean_flow_speed,
        surge_signal=surge_signal,
        zone_flow_speed=[values.copy() for values in smoothed_speeds],
        zone_direction_conflict=[values.copy() for values in smoothed_conflicts],
        zone_flow_direction=[values.copy() for values in smoothed_directions],
        zone_speed_drop=[values.copy() for values in speed_drops],
        stage_timings=stage_timings,
        total_analysis_seconds=total_analysis_seconds,
        profile=profile if not profile_overrides else f"{profile}-gentle",
    )


def populate_movement_signals(
    result: AnalysisResult,
    path,
    *,
    profile: str,
    start_time: float = 0.0,
    end_time: float | None = None,
    progress_event: Callable[[dict[str, object]], None] | None = None,
) -> None:
    """Rebuild optical-flow signals for a legacy cache without rerunning YOLO."""
    settings = config.ANALYSIS_PROFILES.get(profile)
    if settings is None:
        raise ValueError(f"Unknown analysis profile: {profile}")
    if start_time < 0:
        raise ValueError("start_time must be non-negative.")
    if progress_event:
        progress_event({
            "stage": "Preparing movement analysis",
            "fraction": 0.0,
            "determinate": False,
            "seconds_remaining": None,
            "message": "Opening the selected video to measure optical flow only.",
        })

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video for movement analysis: {path}")
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        if total <= 0:
            raise RuntimeError(f"Could not read frame metadata for movement analysis: {path}")
        video_duration = total / video_fps
        selected_end = video_duration if end_time is None else min(float(end_time), video_duration)
        if selected_end <= start_time:
            raise ValueError("end_time must be greater than start_time and within the video.")
        start_frame = min(total - 1, int(start_time * video_fps))
        end_frame = min(total, int(np.ceil(selected_end * video_fps)))
        frame_limit = max(1, end_frame - start_frame)
        sample_stride = max(1, round(video_fps / config.ANALYSIS_SAMPLES_PER_SECOND))
        sample_seconds = sample_stride / video_fps
        flow_width = int(settings["flow_width"])
        if flow_width <= 0:
            raise ValueError("Profile flow width must be positive.")

        raw_speeds: list[np.ndarray] = []
        raw_conflicts: list[np.ndarray] = []
        raw_directions: list[np.ndarray] = []
        sample_timestamps: list[float] = []
        previous_frame = None
        frame_index = 0
        decode_start = max(0, start_frame - 1)
        if decode_start:
            capture.set(cv2.CAP_PROP_POS_FRAMES, decode_start)
            frame_index = decode_start
        started = time.perf_counter()
        while True:
            ok, raw_frame = capture.read()
            if not ok or frame_index >= end_frame:
                break
            if frame_index < start_frame:
                frame_index += 1
                continue
            relative_frame = frame_index - start_frame
            if relative_frame % sample_stride == 0:
                resize_args = {
                    "width": flow_width,
                    "allow_upscale": profile != "accurate",
                }
                frame = resize_for_inference(raw_frame, **resize_args)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                previous_gray = None
                if previous_frame is not None:
                    previous_resized = resize_for_inference(
                        previous_frame, **resize_args
                    )
                    previous_gray = cv2.cvtColor(
                        previous_resized, cv2.COLOR_BGR2GRAY
                    )
                flow = calculate_flow(previous_gray, gray, None, video_fps)
                raw_speeds.append(flow.speed_by_zone)
                raw_conflicts.append(flow.direction_conflict_by_zone)
                raw_directions.append(flow.flow_direction_by_zone)
                sample_timestamps.append(frame_index / video_fps)
                if progress_event:
                    frames_processed = min(frame_index - start_frame + 1, frame_limit)
                    fraction = frames_processed / frame_limit
                    elapsed = time.perf_counter() - started
                    progress_event({
                        "stage": "Measuring movement signals",
                        "fraction": fraction,
                        "determinate": True,
                        "seconds_remaining": (
                            elapsed * (1.0 - fraction) / fraction if fraction > 0 else None
                        ),
                        "message": "Calculating per-zone optical flow for the cached detections.",
                        "frames_processed": frames_processed,
                        "frames_total": frame_limit,
                        "samples_processed": len(raw_speeds),
                        "samples_total": len(result.timestamps),
                        "processing_fps": frames_processed / max(elapsed, 1e-6),
                    })
            previous_frame = raw_frame
            frame_index += 1
    finally:
        capture.release()

    if len(raw_speeds) != len(result.timestamps) or not np.allclose(
        sample_timestamps,
        result.timestamps,
        rtol=0.0,
        atol=1e-6,
    ):
        raise RuntimeError(
            "Movement analysis samples did not match the saved detection timeline."
        )

    speed_array = np.asarray(raw_speeds, dtype=np.float32)
    conflict_array = np.asarray(raw_conflicts, dtype=np.float32)
    direction_array = np.asarray(raw_directions, dtype=np.float32)
    flow_window = max(1, round(config.FLOW_SMOOTHING_WINDOW_SECONDS / sample_seconds))
    smoothed_speeds = _rolling(speed_array, flow_window, median=False)
    smoothed_conflicts = _rolling(conflict_array, flow_window, median=False)
    smoothed_directions = np.stack([
        _rolling(direction_array[:, :, axis], flow_window, median=False)
        for axis in range(2)
    ], axis=-1)
    direction_magnitudes = np.linalg.norm(smoothed_directions, axis=2, keepdims=True)
    smoothed_directions = np.divide(
        smoothed_directions,
        direction_magnitudes,
        out=np.zeros_like(smoothed_directions),
        where=direction_magnitudes > 1e-6,
    )
    speed_drops = np.zeros_like(smoothed_speeds)
    if len(smoothed_speeds) > 1:
        speed_drops[1:] = np.clip(
            (smoothed_speeds[:-1] - smoothed_speeds[1:])
            / np.maximum(smoothed_speeds[:-1], 1.0),
            0.0,
            1.0,
        )
    result.zone_flow_speed = [values.copy() for values in smoothed_speeds]
    result.zone_direction_conflict = [values.copy() for values in smoothed_conflicts]
    result.zone_flow_direction = [values.copy() for values in smoothed_directions]
    result.zone_speed_drop = [values.copy() for values in speed_drops]
    if progress_event:
        progress_event({
            "stage": "Movement signals ready",
            "fraction": 1.0,
            "determinate": True,
            "seconds_remaining": 0.0,
            "message": "Movement signals now align with the saved detection timeline.",
            "frames_processed": frame_limit,
            "frames_total": frame_limit,
            "samples_processed": len(result.timestamps),
            "samples_total": len(result.timestamps),
        })
