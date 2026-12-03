"""Content-addressed Parquet cache for CrowdShield analysis results."""

import argparse
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from threading import Lock
import time
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import config
from .analysis import AnalysisResult, analyze_video, populate_movement_signals
from .risk import RiskSnapshot


_METADATA_KEY = b"crowdshield_metadata"
_MOVEMENT_METADATA_KEY = b"crowdshield_movement_metadata"
_FORMAT_VERSION = 1
_MOVEMENT_FORMAT_VERSION = 1
_CACHE_LOCK_GUARD = Lock()
_CACHE_LOCKS = {}


@contextmanager
def _cache_path_lock(path: Path):
    with _CACHE_LOCK_GUARD:
        entry = _CACHE_LOCKS.get(path)
        lock = Lock() if entry is None else entry[0]
        users = 1 if entry is None else entry[1] + 1
        _CACHE_LOCKS[path] = (lock, users)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
        with _CACHE_LOCK_GUARD:
            current_lock, users = _CACHE_LOCKS[path]
            if users == 1:
                del _CACHE_LOCKS[path]
            else:
                _CACHE_LOCKS[path] = (current_lock, users - 1)


class _LazyImageSequence(Sequence[np.ndarray]):
    def __init__(self, encoded_images: pa.ChunkedArray) -> None:
        self._encoded_images = encoded_images
        self._decoded_images: OrderedDict[int, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return len(self._encoded_images)

    def __getitem__(self, index: int | slice) -> np.ndarray | list[np.ndarray]:
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("Image index out of range.")
        image = self._decoded_images.pop(index, None)
        if image is None:
            image = _decode_image(self._encoded_images[index].as_py())
        self._decoded_images[index] = image
        if len(self._decoded_images) > 8:
            self._decoded_images.popitem(last=False)
        return image


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def analysis_config_hash(
    profile: str,
    start_time: float,
    end_time: float | None,
    profile_overrides: dict[str, int] | None = None,
) -> str:
    values = {
        name: _jsonable(getattr(config, name))
        for name in dir(config)
        if name.isupper() and name not in {
            "PROJECT_ROOT", "DATA_DIR", "OUTPUT_DIR", "ASSETS_DIR", "MODEL_DIR",
            "DEFAULT_ANALYSIS_PROFILE", "MAX_UPLOAD_ANALYSIS_SECONDS",
        }
    }
    payload = {
        "format_version": _FORMAT_VERSION,
        "profile": profile,
        "profile_settings": config.ANALYSIS_PROFILES[profile],
        "profile_overrides": profile_overrides or {},
        "start_time": float(start_time),
        "end_time": None if end_time is None else float(end_time),
        "settings": values,
    }
    encoded = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def cache_path_for(
    video_path: Path,
    file_hash: str,
    config_hash: str,
    display_name: str | None = None,
) -> Path:
    video_name = display_name or video_path.name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(video_name).stem).strip("._-") or "video"
    cache_key = hashlib.sha256(f"{file_hash}:{config_hash}".encode("ascii")).hexdigest()
    return config.OUTPUT_DIR / f"{stem}_{cache_key}.parquet"


def cache_location(
    video_path: Path,
    profile: str,
    start_time: float,
    end_time: float | None,
    profile_overrides: dict[str, int] | None = None,
    display_name: str | None = None,
) -> tuple[Path, str, str]:
    if profile not in config.ANALYSIS_PROFILES:
        raise ValueError(f"Unknown analysis profile: {profile}")
    source_hash = sha256_file(video_path)
    config_hash = analysis_config_hash(profile, start_time, end_time, profile_overrides)
    return cache_path_for(video_path, source_hash, config_hash, display_name), source_hash, config_hash


def _encode_image(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("Could not encode an analysis image for the Parquet cache.")
    return encoded.tobytes()


def _decode_image(encoded: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("The Parquet cache contains an invalid image.")
    return image


def _movement_cache_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}.movement.parquet")


def _save_movement_signals(
    result: AnalysisResult,
    path: Path,
    source_hash: str,
    config_hash: str,
) -> None:
    table = pa.Table.from_pydict({
        "timestamp_seconds": result.timestamps,
        "zone_flow_speed": [values.astype(float).tolist() for values in result.zone_flow_speed],
        "zone_direction_conflict": [
            values.astype(float).tolist() for values in result.zone_direction_conflict
        ],
        "zone_flow_direction": [
            values.astype(float).tolist() for values in result.zone_flow_direction
        ],
        "zone_speed_drop": [values.astype(float).tolist() for values in result.zone_speed_drop],
    })
    table = table.replace_schema_metadata({
        _MOVEMENT_METADATA_KEY: json.dumps({
            "format_version": _MOVEMENT_FORMAT_VERSION,
            "source_hash": source_hash,
            "config_hash": config_hash,
        }, separators=(",", ":")).encode("utf-8"),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        pq.write_table(table, temporary_path, compression="zstd")
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _load_movement_signals(
    result: AnalysisResult,
    path: Path,
    source_hash: str,
    config_hash: str,
) -> None:
    table = pq.read_table(path)
    raw_metadata = (table.schema.metadata or {}).get(_MOVEMENT_METADATA_KEY)
    if raw_metadata is None:
        raise RuntimeError(f"Movement cache metadata is missing: {path}")
    metadata = json.loads(raw_metadata.decode("utf-8"))
    if (
        metadata.get("format_version") != _MOVEMENT_FORMAT_VERSION
        or metadata.get("source_hash") != source_hash
        or metadata.get("config_hash") != config_hash
    ):
        raise RuntimeError(f"Movement cache metadata did not match its source: {path}")
    rows = table.to_pydict()
    timestamps = np.asarray(rows["timestamp_seconds"], dtype=np.float64)
    if not np.array_equal(timestamps, np.asarray(result.timestamps, dtype=np.float64)):
        raise RuntimeError(f"Movement cache timeline did not match its source: {path}")
    result.zone_flow_speed = [
        np.asarray(values, dtype=np.float32) for values in rows["zone_flow_speed"]
    ]
    result.zone_direction_conflict = [
        np.asarray(values, dtype=np.float32)
        for values in rows["zone_direction_conflict"]
    ]
    result.zone_flow_direction = [
        np.asarray(values, dtype=np.float32) for values in rows["zone_flow_direction"]
    ]
    result.zone_speed_drop = [
        np.asarray(values, dtype=np.float32) for values in rows["zone_speed_drop"]
    ]


def _metadata(
    result: AnalysisResult,
    source_hash: str,
    config_hash: str,
    profile: str,
    profile_overrides: dict[str, int] | None,
    start_time: float,
    end_time: float | None,
) -> dict[str, object]:
    return {
        "format_version": _FORMAT_VERSION,
        "source_hash": source_hash,
        "config_hash": config_hash,
        "profile": result.profile,
        "requested_profile": profile,
        "profile_overrides": profile_overrides or {},
        "start_time": float(start_time),
        "end_time": None if end_time is None else float(end_time),
        "video_fps": result.video_fps,
        "effective_fps": result.effective_fps,
        "processing_fps": result.processing_fps,
        "early_warning": result.early_warning,
        "panic_validation": result.panic_validation,
        "scene_boundaries": result.scene_boundaries,
        "stage_timings": result.stage_timings,
        "total_analysis_seconds": result.total_analysis_seconds,
    }


def save_result(
    result: AnalysisResult,
    path: Path,
    source_hash: str,
    config_hash: str,
    profile: str,
    start_time: float,
    end_time: float | None,
    profile_overrides: dict[str, int] | None = None,
) -> None:
    columns = {
        "timestamp_seconds": result.timestamps,
        "people_count": result.counts,
        "zone_counts": [zones.astype(float).tolist() for zones in result.zone_counts],
        "overall_risk": [risk.overall_risk for risk in result.risks],
        "risk_level": [risk.level for risk in result.risks],
        "top_zone": [risk.top_zone for risk in result.risks],
        "risk_reason": [risk.why for risk in result.risks],
        "zone_risk": [risk.zone_risk.astype(float).tolist() for risk in result.risks],
        "trend": [risk.trend for risk in result.risks],
        "flow_deviation": [risk.flow_deviation.astype(float).tolist() for risk in result.risks],
        "speed_surge": [risk.speed_surge.astype(float).tolist() for risk in result.risks],
        "slow_zones": result.slow_zones,
        "mean_flow_speed": result.mean_flow_speed,
        "surge_signal": result.surge_signal,
        "action_inputs_json": [
            json.dumps(list(action_input), separators=(",", ":"))
            for action_input in result.action_inputs
        ],
        "frames_png": [_encode_image(frame) for frame in result.frames],
        "heatmaps_png": [_encode_image(frame) for frame in result.heatmaps],
    }
    movement_fields = (
        "zone_flow_speed",
        "zone_direction_conflict",
        "zone_flow_direction",
        "zone_speed_drop",
    )
    if all(len(getattr(result, field_name)) == len(result.timestamps) for field_name in movement_fields):
        columns.update({
            "zone_flow_speed": [
                values.astype(float).tolist() for values in result.zone_flow_speed
            ],
            "zone_direction_conflict": [
                values.astype(float).tolist()
                for values in result.zone_direction_conflict
            ],
            "zone_flow_direction": [
                values.astype(float).tolist() for values in result.zone_flow_direction
            ],
            "zone_speed_drop": [
                values.astype(float).tolist() for values in result.zone_speed_drop
            ],
        })
    table = pa.Table.from_pandas(pd.DataFrame(columns), preserve_index=False)
    metadata = _metadata(
        result, source_hash, config_hash, profile, profile_overrides, start_time, end_time
    )
    table = table.replace_schema_metadata({
        **(table.schema.metadata or {}),
        _METADATA_KEY: json.dumps(metadata, separators=(",", ":")).encode("utf-8"),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        pq.write_table(table, temporary_path, compression="zstd")
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_result(path: Path) -> tuple[AnalysisResult, dict[str, object]]:
    table = pq.read_table(path)
    raw_metadata = (table.schema.metadata or {}).get(_METADATA_KEY)
    if raw_metadata is None:
        raise RuntimeError(f"Cache metadata is missing: {path}")
    metadata = json.loads(raw_metadata.decode("utf-8"))
    if metadata.get("format_version") != _FORMAT_VERSION:
        raise RuntimeError(f"Unsupported cache format version in {path}.")
    rows = table.select([
        name for name in table.column_names
        if name not in {"frames_png", "heatmaps_png"}
    ]).to_pydict()
    snapshots = [
        RiskSnapshot(
            np.asarray(rows["zone_risk"][index], dtype=np.float32),
            float(rows["overall_risk"][index]),
            rows["risk_level"][index],
            rows["top_zone"][index],
            rows["risk_reason"][index],
            float(rows["trend"][index]),
            np.asarray(rows["flow_deviation"][index], dtype=np.float32),
            np.asarray(rows["speed_surge"][index], dtype=np.float32),
        )
        for index in range(len(rows["timestamp_seconds"]))
    ]
    result = AnalysisResult(
        frames=_LazyImageSequence(table.column("frames_png")),
        heatmaps=_LazyImageSequence(table.column("heatmaps_png")),
        timestamps=[float(value) for value in rows["timestamp_seconds"]],
        counts=[float(value) for value in rows["people_count"]],
        zone_counts=[np.asarray(value, dtype=np.float32) for value in rows["zone_counts"]],
        risks=snapshots,
        slow_zones=rows["slow_zones"],
        action_inputs=[
            (str(value[0]), str(value[1]), int(value[2]), float(value[3]), float(value[4]))
            for value in (json.loads(item) for item in rows["action_inputs_json"])
        ],
        video_fps=float(metadata["video_fps"]),
        effective_fps=float(metadata["effective_fps"]),
        processing_fps=float(metadata["processing_fps"]),
        early_warning=metadata["early_warning"],
        panic_validation=metadata["panic_validation"],
        scene_boundaries=[float(value) for value in metadata["scene_boundaries"]],
        mean_flow_speed=[float(value) for value in rows["mean_flow_speed"]],
        surge_signal=[float(value) for value in rows["surge_signal"]],
        zone_flow_speed=(
            [np.asarray(value, dtype=np.float32) for value in rows["zone_flow_speed"]]
            if "zone_flow_speed" in rows else []
        ),
        zone_direction_conflict=(
            [
                np.asarray(value, dtype=np.float32)
                for value in rows["zone_direction_conflict"]
            ]
            if "zone_direction_conflict" in rows else []
        ),
        zone_flow_direction=(
            [np.asarray(value, dtype=np.float32) for value in rows["zone_flow_direction"]]
            if "zone_flow_direction" in rows else []
        ),
        zone_speed_drop=(
            [np.asarray(value, dtype=np.float32) for value in rows["zone_speed_drop"]]
            if "zone_speed_drop" in rows else []
        ),
        stage_timings={key: float(value) for key, value in metadata["stage_timings"].items()},
        total_analysis_seconds=float(metadata["total_analysis_seconds"]),
        profile=str(metadata["profile"]),
    )
    return result, metadata


def run_or_load(
    video_path: Path,
    profile: str,
    start_time: float = 0.0,
    end_time: float | None = None,
    profile_overrides: dict[str, int] | None = None,
    display_name: str | None = None,
    progress_event: Callable[[dict[str, object]], None] | None = None,
    force: bool = False,
    include_movement_signals: bool = False,
) -> tuple[AnalysisResult, Path, bool]:
    path, source_hash, config_hash = cache_location(
        video_path, profile, start_time, end_time, profile_overrides, display_name
    )
    with _cache_path_lock(path):
        return _run_or_load_at_path(
            video_path,
            profile,
            start_time,
            end_time,
            profile_overrides,
            path,
            source_hash,
            config_hash,
            progress_event,
            force,
            include_movement_signals,
        )


def _run_or_load_at_path(
    video_path: Path,
    profile: str,
    start_time: float,
    end_time: float | None,
    profile_overrides: dict[str, int] | None,
    path: Path,
    source_hash: str,
    config_hash: str,
    progress_event: Callable[[dict[str, object]], None] | None,
    force: bool,
    include_movement_signals: bool,
) -> tuple[AnalysisResult, Path, bool]:
    if path.exists() and not force:
        cache_started = time.perf_counter()
        if progress_event:
            progress_event({
                "stage": "Loading cached Parquet",
                "fraction": 0.0,
                "determinate": False,
                "seconds_remaining": None,
                "elapsed_seconds": 0.0,
                "message": "Loading saved results from outputs/.",
            })
        result, metadata = load_result(path)
        if metadata["source_hash"] != source_hash or metadata["config_hash"] != config_hash:
            raise RuntimeError(f"Cache key metadata did not match its source: {path}")
        if include_movement_signals and not all(
            len(getattr(result, field_name)) == len(result.timestamps)
            for field_name in (
                "zone_flow_speed",
                "zone_direction_conflict",
                "zone_flow_direction",
                "zone_speed_drop",
            )
        ):
            movement_path = _movement_cache_path(path)
            if movement_path.exists():
                _load_movement_signals(
                    result, movement_path, source_hash, config_hash
                )
            else:
                populate_movement_signals(
                    result,
                    video_path,
                    profile=profile,
                    start_time=start_time,
                    end_time=end_time,
                    progress_event=progress_event,
                )
                _save_movement_signals(
                    result, movement_path, source_hash, config_hash
                )
        if progress_event:
            progress_event({
                "stage": "Cache ready",
                "fraction": 1.0,
                "determinate": True,
                "seconds_remaining": 0.0,
                "elapsed_seconds": time.perf_counter() - cache_started,
                "message": "Saved results have loaded successfully.",
            })
        return result, path, True

    def report_analysis(event: dict[str, object]) -> None:
        if progress_event:
            progress_event(event)

    result = analyze_video(
        video_path,
        start_time=start_time,
        end_time=end_time,
        profile=profile,
        profile_overrides=profile_overrides,
        progress_event=report_analysis,
    )
    if progress_event:
        progress_event({
            "stage": "Saving Parquet cache",
            "fraction": 1.0,
            "determinate": False,
            "seconds_remaining": None,
            "elapsed_seconds": result.total_analysis_seconds,
            "message": "Saving completed results to outputs/.",
        })
    save_result(
        result, path, source_hash, config_hash, profile, start_time, end_time,
        profile_overrides,
    )
    if progress_event:
        progress_event({
            "stage": "Cache ready",
            "fraction": 1.0,
            "determinate": True,
            "seconds_remaining": 0.0,
            "elapsed_seconds": result.total_analysis_seconds,
            "message": "Analysis and cache save are complete.",
        })
    return result, path, False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Precompute CrowdShield analysis to a Parquet cache.")
    parser.add_argument("--video", required=True, type=Path, help="Video path to analyze.")
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds.")
    parser.add_argument("--end", type=float, help="End time in seconds.")
    parser.add_argument("--profile", choices=sorted(config.ANALYSIS_PROFILES), default="accurate")
    parser.add_argument("--force", action="store_true", help="Recompute even when a matching cache exists.")
    args = parser.parse_args(argv)
    if not args.video.is_file():
        parser.error(f"Video does not exist: {args.video}")
    started = time.perf_counter()

    def report(event: dict[str, object]) -> None:
        if not event.get("determinate", True):
            print(f"\r{event['stage']}: in progress", end="", flush=True)
            return
        eta = event["seconds_remaining"]
        eta_text = "estimating" if eta is None else f"ETA {float(eta):.0f}s"
        print(
            f"\r{event['stage']}: {float(event['fraction']) * 100:5.1f}% · {eta_text}",
            end="",
            flush=True,
        )

    result, cache_path, cache_hit = run_or_load(
        args.video,
        profile=args.profile,
        start_time=args.start,
        end_time=args.end,
        progress_event=report,
        force=args.force,
    )
    print()
    print(f"Cache {'loaded' if cache_hit else 'saved'}: {cache_path}")
    for stage in ("detection", "density", "flow", "risk"):
        print(f"{stage.capitalize()} time: {result.stage_timings.get(stage, 0.0):.3f}s")
    print(f"Total analysis time: {result.total_analysis_seconds:.3f}s")
    print(f"Command elapsed: {time.perf_counter() - started:.3f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
