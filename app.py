"""CrowdShield AI command-center dashboard."""

from concurrent.futures import ThreadPoolExecutor
import base64
from dataclasses import asdict
import hashlib
from html import escape
import json
import mimetypes
from pathlib import Path
from queue import Empty, Queue
import sys
import tempfile
import time

import cv2
import numpy as np
import plotly.graph_objects as go
import pyarrow as pa
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config
from src.actions import ActionRouter
from src.analysis import AnalysisResult
from src.incident import IncidentAssessment, analyze_incident
from src.precompute import run_or_load


asset_root = Path(__file__).resolve().parent / "assets"
favicon_path = asset_root / "favicon.png"
st.set_page_config(
    page_title="CrowdShield AI",
    page_icon=str(favicon_path) if favicon_path.is_file() else "🛡️",
    layout="wide",
)
style_path = Path(__file__).resolve().parent / "assets" / "style.css"
st.markdown(f"<style>{style_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _asset_data_uri(relative_path: str) -> str | None:
    asset_path = asset_root / relative_path
    if not asset_path.is_file():
        return None
    mime_type = mimetypes.guess_type(asset_path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(asset_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _show_tab_image(name: str, alt: str) -> None:
    image_uri = _asset_data_uri(f"{name}.png")
    if image_uri:
        st.markdown(
            f"<div class='tab-image tab-image-{escape(name)}'>"
            f"<img src='{image_uri}' alt='{escape(alt)}'></div>",
            unsafe_allow_html=True,
        )


def _show_tab_intro(title: str, description: str, image_name: str, image_alt: str) -> None:
    text_column, image_column = st.columns([7, 3], vertical_alignment="center")
    with text_column:
        st.markdown(
            f"<div class='tab-intro-copy'><h2>{escape(title)}</h2>"
            f"<p>{escape(description)}</p></div>",
            unsafe_allow_html=True,
        )
    with image_column:
        _show_tab_image(image_name, image_alt)


@st.cache_resource
def _analysis_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="crowdshield-analysis")


def _execute_analysis_job(
    video_path: Path,
    profile: str,
    start_time: float,
    end_time: float | None,
    display_name: str,
    events: Queue,
) -> tuple[AnalysisResult, Path, bool, float]:
    started = time.perf_counter()
    result, cache_path, cache_hit = run_or_load(
        video_path,
        profile=profile,
        start_time=start_time,
        end_time=end_time,
        display_name=display_name,
        progress_event=events.put,
    )
    return result, cache_path, cache_hit, time.perf_counter() - started


def _incident_source_key(
    video_path: Path,
    is_uploaded: bool,
    display_name: str,
    profile: str,
    start_time: float,
    end_time: float | None,
) -> str:
    if is_uploaded:
        identity = st.session_state["upload_key"]
    else:
        stat = video_path.stat()
        identity = f"{video_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    settings = (
        f"{display_name}:{profile}:{start_time:.6f}:"
        f"{end_time if end_time is not None else ''}"
    )
    return hashlib.sha256(f"{identity}:{settings}".encode("utf-8")).hexdigest()


def _execute_incident_job(
    video_path: Path,
    profile: str,
    start_time: float,
    end_time: float | None,
    display_name: str,
    source_key: str,
    events: Queue,
) -> tuple[AnalysisResult, IncidentAssessment, Path, bool, float]:
    started = time.perf_counter()

    def report_progress(event: dict[str, object]) -> None:
        if event.get("stage") in {"Complete", "Cache ready"}:
            events.put({
                "stage": "Building incident timeline",
                "fraction": 0.0,
                "determinate": False,
                "seconds_remaining": None,
                "message": "Summarizing measured density and movement signals.",
            })
        else:
            events.put(event)

    result, cache_path, cache_hit = run_or_load(
        video_path,
        profile=profile,
        start_time=start_time,
        end_time=end_time,
        display_name=display_name,
        progress_event=report_progress,
        include_movement_signals=True,
    )
    assessment = analyze_incident(result)
    events.put({
        "stage": "Incident evidence ready",
        "fraction": 1.0,
        "determinate": True,
        "seconds_remaining": 0.0,
        "message": "The evidence timeline and recommendations are ready.",
    })
    return (
        result,
        assessment,
        cache_path,
        cache_hit,
        time.perf_counter() - started,
    )


@st.fragment(run_every=0.5)
def _render_analysis_job() -> None:
    job = st.session_state.get("analysis_job")
    if job is None:
        ready_until = st.session_state.get("analysis_ready_until")
        if ready_until is None:
            return
        if time.monotonic() >= ready_until:
            del st.session_state["analysis_ready_until"]
            st.rerun()
            return
        with st.container(key="simulation-progress"):
            st.markdown(
                f"<section class='simulation-progress-card' aria-live='polite'>"
                "<div class='progress-topline'><div><span>CROWDSHIELD SIMULATION</span>"
                "<strong>RESULTS READY</strong></div><b>100%</b></div>"
                f"<p class='progress-video'>Results ready · {escape(st.session_state.get('analysis_ready_video', ''))}</p>"
                "<div class='simulation-progress-track' role='progressbar' aria-label='Simulation complete' "
                "aria-valuemin='0' aria-valuemax='100' aria-valuenow='100'>"
                "<span style='--progress-width:100%'></span></div>"
                "<p class='progress-message'>The Live Monitor dashboard is ready.</p></section>",
                unsafe_allow_html=True,
            )
        return
    latest = job["latest"]
    while True:
        try:
            latest = job["events"].get_nowait()
        except Empty:
            break
    job["latest"] = latest
    stage = str(latest.get("stage", "Preparing video"))
    message = str(latest.get("message", "Processing the selected video."))
    eta = latest.get("seconds_remaining")
    fraction = min(max(float(latest.get("fraction", 0.0)), 0.0), 1.0)
    determinate = bool(latest.get("determinate", True))
    percentage = f"{fraction * 100:.1f}%" if determinate else "Working"
    state = (
        "INITIALIZING"
        if stage in {
            "Checking content-addressed cache",
            "Loading cached Parquet",
            "Preparing video",
            "Initializing detector",
        }
        else "PROCESSING"
    )
    details = []
    frames_processed = latest.get("frames_processed")
    frames_total = latest.get("frames_total")
    if frames_processed is not None and frames_total is not None:
        details.append(f"Frame {int(frames_processed):,} / {int(frames_total):,}")
    samples_processed = latest.get("samples_processed")
    samples_total = latest.get("samples_total")
    if samples_processed is not None and samples_total is not None:
        details.append(f"Sample {int(samples_processed):,} / {int(samples_total):,}")
    processing_fps = latest.get("processing_fps")
    if processing_fps is not None and float(processing_fps) > 0:
        details.append(f"{float(processing_fps):.1f} FPS")
    if eta is not None and determinate:
        details.append(f"About {float(eta):.0f}s remaining")
    detail_markup = "".join(f"<span>{escape(detail)}</span>" for detail in details)
    progress_attributes = (
        f"role='progressbar' aria-valuemin='0' aria-valuemax='100' "
        f"aria-valuenow='{fraction * 100:.1f}'"
        if determinate
        else "role='progressbar' aria-busy='true' aria-label='Simulation is processing'"
    )
    progress_class = "determinate" if determinate else "indeterminate"
    progress_width = f"{fraction * 100:.2f}%" if determinate else "32%"
    with st.container(key="simulation-progress"):
        st.markdown(
            f"<section class='simulation-progress-card' aria-live='polite'>"
            f"<div class='progress-topline'><div><span>CROWDSHIELD SIMULATION</span>"
            f"<strong>{state}</strong></div><b>{percentage}</b></div>"
            f"<p class='progress-video'>Processing <strong>{escape(job['display_name'])}</strong></p>"
            f"<div class='simulation-progress-track {progress_class}' {progress_attributes}>"
            f"<span style='--progress-width:{progress_width}'></span></div>"
            f"<div class='progress-meta'><strong>Current stage</strong><span>{escape(stage)}</span></div>"
            f"<p class='progress-message'>{escape(message)}</p>"
            f"<div class='progress-details'>{detail_markup}</div></section>",
            unsafe_allow_html=True,
        )
    future = job["future"]
    if not future.done():
        return
    try:
        result, cache_path, cache_hit, elapsed = future.result()
    except (RuntimeError, ValueError, OSError, ImportError, cv2.error, pa.ArrowException) as exc:
        st.session_state.analysis_job = None
        st.error(f"Simulation analysis failed: {exc}")
        return
    st.session_state.analysis = result
    st.session_state.analysis_cache_path = str(cache_path)
    st.session_state.analysis_cache_hit = cache_hit
    st.session_state.analysis_load_seconds = elapsed
    st.session_state.analysis_job = None
    st.session_state.analysis_ready_video = job["display_name"]
    st.session_state.analysis_ready_until = time.monotonic() + 1.5
    st.rerun()


@st.fragment(run_every=0.5)
def _render_incident_job() -> None:
    job = st.session_state.get("incident_job")
    if job is None:
        return
    latest = job["latest"]
    while True:
        try:
            latest = job["events"].get_nowait()
        except Empty:
            break
    job["latest"] = latest
    stage = str(latest.get("stage", "Preparing incident analysis"))
    message = str(latest.get("message", "Analyzing the selected video."))
    fraction = min(max(float(latest.get("fraction", 0.0)), 0.0), 1.0)
    determinate = bool(latest.get("determinate", True))
    percentage = f"{fraction * 100:.1f}%" if determinate else "Analyzing"
    details = []
    frames_processed = latest.get("frames_processed")
    frames_total = latest.get("frames_total")
    if frames_processed is not None and frames_total is not None:
        details.append(f"Frame {int(frames_processed):,} / {int(frames_total):,}")
    samples_processed = latest.get("samples_processed")
    samples_total = latest.get("samples_total")
    if samples_processed is not None and samples_total is not None:
        details.append(f"Sample {int(samples_processed):,} / {int(samples_total):,}")
    eta = latest.get("seconds_remaining")
    if eta is not None and determinate:
        details.append(f"About {float(eta):.0f}s remaining")
    detail_markup = "".join(f"<span>{escape(detail)}</span>" for detail in details)
    progress_attributes = (
        f"role='progressbar' aria-valuemin='0' aria-valuemax='100' "
        f"aria-valuenow='{fraction * 100:.1f}'"
        if determinate
        else "role='progressbar' aria-busy='true' aria-label='Incident analysis is processing'"
    )
    progress_class = "determinate" if determinate else "indeterminate"
    progress_width = f"{fraction * 100:.2f}%" if determinate else "32%"
    with st.container(key="incident-progress"):
        st.markdown(
            "<section class='simulation-progress-card incident-progress-card' aria-live='polite'>"
            "<div class='progress-topline'><div><span>INCIDENT ANALYSIS</span>"
            f"<strong>{'PROCESSING' if not determinate or fraction < 1 else 'COMPLETE'}</strong>"
            f"</div><b>{percentage}</b></div>"
            f"<p class='progress-video'>Analyzing <strong>{escape(job['display_name'])}</strong></p>"
            f"<div class='simulation-progress-track {progress_class}' {progress_attributes}>"
            f"<span style='--progress-width:{progress_width}'></span></div>"
            f"<div class='progress-meta'><strong>Current stage</strong><span>{escape(stage)}</span></div>"
            f"<p class='progress-message'>{escape(message)}</p>"
            f"<div class='progress-details'>{detail_markup}</div></section>",
            unsafe_allow_html=True,
        )
    future = job["future"]
    if not future.done():
        return
    try:
        result, assessment, cache_path, cache_hit, elapsed = future.result()
    except (RuntimeError, ValueError, OSError, ImportError, cv2.error, pa.ArrowException) as exc:
        st.session_state["incident_job"] = None
        st.error(f"Incident analysis failed: {exc}")
        return
    st.session_state["incident_result"] = result
    st.session_state["incident_assessment"] = assessment
    st.session_state["incident_run"] = {
        "source_key": job["source_key"],
        "display_name": job["display_name"],
        "profile": job["profile"],
        "start_time": job["start_time"],
        "end_time": job["end_time"],
        "cache_path": str(cache_path),
        "cache_hit": cache_hit,
        "elapsed_seconds": elapsed,
    }
    st.session_state["incident_job"] = None
    st.rerun()


@st.cache_data(show_spinner=False)
def _video_duration(path_text: str, file_size: int, modified_ns: int) -> float:
    capture = cv2.VideoCapture(path_text)
    if not capture.isOpened():
        raise RuntimeError(f"Could not inspect video: {path_text}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    capture.release()
    return frame_count / fps


def _chart(title: str, result: AnalysisResult, column: str) -> go.Figure:
    values = (
        [risk.overall_risk for risk in result.risks]
        if column == "risk"
        else result.mean_flow_speed
        if column == "raw_speed"
        else result.surge_signal
        if column == "raw_surge"
        else [float(max(zones)) if len(zones) else 0.0 for zones in result.zone_counts]
    )
    figure = go.Figure()
    if column == "risk":
        figure.add_hrect(y0=0, y1=config.RISK_LEVEL_THRESHOLDS["green"], fillcolor="#16855b", opacity=0.15, line_width=0)
        figure.add_hrect(y0=config.RISK_LEVEL_THRESHOLDS["green"], y1=config.RISK_LEVEL_THRESHOLDS["yellow"], fillcolor="#e8c547", opacity=0.15, line_width=0)
        figure.add_hrect(y0=config.RISK_LEVEL_THRESHOLDS["yellow"], y1=config.RISK_LEVEL_THRESHOLDS["orange"], fillcolor="#f27c22", opacity=0.15, line_width=0)
        figure.add_hrect(y0=config.RISK_LEVEL_THRESHOLDS["orange"], y1=100, fillcolor="#d63b3b", opacity=0.15, line_width=0)
    if column == "raw":
        figure.add_trace(go.Scatter(x=result.timestamps, y=result.mean_flow_speed, name="Mean flow speed", line={"color": "#48d9ed", "width": 2}))
        figure.add_trace(go.Scatter(x=result.timestamps, y=result.surge_signal, name="Surge term", line={"color": "#ff9f43", "width": 2}))
    else:
        figure.add_trace(go.Scatter(x=result.timestamps, y=values, mode="lines+markers", line={"color": "#48d9ed", "width": 2}, marker={"size": 4}))
    for boundary in result.scene_boundaries:
        figure.add_vline(x=boundary, line_dash="dash", line_color="#f7b955", annotation_text="Scene", annotation_position="top")
    for panic_time in config.PANIC_STARTS_S:
        figure.add_vline(x=panic_time, line_dash="dot", line_color="#ff5264", annotation_text="Panic", annotation_position="top")
    y_title = {
        "risk": "Risk score (0–100)",
        "density": "People in zone",
        "raw": "Signal value",
    }.get(column, "Value")
    figure.update_layout(
        title=title,
        template="plotly_dark",
        height=280,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": "#C5D0DF", "size": 11},
        margin={"l": 12, "r": 12, "t": 48, "b": 28},
        xaxis_title="Time (s)",
        yaxis_title=y_title,
        legend={"orientation": "h", "y": 1.12, "x": 1, "xanchor": "right"},
        hovermode="x unified",
    )
    figure.update_xaxes(gridcolor="rgba(155,190,215,.12)", zerolinecolor="rgba(155,190,215,.12)")
    figure.update_yaxes(gridcolor="rgba(155,190,215,.12)", zerolinecolor="rgba(155,190,215,.12)")
    return figure


def _panic_chart(result: AnalysisResult) -> go.Figure:
    figure = go.Figure()
    if len(result.timestamps) == 0:
        return figure
    windows = [(start - 2, start + 5) for start in config.PANIC_STARTS_S]
    indices = [
        index for index, timestamp in enumerate(result.timestamps)
        if any(start <= timestamp <= end for start, end in windows)
    ]
    if not indices:
        indices = list(range(len(result.timestamps)))
    times = [result.timestamps[index] for index in indices]
    risks = [result.risks[index].overall_risk for index in indices]
    figure.add_trace(go.Scatter(
        x=times, y=risks, mode="lines+markers", name="Risk score",
        line={"color": "#ff8b57", "width": 2}, marker={"size": 5},
    ))
    for panic_time in config.PANIC_STARTS_S:
        if times and min(times) <= panic_time <= max(times):
            figure.add_vline(x=panic_time, line_dash="dot", line_color="#ff5264", annotation_text="Panic")
    figure.update_layout(
        title="Zoomed panic windows",
        template="plotly_dark",
        height=280,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": "#C5D0DF", "size": 11},
        margin={"l": 12, "r": 12, "t": 48, "b": 28},
        xaxis_title="Time (s)",
        yaxis_title="Risk score (0–100)",
        hovermode="x unified",
    )
    figure.update_xaxes(gridcolor="rgba(155,190,215,.12)")
    figure.update_yaxes(gridcolor="rgba(155,190,215,.12)")
    return figure


def _section_label(icon: str, label: str, caption: str = "") -> None:
    st.markdown(
        f"<div class='section-heading'><span>{icon}</span><div><h2>{label}</h2>"
        f"{f'<p>{caption}</p>' if caption else ''}</div></div>",
        unsafe_allow_html=True,
    )


def _show_context() -> None:
    _show_tab_intro(
        "Why CrowdShield",
        "Lessons from real crowd-safety incidents, and where early warning can help.",
        "why",
        "Why early crowd-risk awareness matters",
    )
    st.caption("Figures to be verified against cited sources.")
    left, right = st.columns(2)
    with left.container(key="context-failure-one"):
        st.subheader("Chinnaswamy Stadium — 4 June 2025")
        st.markdown("<span class='eyebrow danger-text'>WHAT FAILED</span>", unsafe_allow_html=True)
        st.write("About 11 people died after a crowd reported at roughly 2.5–3 lakh gathered around a venue with capacity about 35,000. Inquiry reporting cited entry/gate mismanagement and a free-entry announcement.")
    with right.container(key="context-response-one"):
        st.subheader("What CrowdShield would do")
        st.markdown("<span class='eyebrow cyan-text'>SIMULATION RESPONSE</span>", unsafe_allow_html=True)
        st.write("Fixed-scale zone counts, flow conflict, and risk trend would warn before pressure peaks; simulated voice guidance would identify the exact zone for on-site staff.")
    left, right = st.columns(2)
    with left.container(key="context-failure-two"):
        st.subheader("Maha Kumbh 2025")
        st.markdown("<span class='eyebrow danger-text'>WHAT FAILED</span>", unsafe_allow_html=True)
        st.write("AI cameras sent timely alerts, but there were not enough police on the ground to act.")
    with right.container(key="context-response-two"):
        st.subheader("What CrowdShield would do")
        st.markdown("<span class='eyebrow cyan-text'>SIMULATION RESPONSE</span>", unsafe_allow_html=True)
        st.write("Simulation alerts repeat with cooldowns, include zone and estimated people, and provide early-warning lead time. Technology cannot create exits.")
    st.info("**Stampedes happen in seconds and help arrives late: what is innovative?** Predict early + auto on-site guidance + entry throttling.")
    st.warning("**No exit, no space, no staff, police far away?** Prevention first: early alerts and entry caps; reduce pressure from the back with voice guidance; alert responders at prediction time with the exact location. Technology cannot create exits.")


def _show_how_it_works() -> None:
    _show_tab_intro(
        "How It Works",
        "A transparent, sampled pipeline from video frames to a Simulation alert.",
        "how",
        "How the CrowdShield pipeline works",
    )
    steps = [
        ("01", "Sample", "The demo analyzes dense samples from the selected video."),
        ("02", "Measure flow", "Computes Farneback flow between adjacent source frames."),
        ("03", "Calibrate", "Smooths measured people and flow features, calibrates normal flow for each scene."),
        ("04", "Score risk", "Scores a 0–100 risk time series."),
    ]
    columns = st.columns(4)
    for column, (number, title, detail) in zip(columns, steps):
        with column.container(key=f"flow-step-{number}"):
            st.markdown(f"<div class='step-number'>{number}</div>", unsafe_allow_html=True)
            st.subheader(title)
            st.write(detail)
    with st.container(key="how-risk-formula"):
        st.markdown("<span class='eyebrow cyan-text'>RISK MODEL</span>", unsafe_allow_html=True)
        st.write("Risk = configured density, baseline flow deviation, speed-drop, direction-conflict, sudden speed-surge, and TREND terms. All thresholds, weights, paths, smoothing, baseline, scene, and panic settings live in `src/config.py`.")
    st.caption("TODO: crowd-type profiles, staffing scenarios, dispatch logic, venue assessment, LSTM forecasting, edge deployment, and multi-camera zones.")


def _show_roadmap() -> None:
    _show_tab_intro(
        "Roadmap",
        "Remaining 60% · planned capabilities, not active in this Simulation.",
        "roadmap",
        "CrowdShield roadmap",
    )
    roadmap = [
        "Crowd-type profiles", "Staffing scenarios (0 staff / few volunteers / full staff)",
        "Volunteer dispatch", "Police prioritisation", "Venue risk assessment",
        "LSTM risk forecasting", "Edge deployment", "Multi-camera zones",
    ]
    with st.container(key="roadmap-timeline"):
        for index, item in enumerate(roadmap, start=1):
            st.markdown(
                f"<div class='roadmap-item'><span class='roadmap-node'>{index:02d}</span>"
                f"<span class='roadmap-title'>{escape(item)}</span>"
                "<span class='roadmap-status'>PLANNED</span></div>",
                unsafe_allow_html=True,
            )


def _show_limits() -> None:
    _show_tab_intro(
        "Limits",
        "Important constraints for interpreting this Simulation.",
        "limits",
        "CrowdShield limitations",
    )
    columns = st.columns(3)
    limit_cards = [
        ("◌", "Detection conditions", "Detection weakens in very dense crowds and low light."),
        ("⌖", "Count confidence", "Confidence thresholds affect counts."),
        ("✓", "Human confirmation", "When staff is available, a human should confirm Red before operational action."),
    ]
    for column, (icon, title, detail) in zip(columns, limit_cards):
        with column.container(key=f"limit-{title.lower().replace(' ', '-')}"):
            st.markdown(f"<div class='limit-icon'>{icon}</div>", unsafe_allow_html=True)
            st.subheader(title)
            st.write(detail)
    st.caption("This dashboard is a Simulation. It does not dispatch people, control gates, or contact emergency services.")


def _incident_heatmap(
    result: AnalysisResult,
    values: list[list[float]],
    title: str,
    colorbar_title: str,
    colorscale: str,
) -> go.Figure:
    figure = go.Figure(go.Heatmap(
        x=result.timestamps,
        y=[f"Z{index + 1}" for index in range(config.GRID_ROWS * config.GRID_COLS)],
        z=values,
        colorscale=colorscale,
        colorbar={"title": colorbar_title},
        hovertemplate="Time %{x:.2f}s<br>%{y}<br>%{z:.2f}<extra></extra>",
    ))
    figure.update_layout(
        title=title,
        template="plotly_dark",
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": "#C5D0DF", "size": 11},
        margin={"l": 12, "r": 12, "t": 48, "b": 35},
        xaxis_title="Video time (s)",
        yaxis_title="Analysis zone",
    )
    figure.update_xaxes(gridcolor="rgba(155,190,215,.12)")
    figure.update_yaxes(autorange="reversed")
    return figure


def _incident_speed_chart(result: AnalysisResult) -> go.Figure:
    figure = go.Figure()
    for zone_index in range(config.GRID_ROWS * config.GRID_COLS):
        figure.add_trace(go.Scatter(
            x=result.timestamps,
            y=[float(values[zone_index]) for values in result.zone_flow_speed],
            mode="lines",
            name=f"Z{zone_index + 1}",
        ))
    figure.update_layout(
        title="Measured optical-flow speed by zone",
        template="plotly_dark",
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": "#C5D0DF", "size": 11},
        margin={"l": 12, "r": 12, "t": 48, "b": 35},
        xaxis_title="Video time (s)",
        yaxis_title="Flow speed (pixels / second)",
        legend={"orientation": "h", "y": -0.25, "x": 1, "xanchor": "right"},
        hovermode="x unified",
    )
    figure.update_xaxes(gridcolor="rgba(155,190,215,.12)")
    figure.update_yaxes(gridcolor="rgba(155,190,215,.12)")
    return figure


def _incident_flow_frame(frame: np.ndarray, directions: np.ndarray) -> np.ndarray:
    output = frame.copy()
    height, width = output.shape[:2]
    zone_width = width / config.GRID_COLS
    zone_height = height / config.GRID_ROWS
    arrow_length = max(8, int(min(zone_width, zone_height) * 0.24))
    for zone_index, direction in enumerate(directions):
        magnitude = float(np.linalg.norm(direction))
        if magnitude <= 1e-6:
            continue
        row, column = divmod(zone_index, config.GRID_COLS)
        center = (
            int((column + 0.5) * zone_width),
            int((row + 0.5) * zone_height),
        )
        endpoint = (
            int(center[0] + float(direction[0]) * arrow_length),
            int(center[1] + float(direction[1]) * arrow_length),
        )
        cv2.arrowedLine(
            output,
            center,
            endpoint,
            (255, 220, 40),
            max(1, width // 320),
            cv2.LINE_AA,
            tipLength=0.35,
        )
    return output


def _incident_report_json(
    result: AnalysisResult,
    assessment: IncidentAssessment,
    run: dict[str, object],
) -> str:
    payload = {
        "report": "CrowdShield AI Incident Analysis",
        "source_video": run["display_name"],
        "profile": run["profile"],
        "time_range_seconds": {
            "start": run["start_time"],
            "end": run["end_time"],
        },
        "sample_count": len(result.timestamps),
        "base_analysis_cache_hit": run["cache_hit"],
        "incident_elapsed_seconds": round(float(run["elapsed_seconds"]), 3),
        "method": [
            "People are counted in the configured 3 by 3 video grid.",
            "Movement is estimated with Farneback optical flow between adjacent frames.",
            "Thresholded episodes are signal-based candidates, not verified causes.",
            "Direction dispersion may indicate crossing or opposing motion and cannot distinguish them by itself.",
        ],
        "thresholds": {
            "relative_zone_occupancy": config.DENSITY_HIGH_THRESHOLD,
            "slow_flow_pixels_per_second": config.FLOW_SLOW_SPEED_PX_PER_SECOND,
            "speed_drop": config.SPEED_DROP_ALERT_THRESHOLD,
            "direction_dispersion": config.DIRECTION_CONFLICT_THRESHOLD,
        },
        "timeline": [asdict(finding) for finding in assessment.findings],
        "recommendations": assessment.recommendations,
        "limitations": [
            "This analysis cannot establish causation from video alone.",
            "Zone IDs are grid cells; venue geometry and camera calibration are not available.",
            "Optical flow can be affected by camera motion, occlusion, lighting, and detector error.",
            "Detected people counts are not a calibrated physical density measurement.",
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=True)


def _show_incident_report(
    result: AnalysisResult,
    assessment: IncidentAssessment,
    run: dict[str, object],
) -> None:
    findings = assessment.findings
    if findings:
        rows = [{
            "Factor": finding.label,
            "Start (s)": finding.start_seconds,
            "Evidence time (s)": finding.peak_seconds,
            "End (s)": finding.end_seconds,
            "Zone": finding.zone,
            "Peak detected people": round(finding.peak_people, 2),
            "Peak zone risk / 100": round(finding.peak_zone_risk, 2),
            "Min flow speed (px/s)": round(finding.minimum_flow_speed, 2),
            "Max speed drop": round(finding.maximum_speed_drop, 3),
            "Max direction dispersion": round(finding.maximum_direction_dispersion, 3),
            "Samples": finding.sample_count,
        } for finding in findings]
        st.subheader("Chronological incident timeline")
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.info(
            "No sampled zone crossed the configured incident-signal thresholds. "
            "This does not establish that the video contains no risk."
        )

    st.subheader("Evidence-based preventive review")
    if assessment.recommendations:
        for recommendation in assessment.recommendations:
            st.markdown(f"- {recommendation}")
    else:
        st.caption("No event-specific recommendation was generated because no thresholded signal was found.")

    st.download_button(
        "Download incident report (JSON)",
        data=_incident_report_json(result, assessment, run),
        file_name="crowdshield_incident_analysis.json",
        mime="application/json",
        key=f"incident-report-download-{run['source_key'][:12]}",
    )

    if findings:
        default_finding_index = max(
            range(len(findings)),
            key=lambda index: findings[index].peak_zone_risk,
        )
        selected_finding_index = st.selectbox(
            "Inspect timeline evidence",
            options=range(len(findings)),
            index=default_finding_index,
            format_func=lambda index: (
                f"{findings[index].label} · {findings[index].zone} · "
                f"{findings[index].peak_seconds:.2f}s"
            ),
            key=f"incident-evidence-event-{run['source_key'][:12]}",
        )
        evidence_finding = findings[selected_finding_index]
        evidence_index = evidence_finding.evidence_index
        evidence_label = (
            f"{evidence_finding.label} · {evidence_finding.zone} · "
            f"{evidence_finding.peak_seconds:.2f}s"
        )
    else:
        evidence_index = max(
            range(len(result.timestamps)),
            key=lambda index: result.risks[index].overall_risk,
        )
        risk = result.risks[evidence_index]
        evidence_label = (
            f"Highest measured risk sample · {risk.level} · "
            f"{risk.top_zone} · {result.timestamps[evidence_index]:.2f}s"
        )
    st.markdown(f"**Visual evidence:** {escape(evidence_label)}")
    st.caption(
        "Zone arrows show mean measured optical-flow direction. The dispersion "
        "heatmap shows mixed motion; it is not proof of opposing pedestrian streams."
    )
    evidence_columns = st.columns(2)
    with evidence_columns[0]:
        st.image(
            cv2.cvtColor(
                _incident_flow_frame(
                    result.frames[evidence_index],
                    result.zone_flow_direction[evidence_index],
                ),
                cv2.COLOR_BGR2RGB,
            ),
            caption=f"Annotated frame with measured flow direction · {result.timestamps[evidence_index]:.2f}s",
            width="stretch",
        )
    with evidence_columns[1]:
        st.image(
            cv2.cvtColor(result.heatmaps[evidence_index], cv2.COLOR_BGR2RGB),
            caption=f"Detected-person density heatmap · {result.timestamps[evidence_index]:.2f}s",
            width="stretch",
        )

    density_matrix = np.asarray(result.zone_counts, dtype=float).T.tolist()
    dispersion_matrix = np.asarray(result.zone_direction_conflict, dtype=float).T.tolist()
    density_chart, movement_chart = st.columns(2)
    with density_chart:
        st.plotly_chart(
            _incident_heatmap(
                result,
                density_matrix,
                "Detected people by zone over time",
                "People",
                "Viridis",
            ),
            width="stretch",
        )
    with movement_chart:
        st.plotly_chart(
            _incident_heatmap(
                result,
                dispersion_matrix,
                "Measured within-zone direction dispersion",
                "Dispersion",
                "Plasma",
            ),
            width="stretch",
        )
    st.plotly_chart(_incident_speed_chart(result), width="stretch")
    st.caption(
        f"Source: {escape(str(run['display_name']))} · profile {escape(str(run['profile']))} · "
        f"{len(result.timestamps)} sampled frames · "
        f"{'cached base analysis' if run['cache_hit'] else 'base analysis computed'} · "
        f"Incident analysis completed in {float(run['elapsed_seconds']):.1f}s."
    )


def _show_incident_tab(
    selected: Path | None,
    is_uploaded: bool,
    display_name: str,
    profile: str,
    selected_start: float,
    selected_end: float | None,
    range_valid: bool,
) -> None:
    st.subheader("Incident Analysis")
    st.caption(
        "Historical signal review using the current sidebar video and analysis settings. "
        "This mode keeps its own progress and results separate from Live Monitor."
    )
    if selected is None:
        st.info("Upload or select a video using the existing sidebar to start Incident Analysis.")
        return

    source_key = _incident_source_key(
        selected,
        is_uploaded,
        display_name,
        profile,
        selected_start,
        selected_end,
    )
    st.caption(f"Selected video: {display_name}")
    job = st.session_state.get("incident_job")
    if job is not None and job["source_key"] != source_key:
        st.info(
            f"Incident analysis is still processing {job['display_name']}. "
            "Wait for it to finish before starting another incident run."
        )
    button_disabled = not range_valid or job is not None
    if st.button(
        "Analyze selected video",
        type="primary",
        disabled=button_disabled,
        key="incident-analysis-start",
    ):
        events = Queue()
        events.put({
            "stage": "Checking saved analysis",
            "fraction": 0.0,
            "determinate": False,
            "seconds_remaining": None,
            "message": "Checking outputs/ for analysis of this video and these settings.",
        })
        future = _analysis_executor().submit(
            _execute_incident_job,
            selected,
            profile,
            selected_start,
            selected_end,
            display_name,
            source_key,
            events,
        )
        st.session_state["incident_job"] = {
            "future": future,
            "events": events,
            "latest": {
                "stage": "Checking saved analysis",
                "fraction": 0.0,
                "determinate": False,
                "seconds_remaining": None,
            },
            "source_key": source_key,
            "display_name": display_name,
            "profile": profile,
            "start_time": selected_start,
            "end_time": selected_end,
        }
        st.rerun()
    if not range_valid:
        st.warning("The selected video time range is invalid. Adjust it in the existing sidebar.")

    run = st.session_state.get("incident_run")
    if run is not None and run["source_key"] == source_key:
        result = st.session_state["incident_result"]
        assessment = st.session_state["incident_assessment"]
        st.warning(
            "Findings are measured signal candidates, not confirmed causes. "
            "Zone counts are not calibrated people-per-square-metre density, and "
            "camera motion or occlusion can affect optical flow."
        )
        _show_incident_report(result, assessment, run)
    elif run is not None:
        st.info(
            f"The saved incident report is for {run['display_name']}. "
            "Analyze the currently selected video to generate a matching report."
        )


hero_image = _asset_data_uri("banner.png")
logo_image = _asset_data_uri("crowdshield_assets/logo-icon.svg") or _asset_data_uri("logo-new.png")
grid_image = _asset_data_uri("crowdshield_assets/bg-grid.svg")
if grid_image:
    st.markdown(
        f"<style>:root{{--grid-image:url('{grid_image}');}}</style>",
        unsafe_allow_html=True,
    )
hero_style = f" style='--hero-image:url(\"{hero_image}\")'" if hero_image else ""
logo_markup = f"<img class='hero-logo' src='{logo_image}' alt='CrowdShield AI'>" if logo_image else ""
st.markdown(
    f"<header class='hero-header'{hero_style}><div class='hero-brand'>{logo_markup}"
    "<div><div class='hero-title'>CrowdShield AI</div><div class='hero-tagline'>Predict. Prevent. Protect.</div>"
    "</div></div>"
    "<div class='simulation-badge'><span></span> SIMULATION MODE</div></header>",
    unsafe_allow_html=True,
)
if (
    st.session_state.get("analysis_job") is not None
    or st.session_state.get("analysis_ready_until") is not None
):
    _render_analysis_job()

video_options = []
if config.UMN_VIDEO_PATH.exists():
    video_options.append(config.UMN_VIDEO_PATH)
if config.VIDEOS_DIR.exists():
    video_options.extend(sorted(config.VIDEOS_DIR.glob("*.mp4")))
    video_options.extend(sorted(config.VIDEOS_DIR.glob("*.avi")))
sidebar_logo = _asset_data_uri("logo-new.png")
if sidebar_logo:
    st.sidebar.markdown(
        f"<div class='sidebar-logo'><img src='{sidebar_logo}' alt='CrowdShield AI'>"
        "<span>CrowdShield AI<br><small>SIMULATION</small></span></div>",
        unsafe_allow_html=True,
    )
st.sidebar.markdown("<div class='sidebar-heading'>◈ &nbsp; SIMULATION INPUT</div>", unsafe_allow_html=True)
uploaded_video = st.sidebar.file_uploader("Upload video for Simulation", type=["avi", "mp4"], help="The deployed app cannot access the repository's excluded data/ folder.")
selected = None
display_name = ""
is_uploaded = uploaded_video is not None
if uploaded_video is not None:
    upload_bytes = uploaded_video.getvalue()
    upload_key = hashlib.sha256(upload_bytes).hexdigest()
    if st.session_state.get("upload_key") != upload_key:
        suffix = Path(uploaded_video.name).suffix.lower()
        temporary_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temporary_file.write(upload_bytes)
        temporary_file.close()
        st.session_state.upload_key = upload_key
        st.session_state.upload_path = temporary_file.name
    selected = Path(st.session_state.upload_path)
    display_name = uploaded_video.name
elif video_options:
    st.sidebar.markdown("<div class='sidebar-heading'>▤ &nbsp; VIDEO SOURCE</div>", unsafe_allow_html=True)
    selected = st.sidebar.selectbox("Video", video_options, format_func=lambda path: path.name)
    display_name = selected.name
else:
    st.sidebar.info("Simulation: upload an AVI or MP4 video to run the deployed demo.")

st.sidebar.markdown("<div class='sidebar-heading'>⚙ &nbsp; ANALYSIS</div>", unsafe_allow_html=True)
st.sidebar.caption(f"Simulation: {config.ANALYSIS_SAMPLES_PER_SECOND:g} analysis samples/sec; flow uses adjacent source frames.")
high_quality = st.sidebar.checkbox("High quality (slow)", value=False)
profile = "accurate" if high_quality else config.DEFAULT_ANALYSIS_PROFILE
if high_quality:
    st.sidebar.warning("High quality uses the accurate profile and can take several minutes for long videos. Matching analyses are cached.")

selected_start = 0.0
selected_end = None
range_valid = True
if is_uploaded and selected is not None:
    stat = selected.stat()
    video_duration = _video_duration(str(selected), stat.st_size, stat.st_mtime_ns)
    if video_duration > config.MAX_UPLOAD_ANALYSIS_SECONDS:
        selected_start, selected_end = st.sidebar.slider(
            "Simulation time range (seconds)",
            min_value=0.0,
            max_value=float(video_duration),
            value=(0.0, float(config.MAX_UPLOAD_ANALYSIS_SECONDS)),
            step=1.0,
            key=f"upload-range-{st.session_state.upload_key}",
        )
        range_valid = selected_end - selected_start <= config.MAX_UPLOAD_ANALYSIS_SECONDS
        if not range_valid:
            st.sidebar.error("Uploaded video analysis is limited to 120 seconds per run.")

job_active = st.session_state.get("analysis_job") is not None
run = st.sidebar.button(
    "Run demo",
    type="primary",
    disabled=selected is None or not range_valid or job_active,
)
st.sidebar.markdown("<div class='sidebar-footer'>CrowdShield AI <span>·</span> Simulation</div>", unsafe_allow_html=True)

if run:
    st.session_state["dashboard_tabs"] = "Live Monitor"
    events = Queue()
    events.put({
        "stage": "Checking content-addressed cache",
        "fraction": 0.0,
        "determinate": False,
        "seconds_remaining": None,
        "message": "Checking outputs/ for a matching saved analysis.",
    })
    future = _analysis_executor().submit(
        _execute_analysis_job,
        selected,
        profile,
        selected_start,
        selected_end,
        display_name,
        events,
    )
    st.session_state.analysis_job = {
        "future": future,
        "events": events,
        "latest": {
            "stage": "Checking content-addressed cache",
            "fraction": 0.0,
            "determinate": False,
            "seconds_remaining": None,
        },
        "display_name": display_name,
    }
    st.rerun()

result = st.session_state.get("analysis")
if result is not None:
    stage_timings = result.stage_timings
    stage_summary = " · ".join(
        f"{stage.title()} {stage_timings.get(stage, 0.0):.3f}s"
        if stage == "risk"
        else f"{stage.title()} {stage_timings.get(stage, 0.0):.1f}s"
        for stage in ("detection", "density", "flow", "risk")
    )
    cache_note = (
        f"cache hit in {st.session_state.get('analysis_load_seconds', 0.0):.1f}s"
        if st.session_state.get("analysis_cache_hit")
        else "new analysis cached"
    )
    st.caption(
        f"Simulation · {result.profile} profile · {cache_note} · "
        f"Total analysis {result.total_analysis_seconds:.1f}s · {stage_summary}"
    )
tabs = st.tabs([
    "Live Monitor",
    "Incident Analysis",
    "Why CrowdShield",
    "How It Works",
    "Roadmap",
    "Limits",
], key="dashboard_tabs", on_change="rerun")
if tabs[0].open:
    with tabs[0]:
        if result is None:
            with st.container(key="empty-monitor"):
                st.markdown("<div class='empty-state-icon'>◈</div>", unsafe_allow_html=True)
                st.subheader("Simulation standing by")
                st.info("Select the video and click Run demo. The dashboard will precompute a smooth sampled simulation.")
        else:
            action_router = ActionRouter()
            events = []
            for action_input in result.action_inputs:
                event = action_router.route(*action_input)
                if event:
                    events.append((action_input[-1], event))
            st.session_state.actions = events
            default_index = int(max(range(len(result.risks)), key=lambda index: result.risks[index].overall_risk))
            sample_step = result.timestamps[1] - result.timestamps[0] if len(result.timestamps) > 1 else 1.0
            if (
                "simulation_sample_seconds" not in st.session_state
                or st.session_state.simulation_sample_seconds < result.timestamps[0]
                or st.session_state.simulation_sample_seconds > result.timestamps[-1]
            ):
                st.session_state.simulation_sample_seconds = result.timestamps[default_index]
            selected_time = float(st.session_state.simulation_sample_seconds)
            selected_index = min(
                range(len(result.timestamps)),
                key=lambda index: abs(result.timestamps[index] - selected_time),
            )
            current = result.risks[selected_index]
            top_zone_people = max(result.zone_counts[selected_index]) if len(result.zone_counts[selected_index]) else 0
            active_alerts = sum(timestamp <= selected_time for timestamp, _ in events)
            early_warning = f"{result.early_warning:.1f} s" if result.early_warning is not None else "n/a"
            selected_event = next((event for timestamp, event in reversed(events) if timestamp <= selected_time), None)
            simulated_action = selected_event.message if selected_event else "No simulated action triggered."
            banner_class = current.level.lower() if current.level in {"Green", "Yellow", "Orange", "Red"} else "green"
            banner_title = "All clear" if current.level == "Green" else f"{current.level} risk detected"
            st.markdown(
                f"<div class='status-banner status-{banner_class}'><div class='status-level'>{escape(current.level)}</div>"
                f"<div class='status-copy'><strong>{escape(banner_title)} · {escape(current.top_zone)}</strong>"
                f"<span>{escape(current.why)}.</span></div><div class='status-action'><small>SIMULATED ACTION</small>"
                f"<span>{escape(simulated_action)}</span></div></div>",
                unsafe_allow_html=True,
            )
            st.caption(f"Simulation sample at {selected_time:.2f} seconds · slow zones: {', '.join(result.slow_zones[selected_index]) if result.slow_zones[selected_index] else 'none detected'}")
            with st.container(key="metrics-row"):
                metrics = st.columns(6)
                metric_values = [
                    ("♙", "People count", int(round(result.counts[selected_index]))),
                    ("▦", "Max in zone", int(top_zone_people)),
                    ("◉", "Risk / 100", f"{current.overall_risk:.1f}"),
                    ("⚑", "Active alerts", active_alerts),
                    ("◷", "Lead time", early_warning),
                    ("⌁", "Analysis fps", f"{result.processing_fps:.1f}"),
                ]
                icon_files = {
                    "People count": "people.svg",
                    "Max in zone": "zone.svg",
                    "Risk / 100": "risk.svg",
                    "Active alerts": "alert.svg",
                    "Lead time": "clock.svg",
                    "Analysis fps": "speed.svg",
                }
                for column, (icon, label, value) in zip(metrics, metric_values):
                    with column:
                        icon_class = f"metric-icon risk-gauge risk-{banner_class}" if label == "Risk / 100" else "metric-icon"
                        icon_uri = _asset_data_uri(f"crowdshield_assets/icons/{icon_files[label]}")
                        icon_markup = f"<img src='{icon_uri}' alt=''>" if icon_uri else icon
                        st.markdown(f"<div class='{icon_class}'>{icon_markup}</div>", unsafe_allow_html=True)
                        st.metric(label, value)
            st.markdown("<div class='monitor-spacer'></div>", unsafe_allow_html=True)
            sample_slider, sample_badge = st.columns([8, 1])
            with sample_slider:
                selected_time = st.slider(
                    "Simulation sample time (seconds)",
                    min_value=float(result.timestamps[0]),
                    max_value=float(result.timestamps[-1]),
                    step=float(sample_step),
                    format="%.2f",
                    key="simulation_sample_seconds",
                )
            selected_index = min(
                range(len(result.timestamps)),
                key=lambda index: abs(result.timestamps[index] - selected_time),
            )
            with sample_badge:
                st.markdown(f"<div class='time-badge'><small>SIM TIME</small><strong>{selected_time:.2f}s</strong></div>", unsafe_allow_html=True)

            frame_slot, heatmap_slot = st.columns(2)
            camera_icon = _asset_data_uri("crowdshield_assets/icons/camera.svg")
            with frame_slot.container(key="video-panel"):
                camera_markup = f"<img src='{camera_icon}' alt=''>" if camera_icon else "◉"
                st.markdown(f"<div class='media-title'>{camera_markup}<span>Annotated video frame</span></div>", unsafe_allow_html=True)
                st.caption("Simulation · detections, zone boundaries and sample context")
                st.image(cv2.cvtColor(result.frames[selected_index], cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
            with heatmap_slot.container(key="heatmap-panel"):
                st.markdown("<div class='media-title'><span class='heatmap-icon'>▦</span><span>Fixed-scale density heatmap</span></div>", unsafe_allow_html=True)
                st.caption("Simulation · density projection using the configured fixed scale")
                st.image(cv2.cvtColor(result.heatmaps[selected_index], cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
                st.caption("Heatmap scale is fixed from config, not normalised per frame.")

            _section_label("▦", "Zone risk map", "A spatial view of the current sampled risk by zone.")
            threshold = config.RISK_LEVEL_THRESHOLDS
            st.markdown(
                f"<div class='risk-legend'><span><i class='legend-dot level-green'></i>Green &lt; {threshold['green']:g}</span>"
                f"<span><i class='legend-dot level-yellow'></i>Yellow ≥ {threshold['green']:g}</span>"
                f"<span><i class='legend-dot level-orange'></i>Orange ≥ {threshold['yellow']:g}</span>"
                f"<span><i class='legend-dot level-red'></i>Red ≥ {threshold['orange']:g}</span></div>",
                unsafe_allow_html=True,
            )
            for row_start in range(0, len(current.zone_risk), 3):
                grid = st.columns(3)
                for column, index in zip(grid, range(row_start, min(row_start + 3, len(current.zone_risk)))):
                    value = current.zone_risk[index]
                    level = "Red" if value >= threshold["orange"] else "Orange" if value >= threshold["yellow"] else "Yellow" if value >= threshold["green"] else "Green"
                    with column.container(key=f"zone-card-{index + 1}"):
                        st.markdown(
                            f"<div class='zone-risk-card level-{level.lower()}'><span>Z{index + 1}</span>"
                            f"<strong>{value:.1f}</strong><small>{level}</small></div>",
                            unsafe_allow_html=True,
                        )
            _section_label("⌁", "Trend analysis", "Risk and density trends with scene boundaries and panic markers.")
            chart_left, chart_right = st.columns(2)
            chart_left.plotly_chart(_chart("Risk over time", result, "risk"), width="stretch")
            chart_right.plotly_chart(_chart("Max zone density over time", result, "density"), width="stretch")
            raw_left, raw_right = st.columns(2)
            raw_left.plotly_chart(_chart("Raw signals", result, "raw"), width="stretch")
            raw_right.plotly_chart(_panic_chart(result), width="stretch")
            _section_label("✓", "Simulation validation", "Validation signals associated with configured panic periods.")
            with st.container(key="validation-panel"):
                if result.panic_validation:
                    st.dataframe(result.panic_validation, width="stretch", hide_index=True)
                else:
                    st.caption("n/a · Simulation validation unavailable: no panic markers are configured in src/config.py.")
            _section_label("◷", "Action feed", "Simulation events in reverse chronological order.")
            if events:
                with st.container(key="action-feed"):
                    for timestamp, event in reversed(events):
                        st.markdown(
                            f"<div class='feed-event'><div class='feed-marker level-{escape(event.level.lower())}'></div>"
                            f"<div class='feed-content'><div class='feed-meta'><span class='feed-time'>Simulation · {timestamp:.2f}s</span>"
                            f"<span class='feed-level level-{escape(event.level.lower())}'>{escape(event.level)}</span></div>"
                            f"<div class='feed-message'>{escape(event.message)}</div></div></div>",
                            unsafe_allow_html=True,
                        )
                        if event.payload:
                            st.json(event.payload)
                        if event.audio_paths:
                            voice_icon = _asset_data_uri("crowdshield_assets/icons/voice.svg")
                            voice_markup = f"<img class='voice-icon' src='{voice_icon}' alt=''>" if voice_icon else ""
                            st.markdown(
                                f"<div class='voice-caption'>{voice_markup}Cached voice: {len(event.audio_paths)} language tracks</div>",
                                unsafe_allow_html=True,
                            )
            else:
                with st.container(key="action-feed-empty"):
                    st.write("Simulation: no threshold alerts in the sampled run.")
elif tabs[1].open:
    with tabs[1]:
        _render_incident_job()
        _show_incident_tab(
            selected,
            is_uploaded,
            display_name,
            profile,
            selected_start,
            selected_end,
            range_valid,
        )
elif tabs[2].open:
    with tabs[2]:
        _show_context()
elif tabs[3].open:
    with tabs[3]:
        _show_how_it_works()
elif tabs[4].open:
    with tabs[4]:
        _show_roadmap()
elif tabs[5].open:
    with tabs[5]:
        _show_limits()
