"""Main Streamlit entry point for the AI-Based Underground Utility Detection, Mapping, and Excavation Safety application."""

from __future__ import annotations

import html
import re
from typing import Any

import pandas as pd
import streamlit as st

import database
import depth_estimation
import detection
import mapping
import preprocessing
import report
import safety

st.set_page_config(
    page_title="SubSurface AI | GPR Utility Detection & Excavation Safety",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    ("Home", "🏠"),
    ("GPR Upload", "📤"),
    ("Image Processing", "🎛️"),
    ("AI Detection", "🤖"),
    ("Depth Estimation", "📏"),
    ("Underground Mapping", "🗺️"),
    ("Excavation Safety", "🦺"),
    ("History", "🗂️"),
    ("Reports", "📄"),
]

RISK_BADGE_COLORS = {
    "NO DETECTED CONFLICT": ("#064E3B", "#34D399", "rgba(16, 185, 129, 0.35)"),
    "SAFE": ("#064E3B", "#34D399", "rgba(16, 185, 129, 0.35)"),
    "CAUTION": ("#451A03", "#FBBF24", "rgba(245, 158, 11, 0.40)"),
    "HIGH RISK": ("#450A0A", "#F87171", "rgba(239, 68, 68, 0.45)"),
    "CRITICAL": ("#450A0A", "#F87171", "rgba(239, 68, 68, 0.45)"),
}


def inject_custom_css() -> None:
    """Apply dark navy-blue engineering dashboard styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #0D213F 0%, #06101E 48%, #040B15 100%);
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #081529 0%, #050E1C 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.18);
        }
        .brand-panel {
            background: linear-gradient(135deg, rgba(14, 165, 233, 0.18), rgba(15, 36, 68, 0.85));
            border: 1px solid rgba(56, 189, 248, 0.32);
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 14px;
        }
        .brand-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: 0.02em;
            margin: 0;
        }
        .brand-sub {
            font-size: 0.78rem;
            color: #93C5FD;
            margin: 4px 0 0 0;
        }
        .hero-banner {
            background: linear-gradient(125deg, #0C2342 0%, #0A182E 60%, #0D2847 100%);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-left: 4px solid #38BDF8;
            border-radius: 14px;
            padding: 20px 24px;
            margin-bottom: 18px;
            box-shadow: 0 10px 28px rgba(2, 6, 23, 0.45);
        }
        .hero-kicker {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #38BDF8;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0 0 6px 0;
        }
        .hero-desc {
            font-size: 0.94rem;
            color: #CBD5E1;
            margin: 0;
        }
        .stat-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 14px;
            margin: 8px 0 22px 0;
        }
        .stat-card {
            background: linear-gradient(145deg, #0D1E38 0%, #091529 100%);
            border: 1px solid rgba(56, 189, 248, 0.20);
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 6px 18px rgba(2, 6, 23, 0.35);
        }
        .stat-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            margin-bottom: 8px;
        }
        .stat-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.1;
            margin-bottom: 6px;
        }
        .stat-delta {
            font-size: 0.80rem;
            color: #38BDF8;
        }
        .section-card {
            background: rgba(12, 27, 51, 0.75);
            border: 1px solid rgba(56, 189, 248, 0.16);
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 16px;
        }
        .status-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 5px 0;
            font-size: 0.82rem;
            border-bottom: 1px dashed rgba(148, 163, 184, 0.14);
        }
        .status-row:last-child {
            border-bottom: none;
        }
        .badge-ok {
            color: #34D399;
            font-weight: 600;
        }
        .badge-wait {
            color: #94A3B8;
        }
        .risk-pill {
            display: inline-block;
            padding: 6px 14px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.84rem;
            letter-spacing: 0.06em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize default session keys for cross-page GPR pipeline data."""
    defaults: dict[str, Any] = {
        "active_page": "Home",
        "site_name": "Corridor Sector A-12",
        "scan_name": "No scan loaded",
        "scan_details": None,
        "saved_scan_path": None,
        "last_upload_sig": None,
        "raw_image": None,
        "processed_image": None,
        "processing_metrics": None,
        "annotated_image": None,
        "detection_image_shape": None,
        "detections": [],
        "detection_summary": None,
        "detector_backend": "Not run",
        "utilities_with_depth": [],
        "depth_summary": None,
        "depth_calibrated": False,
        "soil_type": "Moist Soil (Typical)",
        "dielectric_constant": depth_estimation.SOIL_DIELECTRIC_PRESETS["Moist Soil (Typical)"],
        "velocity_override_m_ns": 0.0,
        "surface_offset_px": 24,
        "horizontal_start_m": 0.0,
        "scan_length_m": 10.0,
        "time_window_ns": 30.0,
        "planned_excavation_m": 1.5,
        "safety_buffer_m": 0.5,
        "horizontal_buffer_m": 0.5,
        "safety_assessment": None,
        "project_title": report.DEFAULT_PROJECT_TITLE,
        "latest_pdf_bytes": None,
        "latest_pdf_path": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_page_header(kicker: str, title: str, description: str) -> None:
    """Render a consistent engineering section banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-kicker">{html.escape(kicker)}</div>
            <div class="hero-title">{html.escape(title)}</div>
            <p class="hero-desc">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_cards(cards: list[tuple[str, str, str]]) -> None:
    """Render a responsive row of dark navy statistics cards."""
    card_html = []
    for label, value, subtitle in cards:
        card_html.append(
            f'<div class="stat-card">'
            f'<div class="stat-label">{html.escape(label)}</div>'
            f'<div class="stat-value">{html.escape(value)}</div>'
            f'<div class="stat-delta">{html.escape(subtitle)}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="stat-grid">{"".join(card_html)}</div>', unsafe_allow_html=True)


def render_risk_badge(risk_level: str) -> str:
    """Build an HTML badge string for SAFE, CAUTION, or CRITICAL status."""
    bg, fg, border = RISK_BADGE_COLORS.get(
        risk_level, ("#0F2744", "#38BDF8", "rgba(56, 189, 248, 0.35)")
    )
    return (
        f'<span class="risk-pill" style="background:{bg};color:{fg};'
        f'border:1px solid {border};">{html.escape(risk_level)}</span>'
    )


def _set_active_scan(
    image_rgb: Any,
    scan_name: str,
    details: dict[str, Any] | None = None,
    saved_path: str | None = None,
) -> None:
    """Store an active GPR B-scan in session state and reset downstream pipeline outputs."""
    st.session_state["raw_image"] = image_rgb
    st.session_state["scan_name"] = scan_name
    st.session_state["scan_details"] = details
    st.session_state["saved_scan_path"] = saved_path
    st.session_state["processed_image"] = None
    st.session_state["processing_metrics"] = None
    st.session_state["annotated_image"] = None
    st.session_state["detection_image_shape"] = None
    st.session_state["detections"] = []
    st.session_state["detection_summary"] = None
    st.session_state["utilities_with_depth"] = []
    st.session_state["depth_summary"] = None
    st.session_state["safety_assessment"] = None
    st.session_state["latest_pdf_bytes"] = None
    st.session_state["latest_pdf_path"] = None


def load_demo_scan_into_state(num_utilities: int = 3, seed: int = 42) -> None:
    """Generate a synthetic GPR B-scan, save it to outputs/, and reset downstream state."""
    synthetic = preprocessing.generate_synthetic_gpr_bscan(
        num_utilities=num_utilities, seed=seed
    )
    prefix = f"simulated_bscan_{num_utilities}targets"
    saved_path, size_bytes = preprocessing.save_array_as_png(
        synthetic, filename_prefix=prefix, output_dir="outputs"
    )
    details = preprocessing.build_image_details(
        image_rgb=synthetic,
        filename=f"{prefix}.png",
        image_format="PNG",
        color_mode="RGB",
        size_bytes=size_bytes,
        source_type="Synthetic Simulator",
        saved_path=saved_path,
    )
    _set_active_scan(synthetic, f"{prefix}.png", details=details, saved_path=saved_path)


def render_sidebar() -> str:
    """Render sidebar branding, page selector, and live pipeline readiness tracker."""
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-panel">
                <p class="brand-title">📡 SubSurface AI</p>
                <p class="brand-sub">GPR Utility Mapping & Excavation Safety</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        labels = [f"{icon}  {name}" for name, icon in NAV_PAGES]
        name_by_label = {f"{icon}  {name}": name for name, icon in NAV_PAGES}
        current_name = st.session_state.get("active_page", "Home")
        current_idx = next(
            (i for i, (name, _) in enumerate(NAV_PAGES) if name == current_name), 0
        )

        selected_label = st.radio(
            "Navigation",
            options=labels,
            index=current_idx,
            label_visibility="collapsed",
        )
        selected_page = name_by_label[selected_label]
        st.session_state["active_page"] = selected_page

        st.markdown("---")
        st.caption("PIPELINE STATUS")

        raw_ok = st.session_state["raw_image"] is not None
        proc_ok = st.session_state["processed_image"] is not None
        det_count = len(st.session_state["detections"])
        depth_count = len(st.session_state["utilities_with_depth"])
        safety_obj = st.session_state["safety_assessment"]
        safety_txt = safety_obj["overall_risk"] if safety_obj else "Pending"

        rows = [
            ("Raw B-Scan", "Loaded" if raw_ok else "Empty", raw_ok),
            ("Preprocessed", "Ready" if proc_ok else "Pending", proc_ok),
            ("AI Detections", f"{det_count} found" if det_count else "Pending", det_count > 0),
            ("Depth Model", f"{depth_count} mapped" if depth_count else "Pending", depth_count > 0),
            ("Safety Check", safety_txt, safety_obj is not None),
        ]
        status_html = ['<div class="section-card" style="padding:12px 14px;">']
        for label, val, ready in rows:
            cls = "badge-ok" if ready else "badge-wait"
            status_html.append(
                f'<div class="status-row"><span>{html.escape(label)}</span>'
                f'<span class="{cls}">{html.escape(val)}</span></div>'
            )
        status_html.append("</div>")
        st.markdown("".join(status_html), unsafe_allow_html=True)

        st.caption(f"Active Scan: `{st.session_state['scan_name']}`")

    return selected_page


def require_raw_scan() -> bool:
    """Check whether a raw GPR B-scan is loaded; offer a quick demo loader if not."""
    if st.session_state["raw_image"] is not None:
        return True
    st.warning("No GPR B-scan is currently loaded. Upload a radargram or load a simulated sample.")
    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("Load Simulated Demo Scan", type="primary", width="stretch"):
            load_demo_scan_into_state()
            st.rerun()
    return False


def render_home_page() -> None:
    """Display executive engineering overview, KPI statistics cards, and recent logs."""
    render_page_header(
        "Subsurface Engineering Command Center",
        "AI-Based Underground Utility Detection, Mapping & Excavation Safety",
        "Analyze simulated Ground Penetrating Radar (GPR) B-scans from raw signal conditioning "
        "through YOLO hyperbola detection, depth estimation, 2D/3D mapping, and dig clearance verification.",
    )

    stats = database.get_dashboard_stats()
    active_det = len(st.session_state["detections"])
    shallowest = (
        f"{stats['shallowest_utility_m']:.2f} m"
        if stats["shallowest_utility_m"] is not None
        else "N/A"
    )
    mean_conf_pct = f"{stats['mean_confidence'] * 100:.1f}%" if stats["mean_confidence"] else "—"

    render_stat_cards(
        [
            (
                "Total Logged Scans",
                str(stats["total_scans"]),
                f"Active session targets: {active_det}",
            ),
            (
                "Utilities Mapped",
                str(stats["total_utilities"]),
                f"Shallowest recorded: {shallowest}",
            ),
            (
                "High Risk Dig Alerts",
                str(stats["critical_alerts"]),
                f"Caution zones logged: {stats['caution_alerts']}",
            ),
            (
                "Mean AI Confidence",
                mean_conf_pct,
                f"Soil εr: {st.session_state['dielectric_constant']:.1f}",
            ),
        ]
    )

    left, right = st.columns([1.2, 1.0], gap="large")
    with left:
        st.subheader("Engineering Pipeline Overview")
        st.markdown(
            """
            1. **GPR Upload** — Upload radargram images (`.jpg`, `.jpeg`, `.png`), choose a sample scan, or generate synthetic B-scans.
            2. **Image Processing** — Apply grayscale conversion, Gaussian blur, noise reduction, contrast enhancement, and resizing.
            3. **AI Detection** — Run Ultralytics YOLO weights (`models/*.pt`) or clearly labelled simulated demonstration mode.
            4. **Depth Estimation** — Convert two-way travel time and soil permittivity into metric depths and horizontal positions.
            5. **Underground Mapping** — Inspect color-coded 2D cross-sections, continuous route links, and 3D corridor models.
            6. **Excavation Safety & Reports** — Check proposed dig areas, log runs to SQLite, and export ReportLab PDF/CSV reports.
            """
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Load Simulated Demo Scan", type="primary", width="stretch"):
                load_demo_scan_into_state(num_utilities=3, seed=42)
                st.success("Simulated GPR B-scan loaded into active workspace.")
        with c2:
            if st.button("Go to GPR Upload", width="stretch"):
                st.session_state["active_page"] = "GPR Upload"
                st.rerun()

    with right:
        st.subheader("Recent Inspection History")
        scans = database.get_all_scans()
        if scans:
            preview_df = pd.DataFrame(
                [
                    {
                        "ID": s["id"],
                        "Site": s["site_name"],
                        "Utilities": s["utilities_count"],
                        "Min Depth (m)": s["min_depth_m"],
                        "Risk": s["risk_level"],
                    }
                    for s in scans[:6]
                ]
            )
            st.dataframe(preview_df, width="stretch", hide_index=True)
        else:
            st.info(
                "No saved inspection runs in the database yet. Complete an Excavation Safety "
                "check and save the run to populate dashboard metrics."
            )


def render_upload_page() -> None:
    """Ingest, validate, preview, and archive GPR radargram images (JPG, JPEG, PNG)."""
    render_page_header(
        "Stage 1 · Data Acquisition",
        "GPR Image Upload & Sample Selection",
        "Upload JPG, JPEG, or PNG GPR B-scans, select curated sample radargrams, validate file integrity, and archive scans to outputs/.",
    )

    sample_paths = preprocessing.ensure_sample_images("sample_data")

    col_left, col_right = st.columns([1.05, 1.25], gap="large")
    with col_left:
        st.subheader("Site & Acquisition Metadata")
        st.session_state["site_name"] = st.text_input(
            "Project / Site Name", value=st.session_state["site_name"]
        )
        meta_c1, meta_c2 = st.columns(2)
        with meta_c1:
            st.session_state["scan_length_m"] = st.number_input(
                "Horizontal Scan Length (m)",
                min_value=1.0,
                max_value=100.0,
                value=float(st.session_state["scan_length_m"]),
                step=0.5,
            )
        with meta_c2:
            st.session_state["time_window_ns"] = st.number_input(
                "GPR Time Window (ns)",
                min_value=5.0,
                max_value=200.0,
                value=float(st.session_state["time_window_ns"]),
                step=5.0,
            )

        tab_upload, tab_sample, tab_sim = st.tabs(
            ["Upload Image", "Sample Library", "Synthetic Generator"]
        )

        with tab_upload:
            uploaded = st.file_uploader(
                "Upload GPR Radargram (JPG, JPEG, PNG · Max 25 MB)",
                type=["jpg", "jpeg", "png"],
            )
            if uploaded is None:
                st.session_state["last_upload_sig"] = None
            else:
                upload_sig = (uploaded.name, int(uploaded.size))
                if st.session_state.get("last_upload_sig") != upload_sig:
                    try:
                        rgb_img, details, raw_bytes = preprocessing.validate_and_load_gpr_image(
                            uploaded, source_type="Uploaded File"
                        )
                        saved_path = preprocessing.save_uploaded_scan(
                            raw_bytes, filename=uploaded.name, output_dir="outputs"
                        )
                        details["saved_path"] = saved_path
                        st.session_state["last_upload_sig"] = upload_sig
                        _set_active_scan(
                            rgb_img,
                            uploaded.name,
                            details=details,
                            saved_path=saved_path,
                        )
                        st.success(
                            f"Validated `{uploaded.name}` ({details['resolution']}) "
                            f"and saved to `{saved_path}`."
                        )
                    except ValueError as exc:
                        st.error(f"Upload validation failed: {exc}")
                    except Exception as exc:
                        st.error(f"Unexpected error while processing uploaded file: {exc}")
                else:
                    st.info(
                        f"Active upload `{uploaded.name}` saved at "
                        f"`{st.session_state.get('saved_scan_path')}`."
                    )

        with tab_sample:
            if sample_paths:
                sample_map = {p.name: p for p in sample_paths}
                selected_sample = st.selectbox(
                    "Choose a Sample GPR Scan from `sample_data/`",
                    options=list(sample_map.keys()),
                )
                if st.button("Load Selected Sample", type="primary", width="stretch"):
                    try:
                        sample_file = sample_map[selected_sample]
                        rgb_img, details, raw_bytes = preprocessing.validate_and_load_gpr_image(
                            sample_file, source_type="Sample Library"
                        )
                        saved_path = preprocessing.save_uploaded_scan(
                            raw_bytes, filename=sample_file.name, output_dir="outputs"
                        )
                        details["saved_path"] = saved_path
                        st.session_state["last_upload_sig"] = None
                        _set_active_scan(
                            rgb_img,
                            sample_file.name,
                            details=details,
                            saved_path=saved_path,
                        )
                        st.success(
                            f"Loaded sample `{sample_file.name}` and archived copy to `{saved_path}`."
                        )
                    except ValueError as exc:
                        st.error(f"Sample image validation failed: {exc}")
                    except Exception as exc:
                        st.error(f"Could not load sample image: {exc}")
            else:
                st.warning("No JPG, JPEG, or PNG files found in `sample_data/`.")

        with tab_sim:
            sim_col1, sim_col2 = st.columns(2)
            with sim_col1:
                num_targets = st.slider("Embedded Utilities", 1, 4, 3)
            with sim_col2:
                seed = st.number_input("Simulation Seed", min_value=1, max_value=999, value=42)
            if st.button("Generate & Save Synthetic Scan", type="primary", width="stretch"):
                st.session_state["last_upload_sig"] = None
                load_demo_scan_into_state(num_utilities=num_targets, seed=int(seed))
                st.success(
                    f"Generated simulated GPR B-scan and saved to `{st.session_state['saved_scan_path']}`."
                )

    with col_right:
        st.subheader("Radargram Preview & Image Details")
        if st.session_state["raw_image"] is not None:
            st.image(
                st.session_state["raw_image"],
                caption=f"Active GPR Scan: {st.session_state['scan_name']}",
                width="stretch",
            )
            details = st.session_state.get("scan_details")
            if details:
                detail_rows = [
                    {"Property": "File Name", "Value": details["filename"]},
                    {"Property": "Source", "Value": details["source_type"]},
                    {"Property": "Format", "Value": details["format"]},
                    {"Property": "Dimensions", "Value": details["resolution"]},
                    {
                        "Property": "Color Mode / Channels",
                        "Value": f"{details['color_mode']} ({details['channels']} ch)",
                    },
                    {"Property": "File Size", "Value": details["file_size_display"]},
                    {
                        "Property": "Mean Intensity / Contrast Std",
                        "Value": f"{details['mean_intensity']} / {details['std_intensity']}",
                    },
                    {"Property": "Saved Output Path", "Value": details["saved_path"]},
                ]
                st.dataframe(
                    pd.DataFrame(detail_rows),
                    width="stretch",
                    hide_index=True,
                )
        else:
            st.info(
                "Upload a JPG, JPEG, or PNG radargram, pick a sample from `sample_data/`, "
                "or generate a synthetic scan to inspect preview and image details."
            )


def render_processing_page() -> None:
    """Configure and run OpenCV GPR preprocessing and display side-by-side results."""
    render_page_header(
        "Stage 2 · OpenCV Signal Conditioning",
        "GPR Image Processing & Enhancement",
        "Apply grayscale conversion, Gaussian blur, noise reduction, contrast enhancement, and image resizing.",
    )
    if not require_raw_scan():
        return

    raw_img = st.session_state["raw_image"]
    orig_h, orig_w = raw_img.shape[:2]

    ctrl_col, view_col = st.columns([0.95, 1.55], gap="large")
    with ctrl_col:
        st.subheader("OpenCV Pipeline Controls")
        apply_grayscale = st.checkbox("Grayscale Conversion", value=True)
        apply_gaussian = st.checkbox("Gaussian Blur", value=True)
        gaussian_kernel = st.slider(
            "Gaussian Kernel Size",
            min_value=3,
            max_value=11,
            value=3,
            step=2,
            disabled=not apply_gaussian,
        )

        noise_method = st.selectbox(
            "Noise Reduction Filter",
            options=["Non-Local Means", "Bilateral Filter", "Median Filter", "None"],
            index=0,
        )
        noise_strength = st.slider(
            "Denoise Strength",
            min_value=1,
            max_value=15,
            value=7,
            disabled=(noise_method == "None"),
        )

        contrast_method = st.selectbox(
            "Contrast Enhancement",
            options=["CLAHE", "Histogram Equalization", "Contrast Stretching", "None"],
            index=0,
        )
        clahe_clip = st.slider(
            "CLAHE Clip Limit",
            min_value=1.0,
            max_value=6.0,
            value=2.5,
            step=0.5,
            disabled=(contrast_method != "CLAHE"),
        )

        resize_option = st.selectbox(
            "Image Resizing",
            options=[
                f"Keep Original ({orig_w} x {orig_h})",
                "640 x 640 (YOLO Standard)",
                "800 x 480 (Radargram Wide)",
                "640 x 480 (Compact)",
                "Custom Dimensions",
            ],
            index=0,
        )
        target_size: tuple[int, int] | None = None
        if resize_option == "640 x 640 (YOLO Standard)":
            target_size = (640, 640)
        elif resize_option == "800 x 480 (Radargram Wide)":
            target_size = (800, 480)
        elif resize_option == "640 x 480 (Compact)":
            target_size = (640, 480)
        elif resize_option == "Custom Dimensions":
            rc1, rc2 = st.columns(2)
            with rc1:
                custom_w = st.number_input("Width (px)", min_value=64, max_value=2048, value=orig_w, step=32)
            with rc2:
                custom_h = st.number_input("Height (px)", min_value=64, max_value=2048, value=orig_h, step=32)
            target_size = (int(custom_w), int(custom_h))

        with st.expander("GPR Trace Conditioning (Optional)", expanded=False):
            apply_dewow = st.checkbox("Dewow Filter (DC Drift)", value=True)
            apply_bg = st.checkbox("Background Mean Subtraction", value=True)
            apply_gain = st.checkbox("Time-Varying Depth Gain", value=True)

        if st.button("Apply OpenCV Preprocessing", type="primary", width="stretch"):
            processed, metrics = preprocessing.preprocess_gpr_image(
                raw_img,
                apply_grayscale=apply_grayscale,
                apply_gaussian=apply_gaussian,
                gaussian_kernel=gaussian_kernel,
                noise_method=noise_method,
                noise_strength=noise_strength,
                contrast_method=contrast_method,
                clahe_clip_limit=clahe_clip,
                target_size=target_size,
                apply_dewow=apply_dewow,
                apply_bg_removal=apply_bg,
                apply_gain=apply_gain,
            )
            st.session_state["processed_image"] = processed
            st.session_state["processing_metrics"] = metrics
            st.session_state["annotated_image"] = None
            st.session_state["detection_image_shape"] = None
            st.session_state["detections"] = []
            st.session_state["detection_summary"] = None
            st.session_state["utilities_with_depth"] = []
            st.session_state["depth_summary"] = None
            st.session_state["safety_assessment"] = None
            st.success("Preprocessing pipeline completed.")

    with view_col:
        st.subheader("Original vs. Processed GPR Comparison")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown("**Original GPR B-Scan**")
            st.image(raw_img, caption=f"Original ({orig_w} x {orig_h} px)", width="stretch")
        with c2:
            st.markdown("**Processed GPR B-Scan**")
            proc_img = st.session_state.get("processed_image")
            if proc_img is not None:
                ph, pw = proc_img.shape[:2]
                st.image(proc_img, caption=f"Processed ({pw} x {ph} px)", width="stretch")
            else:
                st.info("Configure OpenCV filters and click **Apply OpenCV Preprocessing**.")

        metrics = st.session_state.get("processing_metrics")
        if metrics:
            st.markdown("#### Processing Telemetry")
            summary_df = pd.DataFrame(
                [
                    {
                        "Metric": "Resolution",
                        "Original": metrics["original_resolution"],
                        "Processed": metrics["processed_resolution"],
                    },
                    {
                        "Metric": "Mean Intensity",
                        "Original": metrics["original_mean_intensity"],
                        "Processed": metrics["processed_mean_intensity"],
                    },
                    {
                        "Metric": "Contrast (Std Dev)",
                        "Original": metrics["original_contrast_std"],
                        "Processed": metrics["processed_contrast_std"],
                    },
                ]
            )
            st.dataframe(summary_df, width="stretch", hide_index=True)
            st.caption("Applied Steps: " + " → ".join(metrics["applied_steps"]))

            if st.button("Save Processed Image to outputs/", width="stretch"):
                saved_proc, _ = preprocessing.save_array_as_png(
                    st.session_state["processed_image"],
                    filename_prefix="processed_gpr",
                    output_dir="outputs",
                )
                st.success(f"Saved processed GPR image to `{saved_proc}`.")


def render_detection_page() -> None:
    """Run utility/hyperbola detection via Ultralytics YOLO or simulated demo fallback."""
    render_page_header(
        "Stage 3 · Computer Vision Inference",
        "AI-Based Subsurface Utility Detection (Ultralytics YOLO)",
        "Classify water pipelines, drainage pipelines, electrical cables, and communication cables using trained YOLO weights or clearly labelled simulated demonstration results.",
    )
    if not require_raw_scan():
        return

    source_image = (
        st.session_state["processed_image"]
        if st.session_state["processed_image"] is not None
        else st.session_state["raw_image"]
    )
    source_label = (
        "Preprocessed B-Scan"
        if st.session_state["processed_image"] is not None
        else "Raw B-Scan (unprocessed)"
    )

    available_models = detection.list_available_models("models")
    demo_option = "Simulated Demonstration (No Trained Weights)"
    model_choices = available_models + [demo_option]

    ctrl_col, res_col = st.columns([0.95, 1.5], gap="large")
    with ctrl_col:
        st.subheader("YOLO Inference Settings")
        st.caption(f"Input Source: **{source_label}**")
        if available_models:
            st.success(f"Found {len(available_models)} trained YOLO weight file(s) in `models/`.")
        else:
            st.warning(
                "No trained `.pt` YOLO weights found in `models/`. Running in **Simulated Demonstration Mode** "
                "(results are illustrative only, not real model predictions)."
            )

        selected_model = st.selectbox("Model Weights", options=model_choices, index=0)
        conf_thresh = st.slider("Confidence Threshold", 0.15, 0.95, 0.40, step=0.05)
        iou_thresh = st.slider("NMS IoU Threshold", 0.20, 0.85, 0.45, step=0.05)

        if st.button("Detect Subsurface Utilities", type="primary", width="stretch"):
            model_path = None if selected_model == demo_option else selected_model
            try:
                annotated, dets, summary = detection.detect_utilities(
                    source_image,
                    model_path=model_path,
                    conf_threshold=conf_thresh,
                    iou_threshold=iou_thresh,
                )
                st.session_state["annotated_image"] = annotated
                st.session_state["detection_image_shape"] = source_image.shape
                st.session_state["detections"] = dets
                st.session_state["detection_summary"] = summary
                st.session_state["detector_backend"] = summary["mode_label"]
                st.session_state["utilities_with_depth"] = []
                st.session_state["depth_summary"] = None
                st.session_state["safety_assessment"] = None
                if summary["is_simulated"]:
                    st.info(
                        f"Generated {len(dets)} simulated demonstration bounding box(es). "
                        "These are NOT real YOLO predictions."
                    )
                else:
                    st.success(
                        f"Detected {len(dets)} utility signature(s) using `{summary['model_name']}`."
                    )
            except Exception as exc:
                st.error(f"YOLO inference failed: {exc}")

        if st.session_state["detections"]:
            det_df = pd.DataFrame(
                [
                    {
                        "ID": d["id"],
                        "Utility Class": d["label"],
                        "Confidence": f"{d['confidence']:.0%}",
                        "BBox [x1,y1,x2,y2]": str(d["bbox"]),
                        "Mode": "Simulated Demo" if d.get("is_simulated") else "Trained YOLO",
                    }
                    for d in st.session_state["detections"]
                ]
            )
            st.dataframe(det_df, width="stretch", hide_index=True)

    with res_col:
        st.subheader("Detected Utilities Radargram")
        det_summary = st.session_state.get("detection_summary")
        if det_summary:
            if det_summary["is_simulated"]:
                st.warning(
                    "SIMULATED DEMONSTRATION RESULTS: Generated without trained YOLO `.pt` weights. "
                    "Do not treat these labels or confidence scores as real model predictions."
                )
            else:
                st.success(
                    f"Real Ultralytics YOLO Inference Active · Weights: `{det_summary['model_name']}`"
                )

            counts = det_summary["class_counts"]
            render_stat_cards(
                [
                    ("Water Pipeline", str(counts.get("Water Pipeline", 0)), "Blue bounding box"),
                    ("Drainage Pipeline", str(counts.get("Drainage Pipeline", 0)), "Emerald bounding box"),
                    ("Electrical Cable", str(counts.get("Electrical Cable", 0)), "Amber bounding box"),
                    ("Comm. Cable", str(counts.get("Communication Cable", 0)), "Violet bounding box"),
                ]
            )

        display_img = (
            st.session_state["annotated_image"]
            if st.session_state["annotated_image"] is not None
            else source_image
        )
        st.image(display_img, width="stretch")

        if st.session_state["annotated_image"] is not None:
            if st.button("Save Annotated Detection Image to outputs/", width="stretch"):
                saved_det, _ = preprocessing.save_array_as_png(
                    st.session_state["annotated_image"],
                    filename_prefix="detected_utilities",
                    output_dir="outputs",
                )
                st.success(f"Saved annotated detection image to `{saved_det}`.")


def render_depth_page() -> None:
    """Compute metric utility depths and horizontal positions via depth_estimation.py."""
    render_page_header(
        "Stage 4 · Subsurface Physics",
        "GPR Calibration & Depth Estimation",
        "Estimate burial depth and horizontal position in metres from hyperbola apex arrival times and radar calibration parameters.",
    )
    if not st.session_state["detections"]:
        st.warning("No detected utilities found. Run **AI Detection** first.")
        return

    ref_shape = (
        st.session_state.get("detection_image_shape")
        or st.session_state["raw_image"].shape
    )
    max_offset_px = max(1, int(ref_shape[0]) - 1)

    c1, c2 = st.columns([0.95, 1.5], gap="large")
    with c1:
        st.subheader("GPR Calibration Parameters")
        cal_mode = st.radio(
            "Calibration Status",
            options=[
                "Uncalibrated (Illustrative Estimate)",
                "Calibrated GPR Survey",
            ],
            index=1 if st.session_state.get("depth_calibrated") else 0,
            help="Select 'Calibrated GPR Survey' only when time window, scan length, zero-time, and soil velocity/permittivity reflect verified survey settings.",
        )
        is_calibrated = cal_mode == "Calibrated GPR Survey"

        p1, p2 = st.columns(2)
        with p1:
            scan_length_m = st.number_input(
                "Scan Length (m)",
                min_value=0.5,
                max_value=200.0,
                value=float(st.session_state["scan_length_m"]),
                step=0.5,
            )
            time_window_ns = st.number_input(
                "Time Window (ns)",
                min_value=2.0,
                max_value=300.0,
                value=float(st.session_state["time_window_ns"]),
                step=1.0,
            )
        with p2:
            horiz_start_m = st.number_input(
                "Start Chainage (m)",
                min_value=0.0,
                max_value=10000.0,
                value=float(st.session_state.get("horizontal_start_m", 0.0)),
                step=1.0,
            )
            surface_offset_px = st.number_input(
                "Zero-Time Offset (px)",
                min_value=0,
                max_value=max_offset_px,
                value=min(int(st.session_state.get("surface_offset_px", 24)), max_offset_px),
                step=2,
            )

        soil_names = list(depth_estimation.SOIL_DIELECTRIC_PRESETS.keys())
        default_idx = (
            soil_names.index(st.session_state["soil_type"])
            if st.session_state["soil_type"] in soil_names
            else 3
        )
        soil_choice = st.selectbox("Soil / Medium Preset", soil_names, index=default_idx)
        preset_eps = depth_estimation.SOIL_DIELECTRIC_PRESETS[soil_choice]
        dielectric = st.number_input(
            "Relative Permittivity (εr)",
            min_value=1.0,
            max_value=45.0,
            value=float(preset_eps),
            step=0.5,
        )

        use_vel_override = st.checkbox(
            "Override Wave Velocity Manually (m/ns)",
            value=float(st.session_state.get("velocity_override_m_ns", 0.0)) > 0.0,
        )
        vel_override: float | None = None
        if use_vel_override:
            vel_override = st.number_input(
                "Known EM Wave Velocity (m/ns)",
                min_value=0.02,
                max_value=0.299,
                value=float(
                    st.session_state.get("velocity_override_m_ns")
                    or depth_estimation.compute_wave_velocity(dielectric)
                ),
                step=0.005,
                format="%.4f",
            )

        try:
            active_velocity, vel_source = depth_estimation.resolve_wave_velocity(
                dielectric_constant=dielectric,
                velocity_override_m_ns=vel_override,
            )
            st.metric("Active EM Wave Velocity", f"{active_velocity:.4f} m/ns", delta=vel_source)
        except ValueError as exc:
            st.error(str(exc))
            return

        if st.button("Estimate Depth & Horizontal Position", type="primary", width="stretch"):
            try:
                enriched = depth_estimation.estimate_utility_depths(
                    st.session_state["detections"],
                    image_shape=ref_shape,
                    time_window_ns=float(time_window_ns),
                    scan_length_m=float(scan_length_m),
                    dielectric_constant=float(dielectric),
                    surface_offset_px=int(surface_offset_px),
                    horizontal_start_m=float(horiz_start_m),
                    velocity_override_m_ns=vel_override,
                    is_calibrated=is_calibrated,
                )
                summary = depth_estimation.summarize_depth_estimates(
                    utilities=enriched,
                    is_calibrated=is_calibrated,
                    velocity_m_ns=active_velocity,
                    velocity_source=vel_source,
                )
                st.session_state["depth_calibrated"] = is_calibrated
                st.session_state["soil_type"] = soil_choice
                st.session_state["dielectric_constant"] = float(dielectric)
                st.session_state["scan_length_m"] = float(scan_length_m)
                st.session_state["time_window_ns"] = float(time_window_ns)
                st.session_state["surface_offset_px"] = int(surface_offset_px)
                st.session_state["horizontal_start_m"] = float(horiz_start_m)
                st.session_state["velocity_override_m_ns"] = float(vel_override or 0.0)
                st.session_state["utilities_with_depth"] = enriched
                st.session_state["depth_summary"] = summary
                st.session_state["safety_assessment"] = None
                st.success(
                    f"Computed depth & horizontal position for {len(enriched)} utility target(s) "
                    f"({summary['status_label']})."
                )
            except ValueError as exc:
                st.error(f"Invalid calibration parameter: {exc}")

    with c2:
        st.subheader("Estimated Depth & Horizontal Position (m)")
        utilities = st.session_state["utilities_with_depth"]
        depth_summary = st.session_state.get("depth_summary")

        if utilities and depth_summary:
            if not depth_summary["is_calibrated"]:
                st.warning(
                    "ILLUSTRATIVE ESTIMATES ONLY (UNCALIBRATED): GPR survey calibration has not been "
                    "verified. Estimated depths and horizontal positions in metres are illustrative."
                )
            else:
                st.success(
                    f"Calibrated GPR Estimates · Velocity: {depth_summary['velocity_m_ns']:.4f} m/ns "
                    f"({depth_summary['velocity_source']})"
                )

            shallow_txt = (
                f"{depth_summary['shallowest_m']:.2f} m"
                if depth_summary["shallowest_m"] is not None
                else "N/A"
            )
            deep_txt = (
                f"{depth_summary['deepest_m']:.2f} m"
                if depth_summary["deepest_m"] is not None
                else "N/A"
            )
            render_stat_cards(
                [
                    ("Targets Measured", str(depth_summary["count"]), depth_summary["status_label"]),
                    ("Shallowest Utility", shallow_txt, "Minimum burial depth"),
                    ("Deepest Utility", deep_txt, "Maximum burial depth"),
                    ("Wave Velocity", f"{depth_summary['velocity_m_ns']:.4f} m/ns", depth_summary["velocity_source"]),
                ]
            )

            df = pd.DataFrame(
                [
                    {
                        "ID": u["id"],
                        "Utility": u["label"],
                        "Horizontal Pos (m)": u["horizontal_display"],
                        "Est. Depth (m)": u["depth_display"],
                        "Two-Way Time (ns)": u["two_way_time_ns"],
                        "Est. Diameter (m)": f"{u['estimated_diameter_m']:.2f} m",
                        "Calibration": u["calibration_status"],
                    }
                    for u in utilities
                ]
            )
            st.dataframe(df, width="stretch", hide_index=True)
        else:
            st.info(
                "Review the GPR calibration inputs on the left and click "
                "**Estimate Depth & Horizontal Position**."
            )


def render_mapping_page() -> None:
    """Render interactive 2D cross-sectional and 3D underground utility maps via mapping.py."""
    render_page_header(
        "Stage 5 · Spatial Visualization",
        "Underground Cross-Sectional Utility Mapping",
        "Color-coded subsurface map by utility type (water, drainage, electrical, communication) with data-supported continuous route inference.",
    )
    utilities = st.session_state["utilities_with_depth"]
    if not utilities:
        st.warning("Depth coordinates are not computed yet. Run **Depth Estimation** first.")
        return

    if not any(u.get("is_calibrated", False) for u in utilities):
        st.warning(
            "Mapped positions use uncalibrated depth estimates and are shown for illustrative visualization only."
        )

    max_depth = max(3.0, max(float(u["depth_m"]) for u in utilities) + 0.8)
    planned_depth = float(st.session_state["planned_excavation_m"])
    buffer_m = float(st.session_state["safety_buffer_m"])
    scan_len = float(st.session_state["scan_length_m"])
    horiz_start = float(st.session_state.get("horizontal_start_m", 0.0))

    opt_c1, opt_c2, opt_c3 = st.columns([1.1, 1.0, 1.0])
    with opt_c1:
        show_excavation = st.checkbox("Overlay Planned Excavation & Buffer", value=True)
        connect_routes = st.checkbox(
            "Connect Continuous Routes (When Supported by Scan Data)", value=True
        )
    with opt_c2:
        max_depth_delta = st.slider(
            "Max Route Depth Variation (m)",
            min_value=0.10,
            max_value=1.00,
            value=0.35,
            step=0.05,
            disabled=not connect_routes,
        )
    with opt_c3:
        max_gap = st.slider(
            "Max Route Horizontal Gap (m)",
            min_value=1.0,
            max_value=max(2.0, scan_len),
            value=max(1.0, min(6.0, scan_len)),
            step=0.5,
            disabled=not connect_routes,
        )

    tab_2d, tab_3d = st.tabs(["2D Subsurface Cross-Section", "3D Utility Corridor Model"])
    with tab_2d:
        fig_2d, inferred_routes = mapping.create_2d_cross_section(
            utilities,
            scan_length_m=scan_len,
            horizontal_start_m=horiz_start,
            max_depth_m=max_depth,
            planned_excavation_m=planned_depth if show_excavation else None,
            buffer_m=buffer_m,
            connect_supported_routes=connect_routes,
            max_depth_delta_m=max_depth_delta,
            max_route_gap_m=max_gap,
        )
        st.plotly_chart(fig_2d, width="stretch")

        st.subheader("Continuous Utility Route Analysis")
        if not connect_routes:
            st.info("Route connection overlay is disabled; only discrete utility detections are shown.")
        elif inferred_routes:
            route_df = pd.DataFrame(
                [
                    {
                        "Utility Type": r["label"],
                        "Connected Detections": " → ".join(r["utility_ids"]),
                        "Horizontal Span (m)": r["span_m"],
                        "Max Depth Delta (m)": r["max_depth_variation_m"],
                    }
                    for r in inferred_routes
                ]
            )
            st.dataframe(route_df, width="stretch", hide_index=True)
        else:
            st.info(
                "No continuous routes connected: detected points do not share matching utility classes "
                "within the required depth continuity and horizontal spacing thresholds."
            )

    with tab_3d:
        corridor_w = st.slider("Corridor Width (m)", 2.0, 12.0, 4.0, step=0.5)
        fig_3d = mapping.create_3d_utility_map(
            utilities,
            scan_length_m=scan_len,
            horizontal_start_m=horiz_start,
            corridor_width_m=corridor_w,
            max_depth_m=max_depth,
            planned_excavation_m=planned_depth if show_excavation else None,
        )
        st.plotly_chart(fig_3d, width="stretch")


def render_safety_page() -> None:
    """Evaluate excavation risk zones, highlight map conflicts, and require on-site verification."""
    render_page_header(
        "Stage 6 · Dig Clearance & Compliance",
        "Excavation Safety & Conflict Assessment",
        "Define a proposed excavation area, compare against mapped utilities (HIGH RISK, CAUTION, or NO DETECTED CONFLICT), and inspect conflict highlights.",
    )
    utilities = st.session_state["utilities_with_depth"]
    if not utilities:
        st.warning("Compute utility depths in **Depth Estimation** before running safety checks.")
        return

    st.warning(safety.ON_SITE_VERIFICATION_WARNING)

    scan_len = float(st.session_state["scan_length_m"])
    horiz_start = float(st.session_state.get("horizontal_start_m", 0.0))
    horiz_end = horiz_start + scan_len
    max_depth = max(3.0, max(float(u["depth_m"]) for u in utilities) + 0.8)

    ctrl, out = st.columns([0.95, 1.55], gap="large")
    with ctrl:
        st.subheader("Proposed Excavation Area")
        exc_c1, exc_c2 = st.columns(2)
        with exc_c1:
            exc_start = st.number_input(
                "Excavation Start X (m)",
                min_value=horiz_start,
                max_value=horiz_end,
                value=horiz_start,
                step=0.25,
            )
            planned_depth = st.number_input(
                "Proposed Dig Depth (m)",
                min_value=0.1,
                max_value=10.0,
                value=float(st.session_state["planned_excavation_m"]),
                step=0.1,
            )
            horiz_buffer_m = st.number_input(
                "Lateral Safety Buffer (m)",
                min_value=0.0,
                max_value=3.0,
                value=float(st.session_state.get("horizontal_buffer_m", 0.5)),
                step=0.1,
            )
        with exc_c2:
            exc_end = st.number_input(
                "Excavation End X (m)",
                min_value=horiz_start,
                max_value=horiz_end,
                value=horiz_end,
                step=0.25,
            )
            vert_buffer_m = st.number_input(
                "Vertical Safety Buffer (m)",
                min_value=0.0,
                max_value=3.0,
                value=float(st.session_state["safety_buffer_m"]),
                step=0.1,
            )

        if st.button("Check Excavation Conflicts", type="primary", width="stretch"):
            try:
                result = safety.assess_excavation_safety(
                    utilities,
                    planned_depth_m=float(planned_depth),
                    buffer_m=float(vert_buffer_m),
                    horizontal_buffer_m=float(horiz_buffer_m),
                    excavation_x_range=(float(exc_start), float(exc_end)),
                )
                st.session_state["planned_excavation_m"] = float(planned_depth)
                st.session_state["safety_buffer_m"] = float(vert_buffer_m)
                st.session_state["horizontal_buffer_m"] = float(horiz_buffer_m)
                st.session_state["safety_assessment"] = result
                st.session_state["latest_pdf_bytes"] = None
                st.session_state["latest_pdf_path"] = None
            except ValueError as exc:
                st.error(f"Invalid excavation area input: {exc}")

        if st.session_state["safety_assessment"] is not None:
            if st.button("Save Inspection Run to History", width="stretch"):
                row_id = database.save_scan_record(
                    site_name=st.session_state["site_name"],
                    scan_name=st.session_state["scan_name"],
                    soil_type=st.session_state["soil_type"],
                    dielectric_constant=float(st.session_state["dielectric_constant"]),
                    scan_length_m=scan_len,
                    time_window_ns=float(st.session_state["time_window_ns"]),
                    planned_excavation_m=float(planned_depth),
                    utilities=utilities,
                    safety_assessment=st.session_state["safety_assessment"],
                    saved_scan_path=str(st.session_state.get("saved_scan_path") or ""),
                    detector_backend=str(st.session_state.get("detector_backend") or "Not specified"),
                )
                st.success(f"Saved inspection run #{row_id} to SQLite database.")

    with out:
        assessment = st.session_state["safety_assessment"]
        if assessment:
            overall = assessment["overall_risk"]
            st.markdown(
                f"### Excavation Risk Status: {render_risk_badge(overall)}",
                unsafe_allow_html=True,
            )
            if overall == safety.RISK_HIGH:
                st.error(assessment["summary_message"])
            elif overall == safety.RISK_CAUTION:
                st.warning(assessment["summary_message"])
            else:
                st.success(assessment["summary_message"])

            render_stat_cards(
                [
                    ("High Risk", str(assessment["high_risk_count"]), "Direct conflict"),
                    ("Caution", str(assessment["caution_count"]), "Inside safety buffer"),
                    ("No Conflict", str(assessment["clear_count"]), "Outside hazard zone"),
                ]
            )

            conflict_fig = safety.create_conflict_highlight_map(
                utilities=utilities,
                assessment=assessment,
                scan_length_m=scan_len,
                horizontal_start_m=horiz_start,
                max_depth_m=max(max_depth, float(assessment["planned_depth_m"]) + float(assessment["buffer_m"]) + 0.5),
            )
            st.plotly_chart(conflict_fig, width="stretch")

            eval_df = pd.DataFrame(assessment["evaluations"])
            st.dataframe(eval_df, width="stretch", hide_index=True)
        else:
            st.info(
                "Enter your proposed excavation area coordinates and depth on the left, "
                "then click **Check Excavation Conflicts**."
            )


def render_history_page() -> None:
    """Browse, inspect, filter, and delete saved scan records stored in SQLite via database.py."""
    render_page_header(
        "Audit Trail · SQLite Database",
        "Inspection History & Saved Scans",
        "View previous GPR scans, utility categories, estimated depths, safety status, and delete selected records.",
    )

    stats = database.get_dashboard_stats()
    render_stat_cards(
        [
            ("Saved Scans", str(stats["total_scans"]), "Stored in SQLite"),
            ("Logged Utilities", str(stats["total_utilities"]), "Across all scans"),
            ("High Risk Scans", str(stats["critical_alerts"]), "Immediate conflict flagged"),
            ("Caution Scans", str(stats["caution_alerts"]), "Safety buffer overlap"),
        ]
    )

    filter_col, _ = st.columns([1.0, 2.0])
    with filter_col:
        risk_filter = st.selectbox(
            "Filter by Safety Status",
            options=["All", "HIGH RISK", "CAUTION", "NO DETECTED CONFLICT"],
            index=0,
        )

    scans = database.get_all_scans(risk_filter=risk_filter)
    if not scans:
        st.info(
            "No saved scan records match the current filter. Complete an assessment in "
            "**Excavation Safety** and click **Save Inspection Run to History**."
        )
        return

    summary_df = pd.DataFrame(
        [
            {
                "ID": s["id"],
                "Timestamp": s["timestamp"],
                "Site": s["site_name"],
                "Scan File": s["scan_name"],
                "Utility Categories": s.get("utility_categories") or "N/A",
                "Utilities": s["utilities_count"],
                "Min Depth (m)": s["min_depth_m"],
                "Max Depth (m)": s.get("max_depth_m"),
                "Planned Dig (m)": s["planned_excavation_m"],
                "Calibration": s.get("calibration_status", "Unknown"),
                "Safety Status": s["risk_level"],
            }
            for s in scans
        ]
    )
    st.dataframe(summary_df, width="stretch", hide_index=True)

    st.markdown("---")
    inspect_col, manage_col = st.columns([1.45, 1.0], gap="large")

    with inspect_col:
        st.subheader("Inspect Previous Scan Record")
        scan_options = {
            s["id"]: f"#{s['id']} · {s['site_name']} ({s['timestamp']}) — {s['risk_level']}"
            for s in scans
        }
        selected_id = st.selectbox(
            "Select Scan Record to Inspect",
            options=list(scan_options.keys()),
            format_func=lambda sid: scan_options[sid],
        )
        record = database.get_scan_by_id(int(selected_id))
        if record:
            st.markdown(
                f"**Safety Status:** {render_risk_badge(record['risk_level'])}",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Scan: `{record['scan_name']}` | Soil: {record['soil_type']} (εr={record['dielectric_constant']}) | "
                f"Detector: {record.get('detector_backend', 'N/A')} | "
                f"Calibration: {record.get('calibration_status', 'N/A')}"
            )
            if record.get("saved_scan_path"):
                st.caption(f"Archived Scan File: `{record['saved_scan_path']}`")

            utility_rows = record.get("utility_rows") or []
            if utility_rows:
                detail_df = pd.DataFrame(
                    [
                        {
                            "Utility ID": u["utility_code"],
                            "Category": u["utility_category"],
                            "Confidence": f"{float(u['confidence']):.0%}",
                            "Horizontal X (m)": round(float(u["horizontal_x_m"]), 2),
                            "Est. Depth (m)": round(float(u["estimated_depth_m"]), 2),
                            "Safety Status": u["safety_status"],
                            "Mode": "Simulated" if u["is_simulated"] else "Trained YOLO",
                            "Calibration": "Calibrated" if u["is_calibrated"] else "Illustrative",
                        }
                        for u in utility_rows
                    ]
                )
                st.dataframe(detail_df, width="stretch", hide_index=True)
            else:
                st.info("No individual utility detections were recorded for this scan.")

    with manage_col:
        st.subheader("Manage & Delete Records")
        selected_delete_ids = st.multiselect(
            "Select Scan Record(s) to Delete",
            options=[s["id"] for s in scans],
            format_func=lambda sid: f"#{sid} · {next(s['site_name'] for s in scans if s['id'] == sid)}",
        )
        if st.button(
            "Delete Selected Record(s)",
            type="primary",
            width="stretch",
            disabled=len(selected_delete_ids) == 0,
        ):
            deleted = database.delete_scan_records(selected_delete_ids)
            st.success(f"Deleted {deleted} scan record(s) from SQLite history.")
            st.rerun()

        st.markdown("")
        confirm_clear = st.checkbox("Confirm clear all scan history")
        if st.button("Clear All History", width="stretch", disabled=not confirm_clear):
            database.clear_history()
            st.warning("Cleared all inspection history from SQLite.")
            st.rerun()


def render_reports_page() -> None:
    """Generate downloadable ReportLab PDF and CSV engineering deliverables via report.py."""
    render_page_header(
        "Deliverables · Engineering Documentation",
        "Inspection & Safety Report Generator",
        "Generate and download ReportLab PDF reports with GPR scan images, processed images, utility categories, confidence scores, depths, positions, and excavation safety status.",
    )
    utilities = st.session_state["utilities_with_depth"]
    assessment = st.session_state["safety_assessment"]

    if not utilities or assessment is None:
        st.warning(
            "Complete **Depth Estimation** and **Excavation Safety** before generating a report."
        )
        return

    col1, col2 = st.columns([1.25, 1.0], gap="large")
    with col1:
        st.subheader("PDF Engineering Report (ReportLab)")
        project_title = st.text_input(
            "Report Project Title",
            value=str(st.session_state.get("project_title") or report.DEFAULT_PROJECT_TITLE),
        )
        st.session_state["project_title"] = project_title

        include_annotated = st.checkbox(
            "Include AI Detection Overlay Image",
            value=st.session_state.get("annotated_image") is not None,
            disabled=st.session_state.get("annotated_image") is None,
        )

        scan_info = {
            "project_title": project_title,
            "site_name": st.session_state["site_name"],
            "scan_name": st.session_state["scan_name"],
            "soil_type": st.session_state["soil_type"],
            "dielectric_constant": st.session_state["dielectric_constant"],
            "detector_backend": st.session_state.get("detector_backend", "Not specified"),
        }

        raw_ok = st.session_state.get("raw_image") is not None
        proc_ok = st.session_state.get("processed_image") is not None
        st.caption(
            f"Included Sections: Project Title · Original GPR Scan ({'Yes' if raw_ok else 'Missing'}) · "
            f"Processed Image ({'Yes' if proc_ok else 'Not run'}) · "
            f"{len(utilities)} Utility Records · Safety Status ({assessment['overall_risk']})"
        )

        if st.button("Generate PDF Report", type="primary", width="stretch"):
            try:
                pdf_bytes, saved_path = report.generate_pdf_report(
                    scan_info=scan_info,
                    utilities=utilities,
                    safety_assessment=assessment,
                    raw_image=st.session_state.get("raw_image"),
                    processed_image=st.session_state.get("processed_image"),
                    annotated_image=(
                        st.session_state.get("annotated_image") if include_annotated else None
                    ),
                    output_dir="outputs",
                )
                st.session_state["latest_pdf_bytes"] = pdf_bytes
                st.session_state["latest_pdf_path"] = saved_path
                st.success(f"PDF report generated and saved to `{saved_path}`.")
            except Exception as exc:
                st.error(f"Failed to build PDF report: {exc}")

        if st.session_state.get("latest_pdf_bytes"):
            safe_site = re.sub(r"[^A-Za-z0-9_-]", "_", st.session_state["site_name"].strip()) or "site"
            st.download_button(
                label="Download PDF Report",
                data=st.session_state["latest_pdf_bytes"],
                file_name=f"gpr_safety_report_{safe_site}.pdf",
                mime="application/pdf",
                width="stretch",
            )
            if st.session_state.get("latest_pdf_path"):
                st.caption(f"Archived copy: `{st.session_state['latest_pdf_path']}`")

    with col2:
        st.subheader("CSV Utility Schedule & Summary")
        st.write("Download raw detected utility categories, confidence scores, coordinates, and depths.")
        csv_bytes = report.generate_csv_report(utilities)
        st.download_button(
            label="Download Utility CSV",
            data=csv_bytes,
            file_name="detected_utilities.csv",
            mime="text/csv",
            width="stretch",
        )

        st.markdown("#### Report Preview Summary")
        preview_rows = [
            {
                "ID": u["id"],
                "Category": u["label"],
                "Confidence": f"{float(u['confidence']):.0%}",
                "Position X (m)": u.get("horizontal_display", f"{u['x_m']:.2f} m"),
                "Est. Depth (m)": u.get("depth_display", f"{u['depth_m']:.2f} m"),
            }
            for u in utilities
        ]
        st.dataframe(pd.DataFrame(preview_rows), width="stretch", hide_index=True)


def main() -> None:
    """Initialize application state, render navigation, and route to the active page."""
    inject_custom_css()
    database.init_db()
    init_session_state()

    page = render_sidebar()
    page_routes = {
        "Home": render_home_page,
        "GPR Upload": render_upload_page,
        "Image Processing": render_processing_page,
        "AI Detection": render_detection_page,
        "Depth Estimation": render_depth_page,
        "Underground Mapping": render_mapping_page,
        "Excavation Safety": render_safety_page,
        "History": render_history_page,
        "Reports": render_reports_page,
    }
    page_routes[page]()


if __name__ == "__main__":
    main()
