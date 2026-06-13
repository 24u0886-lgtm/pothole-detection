import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2
import requests
from io import BytesIO
import datetime
import pandas as pd
import json
import os
import pathlib
import time

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Pothole Detector AI", layout="wide", page_icon="🚧")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&display=swap');

:root {
    --bg: #0d0f14; --surface: #141720; --border: #252a36;
    --accent: #f5a623; --accent2: #e05c2a;
    --green: #22c55e; --red: #ef4444; --yellow: #facc15;
    --text: #e8eaf0; --muted: #6b7280; --radius: 12px;
}
html, body, .stApp { background: var(--bg) !important; color: var(--text) !important; }
* { font-family: 'Syne', sans-serif !important; }
#MainMenu, footer, .stDeployButton { display: none !important; }
.block-container { padding: 1.5rem 2.5rem !important; max-width: 1400px !important; }

.hero {
    background: linear-gradient(135deg, #1a1f2e 0%, #0d1117 50%, #1a1205 100%);
    border: 1px solid var(--border); border-radius: 20px;
    padding: 2.2rem 2.8rem; margin-bottom: 1.8rem; position: relative; overflow: hidden;
}
.hero::before {
    content: ''; position: absolute; top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(245,166,35,0.18) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 2.6rem; font-weight: 800;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0 0 0.3rem 0;
}
.hero-sub { color: var(--muted); font-size: 0.95rem; margin: 0; }

.metric-row { display: flex; gap: 1rem; margin-bottom: 1.4rem; flex-wrap: wrap; }
.metric-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 1.1rem 1.4rem;
    flex: 1; min-width: 130px; position: relative; overflow: hidden;
}
.metric-card::after { content: ''; position: absolute; bottom: 0; left: 0; right: 0; height: 3px; }
.metric-card.orange::after { background: var(--accent); }
.metric-card.red::after    { background: var(--red); }
.metric-card.green::after  { background: var(--green); }
.metric-card.blue::after   { background: #60a5fa; }
.metric-label { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.1em; color: var(--muted); text-transform: uppercase; margin: 0 0 0.3rem 0; }
.metric-value { font-size: 1.9rem; font-weight: 800; color: var(--text); margin: 0; line-height: 1; }
.metric-sub   { font-size: 0.72rem; color: var(--muted); margin-top: 0.2rem; }

.badge { display: inline-block; padding: 0.18rem 0.55rem; border-radius: 20px; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; }
.badge-severe   { background: rgba(239,68,68,0.15);  color: var(--red);    border: 1px solid rgba(239,68,68,0.3); }
.badge-moderate { background: rgba(250,204,21,0.12); color: var(--yellow); border: 1px solid rgba(250,204,21,0.3); }
.badge-minor    { background: rgba(34,197,94,0.12);  color: var(--green);  border: 1px solid rgba(34,197,94,0.3); }

.panel { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 1.3rem; margin-bottom: 1rem; }
.section-header { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.15em; text-transform: uppercase; color: var(--muted); margin: 1.6rem 0 0.7rem 0; display: flex; align-items: center; gap: 0.5rem; }
.section-header::after { content: ''; flex: 1; height: 1px; background: var(--border); }

.det-table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
.det-table th { background: #1c2030; color: var(--muted); font-size: 0.67rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; padding: 0.65rem 1rem; text-align: left; }
.det-table td { padding: 0.65rem 1rem; border-bottom: 1px solid var(--border); color: var(--text); }
.det-table tr:last-child td { border-bottom: none; }
.det-table tr:hover td { background: #1a1f2e; }

.alert { border-radius: var(--radius); padding: 0.9rem 1.1rem; margin: 0.7rem 0; font-size: 0.88rem; display: flex; align-items: center; gap: 0.6rem; }
.alert-warn { background: rgba(250,204,21,0.08); border: 1px solid rgba(250,204,21,0.25); color: var(--yellow); }
.alert-ok   { background: rgba(34,197,94,0.08);  border: 1px solid rgba(34,197,94,0.25);  color: var(--green); }
.alert-info { background: rgba(96,165,250,0.08); border: 1px solid rgba(96,165,250,0.25); color: #60a5fa; }

.stDownloadButton > button, .stButton > button {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: #0d0f14 !important; font-weight: 700 !important;
    border: none !important; border-radius: 8px !important;
    padding: 0.5rem 1.3rem !important;
}
[data-testid="stSidebar"] { background: var(--surface) !important; border-right: 1px solid var(--border) !important; }
div[data-testid="stImage"] img { border-radius: var(--radius); border: 1px solid var(--border); }
.stSuccess { background: rgba(34,197,94,0.1) !important; color: var(--green) !important; border-left: 3px solid var(--green) !important; }
.stWarning { background: rgba(245,166,35,0.1) !important; color: var(--accent) !important; border-left: 3px solid var(--accent) !important; }
.stError   { background: rgba(239,68,68,0.1) !important; color: var(--red) !important; border-left: 3px solid var(--red) !important; }
.stInfo    { background: rgba(96,165,250,0.1) !important; color: #60a5fa !important; border-left: 3px solid #60a5fa !important; }
h1,h2,h3,h4,p,label,.stMarkdown { color: var(--text) !important; }
</style>
""", unsafe_allow_html=True)


# ─── SESSION STATE ───────────────────────────────────────────────────────────────
if "history"        not in st.session_state: st.session_state.history        = []
if "total_scans"    not in st.session_state: st.session_state.total_scans    = 0
if "total_potholes" not in st.session_state: st.session_state.total_potholes = 0


# ─── LOAD MODEL ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    HERE    = pathlib.Path(__file__).resolve().parent
    weights = HERE / "best.pt"
    if not weights.exists():
        return None
    try:
        return YOLO(str(weights))
    except Exception as e:
        st.sidebar.error(f"Model load failed: {e}")
        return None

model = load_model()


# ─── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    # Confidence / IoU are fixed defaults (removed from frontend per user request)
    DEFAULT_CONF = 0.25
    DEFAULT_IOU  = 0.40
    # Fixed map image size (removed width/height controls from UI per user request)
    MAP_WIDTH = 1280
    MAP_HEIGHT = 720
    # Defaults are enforced programmatically (not shown in UI)

    st.markdown("---")
    st.markdown("### 🔑 API Keys")

    maptiler_key = st.text_input(
        "MapTiler API Key",
        type="password", key="maptiler_key",
        placeholder="Get free key at maptiler.com",
        help="Used for geocoding (address→coordinates) and the map preview. Free at cloud.maptiler.com"
    )
    # (Mapillary removed — this project uses MapTiler only)

    st.markdown("---")
    source_radio = st.radio(
        "Select Source",
        ["📁 Image Upload", "📷 Webcam", "🗺 Street View (MapTiler)"],
        key="source_radio"
    )

    if source_radio == "🗺 Street View (MapTiler)":
        # MapTiler-only options
        map_style     = st.selectbox(
            "Map Style",
            ["streets-v2", "satellite", "outdoor-v2", "topo-v2"],
            key="map_style"
        )
        # Map fetch tuning
        map_zoom = st.slider("Map zoom", 14, 19, 16, key="map_zoom",
                             help="Higher zoom shows more detail; increase for pothole scanning.")
    # map width/height removed per user request; using fixed default sizes

    st.markdown("---")
    if model is None:
        st.error("⚠️ Model not loaded\nPlace best.pt next to app.py")
    else:
        st.success("✅ Model ready")

    if st.button("🗑 Clear History", key="clear_hist"):
        st.session_state.history        = []
        st.session_state.total_scans    = 0
        st.session_state.total_potholes = 0
        st.rerun()

    st.caption("Pothole Detector AI · YOLO + Streamlit")


# ─── HERO ────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <p class="hero-title">🚧 Pothole Detector AI</p>
    <p class="hero-sub">Upload road images, capture from webcam, or scan any address worldwide via MapTiler + Mapillary — no Google needed.</p>
</div>
""", unsafe_allow_html=True)

# Session summary
ts = st.session_state.total_scans
tp = st.session_state.total_potholes
st.markdown(f"""
<div class="metric-row">
    <div class="metric-card orange"><p class="metric-label">Total Scans</p><p class="metric-value">{ts}</p><p class="metric-sub">this session</p></div>
    <div class="metric-card red"><p class="metric-label">Total Potholes</p><p class="metric-value">{tp}</p><p class="metric-sub">accumulated</p></div>
    <div class="metric-card green"><p class="metric-label">Avg / Scan</p><p class="metric-value">{f"{tp/ts:.1f}" if ts else "—"}</p><p class="metric-sub">per image</p></div>
</div>
""", unsafe_allow_html=True)


# ─── HELPER FUNCTIONS ────────────────────────────────────────────────────────────

def severity_from_area(area_ratio: float) -> str:
    if area_ratio < 0.001: return "Minor"
    if area_ratio < 0.01:  return "Moderate"
    return "Severe"

def geocode_address(address: str, api_key: str = None):
    """Geocode an address. Use MapTiler when api_key is provided, otherwise fall back to
    OpenStreetMap Nominatim (free, no key).

    Returns (lat, lng, display_name) or (None, None, None) on failure.
    """
    # Prefer MapTiler geocoding when an API key is available
    if api_key:
        try:
            # MapTiler geocoding endpoint
            url = f"https://api.maptiler.com/geocoding/{requests.utils.requote_uri(address)}.json"
            params = {"key": api_key, "limit": 1}
            r = requests.get(url, params=params, timeout=10)
            r.raise_for_status()
            data = r.json()
            features = data.get("features") or []
            if features:
                feat = features[0]
                coords = feat.get("geometry", {}).get("coordinates", [])
                if len(coords) >= 2:
                    lng, lat = float(coords[0]), float(coords[1])
                    display_name = feat.get("place_name") or feat.get("properties", {}).get("label")
                    return lat, lng, display_name
            st.error("Address not found via MapTiler. Try a more specific query.")
            return None, None, None
        except requests.exceptions.Timeout:
            st.error("MapTiler geocoding timed out. Try again.")
            return None, None, None
        except Exception as e:
            # fall back to Nominatim below if MapTiler fails
            st.warning(f"MapTiler geocode failed, falling back to OSM: {e}")

    # Fallback: OpenStreetMap Nominatim (no API key required)
    try:
        url = "https://nominatim.openstreetmap.org/search"
        params = {"q": address, "format": "json", "limit": 1}
        headers = {"User-Agent": "pothole-detector-app/1.0"}
        r = requests.get(url, params=params, headers=headers, timeout=10)
        r.raise_for_status()
        data = r.json()
        if data:
            return float(data[0]["lat"]), float(data[0]["lon"]), data[0].get("display_name")
        else:
            st.error("Address not found. Try adding city/country e.g. 'MG Road, Bengaluru, India'")
            return None, None, None
    except requests.exceptions.ConnectionError:
        st.error("No internet connection. Check your network.")
        return None, None, None
    except requests.exceptions.Timeout:
        st.error("Geocoding request timed out. Try again.")
        return None, None, None
    except Exception as e:
        st.error(f"Geocoding failed: {e}")
        return None, None, None


def run_inference(pil_img: Image.Image):
    """Run YOLO on a PIL image. Returns (annotated_PIL, detections_list, elapsed_sec)."""
    if model is None:
        st.error("Model not loaded — place best.pt next to app.py and restart.")
        return None, [], 0.0
    t0      = time.time()
    results = model.predict(pil_img, conf=DEFAULT_CONF, iou=DEFAULT_IOU)
    elapsed = time.time() - t0

    res     = results[0]
    plotted = res.plot()
    if isinstance(plotted, np.ndarray):
        if plotted.ndim == 3 and plotted.shape[2] == 3:
            plotted = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
        annotated = Image.fromarray(plotted.astype("uint8"))
    else:
        annotated = plotted

    detections = []
    try:
        boxes = res.boxes
        if boxes is not None and len(boxes):
            img_w, img_h = pil_img.size
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                w, h       = x2 - x1, y2 - y1
                area_ratio = (w * h) / (img_w * img_h)
                detections.append({
                    "id":         i + 1,
                    "label":      res.names.get(int(box.cls[0]), "pothole"),
                    "confidence": float(box.conf[0]),
                    "severity":   severity_from_area(area_ratio),
                    "bbox":       f"{int(w)}×{int(h)} px",
                    "area_pct":   round(area_ratio * 100, 3),
                })
    except Exception:
        pass

    return annotated, detections, elapsed


def severity_badge(sev: str) -> str:
    sev = sev.lower()
    if sev == "severe":
        return '<span class="badge badge-severe">Severe</span>'
    if sev == "moderate":
        return '<span class="badge badge-moderate">Moderate</span>'
    return '<span class="badge badge-minor">Minor</span>'


def pil_to_bytes(pil: Image.Image) -> bytes:
    buf = BytesIO()
    pil.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


def maptiler_static_map_url(lat: float, lng: float, api_key: str, style: str = "streets-v2", zoom: int = 16, width: int = 800, height: int = 400) -> str:
    # MapTiler static maps endpoint
    url = f"https://api.maptiler.com/maps/{style}/static/{lng},{lat},{zoom}/{width}x{height}.png"
    return f"{url}?key={api_key}"


def fetch_maptiler_image(lat: float, lng: float, api_key: str = None, zoom: int = 16, style: str = "streets-v2", width: int = 1280, height: int = 720) -> Image.Image:
    """Fetch map using free OpenStreetMap tiles — no API key needed.

    The function keeps the same name/signature for compatibility but ignores api_key.
    It stitches a 3x3 grid of 256px OSM tiles centered on the requested lat/lng.
    """
    import math
    n = 2 ** zoom
    x_tile = int((lng + 180) / 360 * n)
    y_tile = int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n)

    tile_size = 256
    grid = 3
    canvas = Image.new("RGB", (tile_size * grid, tile_size * grid))
    headers = {"User-Agent": "pothole-detector-app/1.0"}

    for dx in range(grid):
        for dy in range(grid):
            tx, ty = x_tile + dx - 1, y_tile + dy - 1
            url = f"https://tile.openstreetmap.org/{zoom}/{tx}/{ty}.png"
            try:
                r = requests.get(url, headers=headers, timeout=10)
                r.raise_for_status()
                tile = Image.open(BytesIO(r.content)).convert("RGB")
                canvas.paste(tile, (dx * tile_size, dy * tile_size))
            except Exception:
                # leave blank if tile fails
                pass

    # Optionally resize to requested width/height while preserving aspect
    try:
        return canvas.resize((width, height), resample=Image.LANCZOS)
    except Exception:
        return canvas


def fetch_osm_static_image(lat: float, lng: float, zoom: int = 17):
    """Fetch static map tile from OpenStreetMap — completely free, no key needed.
    Returns a stitched 3x3 tile image centered at lat,lng for the given zoom.
    """
    import math
    n = 2 ** zoom
    x_tile = int((lng + 180) / 360 * n)
    y_tile = int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n)

    tile_size = 256
    grid = 3
    canvas = Image.new("RGB", (tile_size * grid, tile_size * grid))
    headers = {"User-Agent": "pothole-detector-app/1.0"}

    for dx in range(grid):
        for dy in range(grid):
            tx, ty = x_tile + dx - 1, y_tile + dy - 1
            url = f"https://tile.openstreetmap.org/{zoom}/{tx}/{ty}.png"
            try:
                r = requests.get(url, headers=headers, timeout=10)
                r.raise_for_status()
                tile = Image.open(BytesIO(r.content)).convert("RGB")
                canvas.paste(tile, (dx * tile_size, dy * tile_size))
            except Exception:
                # leave blank if tile fails
                pass

    return canvas


def display_results(pil_img: Image.Image, source_label: str):
    """Run inference and render the full results UI."""
    with st.spinner("Running YOLO inference…"):
        annotated, detections, elapsed = run_inference(pil_img)
    if annotated is None:
        return

    # Apply display confidence filter (use the fixed default)
    try:
        conf_thresh = float(DEFAULT_CONF)
        filtered = [d for d in detections if d["confidence"] >= conf_thresh]
    except Exception:
        filtered = detections

    n     = len(filtered)
    high  = sum(1 for d in filtered if d["severity"] == "Severe")
    avg_c = (sum(d["confidence"] for d in detections) / n) if n else 0.0

    # Per-scan metric strip
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card orange"><p class="metric-label">Potholes Found</p><p class="metric-value">{n}</p><p class="metric-sub">this scan</p></div>
        <div class="metric-card red"><p class="metric-label">Severe</p><p class="metric-value">{high}</p><p class="metric-sub">needs attention</p></div>
    <!-- Avg Confidence removed per user request -->
        <div class="metric-card green"><p class="metric-label">Inference</p><p class="metric-value">{elapsed:.2f}s</p><p class="metric-sub">wall-clock</p></div>
    </div>
    """, unsafe_allow_html=True)

    # Alert banner
    if n == 0:
        st.markdown('<div class="alert alert-ok">✅ No potholes detected in this image.</div>', unsafe_allow_html=True)
    elif high > 0:
        st.markdown(f'<div class="alert alert-warn">⚠️ {high} severe pothole{"s" if high>1 else ""} detected — immediate road repair recommended.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="alert alert-info">ℹ️ {n} pothole{"s" if n>1 else ""} detected (none critical).</div>', unsafe_allow_html=True)

    # Side-by-side images
    st.markdown('<p class="section-header">📷 Detection View</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.image(pil_img,   caption="Original",     use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.image(annotated, caption="AI Annotated",  use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Detection table
    if filtered:
        st.markdown('<p class="section-header">🔍 Detection Details</p>', unsafe_allow_html=True)
        rows = "".join(
            f"<tr><td>#{d['id']}</td><td>{d['label']}</td><td>{severity_badge(d['severity'])}</td>"
            f"<td>{d['confidence']:.1%}</td><td>{d['bbox']}</td><td>{d['area_pct']}%</td></tr>"
            for d in filtered
        )
        st.markdown(f"""
        <div class="panel">
        <table class="det-table">
          <thead><tr><th>#</th><th>Label</th><th>Severity</th><th>Confidence</th><th>BBox</th><th>Area %</th></tr></thead>
          <tbody>{rows}</tbody>
        </table></div>
        """, unsafe_allow_html=True)

    # Export buttons
    st.markdown('<p class="section-header">💾 Export</p>', unsafe_allow_html=True)
    ec1, ec2 = st.columns(2, gap="medium")
    uid = f"{source_label[:15]}_{n}_{int(time.time())}"
    with ec1:
        st.download_button(
            "⬇ Download Annotated Image",
            data=pil_to_bytes(annotated),
            file_name="annotated.png", mime="image/png",
            key=f"dl_img_{uid}"
        )
    with ec2:
        report = {
            "timestamp":        datetime.datetime.utcnow().isoformat() + "Z",
            "source":           source_label,
            "inference_time_s": round(elapsed, 3),
            "total_potholes":   n,
            "detections":       filtered,
        }
        st.download_button(
            "📄 Download JSON Report",
            data=json.dumps(report, indent=2),
            file_name="pothole_report.json", mime="application/json",
            key=f"dl_json_{uid}"
        )

    # Update session state
    st.session_state.total_scans    += 1
    st.session_state.total_potholes += n
    st.session_state.history.insert(0, {
        "Time":     datetime.datetime.now().strftime("%H:%M:%S"),
        "Source":   source_label[:35],
        "Potholes": n,
        "Severe":   high,
    # Avg Conf removed from history record
        "Elapsed":  f"{elapsed:.2f}s",
    })


# ════════════════════════════════════════════════════════════════════════════════
# SOURCE: IMAGE UPLOAD
# ════════════════════════════════════════════════════════════════════════════════
if source_radio == "📁 Image Upload":
    uploaded = st.file_uploader("Drop a road image here", type=["jpg","jpeg","png"], key="uploader")
    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        pil_img.thumbnail((1024, 1024))
        display_results(pil_img, uploaded.name)


# ════════════════════════════════════════════════════════════════════════════════
# SOURCE: WEBCAM
# ════════════════════════════════════════════════════════════════════════════════
elif source_radio == "📷 Webcam":
    st.info("Take a snapshot below — inference runs automatically on the captured photo.")
    cam_img = st.camera_input("Take a photo", key="webcam")
    if cam_img:
        pil_img = Image.open(cam_img).convert("RGB")
        pil_img.thumbnail((1024, 1024))
        display_results(pil_img, "webcam_snapshot")


# ════════════════════════════════════════════════════════════════════════════════
# SOURCE: STREET VIEW — MapTiler geocoding + MapTiler static map
# ════════════════════════════════════════════════════════════════════════════════
elif source_radio == "🗺 Street View (MapTiler)":

    st.markdown("### 🗺 MapTiler Street Scan")
    st.markdown(
        "Enter a road address or coordinates. MapTiler geocodes the address and returns a static map image which the model will scan for potholes."
    )

    if not maptiler_key:
        st.warning("⚠️ Enter your MapTiler API Key in the sidebar. Free at cloud.maptiler.com")

    input_mode = st.radio("Input type", ["📍 Address", "🌐 Coordinates"], horizontal=True, key="sv_input_mode")
    lat = lng = display_name = None

    if input_mode == "📍 Address":
        address = st.text_input("Enter address", placeholder="e.g. MG Road, Bengaluru, India", key="sv_address")
        if address and maptiler_key:
            with st.spinner("Geocoding address with MapTiler…"):
                lat, lng, display_name = geocode_address(address, maptiler_key)
            if lat:
                st.success(f"📍 {display_name}")
                st.caption(f"Coordinates: {lat:.5f}, {lng:.5f}")
    else:
        c1, c2 = st.columns(2)
        with c1:
            lat = st.number_input("Latitude", value=12.97160, format="%.5f", key="sv_lat")
        with c2:
            lng = st.number_input("Longitude", value=77.59460, format="%.5f", key="sv_lng")
        display_name = f"{lat:.5f}, {lng:.5f}"

    # Preview
    if lat and lng and maptiler_key:
        st.markdown('<p class="section-header">📌 Location Preview</p>', unsafe_allow_html=True)
        map_url = maptiler_static_map_url(lat, lng, maptiler_key, style=map_style, zoom=map_zoom, width=MAP_WIDTH, height=MAP_HEIGHT)
        st.markdown(f"""
        <div class="panel" style="padding:0.5rem;">
            <img src="{map_url}" style="width:100%;border-radius:10px;" alt="MapTiler map preview"/>
            <p style="color:var(--muted);font-size:0.7rem;margin:0.4rem 0 0 0.3rem;">
                © MapTiler © OpenStreetMap contributors
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Fetch + detect
    if lat and lng and maptiler_key:
        if st.button("🔍 Fetch MapTiler Image & Detect Potholes", key="sv_run"):
            with st.spinner("Fetching MapTiler image…"):
                try:
                    pil_img = fetch_maptiler_image(lat, lng, maptiler_key, style=map_style, zoom=map_zoom, width=MAP_WIDTH, height=MAP_HEIGHT)
                except Exception as e:
                    st.error(f"Failed to fetch MapTiler image: {e}")
                    pil_img = None

            if pil_img:
                # Keep a copy for display and run inference on the original image
                disp_copy = pil_img.copy()
                inf_img = pil_img.copy()
                display_results(inf_img, display_name or f"{lat:.5f},{lng:.5f}")


# ════════════════════════════════════════════════════════════════════════════════
# SESSION HISTORY
# ════════════════════════════════════════════════════════════════════════════════
if st.session_state.history:
    st.markdown('<p class="section-header">🕑 Session History</p>', unsafe_allow_html=True)
    rows = "".join(
    f"<tr><td>{r['Time']}</td><td>{r['Source']}</td><td>{r['Potholes']}</td>"
    f"<td>{r['Severe']}</td><td>{r['Elapsed']}</td></tr>"
        for r in st.session_state.history
    )
    st.markdown(f"""
    <div class="panel">
    <table class="det-table">
    <thead><tr><th>Time</th><th>Source</th><th>Potholes</th><th>Severe</th><th>Elapsed</th></tr></thead>
      <tbody>{rows}</tbody>
    </table></div>
    """, unsafe_allow_html=True)

    with st.sidebar.expander("📋 Session History", expanded=False):
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)

st.markdown("---")
st.caption("💡 Tip: higher-resolution images and GPU inference yield better results. Confidence ≥ 0.5 reduces false positives.")
st.markdown("---")
st.caption("💡 Tip: higher-resolution images and GPU inference yield better results. Confidence ≥ 0.5 reduces false positives.")