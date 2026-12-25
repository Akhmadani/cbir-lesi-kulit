import base64
import csv
import html
import mimetypes
import os
import pickle
import time
import urllib.request
import zipfile
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

# ==============================================================================
# KONFIGURASI PROYEK & PATH BASE (aman dijalankan dari folder mana pun)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent

APP_NAME_LEFT = "DERMA"
APP_NAME_RIGHT = "SEEK"

NPZ_PATH = BASE_DIR / "features_index.npz"
PKL_PATH = BASE_DIR / "database_mobilenet.pkl"
IMAGES_DIR = BASE_DIR / "images"
ZIP_PATH = BASE_DIR / "ham10000_thumbs.zip"

# Opsional: isi dengan direct download URL dari GitHub Releases,
# atau atur via Streamlit Secrets dengan key IMAGES_ZIP_URL
DEFAULT_ZIP_URL = ""

IMAGE_DIRS = [
    IMAGES_DIR,
    BASE_DIR.parent / "HAM10000_images_part_1",
    BASE_DIR.parent / "HAM10000_images_part_2",
]

HERO_CANDIDATES = [
    BASE_DIR / "assets" / "hero.jpg",
    BASE_DIR / "assets" / "hero.jpeg",
    BASE_DIR / "assets" / "hero.png",
    BASE_DIR / "hero.jpg",
    BASE_DIR / "hero.png",
]

LOGO_CANDIDATES = [
    BASE_DIR / "assets" / "logo_ds.png",
    BASE_DIR / "assets" / "logo_ds.svg",
    BASE_DIR / "assets" / "logo_ds.jpg",
    BASE_DIR / "assets" / "logo_ds.jpeg",
]

ICON_CANDIDATES = [
    BASE_DIR / "assets" / "logo_ds.png",
    BASE_DIR / "assets" / "logo_ds.ico",
    BASE_DIR / "assets" / "logo_ds.jpg",
    BASE_DIR / "assets" / "logo_ds.jpeg",
    BASE_DIR / "assets" / "logo_ds.svg",
]

PROJECT_AUTHORS = [
    {"nama": "Akhmadani Bahaillah", "peran": "Tim Pengembang"},
    {"nama": "Muhammad Bayu Aji Bagaskara", "peran": "Tim Pengembang"},
    {"nama": "Agus Eko Minarno", "peran": "Dosen Pembimbing"},
]
INSTITUTION = "Teknik Informatika, Universitas Muhammadiyah Malang"
CODE_OCEAN_URL = "https://codeocean.com/capsule/2262720/tree/v1"
GITHUB_REPO_URL = "https://github.com/Akhmadani/cbir-lesi-kulit"


# ==============================================================================
# PEMUATAN FAVICON & KONFIGURASI HALAMAN (WAJIB PERINTAH STREAMLIT PERTAMA)
# ==============================================================================
def load_favicon(candidates: list[Path]) -> tuple[Image.Image | str, str | None]:
    for path in candidates:
        if not path.exists():
            continue
        if path.suffix.lower() == ".svg":
            return str(path), None
        try:
            with Image.open(path) as raw:
                img = raw.convert("RGBA")
                # Potong hanya area transparan di tepi agar logo penuh di tab browser
                alpha_bbox = img.getchannel("A").getbbox()
                if alpha_bbox:
                    img = img.crop(alpha_bbox)
                side = max(img.size)
                square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
                square.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
                favicon = square.resize((128, 128), Image.Resampling.LANCZOS)
            return favicon, None
        except Exception as exc:
            return "🔬", f"File icon gagal dibaca ({path.name}): {exc}"

    return "🔬", f"File icon tidak ditemukan di: {BASE_DIR / 'assets'}"


FAVICON_PATH = BASE_DIR / "assets" / "favicon.png"
PAGE_ICON = str(FAVICON_PATH) if FAVICON_PATH.exists() else "🔬"
PAGE_ICON_ERR = None if FAVICON_PATH.exists() else f"File icon tidak ditemukan di: {FAVICON_PATH}"

st.set_page_config(
    page_title="DERMASEEK - Referensi Visual Dermatoskopi",
    page_icon=PAGE_ICON,
    layout="wide",
)


# ==============================================================================
# UTILITAS ASET & STATE
# ==============================================================================
def init_state():
    defaults = {
        "page": "Beranda",
        "input_mode": "Unggah Gambar",
        "selected_sample": "ISIC_0034296.jpg",
        "compare_filename": None,
        "last_query_label": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def go_to(page_name: str, sample: str | None = None):
    st.session_state["page"] = page_name
    if sample is not None:
        st.session_state["input_mode"] = "Pilih dari Dataset"
        st.session_state["selected_sample"] = sample
        st.session_state["compare_filename"] = None


def _detect_mime(data: bytes, path_str: str) -> str:
    if path_str.lower().endswith(".svg"):
        return "image/svg+xml"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    mime, _ = mimetypes.guess_type(path_str)
    return mime or "image/jpeg"


@st.cache_data(show_spinner=False)
def _file_to_data_uri(path_str: str, mtime: float) -> str:
    del mtime  # Dipakai sebagai kunci invalidasi cache saat file diperbarui
    with open(path_str, "rb") as f:
        raw = f.read()
    mime = _detect_mime(raw, path_str)
    encoded = base64.b64encode(raw).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def read_asset_data_uri(candidates: list[Path]) -> str | None:
    for path in candidates:
        if path.exists():
            return _file_to_data_uri(str(path), path.stat().st_mtime)
    return None


def get_logo_html(size: int = 38) -> str:
    uri = read_asset_data_uri(LOGO_CANDIDATES)
    if uri:
        return (
            f'<img src="{uri}" alt="Logo DS" '
            f'style="width:{size}px;height:{size}px;object-fit:contain;display:block;" />'
        )
    # Fallback vektor SVG monogram lingkaran "DS" bernuansa teal #147B77
    return f"""
<svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Logo DS">
  <path d="M23 5.4A28 28 0 0 1 41 5.4" stroke="#147B77" stroke-width="3.2" stroke-linecap="round"/>
  <path d="M51.8 12.2A28 28 0 0 1 51.8 51.8" stroke="#147B77" stroke-width="3.2" stroke-linecap="round"/>
  <path d="M41 58.6A28 28 0 0 1 23 58.6" stroke="#147B77" stroke-width="3.2" stroke-linecap="round"/>
  <path d="M12.2 51.8A28 28 0 0 1 12.2 12.2" stroke="#147B77" stroke-width="3.2" stroke-linecap="round"/>
  <circle cx="32" cy="32" r="21.5" stroke="#147B77" stroke-width="1.6" stroke-opacity="0.45"/>
  <text x="32" y="39.5" text-anchor="middle" fill="#147B77"
        font-family="Georgia, 'Times New Roman', serif" font-weight="700"
        font-size="22.5" letter-spacing="-0.5">DS</text>
</svg>
""".strip()


# ==============================================================================
# CSS GLOBAL & DESIGN SYSTEM
# ==============================================================================
def inject_css():
    active = st.session_state["page"]
    active_key_map = {
        "Beranda": "nav_beranda",
        "Cara Kerja": "nav_cara_kerja",
        "Tentang": "nav_tentang",
    }
    active_nav_key = active_key_map.get(active, "")
    active_nav_css = ""
    if active_nav_key:
        active_nav_css = f"""
.st-key-{active_nav_key} button {{
    color: #147B77 !important;
    font-weight: 700 !important;
    border-bottom: 3px solid #147B77 !important;
    border-radius: 0 !important;
}}
"""

    st.html(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {{
    --navy: #1B313F;
    --teal: #147B77;
    --teal-hover: #0F6360;
    --coral: #DC7658;
    --sage: #E2F0EC;
    --sage-soft: #EEF6F4;
    --surface: #FFFFFF;
    --muted: #526573;
    --border: #E2E9EC;
}}

html, body, [class*="css"], .stApp {{
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--navy);
    background-color: #FFFFFF;
}}

/* Sembunyikan chrome default Streamlit */
#MainMenu, footer, header[data-testid="stHeader"] {{
    visibility: hidden;
    height: 0;
}}
section[data-testid="stSidebar"] {{
    display: none;
}}

.block-container {{
    padding-top: 0.75rem !important;
    padding-bottom: 0 !important;
    padding-left: 0 !important;
    padding-right: 0 !important;
    max-width: 100% !important;
}}

/* -------------------- HEADER -------------------- */
.st-key-header_bar {{
    position: sticky;
    top: 0;
    z-index: 999;
    background: rgba(255, 255, 255, 0.96);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 0.65rem clamp(1.2rem, 5vw, 4.5rem);
}}

.ds-brand {{
    display: inline-flex;
    align-items: center;
    gap: 0.65rem;
    padding-top: 0.15rem;
    user-select: none;
}}
.ds-wordmark {{
    font-size: 1.18rem;
    letter-spacing: 0.06em;
    line-height: 1;
}}
.ds-wordmark strong {{
    font-weight: 800;
    color: var(--navy);
}}
.ds-wordmark span {{
    font-weight: 400;
    color: var(--teal);
}}

/* Tombol navigasi header */
.st-key-nav_beranda button,
.st-key-nav_cara_kerja button,
.st-key-nav_tentang button {{
    background: transparent !important;
    border: none !important;
    border-bottom: 3px solid transparent !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    color: var(--navy) !important;
    font-weight: 500 !important;
    font-size: 0.98rem !important;
    padding: 0.45rem 0.25rem !important;
    min-height: 2.3rem !important;
    width: auto !important;
    margin: 0 auto !important;
    display: block !important;
    transition: color 0.18s ease, border-color 0.18s ease !important;
}}
.st-key-nav_beranda button p,
.st-key-nav_cara_kerja button p,
.st-key-nav_tentang button p {{
    color: inherit !important;
    font-weight: inherit !important;
    font-size: 0.98rem !important;
}}
.st-key-nav_beranda button:hover,
.st-key-nav_cara_kerja button:hover,
.st-key-nav_tentang button:hover {{
    color: var(--teal) !important;
    background: transparent !important;
}}
{active_nav_css}

/* Pill CTA header */
.st-key-header_cta button {{
    background-color: var(--navy) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 0.58rem 1.7rem !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 16px rgba(27, 49, 63, 0.16) !important;
    float: right;
    transition: transform 0.15s ease, background-color 0.15s ease !important;
}}
.st-key-header_cta button p {{
    color: #FFFFFF !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
}}
.st-key-header_cta button:hover {{
    background-color: #132530 !important;
    transform: translateY(-1px);
}}

/* -------------------- HERO SECTION -------------------- */
.st-key-hero_section {{
    position: relative;
    background: linear-gradient(90deg, #E2F0EC 0%, #E2F0EC 57%, #FFFFFF 57%, #FFFFFF 100%);
    padding: clamp(2.5rem, 5vw, 4.5rem) clamp(1.2rem, 5vw, 4.5rem) clamp(3rem, 5vw, 5rem);
    overflow: visible;
}}

.ds-hero-photo-wrap {{
    position: relative;
    padding-top: 1.5rem;
    padding-left: 1.5rem;
}}
.ds-hero-arc {{
    position: absolute;
    top: -12px;
    left: -12px;
    width: 170px;
    height: 170px;
    border-radius: 999px;
    background: conic-gradient(from 180deg, #C9DED8 0deg 95deg, #EAD8CE 95deg 180deg, transparent 180deg 360deg);
    -webkit-mask: radial-gradient(circle, transparent 52%, #000 53%);
    mask: radial-gradient(circle, transparent 52%, #000 53%);
    z-index: 0;
    opacity: 0.95;
}}
.ds-hero-photo {{
    position: relative;
    z-index: 1;
    width: 100%;
    aspect-ratio: 4 / 3.4;
    object-fit: cover;
    object-position: center;
    border-radius: 24px;
    box-shadow: 0 20px 50px rgba(27, 49, 63, 0.14);
    display: block;
    background: #DCE8E5;
}}
.ds-hero-placeholder {{
    position: relative;
    z-index: 1;
    width: 100%;
    aspect-ratio: 4 / 3.4;
    border-radius: 24px;
    background: linear-gradient(135deg, #CFE3DE 0%, #E9F3F0 100%);
    border: 2px dashed rgba(20, 123, 119, 0.35);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 2rem;
    color: var(--navy);
}}

/* Overlapping white card */
.st-key-hero_card {{
    background: #FFFFFF;
    border: 1px solid #E7EEF0;
    border-radius: 28px;
    padding: clamp(1.8rem, 3.2vw, 3.1rem) clamp(1.8rem, 3.4vw, 3.2rem);
    box-shadow: 0 24px 65px rgba(27, 49, 63, 0.09);
    margin-left: -4.2rem;
    margin-top: 0.5rem;
    position: relative;
    z-index: 10;
}}

.ds-badge {{
    display: inline-block;
    background: #E2F0EC;
    color: var(--teal);
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.42rem 1rem;
    border-radius: 999px;
    margin-bottom: 1.25rem;
}}
.ds-hero-title {{
    font-size: clamp(2.1rem, 3.5vw, 3.25rem);
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.025em;
    color: var(--navy);
    margin: 0 0 1.25rem 0;
}}
.ds-hero-title .accent {{
    color: var(--coral);
}}
.ds-hero-desc {{
    font-size: 1.03rem;
    line-height: 1.68;
    color: var(--muted);
    margin: 0 0 1.7rem 0;
    max-width: 32rem;
    text-align: justify;
    text-justify: inter-word;
}}
.ds-hero-note {{
    font-size: 0.82rem;
    line-height: 1.5;
    color: #6C7E8B;
    margin-top: 0.9rem;
}}

/* Teal CTA Pill */
.st-key-hero_cta button,
.st-key-services_cta button,
.st-key-scope_cta button {{
    background-color: var(--teal) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 0.75rem 2.1rem !important;
    font-weight: 700 !important;
    box-shadow: 0 10px 24px rgba(20, 123, 119, 0.25) !important;
    transition: transform 0.15s ease, background-color 0.15s ease !important;
}}
.st-key-hero_cta button p,
.st-key-services_cta button p,
.st-key-scope_cta button p {{
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
}}
.st-key-hero_cta button:hover,
.st-key-services_cta button:hover,
.st-key-scope_cta button:hover {{
    background-color: var(--teal-hover) !important;
    transform: translateY(-1px);
}}

/* -------------------- SERVICES SECTION -------------------- */
.st-key-services_section {{
    background: #FFFFFF;
    padding: clamp(3.2rem, 5.5vw, 5rem) clamp(1.2rem, 5vw, 4.5rem);
}}
.ds-section-center {{
    text-align: center;
    max-width: 44rem;
    margin: 0 auto 2.8rem auto;
}}
.ds-eyebrow {{
    color: var(--coral);
    font-size: 0.82rem;
    font-weight: 800;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 0.55rem;
}}
.ds-section-title {{
    font-size: clamp(1.8rem, 2.8vw, 2.55rem);
    font-weight: 800;
    color: var(--navy);
    letter-spacing: -0.02em;
    line-height: 1.18;
    margin: 0 0 0.9rem 0;
}}
.ds-section-subtitle {{
    color: var(--muted);
    font-size: 1.02rem;
    line-height: 1.65;
    margin: 0;
}}
.ds-feature-card {{
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 1.85rem 1.5rem;
    height: 100%;
    transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}}
.ds-feature-card:hover {{
    transform: translateY(-4px);
    box-shadow: 0 16px 36px rgba(27, 49, 63, 0.08);
    border-color: rgba(20, 123, 119, 0.35);
}}
.ds-icon-circle {{
    width: 50px;
    height: 50px;
    border-radius: 14px;
    background: var(--sage);
    color: var(--teal);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 1.2rem;
    font-size: 1.35rem;
}}
.ds-feature-card h4 {{
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--navy);
    margin: 0 0 0.55rem 0;
}}
.ds-feature-card p {{
    font-size: 0.92rem;
    line-height: 1.6;
    color: var(--muted);
    margin: 0;
}}

/* -------------------- DARK SCOPE SECTION -------------------- */
.st-key-scope_section {{
    background: radial-gradient(circle at 88% 12%, rgba(20, 123, 119, 0.36) 0%, rgba(27, 49, 63, 1) 46%);
    background-color: var(--navy);
    padding: clamp(3.5rem, 6vw, 5.2rem) clamp(1.2rem, 5vw, 4.5rem);
    color: #FFFFFF;
}}
.ds-dark-title {{
    font-size: clamp(1.8rem, 2.9vw, 2.6rem);
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    line-height: 1.15;
    margin: 0.45rem 0 1.2rem 0;
}}
.ds-dark-text {{
    color: rgba(255, 255, 255, 0.8);
    font-size: 1rem;
    line-height: 1.7;
    margin-bottom: 1rem;
    max-width: 34rem;
}}
.ds-glass-card {{
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 24px;
    padding: 2.2rem 2.2rem;
    backdrop-filter: blur(8px);
}}
.ds-glass-card h4 {{
    color: #FFFFFF;
    font-size: 1.32rem;
    font-weight: 700;
    margin: 0 0 1.35rem 0;
}}
.ds-glass-item {{
    display: flex;
    align-items: flex-start;
    gap: 0.9rem;
    margin-bottom: 1rem;
    color: rgba(255, 255, 255, 0.9);
    font-size: 0.98rem;
    line-height: 1.5;
}}
.ds-glass-item:last-child {{
    margin-bottom: 0;
}}
.ds-dot-wrap {{
    width: 28px;
    height: 28px;
    border-radius: 999px;
    background: rgba(220, 118, 88, 0.22);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 0.1rem;
}}
.ds-dot {{
    width: 10px;
    height: 10px;
    border-radius: 999px;
    background: var(--coral);
}}

/* -------------------- INNER PAGE CONTAINER -------------------- */
.st-key-inner_page {{
    background: #F7FAFA;
    padding: 2.2rem clamp(1.2rem, 5vw, 4.5rem) 4rem;
    min-height: 75vh;
}}
.ds-inner-card {{
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 1.5rem 1.7rem;
    box-shadow: 0 6px 20px rgba(27, 49, 63, 0.04);
    margin-bottom: 1rem;
}}
.ds-metric-box {{
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 1.25rem 1.3rem;
    text-align: center;
}}
.ds-metric-val {{
    font-size: 1.75rem;
    font-weight: 800;
    color: var(--teal);
    line-height: 1.15;
}}
.ds-metric-label {{
    font-size: 0.85rem;
    color: var(--muted);
    margin-top: 0.25rem;
}}
.ds-pipeline-step {{
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-top: 4px solid var(--teal);
    border-radius: 16px;
    padding: 1.25rem 1rem;
    text-align: center;
    height: 100%;
}}
.ds-pipeline-num {{
    display: inline-block;
    background: var(--sage);
    color: var(--teal);
    font-weight: 800;
    font-size: 0.78rem;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.65rem;
}}
.ds-pipeline-step h5 {{
    color: var(--navy);
    font-size: 0.96rem;
    font-weight: 700;
    margin: 0 0 0.4rem 0;
}}
.ds-pipeline-step p {{
    color: var(--muted);
    font-size: 0.84rem;
    line-height: 1.5;
    margin: 0;
}}
.ds-rank-badge {{
    display: inline-block;
    background: var(--navy);
    color: #FFFFFF;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    margin-bottom: 0.4rem;
}}
.ds-sim-bar-bg {{
    width: 100%;
    height: 8px;
    background: #E6EFEF;
    border-radius: 999px;
    overflow: hidden;
    margin: 0.45rem 0 0.5rem 0;
}}
.ds-sim-bar-fill {{
    height: 100%;
    background: linear-gradient(90deg, #147B77 0%, #2AA09B 100%);
    border-radius: 999px;
}}
.ds-notice-banner {{
    background: #FFF8F1;
    border: 1px solid #F3D9C9;
    color: #8A432C;
    border-radius: 14px;
    padding: 0.85rem 1.1rem;
    font-size: 0.88rem;
    line-height: 1.55;
    margin-top: 1rem;
}}

/* -------------------- HALAMAN PENCARIAN (TERTATA & DRAG-DROP) -------------------- */
.st-key-search_wrap {{
    max-width: 1120px !important;
    margin: 0 auto !important;
    width: 100% !important;
}}
.st-key-search_panel {{
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 22px;
    padding: 1.75rem 2rem 1.4rem;
    box-shadow: 0 10px 30px rgba(27, 49, 63, 0.05);
    margin-bottom: 1.5rem;
}}
.st-key-search_panel label[data-testid="stWidgetLabel"] p {{
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    color: var(--navy) !important;
}}
.ds-search-divider {{
    border: none;
    border-top: 1px solid #E8EEF0;
    margin: 0.65rem 0 1.25rem 0;
}}

/* Dropzone drag & drop */
.st-key-search_panel [data-testid="stFileUploader"] {{
    margin-top: 0.1rem;
}}
.st-key-search_panel [data-testid="stFileUploaderDropzone"] {{
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    gap: 0.7rem !important;
    min-height: 195px !important;
    padding: 2rem 1.5rem !important;
    background: #F4F9F8 !important;
    border: 2px dashed rgba(20, 123, 119, 0.45) !important;
    border-radius: 18px !important;
    transition: border-color 0.18s ease, background-color 0.18s ease !important;
}}
.st-key-search_panel [data-testid="stFileUploaderDropzone"]::before {{
    content: "Tarik & letakkan foto dermatoskopi di sini";
    display: block;
    font-size: 1.05rem;
    font-weight: 700;
    color: #1B313F;
    pointer-events: none;
}}
.st-key-search_panel [data-testid="stFileUploaderDropzone"]:hover {{
    background: #EAF4F2 !important;
    border-color: #147B77 !important;
}}
.st-key-search_panel [data-testid="stFileUploaderDropzone"] > div {{
    display: flex !important;
    flex-wrap: wrap !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.65rem !important;
    text-align: center !important;
}}
.st-key-search_panel [data-testid="stFileUploaderDropzoneInstructions"] {{
    text-align: center !important;
    margin: 0 !important;
}}
.st-key-search_panel [data-testid="stFileUploaderDropzone"] small {{
    color: #647683 !important;
    font-size: 0.84rem !important;
}}
.st-key-search_panel [data-testid="stFileUploaderDropzone"] button {{
    background-color: #147B77 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 0.5rem 1.6rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    box-shadow: 0 6px 14px rgba(20, 123, 119, 0.2) !important;
    transition: background-color 0.15s ease, transform 0.15s ease !important;
}}
.st-key-search_panel [data-testid="stFileUploaderDropzone"] button:hover {{
    background-color: #0F6360 !important;
    transform: translateY(-1px);
}}
.st-key-search_panel [data-testid="stFileUploaderDropzone"] button span,
.st-key-search_panel [data-testid="stFileUploaderDropzone"] button p {{
    color: #FFFFFF !important;
}}

/* Info strip halus di bagian bawah kartu */
.ds-upload-meta {{
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    align-items: center;
    gap: 0.6rem 1rem;
    margin-top: 1.15rem;
    padding-top: 0.95rem;
    border-top: 1px solid #EDF2F3;
    font-size: 0.83rem;
    color: #5C6F7C;
}}
.ds-upload-meta .sep {{
    color: #C4D0D5;
}}

/* -------------------- FOOTER -------------------- */
.ds-footer {{
    background: #FFFFFF;
    border-top: 1px solid var(--border);
    padding: 1.5rem clamp(1.2rem, 5vw, 4.5rem);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    font-size: 0.86rem;
    color: var(--muted);
}}
.ds-footer a {{
    color: var(--teal);
    text-decoration: none;
    font-weight: 600;
}}
.ds-footer a:hover {{
    text-decoration: underline;
}}

/* -------------------- RESPONSIVE -------------------- */
@media (max-width: 900px) {{
    .st-key-hero_section {{
        background: linear-gradient(180deg, #E2F0EC 0%, #E2F0EC 48%, #FFFFFF 48%, #FFFFFF 100%);
    }}
    .st-key-hero_card {{
        margin-left: 0 !important;
        margin-top: 1.2rem !important;
        padding: 1.8rem 1.4rem !important;
    }}
    .ds-hero-desc {{
        text-align: left;
    }}
    .st-key-header_cta button {{
        float: none;
        width: 100% !important;
    }}
}}

@media (max-width: 768px) {{
    .st-key-search_panel {{
        padding: 1.25rem 1.1rem;
    }}
    .st-key-search_panel [data-testid="stFileUploaderDropzone"] {{
        min-height: 165px !important;
        padding: 1.5rem 1rem !important;
    }}
}}
</style>
"""
    )


# ==============================================================================
# MODEL & DATABASE (LAZY LOAD — HANYA DIPANGGIL DI HALAMAN PENCARIAN / CARA KERJA)
# ==============================================================================
@st.cache_resource(show_spinner="Memuat model ekstraksi fitur MobileNetV2...")
def load_model():
    from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2

    return MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3),
    )


@st.cache_resource(show_spinner="Memuat indeks vektor fitur...")
def load_database():
    if NPZ_PATH.exists():
        data = np.load(NPZ_PATH, allow_pickle=False)
        filenames = data["filenames"].tolist()
        features = data["features"].astype(np.float32)
    elif PKL_PATH.exists():
        with open(PKL_PATH, "rb") as f:
            raw_db = pickle.load(f)
        filenames = [item["filename"] for item in raw_db]
        features = np.vstack([item["features"] for item in raw_db]).astype(np.float32)
    else:
        return None, None

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-10, norms)
    return filenames, features / norms


@st.cache_resource(show_spinner="Menyiapkan koleksi arsip thumbnail...")
def ensure_thumbnails() -> bool:
    if IMAGES_DIR.is_dir() and len(os.listdir(IMAGES_DIR)) > 100:
        return True
    if IMAGE_DIRS[1].is_dir():
        return True

    zip_url = DEFAULT_ZIP_URL
    try:
        if "IMAGES_ZIP_URL" in st.secrets:
            zip_url = st.secrets["IMAGES_ZIP_URL"]
    except Exception:
        pass

    if not zip_url:
        return False

    try:
        if not ZIP_PATH.exists():
            urllib.request.urlretrieve(zip_url, str(ZIP_PATH))
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(str(BASE_DIR))
        ZIP_PATH.unlink(missing_ok=True)
        return True
    except Exception as exc:
        st.warning(f"Thumbnail belum berhasil diunduh otomatis: {exc}")
        return False


def find_image_path(filename: str) -> str | None:
    for folder in IMAGE_DIRS:
        candidate = folder / filename
        if candidate.exists():
            return str(candidate)
    return None


def pil_to_data_uri(pil_img: Image.Image, max_size: int = 420, quality: int = 82) -> str:
    img = pil_img.convert("RGB").copy()
    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


@st.cache_data(show_spinner=False)
def path_to_data_uri(path: str | None, max_size: int = 420, quality: int = 82) -> str | None:
    if not path or not os.path.exists(path):
        return None
    with Image.open(path) as img:
        return pil_to_data_uri(img, max_size=max_size, quality=quality)


def extract_features_from_pil(pil_img: Image.Image, model) -> np.ndarray:
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    img = pil_img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    feat = model.predict(arr, verbose=0).flatten().astype(np.float32)
    norm = np.linalg.norm(feat)
    return feat / (norm if norm != 0 else 1e-10)


def retrieve_top_k(query_feat: np.ndarray, filenames: list[str], db_norm: np.ndarray, top_k: int = 5):
    similarities = np.dot(db_norm, query_feat)
    distances = 1.0 - similarities
    top_indices = np.argsort(distances)[:top_k]
    return [
        {
            "filename": filenames[idx],
            "distance": float(distances[idx]),
            "similarity": float(np.clip(similarities[idx], 0.0, 1.0)),
        }
        for idx in top_indices
    ]


# ==============================================================================
# KOMPONEN GLOBAL: HEADER & FOOTER
# ==============================================================================
def render_header():
    with st.container(key="header_bar"):
        c_logo, c_nav1, c_nav2, c_nav3, c_cta = st.columns([2.2, 0.9, 1.05, 0.9, 1.35], vertical_alignment="center")
        with c_logo:
            st.html(
                f"""
<div class="ds-brand">
    {get_logo_html(38)}
    <div class="ds-wordmark"><strong>{APP_NAME_LEFT}</strong><span>{APP_NAME_RIGHT}</span></div>
</div>
"""
            )
        with c_nav1:
            st.button("Beranda", key="nav_beranda", on_click=go_to, args=("Beranda",))
        with c_nav2:
            st.button("Cara Kerja", key="nav_cara_kerja", on_click=go_to, args=("Cara Kerja",))
        with c_nav3:
            st.button("Tentang", key="nav_tentang", on_click=go_to, args=("Tentang",))
        with c_cta:
            st.button("Mulai Cari", key="header_cta", on_click=go_to, args=("Pencarian",))


def render_footer():
    st.html(
        f"""
<footer class="ds-footer">
    <div><strong>DERMASEEK</strong> &middot; Referensi Visual Dermatoskopi &middot; Prototipe Akademik (Non-Medis)</div>
    <div>
        <a href="{CODE_OCEAN_URL}" target="_blank">Code Ocean</a>
        &nbsp;&middot;&nbsp;
        <a href="{GITHUB_REPO_URL}" target="_blank">GitHub</a>
    </div>
</footer>
"""
    )


# ==============================================================================
# HALAMAN 1: BERANDA (TANPA MENYEBUT NAMA MODEL & DATASET)
# ==============================================================================
def render_home():
    hero_uri = read_asset_data_uri(HERO_CANDIDATES)
    if hero_uri:
        photo_html = f'<img src="{hero_uri}" alt="Pemeriksaan dermatoskopi" class="ds-hero-photo" />'
    else:
        photo_html = """
<div class="ds-hero-photo-wrap-inner ds-hero-placeholder">
    <div style="font-size:2rem;margin-bottom:0.6rem;">🔬</div>
    <strong>Foto Utama Belum Ditempatkan</strong>
    <span style="font-size:0.86rem;color:#526573;margin-top:0.4rem;">
        Simpan foto dermatoskop pilihanmu sebagai <code>assets/hero.jpg</code>
    </span>
</div>
"""

    # Hero Section
    with st.container(key="hero_section"):
        col_photo, col_card = st.columns([1.08, 1.0], vertical_alignment="center")
        with col_photo:
            st.html(
                f"""
<div class="ds-hero-photo-wrap">
    <div class="ds-hero-arc"></div>
    {photo_html}
</div>
"""
            )
        with col_card:
            with st.container(key="hero_card"):
                st.html(
                    """
<div class="ds-badge">Referensi Visual Dermatoskopi</div>
<h1 class="ds-hero-title">Temukan Kasus<br/><span class="accent">Lesi Kulit Serupa</span><br/>Dengan Mudah</h1>
<p class="ds-hero-desc">
    Unggah foto dermatoskopi untuk menelusuri ribuan arsip kasus dengan kemiripan visual terdekat sebagai bahan kajian dan edukasi.
</p>
"""
                )
                st.button("Mulai Pencarian", key="hero_cta", on_click=go_to, args=("Pencarian",))
                st.html(
                    """
<div class="ds-hero-note">
    Sebagai referensi visual dan edukasi; bukan pengganti diagnosis tenaga medis profesional.
</div>
"""
                )

    # Services Section (4 kartu)
    with st.container(key="services_section"):
        st.html(
            """
<div class="ds-section-center">
    <div class="ds-eyebrow">Layanan Utama</div>
    <h2 class="ds-section-title">Dukungan Kajian Visual Terstruktur</h2>
    <p class="ds-section-subtitle">
        Dirancang untuk mempermudah penelusuran perbandingan kasus dermatoskopi secara cepat, rapi, dan mudah dipahami dalam satu tempat.
    </p>
</div>
"""
        )

        features = [
            ("🔎", "Pencarian Kemiripan", "Telusuri arsip kasus dengan pola visual terdekat cukup dari satu unggahan foto dermatoskopi."),
            ("🖼️", "Perbandingan Berdampingan", "Amati kesamaan warna, tepi, serta tekstur antara foto uji dan kasus rujukan secara langsung."),
            ("📄", "Ekspor Ringkasan", "Unduh daftar peringkat dan skor kemiripan dalam format CSV untuk dokumentasi kajian maupun laporan."),
            ("🛡️", "Cepat & Privat", "Proses pencarian berlangsung langsung di memori tanpa menyimpan foto yang Anda unggah secara permanen."),
        ]
        cols = st.columns(4, gap="medium")
        for col, (feat_icon, title, desc) in zip(cols, features):
            with col:
                st.html(
                    f"""
<div class="ds-feature-card">
    <div class="ds-icon-circle">{feat_icon}</div>
    <h4>{title}</h4>
    <p>{desc}</p>
</div>
"""
                )

        st.html("<div style='height:2.2rem;'></div>")
        _, c_btn, _ = st.columns([1.4, 0.8, 1.4])
        with c_btn:
            st.button("Mulai Pencarian", key="services_cta", on_click=go_to, args=("Pencarian",), use_container_width=True)

    # Dark Scope Section
    with st.container(key="scope_section"):
        c_left, c_right = st.columns([1.1, 1.0], gap="large", vertical_alignment="center")
        with c_left:
            st.html(
                """
<div class="ds-eyebrow">Ruang Lingkup Penggunaan</div>
<h2 class="ds-dark-title">Bukan Pengganti Pemeriksaan Klinis</h2>
<p class="ds-dark-text">
    Platform ini menghadirkan pendekatan penelusuran kemiripan gambar untuk membantu eksplorasi pola visual secara sistematis. Setiap hasil diurutkan berdasarkan kedekatan karakteristik citra, bukan kesimpulan diagnosis medis.
</p>
<p class="ds-dark-text">
    Untuk kebutuhan penilaian klinis maupun penanganan pasien, hasil penelusuran tetap harus disertai pemeriksaan langsung oleh tenaga medis profesional.
</p>
"""
            )
            st.button("Pelajari Cara Kerja", key="scope_cta", on_click=go_to, args=("Cara Kerja",))
        with c_right:
            st.html(
                """
<div class="ds-glass-card">
    <h4>Kapan platform ini tepat digunakan:</h4>
    <div class="ds-glass-item">
        <div class="ds-dot-wrap"><div class="ds-dot"></div></div>
        <span>Referensi visual awal untuk kajian dan pembelajaran dermatoskopi</span>
    </div>
    <div class="ds-glass-item">
        <div class="ds-dot-wrap"><div class="ds-dot"></div></div>
        <span>Membandingkan kemiripan pigmentasi dan tekstur antar kasus serupa</span>
    </div>
    <div class="ds-glass-item">
        <div class="ds-dot-wrap"><div class="ds-dot"></div></div>
        <span>Menyusun dokumentasi perbandingan kasus untuk keperluan riset</span>
    </div>
    <div class="ds-glass-item">
        <div class="ds-dot-wrap"><div class="ds-dot"></div></div>
        <span>Mendukung eksplorasi ribuan arsip kasus secara lebih terarah</span>
    </div>
</div>
"""
            )


# ==============================================================================
# HALAMAN 2: PENCARIAN (CORE CBIR WORKSPACE)
# ==============================================================================
def render_search():
    with st.container(key="inner_page"):
        with st.container(key="search_wrap"):
            st.html(
                """
<div style="margin-bottom:1.6rem;">
    <div class="ds-eyebrow">Ruang Pencarian</div>
    <h1 class="ds-section-title" style="margin-bottom:0.35rem;">Pencarian Kemiripan Citra</h1>
    <p class="ds-section-subtitle">Unggah foto dermatoskopi atau pilih sampel arsip untuk menemukan kasus dengan kemiripan visual terdekat.</p>
</div>
"""
            )

            filenames, db_norm = load_database()
            if filenames is None:
                st.error(
                    f"Indeks database tidak ditemukan. Pastikan `{NPZ_PATH.name}` atau `{PKL_PATH.name}` "
                    f"berada di folder yang sama dengan `app.py` ({BASE_DIR})."
                )
                return

            if st.session_state["selected_sample"] not in filenames:
                st.session_state["selected_sample"] = filenames[0]

            has_images = ensure_thumbnails()

            query_img = None
            query_label = ""

            # Satu kartu panel kontrol & input yang menyatu
            with st.container(key="search_panel"):
                ctrl_l, ctrl_r = st.columns([1.3, 1.0], gap="large", vertical_alignment="center")
                with ctrl_l:
                    input_mode = st.radio(
                        "Sumber Citra Query",
                        ["Unggah Gambar", "Pilih dari Dataset"],
                        horizontal=True,
                        key="input_mode",
                    )
                with ctrl_r:
                    top_k = st.slider("Jumlah hasil (Top-K)", min_value=1, max_value=12, value=5)

                st.html('<hr class="ds-search-divider" />')

                if input_mode == "Unggah Gambar":
                    uploaded = st.file_uploader(
                        "Unggah foto dermatoskopi",
                        type=["jpg", "jpeg", "png"],
                        label_visibility="collapsed",
                    )
                    if uploaded is not None:
                        with Image.open(uploaded) as raw_img:
                            query_img = raw_img.convert("RGB").copy()
                        query_label = uploaded.name
                else:
                    selected_name = st.selectbox(
                        "Pilih arsip citra HAM10000",
                        filenames,
                        key="selected_sample",
                    )
                    img_path = find_image_path(selected_name)
                    if img_path:
                        with Image.open(img_path) as raw_img:
                            query_img = raw_img.convert("RGB").copy()
                        query_label = selected_name
                    else:
                        st.warning(
                            f"Thumbnail `{selected_name}` belum tersedia di server. "
                            "Atur `IMAGES_ZIP_URL` di Streamlit Secrets atau gunakan mode **Unggah Gambar**."
                        )

                st.html(
                    """
<div class="ds-upload-meta">
    <span>• Diproses sementara di memori &amp; tidak disimpan</span>
    <span class="sep">&middot;</span>
    <span>• Format JPG, JPEG, PNG</span>
    <span class="sep">&middot;</span>
    <span>• Disesuaikan otomatis ke 224&times;224 piksel</span>
</div>
"""
                )

            # Reset perbandingan jika gambar query berubah atau dihapus
            if st.session_state.get("last_query_label") != query_label:
                st.session_state["compare_filename"] = None
                st.session_state["last_query_label"] = query_label

            if query_img is None:
                return

            safe_query_label = html.escape(query_label)

            # Eksekusi ekstraksi fitur & retrieval
            model = load_model()
            t0 = time.perf_counter()
            with st.spinner("Mengekstrak fitur visual dan mencari arsip paling mirip..."):
                query_feat = extract_features_from_pil(query_img, model)
                results = retrieve_top_k(query_feat, filenames, db_norm, top_k=top_k)
            elapsed = time.perf_counter() - t0

            # Ringkasan hasil
            with st.container(border=True):
                q_col, info_col = st.columns([1.0, 2.2], gap="large", vertical_alignment="center")
                with q_col:
                    query_uri = pil_to_data_uri(query_img, max_size=480)
                    st.html(
                        f"""
<div style="font-size:0.9rem;font-weight:700;color:#1B313F;margin-bottom:0.45rem;">Citra Query</div>
<img src="{query_uri}" alt="{safe_query_label}"
     style="width:100%;max-height:240px;object-fit:cover;border-radius:14px;border:1px solid #E2E9EC;display:block;" />
<div style="font-size:0.8rem;color:#526573;text-align:center;margin-top:0.35rem;">{safe_query_label}</div>
"""
                    )
                with info_col:
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        st.html(
                            f'<div class="ds-metric-box"><div class="ds-metric-val">{len(filenames):,}</div><div class="ds-metric-label">Total Arsip Terindeks</div></div>'
                        )
                    with m2:
                        st.html(
                            f'<div class="ds-metric-box"><div class="ds-metric-val">{results[0]["similarity"]*100:.1f}%</div><div class="ds-metric-label">Kemiripan Tertinggi</div></div>'
                        )
                    with m3:
                        st.html(
                            f'<div class="ds-metric-box"><div class="ds-metric-val">{elapsed:.2f} dtk</div><div class="ds-metric-label">Waktu Pencarian</div></div>'
                        )

                    st.html(
                        '<div class="ds-notice-banner"><strong>Catatan:</strong> Hasil disusun berdasarkan kedekatan pola visual citra sebagai referensi edukasi, bukan alat diagnosis penyakit kulit.</div>'
                    )

            st.html("<div style='height:1.1rem;'></div>")

            # 3 Tab Hasil
            tab_grid, tab_table, tab_chart = st.tabs(["Grid Visual", "Tabel Skor", "Grafik Skor"])

            with tab_grid:
                if not has_images:
                    st.info(
                        "File thumbnail belum tersedia di server. Daftar peringkat lengkap tetap bisa dilihat pada tab **Tabel Skor** dan **Grafik Skor**."
                    )

                cols_per_row = min(top_k, 5)
                for start in range(0, len(results), cols_per_row):
                    row_cols = st.columns(cols_per_row, gap="medium")
                    for offset, col in enumerate(row_cols):
                        idx = start + offset
                        if idx >= len(results):
                            break
                        res = results[idx]
                        sim_pct = res["similarity"] * 100
                        safe_fname = html.escape(res["filename"])
                        with col:
                            res_path = find_image_path(res["filename"])
                            res_uri = path_to_data_uri(res_path, max_size=360)
                            if res_uri:
                                img_html = (
                                    f'<img src="{res_uri}" alt="{safe_fname}" '
                                    f'style="width:100%;aspect-ratio:4/3;object-fit:cover;border-radius:12px;'
                                    f'border:1px solid #E2E9EC;display:block;margin-bottom:0.45rem;" />'
                                )
                            else:
                                img_html = (
                                    '<div style="width:100%;aspect-ratio:4/3;background:#EEF4F3;'
                                    'border:1px dashed #B9CECA;border-radius:12px;display:flex;'
                                    'align-items:center;justify-content:center;color:#526573;'
                                    'font-size:0.78rem;margin-bottom:0.45rem;">Thumbnail tidak tersedia</div>'
                                )

                            st.html(
                                f"""
<span class="ds-rank-badge">Rank #{idx + 1}</span>
{img_html}
<div style="font-size:0.86rem;font-weight:700;color:#1B313F;margin-top:0.2rem;">{safe_fname}</div>
<div class="ds-sim-bar-bg"><div class="ds-sim-bar-fill" style="width:{sim_pct:.1f}%;"></div></div>
<div style="font-size:0.8rem;color:#526573;margin-bottom:0.45rem;">
    Kemiripan: <strong>{sim_pct:.1f}%</strong> &middot; d = <code>{res["distance"]:.3f}</code>
</div>
"""
                            )
                            if st.button("Bandingkan", key=f"cmp_{idx}_{res['filename']}", use_container_width=True):
                                st.session_state["compare_filename"] = res["filename"]

            with tab_table:
                rows = [
                    {
                        "Rank": i + 1,
                        "Filename": r["filename"],
                        "Cosine Distance": round(r["distance"], 4),
                        "Cosine Similarity (%)": round(r["similarity"] * 100, 2),
                    }
                    for i, r in enumerate(results)
                ]
                st.dataframe(rows, hide_index=True, use_container_width=True)

                csv_buf = StringIO()
                writer = csv.writer(csv_buf)
                writer.writerow(["Rank", "Filename", "Cosine Distance", "Cosine Similarity (%)"])
                for r in rows:
                    writer.writerow([r["Rank"], r["Filename"], r["Cosine Distance"], r["Cosine Similarity (%)"]])
                st.download_button(
                    label="Unduh Hasil (CSV)",
                    data=csv_buf.getvalue().encode("utf-8"),
                    file_name=f"dermaseek_top{top_k}.csv",
                    mime="text/csv",
                    key="download_csv",
                )

            with tab_chart:
                chart_rows_html = ""
                for i, r in enumerate(results):
                    pct = r["similarity"] * 100
                    bar_color = "#DC7658" if i == 0 else "#147B77"
                    safe_bar_name = html.escape(r["filename"])
                    chart_rows_html += f"""
<div style="display:flex;align-items:center;gap:0.9rem;margin-bottom:0.75rem;">
    <div style="width:155px;font-size:0.86rem;font-weight:600;color:#1B313F;flex-shrink:0;">
        #{i + 1} &middot; {safe_bar_name}
    </div>
    <div style="flex:1;height:18px;background:#E9F1F1;border-radius:999px;overflow:hidden;">
        <div style="width:{pct:.1f}%;height:100%;background:{bar_color};border-radius:999px;"></div>
    </div>
    <div style="width:60px;text-align:right;font-size:0.86rem;font-weight:700;color:#1B313F;flex-shrink:0;">
        {pct:.1f}%
    </div>
</div>
"""
                st.html(
                    f"""
<div class="ds-inner-card">
    <h4 style="margin:0 0 1.1rem 0;color:#1B313F;">Perbandingan Skor Kemiripan (Top-{top_k})</h4>
    {chart_rows_html}
</div>
"""
                )

            # Panel Perbandingan Berdampingan
            cmp_name = st.session_state.get("compare_filename")
            selected_res = next((r for r in results if r["filename"] == cmp_name), None)
            if selected_res:
                safe_cmp_name = html.escape(selected_res["filename"])
                st.html("<div style='height:1.1rem;'></div>")
                with st.container(border=True):
                    st.markdown(f"#### Perbandingan Berdampingan: `{query_label}` vs `{selected_res['filename']}`")
                    cp1, cp2 = st.columns(2, gap="large")
                    with cp1:
                        q_cmp_uri = pil_to_data_uri(query_img, max_size=640)
                        st.html(
                            f"""
<img src="{q_cmp_uri}" alt="{safe_query_label}"
     style="width:100%;max-height:420px;object-fit:contain;background:#F4F8F7;border-radius:14px;border:1px solid #E2E9EC;display:block;" />
<div style="font-size:0.82rem;color:#526573;text-align:center;margin-top:0.4rem;">Query: {safe_query_label}</div>
"""
                        )
                    with cp2:
                        c_path = find_image_path(selected_res["filename"])
                        c_uri = path_to_data_uri(c_path, max_size=640)
                        if c_uri:
                            st.html(
                                f"""
<img src="{c_uri}" alt="{safe_cmp_name}"
     style="width:100%;max-height:420px;object-fit:contain;background:#F4F8F7;border-radius:14px;border:1px solid #E2E9EC;display:block;" />
<div style="font-size:0.82rem;color:#526573;text-align:center;margin-top:0.4rem;">
    Kandidat: {safe_cmp_name} | Kemiripan: {selected_res['similarity']*100:.2f}% | Jarak: {selected_res['distance']:.4f}
</div>
"""
                            )
                        else:
                            st.info("File thumbnail kandidat belum tersedia secara lokal.")


# ==============================================================================
# HALAMAN 3: CARA KERJA (METODOLOGI, DATASET & EVALUASI)
# ==============================================================================
def render_how_it_works():
    with st.container(key="inner_page"):
        st.html(
            """
<div class="ds-section-center" style="margin-bottom:2.2rem;">
    <div class="ds-eyebrow">Metodologi &amp; Teknis</div>
    <h1 class="ds-section-title">Bagaimana DERMASEEK Bekerja?</h1>
    <p class="ds-section-subtitle">
        Sistem menggunakan pendekatan <em>Content-Based Image Retrieval</em> (CBIR) untuk membandingkan kemiripan representasi visual antar citra dermatoskopi.
    </p>
</div>
"""
        )

        # 5 Tahap Pipeline
        steps = [
            ("Tahap 1", "Input Citra", "Foto dermatoskopi diunggah pengguna atau dipilih dari arsip koleksi HAM10000."),
            ("Tahap 2", "Praproses", "Citra diubah ke format RGB, di-resize menjadi 224×224 piksel, dan dinormalisasi sesuai standar MobileNetV2."),
            ("Tahap 3", "Ekstraksi Fitur", "MobileNetV2 (bobot ImageNet, Global Average Pooling) mengubah citra menjadi vektor 1.280 dimensi."),
            ("Tahap 4", "Pengukuran Jarak", "Seluruh vektor dinormalisasi L2 sehingga Cosine Similarity dihitung cepat melalui dot product matriks."),
            ("Tahap 5", "Pemeringkatan", "Hasil diurutkan dari jarak terkecil ke terbesar untuk menampilkan daftar kasus Top-K paling mirip."),
        ]
        p_cols = st.columns(5, gap="small")
        for col, (tag, title, desc) in zip(p_cols, steps):
            with col:
                st.html(
                    f"""
<div class="ds-pipeline-step">
    <div class="ds-pipeline-num">{tag}</div>
    <h5>{title}</h5>
    <p>{desc}</p>
</div>
"""
                )

        st.html("<div style='height:2rem;'></div>")

        # Rumus Cosine & Penafsiran
        col_eq, col_info = st.columns(2, gap="large")
        with col_eq:
            with st.container(border=True):
                st.markdown("#### Rumus Kemiripan Vektor (Cosine)")
                st.latex(r"\text{Cosine Similarity} = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\| \, \|\mathbf{d}\|}")
                st.latex(r"\text{Cosine Distance} = 1 - \text{Cosine Similarity}")
                st.caption(
                    "Vektor query q dan vektor database d masing-masing berdimensi 1.280. "
                    "Normalisasi L2 di awal membuat pencarian terhadap 10.015 citra berjalan instan."
                )
        with col_info:
            st.html(
                """
<div class="ds-inner-card" style="height:100%;">
    <h4 style="color:#1B313F;margin:0 0 0.85rem 0;">Cara Membaca Skor</h4>
    <p style="color:#526573;font-size:0.93rem;line-height:1.65;margin:0 0 0.7rem 0;">
        <strong>Mendekati 100% (d mendekati 0):</strong> Arah vektor fitur sangat serupa—menunjukkan kemiripan kuat pada tekstur, batas bentuk, dan dominasi warna lesi.
    </p>
    <p style="color:#526573;font-size:0.93rem;line-height:1.65;margin:0 0 0.7rem 0;">
        <strong>Skor menengah:</strong> Terdapat kemiripan sebagian, misalnya pada corak latar kulit atau pola kontras tepi lesi.
    </p>
    <p style="color:#526573;font-size:0.93rem;line-height:1.65;margin:0;">
        <strong>Batasan visual:</strong> Pencahayaan berbeda, bayangan rambut, atau sudut pengambilan gambar dapat memengaruhi peringkat hasil.
    </p>
</div>
"""
            )

        st.html("<div style='height:1.8rem;'></div>")

        # Koleksi Dataset HAM10000 & Optimasi
        st.html('<h3 style="color:#1B313F;margin:0 0 1rem 0;">Koleksi Dataset HAM10000 &amp; Optimasi Aset</h3>')
        d1, d2, d3, d4 = st.columns(4)
        stats = [
            ("10.015", "Citra Dermatoskopi HAM10000"),
            ("1.280", "Dimensi Vektor Fitur"),
            ("18,05 MB", "Indeks Terkompresi (.npz float16)"),
            ("47,68 MB", "Arsip Thumbnail 224×224"),
        ]
        for col, (val, label) in zip((d1, d2, d3, d4), stats):
            with col:
                st.html(
                    f'<div class="ds-metric-box"><div class="ds-metric-val">{val}</div><div class="ds-metric-label">{label}</div></div>'
                )

        st.html(
            """
<div class="ds-notice-banner" style="margin-top:1.5rem;">
    <strong>Keterangan Akademik:</strong> Seluruh pengujian reproduksibilitas notebook ekstraksi dan indeksisasi disimpan pada Compute Capsule Code Ocean agar proses penelitian dapat diverifikasi ulang.
</div>
"""
        )


# ==============================================================================
# HALAMAN 4: TENTANG (PROFIL, TEKNOLOGI, FAQ & DISCLAIMER)
# ==============================================================================
def render_about():
    with st.container(key="inner_page"):
        st.html(
            """
<div style="margin-bottom:2rem;">
    <div class="ds-eyebrow">Profil Proyek</div>
    <h1 class="ds-section-title" style="margin-bottom:0.4rem;">Tentang DERMASEEK</h1>
    <p class="ds-section-subtitle">
        Prototipe sistem temu kembali citra lesi kulit berbasis konten yang dikembangkan untuk keperluan mata kuliah <em>Image Retrieval</em>.
    </p>
</div>
"""
        )

        col_proj, col_stack = st.columns([1.2, 1.0], gap="large")
        with col_proj:
            authors_html = ""
            for i, a in enumerate(PROJECT_AUTHORS):
                parts = [p for p in a["nama"].strip().split() if p]
                initials = (
                    (parts[0][0] + parts[1][0]).upper()
                    if len(parts) >= 2
                    else (parts[0][:2].upper() if parts else "?")
                )
                row_style = (
                    "padding:0.75rem 0;border-bottom:1px solid #EDF2F3;"
                    if i < len(PROJECT_AUTHORS) - 1
                    else "padding:0.75rem 0 0.1rem 0;"
                )
                is_advisor = "Dosen" in a["peran"]
                avatar_bg = "#FFF1EC" if is_advisor else "#E2F0EC"
                avatar_fg = "#C65D3E" if is_advisor else "#147B77"

                authors_html += f"""
<div style="display:flex;align-items:center;gap:0.85rem;{row_style}">
    <div style="width:40px;height:40px;border-radius:12px;background:{avatar_bg};color:{avatar_fg};font-weight:800;font-size:0.86rem;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
        {html.escape(initials)}
    </div>
    <div style="min-width:0;">
        <div style="font-size:0.96rem;font-weight:700;color:#1B313F;line-height:1.3;">{html.escape(a["nama"])}</div>
        <div style="font-size:0.84rem;color:#526573;line-height:1.4;margin-top:0.1rem;">{html.escape(a["peran"])}</div>
    </div>
</div>
"""

            st.html(
                f"""
<div class="ds-inner-card">
    <h4 style="color:#1B313F;margin:0 0 0.25rem 0;">Tim Pengembang &amp; Institusi</h4>
    <div style="color:#526573;font-size:0.9rem;margin:0 0 0.2rem 0;padding-bottom:0.85rem;border-bottom:1px solid #E2E9EC;">
        {html.escape(INSTITUTION)}
    </div>
    <div>{authors_html}</div>
</div>
"""
            )

        with col_stack:
            pills = ["Python 3.11", "TensorFlow / Keras", "MobileNetV2", "NumPy", "Pillow", "Streamlit", "HAM10000"]
            pills_html = "".join(
                f'<span style="display:inline-block;background:#E2F0EC;color:#147B77;font-weight:700;font-size:0.84rem;padding:0.4rem 0.9rem;border-radius:999px;margin:0.25rem 0.25rem 0 0;">{p}</span>'
                for p in pills
            )
            st.html(
                f"""
<div class="ds-inner-card">
    <h4 style="color:#1B313F;margin:0 0 0.8rem 0;">Teknologi yang Digunakan</h4>
    <div>{pills_html}</div>
    <p style="color:#526573;font-size:0.9rem;margin:1rem 0 0 0;line-height:1.6;">
        Tautan reproduksibilitas tersedia di <a href="{CODE_OCEAN_URL}" target="_blank" style="color:#147B77;font-weight:600;">Code Ocean</a>
        dan <a href="{GITHUB_REPO_URL}" target="_blank" style="color:#147B77;font-weight:600;">GitHub</a>.
    </p>
</div>
"""
            )

        st.html('<h3 style="color:#1B313F;margin:1.6rem 0 0.8rem 0;">Pertanyaan Umum (FAQ)</h3>')
        with st.expander("Apakah web ini bisa mendiagnosis penyakit kulit?"):
            st.write(
                "Tidak. DERMASEEK hanya melakukan pencarian kemiripan visual antar citra dermatoskopi "
                "sebagai bahan kajian dan referensi akademik, bukan diagnosis klinis."
            )
        with st.expander("Apakah gambar yang saya unggah disimpan di server?"):
            st.write(
                "Tidak. Gambar unggahan hanya diproses sementara di memori untuk mengekstrak vektor fitur "
                "dan mencari kandidat paling mirip, kemudian hilang saat sesi berakhir."
            )
        with st.expander("Mengapa hasil pencarian kadang tampak berbeda warna atau kategori?"):
            st.write(
                "Kemiripan visual diukur dari kombinasi tekstur, bentuk tepi, serta pencahayaan gambar. "
                "Dua kasus berbeda bisa memiliki kemiripan pola permukaan atau warna kulit yang sangat dekat."
            )
        with st.expander("Berapa lama proses pencarian berlangsung?"):
            st.write(
                "Setelah model dimuat pertama kali pada sesi server, setiap pencarian pada 10.015 arsip "
                "citra biasanya selesai dalam hitungan kurang dari satu detik hingga beberapa detik."
            )

        st.html(
            """
<div class="ds-notice-banner" style="margin-top:1.4rem;">
    <strong>Disclaimer Etika &amp; Akademik:</strong> Seluruh fitur pada aplikasi ini ditujukan untuk keperluan pendidikan, pembelajaran, dan riset temu kembali citra menggunakan dataset publik HAM10000. Selalu konsultasikan kondisi kesehatan kulit kepada dokter atau tenaga medis profesional.
</div>
"""
        )


# ==============================================================================
# ENTRY POINT
# ==============================================================================
def main():
    init_state()
    inject_css()
    render_header()

    if PAGE_ICON_ERR:
        st.warning(PAGE_ICON_ERR)

    page = st.session_state["page"]
    if page == "Beranda":
        render_home()
    elif page == "Pencarian":
        render_search()
    elif page == "Cara Kerja":
        render_how_it_works()
    elif page == "Tentang":
        render_about()

    render_footer()


if __name__ == "__main__":
    main()