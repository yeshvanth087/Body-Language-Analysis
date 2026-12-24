"""Premium Midnight Plum + Royal Purple + Rose Gold design system.

Exact Colour Palette:
  - Main background:      #151219
  - Card background:      #211B27
  - Secondary background: #302438
  - Primary accent:       #A78BFA (Royal Purple)
  - Secondary accent:     #D6A06F (Rose Gold)
  - Highlight:            #E9A8B5 (Blush Rose Pink)
  - Success:              #70C69B (Sage Emerald)
  - Main text:            #FAF7FC
  - Secondary text:       #B8ACBF
  - Borders:              #403647
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

import streamlit as st

# Core palette tokens exported for charts and pages.
BG_MAIN = "#151219"
BG_CARD = "#211B27"
BG_SURFACE = "#302438"
ACCENT_PRIMARY = "#A78BFA"
ACCENT_PRIMARY_DEEP = "#6D28D9"
ACCENT_SECONDARY = "#D6A06F"  # Rose Gold
ACCENT_HIGHLIGHT = "#E9A8B5"  # Blush Rose Pink
COLOR_SUCCESS = "#70C69B"
COLOR_WARNING = "#D6A06F"
TEXT_MAIN = "#FAF7FC"
TEXT_MUTED = "#B8ACBF"
BORDER_COLOR = "#403647"

LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.svg"


def inject_design_system() -> None:
    """Inject Midnight Plum + Royal Purple + Rose Gold glassmorphic styling."""
    st.html(
        f"""
        <style>
        /* Ambient midnight plum & royal purple canvas */
        [data-testid="stAppViewContainer"] {{
            background:
                radial-gradient(880px 440px at 12% -6%, rgba(167, 139, 250, 0.14), transparent 62%),
                radial-gradient(760px 390px at 90% 4%, rgba(214, 160, 111, 0.10), transparent 58%),
                radial-gradient(640px 360px at 52% 96%, rgba(233, 168, 181, 0.06), transparent 65%),
                {BG_MAIN};
        }}

        [data-testid="stHeader"] {{
            background: rgba(21, 18, 25, 0.78);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border-bottom: 1px solid rgba(64, 54, 71, 0.70);
        }}

        /* Elegant dark charcoal-plum sidebar */
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #1B1522 0%, #151219 55%, #120E16 100%);
            border-right: 1px solid {BORDER_COLOR};
        }}

        [data-testid="stSidebar"] [role="radiogroup"] {{
            gap: 0.28rem;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] > label {{
            border-radius: 10px;
            padding: 0.56rem 0.85rem;
            border: 1px solid transparent;
            transition: background-color 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] > label:hover {{
            background: rgba(167, 139, 250, 0.10);
            border-color: rgba(167, 139, 250, 0.28);
        }}

        [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {{
            background: linear-gradient(90deg, rgba(167, 139, 250, 0.22) 0%, rgba(233, 168, 181, 0.09) 100%);
            border-color: rgba(167, 139, 250, 0.52);
            box-shadow: inset 3px 0 0 {ACCENT_PRIMARY}, 0 6px 20px rgba(167, 139, 250, 0.14);
        }}

        [data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child {{
            display: none;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] > label p {{
            font-weight: 500;
            font-size: 0.92rem;
            color: {TEXT_MUTED};
        }}

        [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p {{
            color: {TEXT_MAIN};
            font-weight: 600;
        }}

        /* Glass-effect card containers with soft shadows and gentle glow */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: linear-gradient(165deg, rgba(48, 36, 56, 0.42) 0%, rgba(33, 27, 39, 0.80) 100%);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(64, 54, 71, 0.90);
            border-radius: 16px;
            box-shadow: 0 12px 34px rgba(8, 5, 12, 0.40), inset 0 1px 0 rgba(233, 168, 181, 0.08);
            transition: border-color 200ms ease, box-shadow 200ms ease;
        }}

        [data-testid="stVerticalBlockBorderWrapper"]:hover {{
            border-color: rgba(167, 139, 250, 0.46);
            box-shadow: 0 16px 38px rgba(8, 5, 12, 0.50), 0 0 24px rgba(167, 139, 250, 0.10), inset 0 1px 0 rgba(233, 168, 181, 0.14);
        }}

        /* Elegant royal purple gradient primary buttons */
        button[kind="primary"] {{
            background: linear-gradient(135deg, #5B21B6 0%, #6D28D9 52%, #7C3AED 100%);
            border: 1px solid rgba(167, 139, 250, 0.50);
            color: #FAF7FC;
            font-weight: 600;
            box-shadow: 0 8px 24px rgba(124, 58, 237, 0.36), inset 0 1px 0 rgba(233, 168, 181, 0.22);
            transition: transform 150ms ease, box-shadow 180ms ease, filter 160ms ease;
        }}

        button[kind="primary"]:hover:not(:disabled) {{
            transform: translateY(-1px);
            box-shadow: 0 12px 30px rgba(167, 139, 250, 0.42), 0 0 18px rgba(233, 168, 181, 0.18);
            filter: brightness(1.06);
        }}

        /* Secondary & download buttons */
        button[kind="secondary"], [data-testid="stDownloadButton"] button {{
            background: linear-gradient(180deg, rgba(48, 36, 56, 0.85), rgba(33, 27, 39, 0.95));
            border: 1px solid {BORDER_COLOR};
            color: {TEXT_MAIN};
            transition: border-color 180ms ease, background-color 180ms ease, transform 130ms ease, box-shadow 180ms ease;
        }}

        button[kind="secondary"]:hover:not(:disabled), [data-testid="stDownloadButton"] button:hover:not(:disabled) {{
            border-color: rgba(214, 160, 111, 0.65);
            background: #3A2C44;
            box-shadow: 0 6px 18px rgba(214, 160, 111, 0.14);
            transform: translateY(-1px);
        }}

        /* Segmented controls & slider polish */
        [data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
            background: linear-gradient(135deg, rgba(167, 139, 250, 0.28), rgba(214, 160, 111, 0.16));
            border-color: rgba(167, 139, 250, 0.55);
            color: {TEXT_MAIN};
        }}

        /* Drag-and-drop upload dropzone */
        [data-testid="stFileUploaderDropzone"] {{
            background: linear-gradient(180deg, rgba(48, 36, 56, 0.50), rgba(33, 27, 39, 0.86));
            border: 1.5px dashed rgba(167, 139, 250, 0.55);
            border-radius: 16px;
            padding: 2.2rem 1.5rem;
            box-shadow: inset 0 1px 0 rgba(233, 168, 181, 0.08);
            transition: border-color 180ms ease, background-color 180ms ease, box-shadow 180ms ease;
        }}

        [data-testid="stFileUploaderDropzone"]:hover {{
            border-color: {ACCENT_SECONDARY};
            background: rgba(214, 160, 111, 0.08);
            box-shadow: 0 0 0 3px rgba(214, 160, 111, 0.12), 0 8px 24px rgba(167, 139, 250, 0.12);
        }}

        /* Glassmorphic hero banner */
        .ka-hero {{
            position: relative;
            overflow: hidden;
            background: linear-gradient(132deg, rgba(167, 139, 250, 0.18) 0%, rgba(33, 27, 39, 0.86) 44%, rgba(214, 160, 111, 0.14) 84%, rgba(233, 168, 181, 0.12) 100%);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid rgba(167, 139, 250, 0.34);
            border-radius: 20px;
            padding: 1.9rem 2.1rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 20px 46px rgba(7, 4, 12, 0.48), inset 0 1px 0 rgba(233, 168, 181, 0.16);
        }}

        .ka-eyebrow {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: {ACCENT_SECONDARY};
            background: rgba(214, 160, 111, 0.11);
            border: 1px solid rgba(214, 160, 111, 0.36);
            border-radius: 999px;
            padding: 0.24rem 0.74rem;
            margin-bottom: 0.85rem;
        }}

        .ka-hero-title {{
            font-size: clamp(1.55rem, 2.7vw, 2.25rem);
            font-weight: 800;
            line-height: 1.18;
            letter-spacing: -0.025em;
            color: {TEXT_MAIN};
            margin: 0 0 0.55rem 0;
        }}

        .ka-gradient-text {{
            background: linear-gradient(90deg, {ACCENT_PRIMARY} 0%, {ACCENT_HIGHLIGHT} 52%, {ACCENT_SECONDARY} 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        .ka-hero-sub {{
            color: {TEXT_MUTED};
            font-size: 0.96rem;
            line-height: 1.56;
            max-width: 790px;
            margin: 0;
        }}

        /* Glass KPI Cards with rose-gold highlight statistics */
        .ka-kpi {{
            background: linear-gradient(160deg, rgba(48, 36, 56, 0.50) 0%, rgba(33, 27, 39, 0.86) 100%);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid {BORDER_COLOR};
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            height: 100%;
            box-shadow: 0 10px 28px rgba(8, 5, 12, 0.38), inset 0 1px 0 rgba(233, 168, 181, 0.10);
            transition: transform 170ms ease, border-color 180ms ease, box-shadow 180ms ease;
        }}

        .ka-kpi:hover {{
            transform: translateY(-2px);
            border-color: rgba(214, 160, 111, 0.55);
            box-shadow: 0 14px 32px rgba(8, 5, 12, 0.46), 0 0 20px rgba(214, 160, 111, 0.10);
        }}

        .ka-kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            color: {TEXT_MUTED};
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.45rem;
        }}

        .ka-kpi-value {{
            font-size: 1.68rem;
            font-weight: 700;
            line-height: 1.2;
            color: {ACCENT_SECONDARY};
            font-variant-numeric: tabular-nums;
            text-shadow: 0 0 24px rgba(214, 160, 111, 0.16);
        }}

        .ka-kpi-sub {{
            font-size: 0.78rem;
            color: {TEXT_MUTED};
            margin-top: 0.36rem;
        }}

        .ka-dot {{
            display: inline-block;
            width: 7px;
            height: 7px;
            border-radius: 999px;
            margin-right: 0.38rem;
            vertical-align: middle;
        }}

        /* Glass capability cards */
        .ka-feature {{
            background: linear-gradient(165deg, rgba(48, 36, 56, 0.46) 0%, rgba(33, 27, 39, 0.84) 100%);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid {BORDER_COLOR};
            border-radius: 16px;
            padding: 1.32rem 1.38rem;
            height: 100%;
            box-shadow: 0 12px 30px rgba(8, 5, 12, 0.38), inset 0 1px 0 rgba(233, 168, 181, 0.09);
            transition: transform 180ms ease, border-color 200ms ease, box-shadow 200ms ease;
        }}

        .ka-feature:hover {{
            transform: translateY(-2px);
            border-color: rgba(233, 168, 181, 0.48);
            box-shadow: 0 16px 36px rgba(8, 5, 12, 0.48), 0 0 22px rgba(167, 139, 250, 0.12);
        }}

        .ka-pill {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.19rem 0.62rem;
            border-radius: 999px;
            border: 1px solid transparent;
            letter-spacing: 0.02em;
        }}

        .ka-pill-purple {{ color: #E9DFFE; background: rgba(167, 139, 250, 0.16); border-color: rgba(167, 139, 250, 0.42); }}
        .ka-pill-rose   {{ color: #F9E5D2; background: rgba(214, 160, 111, 0.16); border-color: rgba(214, 160, 111, 0.42); }}
        .ka-pill-pink   {{ color: #FCE1E6; background: rgba(233, 168, 181, 0.16); border-color: rgba(233, 168, 181, 0.42); }}
        .ka-pill-sage   {{ color: #D4F3E3; background: rgba(112, 198, 155, 0.16); border-color: rgba(112, 198, 155, 0.40); }}

        .ka-section-title {{
            font-size: 1.08rem;
            font-weight: 700;
            color: {TEXT_MAIN};
            letter-spacing: -0.01em;
            margin: 0.3rem 0 0.2rem 0;
        }}

        .ka-section-sub {{
            font-size: 0.85rem;
            color: {TEXT_MUTED};
            margin: 0 0 0.75rem 0;
        }}

        .ka-brand {{
            display: flex;
            align-items: center;
            gap: 0.72rem;
            padding: 0.3rem 0.2rem 0.9rem 0.2rem;
            border-bottom: 1px solid {BORDER_COLOR};
            margin-bottom: 0.75rem;
        }}

        .ka-brand-name {{
            font-size: 1.06rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {TEXT_MAIN};
            line-height: 1.15;
        }}

        .ka-brand-tag {{
            font-size: 0.7rem;
            font-weight: 600;
            color: {ACCENT_SECONDARY};
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }}

        .ka-disclaimer {{
            background: rgba(214, 160, 111, 0.09);
            border: 1px solid rgba(214, 160, 111, 0.34);
            border-left: 3px solid {ACCENT_SECONDARY};
            border-radius: 12px;
            padding: 0.78rem 1rem;
            color: #F4DFCC;
            font-size: 0.83rem;
            line-height: 1.48;
            margin: 0.65rem 0 1rem 0;
        }}

        .ka-hw-box {{
            background: linear-gradient(165deg, rgba(48, 36, 56, 0.48), rgba(33, 27, 39, 0.88));
            border: 1px solid {BORDER_COLOR};
            border-radius: 12px;
            padding: 0.78rem 0.88rem;
            margin-top: 0.4rem;
            box-shadow: 0 8px 20px rgba(8, 5, 12, 0.32);
        }}

        .ka-hw-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.79rem;
            color: {TEXT_MUTED};
            margin: 0.24rem 0;
        }}

        .ka-hw-val {{
            color: {TEXT_MAIN};
            font-family: 'JetBrains Mono', monospace;
            font-weight: 500;
            font-size: 0.76rem;
        }}

        .ka-report-banner {{
            background: linear-gradient(125deg, rgba(167, 139, 250, 0.18), rgba(33, 27, 39, 0.88) 54%, rgba(214, 160, 111, 0.14));
            backdrop-filter: blur(14px);
            border: 1px solid rgba(167, 139, 250, 0.32);
            border-radius: 16px;
            padding: 1.38rem 1.65rem;
            margin-bottom: 1rem;
            box-shadow: 0 14px 34px rgba(8, 5, 12, 0.40);
        }}

        /* Responsive breakpoints */
        @media (max-width: 900px) {{
            .ka-hero {{ padding: 1.3rem 1.25rem; }}
            .ka-kpi-value {{ font-size: 1.35rem; }}
            .ka-feature {{ padding: 1rem 1.05rem; }}
        }}

        @media (max-width: 640px) {{
            .ka-hero-title {{ font-size: 1.42rem; }}
            .ka-hero-sub {{ font-size: 0.88rem; }}
            [data-testid="stFileUploaderDropzone"] {{ padding: 1.4rem 0.9rem; }}
        }}
        </style>
        """
    )


def render_sidebar_brand() -> None:
    """Render the custom SVG brand mark and product name in the sidebar."""
    svg_markup = LOGO_PATH.read_text(encoding="utf-8") if LOGO_PATH.is_file() else ""
    st.html(
        f"""
        <div class="ka-brand">
          <div style="flex-shrink:0;width:40px;height:40px;">{svg_markup}</div>
          <div>
            <div class="ka-brand-name">Kinesis AI</div>
            <div class="ka-brand-tag">Body Language Suite</div>
          </div>
        </div>
        """
    )


def render_hero(eyebrow: str, title_prefix: str, gradient_word: str, subtitle: str) -> None:
    st.html(
        f"""
        <div class="ka-hero">
          <div class="ka-eyebrow">● {html.escape(eyebrow)}</div>
          <h1 class="ka-hero-title">{html.escape(title_prefix)} <span class="ka-gradient-text">{html.escape(gradient_word)}</span></h1>
          <p class="ka-hero-sub">{html.escape(subtitle)}</p>
        </div>
        """
    )


def render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.html(
        f"""
        <div style="margin-bottom:1.1rem;">
          <div class="ka-eyebrow">● {html.escape(eyebrow)}</div>
          <h1 style="font-size:clamp(1.4rem,2.2vw,1.85rem);font-weight:800;color:{TEXT_MAIN};margin:0 0 0.25rem 0;letter-spacing:-0.02em;">{html.escape(title)}</h1>
          <p style="font-size:0.9rem;color:{TEXT_MUTED};margin:0;">{html.escape(subtitle)}</p>
        </div>
        """
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str,
    dot_color: str = ACCENT_PRIMARY,
) -> None:
    st.html(
        f"""
        <div class="ka-kpi">
          <div class="ka-kpi-label"><span class="ka-dot" style="background:{dot_color};box-shadow:0 0 10px {dot_color};"></span>{html.escape(label)}</div>
          <div class="ka-kpi-value">{html.escape(value)}</div>
          <div class="ka-kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """
    )


def render_capability_card(
    title: str,
    badge_text: str,
    badge_variant: str,
    description: str,
    stat_label: str,
    stat_value: str,
) -> None:
    st.html(
        f"""
        <div class="ka-feature">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.75rem;">
            <span style="font-size:1.03rem;font-weight:700;color:{TEXT_MAIN};">{html.escape(title)}</span>
            <span class="ka-pill ka-pill-{html.escape(badge_variant)}">{html.escape(badge_text)}</span>
          </div>
          <p style="font-size:0.86rem;color:{TEXT_MUTED};line-height:1.5;margin:0 0 1rem 0;">{html.escape(description)}</p>
          <div style="display:flex;justify-content:space-between;align-items:center;padding-top:0.75rem;border-top:1px solid {BORDER_COLOR};">
            <span style="font-size:0.76rem;color:{TEXT_MUTED};text-transform:uppercase;letter-spacing:0.04em;">{html.escape(stat_label)}</span>
            <span style="font-size:0.92rem;font-weight:700;color:{ACCENT_SECONDARY};font-family:'JetBrains Mono',monospace;">{html.escape(stat_value)}</span>
          </div>
        </div>
        """
    )


def render_disclaimer_banner(text: str) -> None:
    st.html(f'<div class="ka-disclaimer"><strong>Responsible AI Notice:</strong> {html.escape(text)}</div>')


def render_section_heading(title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="ka-section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.html(f'<div class="ka-section-title">{html.escape(title)}</div>{sub_html}')


def render_hardware_card(
    cuda_ok: bool,
    gpu_name: Optional[str],
    free_gb: float,
    total_gb: float,
    ready_models: int,
    total_models: int,
) -> None:
    dot = COLOR_SUCCESS if cuda_ok else COLOR_WARNING
    mode = "CUDA FP16" if cuda_ok else "CPU Fallback"
    vram_txt = f"{free_gb:.2f} / {total_gb:.1f} GB" if cuda_ok else "Host RAM"
    gpu_short = (gpu_name or "CPU only").replace("NVIDIA GeForce ", "")
    st.html(
        f"""
        <div class="ka-hw-box">
          <div class="ka-hw-row">
            <span><span class="ka-dot" style="background:{dot};box-shadow:0 0 8px {dot};"></span>Compute</span>
            <span class="ka-hw-val">{html.escape(mode)}</span>
          </div>
          <div class="ka-hw-row">
            <span>Device</span>
            <span class="ka-hw-val" title="{html.escape(gpu_name or 'CPU')}">{html.escape(gpu_short[:20])}</span>
          </div>
          <div class="ka-hw-row">
            <span>Free VRAM</span>
            <span class="ka-hw-val" style="color:{ACCENT_SECONDARY};">{html.escape(vram_txt)}</span>
          </div>
          <div class="ka-hw-row">
            <span>Models</span>
            <span class="ka-hw-val" style="color:{COLOR_SUCCESS if ready_models == total_models else COLOR_WARNING};">{ready_models}/{total_models} ready</span>
          </div>
        </div>
        """
    )


def render_vad_summary_bar(label: str, score: float, std: float, color: str) -> None:
    pct = max(0.0, min(100.0, (score / 10.0) * 100.0))
    st.html(
        f"""
        <div style="margin-bottom:0.78rem;">
          <div style="display:flex;justify-content:space-between;font-size:0.84rem;margin-bottom:0.28rem;">
            <span style="font-weight:600;color:{TEXT_MAIN};">{html.escape(label)}</span>
            <span style="font-family:'JetBrains Mono',monospace;color:{TEXT_MUTED};">
              <strong style="color:{ACCENT_SECONDARY};">{score:.2f}</strong> / 10 &nbsp;±{std:.2f}
            </span>
          </div>
          <div style="height:8px;width:100%;background:{BG_SURFACE};border-radius:999px;overflow:hidden;border:1px solid {BORDER_COLOR};">
            <div style="height:100%;width:{pct:.1f}%;background:{color};border-radius:999px;box-shadow:0 0 12px {color};"></div>
          </div>
        </div>
        """
    )
