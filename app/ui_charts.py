"""Midnight Plum, Royal Purple & Rose Gold Apache ECharts 6.1 visualizations.

Zero blue, cyan, or navy tones anywhere — styled exclusively with:
  Royal Purple #A78BFA | Rose Gold #D6A06F | Blush Rose #E9A8B5 | Sage #70C69B
  Card #211B27 | Surface #302438 | Text #FAF7FC | Muted #B8ACBF | Border #403647
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from app import ui_theme as T

_TOOLTIP_STYLE = {
    "backgroundColor": T.BG_SURFACE,
    "borderColor": T.BORDER_COLOR,
    "borderWidth": 1,
    "textStyle": {"color": T.TEXT_MAIN, "fontSize": 12},
}

_GRID_LINE = {"lineStyle": {"color": "rgba(64,54,71,0.60)", "type": "dashed"}}


def render_action_bar_chart(
    predictions: List[Dict[str, object]],
    series_name: str,
    alt_text: str,
    key: str,
    accent: str = T.ACCENT_PRIMARY,
) -> None:
    """Horizontal confidence bar chart for a single action recognition model."""
    if not predictions:
        st.info(f"No {series_name} predictions available.", title="No output")
        return

    df = pd.DataFrame(predictions).sort_values("confidence", ascending=True).reset_index(drop=True)
    chart_height = max(220, 68 + 34 * len(df))
    st.echarts_chart(
        {
            "tooltip": {**_TOOLTIP_STYLE, "trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.3f"},
            "grid": {"left": 148, "right": 52, "top": 14, "bottom": 34},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "min": 0, "max": 1, "name": "Confidence", "nameLocation": "middle", "nameGap": 22, "splitLine": _GRID_LINE},
            "yAxis": {"type": "category", "axisLine": {"lineStyle": {"color": T.BORDER_COLOR}}},
            "series": [
                {
                    "type": "bar",
                    "name": series_name,
                    "barMaxWidth": 20,
                    "itemStyle": {"color": accent},
                    "encode": {"x": "confidence", "y": "label"},
                    "label": {"show": True, "position": "right", "formatter": "%.2f", "color": T.TEXT_MAIN},
                }
            ],
        },
        height=chart_height,
        key=key,
        alt=alt_text,
    )


def render_action_comparison_chart(
    ucf_preds: List[Dict[str, object]],
    hmdb_preds: List[Dict[str, object]],
) -> None:
    """Confidence overview keeping UCF101 (purple) and HMDB51 (blush rose) separate."""
    rows: List[Dict[str, object]] = []
    for p in ucf_preds[:5]:
        rows.append({"model_label": f"UCF · {p['label']}", "UCF101": float(p["confidence"]), "HMDB51": 0.0})
    for p in hmdb_preds[:5]:
        rows.append({"model_label": f"HMDB · {p['label']}", "UCF101": 0.0, "HMDB51": float(p["confidence"])})
    if not rows:
        return

    df = pd.DataFrame(rows)
    st.echarts_chart(
        {
            "legend": {"top": 0, "textStyle": {"color": T.TEXT_MUTED}},
            "tooltip": {**_TOOLTIP_STYLE, "trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.3f"},
            "grid": {"left": 156, "right": 34, "top": 36, "bottom": 34},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "min": 0, "max": 1, "name": "Confidence", "nameLocation": "middle", "nameGap": 22, "splitLine": _GRID_LINE},
            "yAxis": {"type": "category", "inverse": True},
            "series": [
                {"type": "bar", "name": "UCF101", "stack": "conf", "itemStyle": {"color": T.ACCENT_PRIMARY}, "encode": {"x": "UCF101", "y": "model_label"}},
                {"type": "bar", "name": "HMDB51", "stack": "conf", "itemStyle": {"color": T.ACCENT_HIGHLIGHT}, "encode": {"x": "HMDB51", "y": "model_label"}},
            ],
        },
        height=max(260, 75 + 26 * len(df)),
        key="action_comparison_chart",
        alt="Confidence comparison of top UCF101 and HMDB51 action predictions shown separately",
    )


def render_emotion_bar_chart(top_categories: List[Dict[str, object]]) -> None:
    """Horizontal bar chart of aggregated apparent-emotion cues in blush rose pink."""
    if not top_categories:
        st.info("No apparent-emotion predictions available (disabled or no person detected).")
        return

    df = pd.DataFrame(top_categories).sort_values("mean_confidence", ascending=True).reset_index(drop=True)
    chart_height = max(255, 68 + 30 * len(df))
    st.echarts_chart(
        {
            "tooltip": {**_TOOLTIP_STYLE, "trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.3f"},
            "grid": {"left": 140, "right": 54, "top": 14, "bottom": 34},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "min": 0, "max": 1, "name": "Mean confidence", "nameLocation": "middle", "nameGap": 22, "splitLine": _GRID_LINE},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "name": "Mean confidence",
                    "barMaxWidth": 20,
                    "itemStyle": {"color": T.ACCENT_HIGHLIGHT},
                    "encode": {
                        "x": "mean_confidence",
                        "y": "category",
                        "tooltip": ["mean_confidence", "std_confidence", "max_confidence"],
                    },
                    "label": {"show": True, "position": "right", "formatter": "%.2f", "color": T.TEXT_MAIN},
                }
            ],
        },
        height=chart_height,
        key="emotic_categories_chart",
        alt="Top EMOTIC apparent-emotion cue confidences averaged across person-detected frames",
    )


def render_vad_gauge(label: str, score: float, color: str, key: str) -> None:
    """Sleek radial gauge meter for Valence, Arousal, or Dominance (1–10 scale)."""
    st.echarts_chart(
        {
            "tooltip": {**_TOOLTIP_STYLE, "formatter": "{a}: {c} / 10"},
            "series": [
                {
                    "name": label,
                    "type": "gauge",
                    "min": 1,
                    "max": 10,
                    "startAngle": 205,
                    "endAngle": -25,
                    "radius": "94%",
                    "progress": {"show": True, "roundCap": True, "width": 11, "itemStyle": {"color": color}},
                    "axisLine": {"roundCap": True, "lineStyle": {"width": 11, "color": [[1, T.BG_SURFACE]]}},
                    "pointer": {"show": False},
                    "axisTick": {"show": False},
                    "splitLine": {"show": False},
                    "axisLabel": {"show": False},
                    "title": {"offsetCenter": [0, "58%"], "fontSize": 12, "color": T.TEXT_MUTED},
                    "detail": {
                        "valueAnimation": True,
                        "offsetCenter": [0, "8%"],
                        "fontSize": 22,
                        "fontWeight": 700,
                        "color": T.ACCENT_SECONDARY,
                        "formatter": "{value}",
                    },
                    "data": [{"value": round(float(score), 2), "name": label}],
                }
            ],
        },
        height=175,
        key=key,
        alt=f"{label} gauge showing {score:.2f} out of 10",
    )


def render_movement_timeline_chart(timeline_df: pd.DataFrame, key: str = "movement_speed_chart") -> None:
    """Subtle pink & purple area timeline chart with interactive zoom slider."""
    if timeline_df.empty:
        st.info("No movement timeline data available.")
        return

    df = timeline_df[["frame_index", "body_speed_mean", "temp_speed_roll_mean"]].copy()
    df["frame_index"] = df["frame_index"].astype(int).astype(str)
    st.echarts_chart(
        {
            "legend": {"top": 0, "textStyle": {"color": T.TEXT_MUTED}},
            "tooltip": {**_TOOLTIP_STYLE, "trigger": "axis", "valueFormatter": "%.3f"},
            "grid": {"left": 50, "right": 22, "top": 36, "bottom": 60},
            "dataZoom": [
                {
                    "type": "slider",
                    "height": 18,
                    "bottom": 10,
                    "borderColor": T.BORDER_COLOR,
                    "backgroundColor": T.BG_MAIN,
                    "fillerColor": "rgba(167,139,250,0.22)",
                    "textStyle": {"color": T.TEXT_MUTED},
                }
            ],
            "dataset": {"source": df},
            "xAxis": {"type": "category", "name": "Frame", "nameLocation": "middle", "nameGap": 22},
            "yAxis": {"type": "value", "name": "Speed (norm/s)", "splitLine": _GRID_LINE},
            "series": [
                {
                    "type": "line",
                    "name": "Body speed",
                    "showSymbol": False,
                    "lineStyle": {"width": 2, "color": T.ACCENT_HIGHLIGHT},
                    "areaStyle": {"color": "rgba(233,168,181,0.14)"},
                    "encode": {"x": "frame_index", "y": "body_speed_mean"},
                },
                {
                    "type": "line",
                    "name": "Rolling mean",
                    "smooth": True,
                    "showSymbol": False,
                    "lineStyle": {"width": 2.4, "color": T.ACCENT_PRIMARY},
                    "encode": {"x": "frame_index", "y": "temp_speed_roll_mean"},
                },
            ],
        },
        height=320,
        key=key,
        alt="Body movement speed and smoothed trend across analyzed frames",
    )


def render_joint_angles_chart(timeline_df: pd.DataFrame, key: str = "joint_angles_chart") -> None:
    """Multi-series joint angles & torso inclination chart in plum/purple/rose palette."""
    needed = [
        "frame_index", "torso_inclination_deg",
        "l_elbow_angle_deg", "r_elbow_angle_deg",
        "l_hip_angle_deg", "r_hip_angle_deg",
    ]
    present = [c for c in needed if c in timeline_df.columns]
    if timeline_df.empty or len(present) < 2:
        return

    df = timeline_df[present].copy()
    df["frame_index"] = df["frame_index"].astype(int).astype(str)
    meta = {
        "torso_inclination_deg": ("Torso inclination", T.ACCENT_PRIMARY),
        "l_elbow_angle_deg": ("Left elbow", T.ACCENT_HIGHLIGHT),
        "r_elbow_angle_deg": ("Right elbow", "#C084FC"),
        "l_hip_angle_deg": ("Left hip", T.COLOR_SUCCESS),
        "r_hip_angle_deg": ("Right hip", T.ACCENT_SECONDARY),
    }
    series = [
        {
            "type": "line",
            "name": meta[c][0],
            "showSymbol": False,
            "smooth": True,
            "lineStyle": {"width": 2, "color": meta[c][1]},
            "encode": {"x": "frame_index", "y": c},
        }
        for c in present if c != "frame_index"
    ]
    st.echarts_chart(
        {
            "legend": {"top": 0, "textStyle": {"color": T.TEXT_MUTED}},
            "tooltip": {**_TOOLTIP_STYLE, "trigger": "axis", "valueFormatter": "%.1f"},
            "grid": {"left": 50, "right": 22, "top": 42, "bottom": 34},
            "dataset": {"source": df},
            "xAxis": {"type": "category", "name": "Frame", "nameLocation": "middle", "nameGap": 22},
            "yAxis": {"type": "value", "name": "Degrees", "splitLine": _GRID_LINE},
            "series": series,
        },
        height=300,
        key=key,
        alt="Torso inclination, elbow, and hip joint angles across analyzed video frames",
    )


def render_kinect_skeleton_2d(
    coords_frame: np.ndarray,
    joint_names: Sequence[str],
    bones: Sequence[Tuple[int, int]],
    frame_idx: int,
) -> None:
    """Interactive ECharts 2D projection (XY) of one 25-joint Kinect v2 skeleton frame."""
    xs = coords_frame[:, 0]
    ys = coords_frame[:, 1]
    pad = 0.25
    xmin, xmax = float(xs.min()) - pad, float(xs.max()) + pad
    ymin, ymax = float(ys.min()) - pad, float(ys.max()) + pad

    nodes = [
        {
            "name": joint_names[i],
            "value": [round(float(xs[i]), 3), round(float(ys[i]), 3)],
            "itemStyle": {
                "color": (
                    T.COLOR_SUCCESS if i in (7, 11, 21, 22, 23, 24)
                    else (T.ACCENT_SECONDARY if i in (2, 3, 20) else T.ACCENT_HIGHLIGHT)
                )
            },
        }
        for i in range(len(joint_names))
    ]
    bone_lines = [
        {
            "coords": [
                [round(float(xs[a]), 3), round(float(ys[a]), 3)],
                [round(float(xs[b]), 3), round(float(ys[b]), 3)],
            ]
        }
        for a, b in bones
    ]

    st.echarts_chart(
        {
            "tooltip": {**_TOOLTIP_STYLE, "trigger": "item", "formatter": "{b}: ({c})"},
            "grid": {"left": 44, "right": 26, "top": 24, "bottom": 36},
            "xAxis": {"type": "value", "min": round(xmin, 2), "max": round(xmax, 2), "name": "X (norm)", "splitLine": _GRID_LINE},
            "yAxis": {"type": "value", "min": round(ymin, 2), "max": round(ymax, 2), "name": "Y (norm)", "splitLine": _GRID_LINE},
            "series": [
                {
                    "type": "lines",
                    "coordinateSystem": "cartesian2d",
                    "silent": True,
                    "lineStyle": {"color": T.ACCENT_PRIMARY, "width": 3, "opacity": 0.90},
                    "data": bone_lines,
                },
                {
                    "type": "scatter",
                    "symbolSize": 11,
                    "data": nodes,
                    "emphasis": {"scale": 1.6},
                },
            ],
        },
        height=390,
        key="ntu_skeleton_viewer",
        alt=f"Interactive 25-joint Kinect v2 skeleton pose at frame {frame_idx}",
    )


def render_joint_velocity_chart(joint_names: Sequence[str], mean_speeds: np.ndarray) -> None:
    """Bar chart of average per-joint movement magnitude in royal purple."""
    df = pd.DataFrame({"joint": list(joint_names), "speed": np.round(mean_speeds, 4)})
    df = df.sort_values("speed", ascending=False).head(12).sort_values("speed", ascending=True).reset_index(drop=True)
    st.echarts_chart(
        {
            "tooltip": {**_TOOLTIP_STYLE, "trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.4f"},
            "grid": {"left": 124, "right": 48, "top": 14, "bottom": 34},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "name": "Mean velocity", "nameLocation": "middle", "nameGap": 22, "splitLine": _GRID_LINE},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "name": "Joint speed",
                    "barMaxWidth": 18,
                    "itemStyle": {"color": T.ACCENT_PRIMARY},
                    "encode": {"x": "speed", "y": "joint"},
                    "label": {"show": True, "position": "right", "formatter": "%.3f", "color": T.TEXT_MAIN},
                }
            ],
        },
        height=340,
        key="ntu_joint_velocity_chart",
        alt="Top 12 most active body joints ranked by mean movement speed",
    )
