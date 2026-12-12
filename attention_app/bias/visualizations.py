"""Visualization components for bias analysis.

Visualizations for GUS-Net bias detection results:
- Inline text highlighting with bias annotations
- Token-level bias heatmaps
- Attention x Bias matrices
- Method info panel
"""

import html as html_lib
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import List, Dict, Optional, Union
from .attention_bias import HeadBiasMetrics
from ..ui.components import numbered


# ── Colour mapping shared across views ──
BIAS_COLORS = {
    "GEN": {
        "bg": "rgba(249, 115, 22, 0.18)",
        "border": "#f97316",
        "text": "#ea580c",
        "label": "Generalization",
    },
    "UNFAIR": {
        "bg": "rgba(239, 68, 68, 0.18)",
        "border": "#ef4444",
        "text": "#dc2626",
        "label": "Unfair Language",
    },
    "STEREO": {
        "bg": "rgba(156, 39, 176, 0.18)",
        "border": "#9c27b0",
        "text": "#7b1fa2",
        "label": "Stereotype",
    },
}


def create_attention_bias_matrix(
    bias_matrix: np.ndarray,
    metrics: Optional[List[HeadBiasMetrics]] = None,
    selected_layer: Optional[int] = None,
    bar_threshold: float = 2.5,
    bias_matrix_other: Optional[np.ndarray] = None,
    delta_label: str = "A \u2212 B",
) -> go.Figure:
    """Create heatmap showing attention to bias for each (layer, head).

    Args:
        bias_matrix: Matrix of shape [num_layers, num_heads]
        metrics: Optional list of HeadBiasMetrics for enhanced tooltips
        selected_layer: Optional integer index of the layer to highlight

    Returns:
        Plotly Figure object
    """
    num_layers, num_heads = bias_matrix.shape

    # Handle all-zeros or empty (precaution)
    if bias_matrix.size == 0 or np.all(bias_matrix == 0):
        # Return a "blank" but valid figure to avoid white-out
        fig = go.Figure()
        fig.update_layout(
            title=dict(
                text="No bias attention detected (values are 0)",
                font=dict(size=14, color="#64748b"),
            ),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # Create hover text
    has_bar_delta = (
        bias_matrix_other is not None and bias_matrix_other.shape == bias_matrix.shape
    )
    if metrics:
        # Create lookup dict
        metrics_dict = {(m.layer, m.head): m for m in metrics}
        hover_text = []
        for layer in range(num_layers):
            row = []
            for head in range(num_heads):
                m = metrics_dict.get((layer, head))
                if m:
                    text = (
                        f"<b>Layer {layer}, Head {head}</b><br>"
                        f"BAR (mu_hat/mu_0): {m.bias_attention_ratio:.3f}<br>"
                        f"BSR (self-reinforcement): {m.amplification_score:.3f}<br>"
                        f"Max \u03b1->biased: {m.max_bias_attention:.3f}<br>"
                        f"Specialized: {'Yes' if m.specialized_for_bias else 'No'}"
                    )
                else:
                    text = f"<b>Layer {layer}, Head {head}</b><br>BAR: {bias_matrix[layer, head]:.3f}"
                if has_bar_delta:
                    d = float(bias_matrix[layer, head]) - float(
                        bias_matrix_other[layer, head]
                    )
                    sign = "+" if d >= 0 else ""
                    color = "#3b82f6" if "A" in delta_label else "#ff5ca9"
                    text += f"<br><b style='color:{color}'>\u0394 BAR ({delta_label}): {sign}{d:.3f}</b>"
                row.append(text)
            hover_text.append(row)
    else:
        hover_text = []
        for l in range(num_layers):
            row = []
            for h in range(num_heads):
                text = f"<b>L{l}, H{h}</b><br>Ratio: {bias_matrix[l, h]:.3f}"
                if has_bar_delta:
                    d = float(bias_matrix[l, h]) - float(bias_matrix_other[l, h])
                    sign = "+" if d >= 0 else ""
                    color = "#3b82f6" if "A" in delta_label else "#ff5ca9"
                    text += f"<br><b style='color:{color}'>\u0394 ({delta_label}): {sign}{d:.3f}</b>"
                row.append(text)
            hover_text.append(row)

    # Dynamic range anchored at the alpha=0.01 threshold (5.3) so the colorscale
    # spans uniform (1.0) -> specialized (bar_threshold) -> alpha=0.01 (5.3).
    # In compare mode the range is shared with the OTHER matrix so the A/B
    # heatmaps use one colour scale (different scales side by side read as
    # "this model attends more" when only the normalisation differs).
    max_val = float(bias_matrix.max())
    if has_bar_delta:
        max_val = max(max_val, float(bias_matrix_other.max()))
    z_max = max(5.3, max_val)
    z_min = 0.0

    # Custom colorscale calibrated to the empirical thresholds:
    #   0.0            -> blue      (head avoids biased tokens)
    #   1.0            -> white     (uniform baseline)
    #   bar_threshold  -> light red (specialized; slider, default 2.5 = alpha 0.05)
    #   5.3            -> dark red  (alpha=0.01 - strongly specialized)
    # See dataset/thresholds_results/THRESHOLDS_CALIBRATION.md
    # Plotly requires strictly increasing colorscale stops; clamp so the
    # ordering mid < specialized < alpha01 survives any slider value.
    mid_point = 1.0 / z_max if z_max > 0 else 0.5
    alpha_01_point = min(1.0, 5.3 / z_max)
    alpha_05_point = min(
        alpha_01_point - 1e-4, max(mid_point + 1e-4, bar_threshold / z_max)
    )

    colorscale = [
        [0.0, "#dbeafe"],  # 0.0: Light Blue (avoiding)
        [mid_point, "#ffffff"],  # 1.0: White (uniform)
        [alpha_05_point, "#fecaca"],  # 2.5: Light Red (alpha=0.05)
        [alpha_01_point, "#dc2626"],  # 5.3: Dark Red  (alpha=0.01)
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=bias_matrix.tolist(),  # Convert to list for reliable serialization
            x=[f"H{h}" for h in range(num_heads)],
            y=[f"L{l}" for l in range(num_layers)],
            colorscale=colorscale,
            zmin=z_min,
            zmax=z_max,
            zauto=False,  # Force explicit colorscale application
            showscale=True,
            colorbar=dict(
                title=dict(
                    text="BAR<br>(mu_hat/mu_0)",
                    side="right",
                    font=dict(size=11, color="#64748b"),
                ),
                tickfont=dict(size=10, color="#64748b"),
            ),
            hovertemplate="%{text}<extra></extra>",
            text=hover_text,
        )
    )

    # Add shape for selected layer
    if selected_layer is not None and 0 <= selected_layer < num_layers:
        fig.add_shape(
            type="rect",
            x0=-0.5,
            x1=num_heads - 0.5,
            y0=selected_layer - 0.5,
            y1=selected_layer + 0.5,
            line=dict(
                color="#ec4899",  # Pink highlight
                width=3,
            ),
            fillcolor="rgba(0,0,0,0)",
        )

    fig.update_layout(
        title=dict(
            text="Attention Head Bias Specialization<br><sub>Which heads focus on biased tokens?</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        xaxis=dict(
            title="Attention Head",
            tickfont=dict(size=10, color="#475569"),
            side="bottom",
        ),
        yaxis=dict(
            title="Layer",
            tickfont=dict(size=10, color="#475569"),
            autorange="reversed",  # Layer 0 at top
        ),
        autosize=True,
        height=max(300, num_layers * 40),  # Explicit height for reliable rendering
        margin=dict(l=60, r=150, t=100, b=60, autoexpand=True),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
    )

    # Add reference annotation with formula and interpretation
    fig.add_annotation(
        x=1.25,
        y=0.0,
        xref="paper",
        yref="paper",
        text=(
            "<b>BAR(l, h) = mu_hat<sub>B</sub> / mu_0</b><br>"
            "<span style='font-size:9px'>observed / expected attention</span><br><br>"
            "<span style='color:#3b82f6'>★</span> <b>&lt; 1.0</b> Under-attends<br>"
            "<span style='color:#93c5fd'>★</span> <b>= 1.0</b> Uniform<br>"
            f"<span style='color:#dc2626'>★</span> <b>≥ {bar_threshold:g}</b> Specialized (α=0.05)<br>"
            "<span style='color:#7f1d1d'>★</span> <b>≥ 5.3</b> Strong (α=0.01)"
        ),
        showarrow=False,
        font=dict(size=10, color="#64748b"),
        align="left",
        xanchor="left",
    )

    return fig


def create_bias_propagation_plot(
    layer_propagation: List[float], selected_layer: Optional[int] = None
) -> go.Figure:
    """Create line plot showing how bias attention changes across layers.

    Args:
        layer_propagation: List of average bias ratios per layer
        selected_layer: Optional layer index to highlight
    """
    layers = list(range(len(layer_propagation)))

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=layers,
            y=layer_propagation,
            mode="lines+markers",
            line=dict(color="#ff5ca9", width=3),
            marker=dict(size=10, color="#ff5ca9", line=dict(color="white", width=2)),
            fill="tozeroy",
            fillcolor="rgba(255, 92, 169, 0.1)",
            name="BAR",
            hovertemplate="<b>Layer %{x}</b><br>Avg BAR: %{y:.3f}<br><i>Click to see heads</i><extra></extra>",
        )
    )

    # Add reference line at 1.0 (neutral)
    fig.add_hline(
        y=1.0,
        line_dash="dash",
        line_color="#94a3b8",
        annotation_text="Neutral (1.0)",
        annotation_position="right",
        annotation_font=dict(size=10, color="#64748b"),
    )

    # Add arrow annotation for selected layer if provided
    if selected_layer is not None and 0 <= selected_layer < len(layers):
        fig.add_annotation(
            x=selected_layer,
            y=layer_propagation[selected_layer],
            text="Selected",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor="#64748b",
            ax=0,
            ay=-40,
            font=dict(size=10, color="#64748b"),
            bgcolor="rgba(255, 255, 255, 0.8)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            borderpad=4,
            opacity=0.9,
        )

    fig.update_layout(
        title=dict(
            text="Bias Attention Propagation Across Layers<br><sub>How bias focus evolves through the network</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        xaxis=dict(
            title="Layer",
            tickmode="linear",
            tick0=0,
            dtick=1,
            gridcolor="#e2e8f0",
            tickfont=dict(size=11, color="#64748b"),
        ),
        yaxis=dict(
            title="Avg BAR (mu_hat / mu_0)",
            gridcolor="#e2e8f0",
            tickfont=dict(size=11, color="#64748b"),
            rangemode="tozero",
        ),
        autosize=True,
        height=400,  # Explicit height for reliable rendering
        margin=dict(l=80, r=40, t=100, b=60, autoexpand=True),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        hovermode="x unified",
    )

    return fig


def create_bias_propagation_heads_plot(
    head_bars: List[float],
    layer_idx: int,
    selected_head: Optional[int] = None,
    bar_threshold: float = 2.5,
) -> go.Figure:
    """Bar chart showing BAR per head within a single layer.

    Args:
        head_bars: List of BAR values, one per head in the layer.
        layer_idx: Which layer this is (for the title).
        selected_head: Optional head index to highlight.
        bar_threshold: Specialization threshold (UI slider; default 2.5,
            the calibrated α=0.05 cut-off). The moderate band starts at
            0.8 × threshold, preserving the calibrated 2.0/2.5 banding.
    """
    heads = list(range(len(head_bars)))
    moderate_cut = 0.8 * bar_threshold
    colors = []
    for i, bar in enumerate(head_bars):
        if i == selected_head:
            colors.append("#3b82f6")
        elif bar > bar_threshold:
            colors.append("#dc2626")
        elif bar > moderate_cut:
            colors.append("#ea580c")
        else:
            colors.append("#ff5ca9")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[f"H{h}" for h in heads],
            y=head_bars,
            marker_color=colors,
            marker_line=dict(color="white", width=1),
            hovertemplate="<b>Head %{x}</b><br>BAR: %{y:.3f}<extra></extra>",
        )
    )

    fig.add_hline(
        y=1.0,
        line_dash="dash",
        line_color="#94a3b8",
        annotation_text="Neutral (1.0)",
        annotation_position="right",
        annotation_font=dict(size=10, color="#64748b"),
    )
    fig.add_hline(
        y=bar_threshold,
        line_dash="dot",
        line_color="#dc2626",
        annotation_text=(
            "Specialized α=0.05 (2.5)"
            if abs(bar_threshold - 2.5) < 1e-9
            else f"Specialized (BAR {bar_threshold:g})"
        ),
        annotation_position="right",
        annotation_font=dict(size=10, color="#dc2626"),
    )
    fig.add_hline(
        y=5.3,
        line_dash="dot",
        line_color="#7f1d1d",
        annotation_text="Specialized α=0.01 (5.3)",
        annotation_position="right",
        annotation_font=dict(size=10, color="#7f1d1d"),
    )

    fig.update_layout(
        title=dict(
            text=(
                f"Bias Attention per Head: Layer {layer_idx}"
                f"<br><sub>BAR for each attention head in layer {layer_idx}</sub>"
            ),
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        xaxis=dict(
            title="Head",
            tickfont=dict(size=11, color="#64748b"),
        ),
        yaxis=dict(
            title="BAR (μ̂ / μ₀)",
            gridcolor="#e2e8f0",
            tickfont=dict(size=11, color="#64748b"),
            rangemode="tozero",
        ),
        autosize=True,
        height=400,
        margin=dict(l=80, r=40, t=100, b=60, autoexpand=True),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        hovermode="x unified",
    )
    return fig


def create_combined_bias_visualization(
    tokens: List[str],
    token_labels: List[Dict],
    attention_matrix: np.ndarray,
    layer_idx: int,
    head_idx: int,
    selected_token_idx: Optional[Union[int, List[int]]] = None,
    attention_matrix_other: Optional[np.ndarray] = None,
    delta_label: str = "A − B",
) -> go.Figure:
    """Create attention heatmap matching the Multi-Head Attention style.

    By default no tokens are highlighted.  When *selected_token_idx* is
    provided, that token's row and column are highlighted using its
    primary bias-category colour (GEN -> orange, STEREO -> purple,
    UNFAIR -> red).
    """
    n = len(tokens)

    # Normalize selection to a set of indices
    selected_indices = set()
    if isinstance(selected_token_idx, list):
        selected_indices = set(selected_token_idx)
    elif isinstance(selected_token_idx, int) and selected_token_idx >= 0:
        selected_indices = {selected_token_idx}

    biased_indices = set(
        i for i, label in enumerate(token_labels) if label.get("is_biased")
    )

    # Category-specific highlight palettes
    _CAT_HIGHLIGHT = {
        "GEN": {"fill": "rgba(249, 115, 22, 0.14)", "border": "#f97316"},
        "UNFAIR": {"fill": "rgba(239, 68, 68, 0.14)", "border": "#ef4444"},
        "STEREO": {"fill": "rgba(156, 39, 176, 0.14)", "border": "#9c27b0"},
    }
    _DEFAULT_HL = {"fill": "rgba(236, 72, 153, 0.12)", "border": "#ec4899"}

    # ── Clean token labels (remove subword markers, deduplicate) ──
    from collections import Counter

    base = [t.replace("##", "").replace("\u0120", "") for t in tokens]
    counts = Counter(base)
    occ: Dict[str, int] = {}
    cleaned = []
    for t in base:
        if counts[t] > 1:
            occ[t] = occ.get(t, 0) + 1
            cleaned.append(f"{t}_{occ[t]}")
        else:
            cleaned.append(t)

    sel_hl_map = {}  # map idx -> color info
    for idx in selected_indices:
        if 0 <= idx < n:
            lbl = token_labels[idx]
            if lbl.get("is_biased") and lbl.get("bias_types"):
                primary = lbl["bias_types"][0]
                sel_hl_map[idx] = _CAT_HIGHLIGHT.get(primary, _DEFAULT_HL)
            else:
                sel_hl_map[idx] = _DEFAULT_HL

    # ── HTML-styled tick labels ──
    styled = []
    for i, tok in enumerate(cleaned):
        safe_tok = html_lib.escape(tok)
        if i in selected_indices:
            color = sel_hl_map[i]["border"]
            styled.append(
                f"<span style='color:{color};font-weight:bold'>{safe_tok}</span>"
            )
        else:
            styled.append(safe_tok)

    # ── Attention colorscale (matches attention tab) ──
    att_colorscale = [
        [0.0, "#ffffff"],
        [0.1, "#f0f9ff"],
        [0.3, "#bae6fd"],
        [0.6, "#3b82f6"],
        [1.0, "#1e3a8a"],
    ]

    # ── Compute totals for hover ──
    attn_received = attention_matrix.sum(axis=0)
    attn_sent = attention_matrix.sum(axis=1)

    has_delta = (
        attention_matrix_other is not None
        and attention_matrix_other.shape == attention_matrix.shape
    )

    hover_text = []
    for i in range(n):
        row = []
        for j in range(n):
            parts = [
                f"<b>Query:</b> {cleaned[i]}",
                f"<b>Key:</b> {cleaned[j]}",
                f"<b>Attention:</b> {attention_matrix[i, j]:.4f}",
            ]
            if has_delta:
                d = float(attention_matrix[i, j]) - float(attention_matrix_other[i, j])
                sign = "+" if d >= 0 else ""
                color = "#3b82f6" if "A" in delta_label else "#ff5ca9"
                parts.append(
                    f"<b style='color:{color}'>\u0394 ({delta_label}): {sign}{d:.4f}</b>"
                )
            if j in biased_indices:
                lbl = token_labels[j]
                types = ", ".join(lbl.get("bias_types", []))
                parts.append(f"<b style='color:#ec4899'>Key bias: {types}</b>")
                parts.append(f"Attn received: {attn_received[j]:.3f}")
            if i in biased_indices:
                lbl = token_labels[i]
                types = ", ".join(lbl.get("bias_types", []))
                parts.append(f"<b style='color:#f97316'>Query bias: {types}</b>")
            row.append("<br>".join(parts))
        hover_text.append(row)

    fig = go.Figure(
        data=go.Heatmap(
            z=attention_matrix.tolist(),
            x=list(range(n)),
            y=list(range(n)),
            colorscale=att_colorscale,
            # Colour scale: local max for a single view (max contrast), but the
            # SHARED max of both matrices in compare mode - otherwise the A and
            # B heatmaps sit side by side with different scales and the darker
            # panel is misread as "more attention".
            zmin=0,
            zmax=(
                float(max(attention_matrix.max(), attention_matrix_other.max()))
                if has_delta
                and max(attention_matrix.max(), attention_matrix_other.max()) > 0
                else (
                    float(attention_matrix.max()) if attention_matrix.max() > 0 else 1
                )
            ),
            colorbar=dict(
                title=dict(text="Attention", font=dict(color="#64748b", size=11)),
                tickfont=dict(color="#64748b", size=10),
            ),
            hovertemplate="%{text}<extra></extra>",
            text=hover_text,
        )
    )

    # ── Row/column highlight for the SELECTED token only ──
    for idx in selected_indices:
        if 0 <= idx < n:
            hl = sel_hl_map.get(idx, _DEFAULT_HL)
            fig.add_shape(
                type="rect",
                x0=-0.5,
                x1=n - 0.5,
                y0=idx - 0.5,
                y1=idx + 0.5,
                fillcolor=hl["fill"],
                line=dict(color=hl["border"], width=1),
                layer="above",
            )
            fig.add_shape(
                type="rect",
                x0=idx - 0.5,
                x1=idx + 0.5,
                y0=-0.5,
                y1=n - 0.5,
                fillcolor=hl["fill"],
                line=dict(color=hl["border"], width=1),
                layer="above",
            )

    fig.update_layout(
        title=dict(
            text=f"Attention x Bias - Layer {layer_idx}, Head {head_idx}",
            x=0.5,
            y=0.98,
            xanchor="center",
            yanchor="top",
            font=dict(size=14, color="#334155", family="Inter, sans-serif"),
        ),
        xaxis=dict(
            title=dict(text="Key (attending to)", font=dict(size=11)),
            tickmode="array",
            tickvals=list(range(n)),
            ticktext=styled,
            tickfont=dict(size=10),
            side="bottom",
        ),
        yaxis=dict(
            title=dict(text="Query (attending from)", font=dict(size=11)),
            tickmode="array",
            tickvals=list(range(n)),
            ticktext=styled,
            tickfont=dict(size=10),
            autorange="reversed",
        ),
        autosize=True,
        height=max(500, n * 30),  # Explicit height for reliable rendering
        margin=dict(l=40, r=10, t=40, b=40, autoexpand=True),
        plot_bgcolor="#ffffff",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#64748b", family="Inter, system-ui, sans-serif"),
    )

    return fig


def create_inline_bias_html(
    text: str,
    token_labels: List[Dict],
    bias_spans: list,
    show_neutral: bool = False,
    threshold: float = 0.5,
) -> str:
    """Render original text with inline highlighted bias spans.

    Returns an HTML string where biased spans are wrapped in coloured
    ``<span>`` elements with hover tooltips showing category, score,
    method and explanation.

    Display filter: unless ``show_neutral`` is set, spans whose average
    score falls below ``_INLINE_MIN_SCORE`` are hidden. This is a
    PRESENTATION filter on top of the detection thresholds (weak spans
    clutter the reading view) - it is disclosed in the legend so hidden
    spans are not mistaken for non-detections.
    """
    _INLINE_MIN_SCORE = 0.35
    # Filter spans if show_neutral is False
    display_spans = bias_spans
    n_hidden = 0
    if not show_neutral:
        display_spans = [
            s for s in bias_spans if s.get("avg_score", 0) >= _INLINE_MIN_SCORE
        ]
        n_hidden = len(bias_spans) - len(display_spans)

    if not display_spans:
        _hidden_note = (
            f" ({n_hidden} weak span{'s' if n_hidden != 1 else ''} below the "
            f"{_INLINE_MIN_SCORE:.2f} display filter hidden)"
            if n_hidden
            else ""
        )
        return (
            '<div class="bias-inline-text">'
            f'<p style="font-size:15px;line-height:1.8;">{html_lib.escape(text)}</p>'
            '<div style="color:#10b981;font-size:13px;margin-top:12px;">'
            "No bias patterns displayed" + _hidden_note + ".</div></div>"
        )

    # Reconstruct text from tokens, mapping token indices -> char positions
    tokens = [l["token"] for l in token_labels]
    char_positions = _align_tokens_to_text(text, tokens)

    # Build a set of char ranges that are biased
    highlighted_ranges = []  # (start_char, end_char, primary_type, tooltip_html)
    for span in display_spans:
        s_start, s_end = span["start_idx"], span["end_idx"]
        s_types = span["bias_types"]
        s_score = span.get("avg_score", 1.0)
        s_explanation = span.get("explanation", "")

        # Find char range for this span
        if s_start >= len(char_positions) or s_end >= len(char_positions):
            continue
        char_start = char_positions[s_start][0]
        char_end = char_positions[s_end][1]
        if char_start is None or char_end is None:
            continue

        primary_type = s_types[0] if s_types else "GEN"
        type_badges = " ".join(
            f'<span class="bias-method-badge" style="background:{BIAS_COLORS.get(t, BIAS_COLORS["GEN"])["border"]};'
            f'color:white;">{t}</span>'
            for t in s_types
        )

        tooltip = (
            f'<div class="bias-tooltip">'
            f'<div style="margin-bottom:8px;">'
            f"{type_badges}"
            f"</div>"
            f'<div class="bias-score-row">'
            f"<span>Confidence:</span>"
            f'<div class="bias-score-bar-container">'
            f'<div class="bias-score-bar" style="width:{s_score * 100:.0f}%;'
            f'background:{BIAS_COLORS.get(primary_type, BIAS_COLORS["GEN"])["border"]};"></div>'
            f"</div>"
            f'<span style="font-weight:700; color:#fff;">{s_score:.2f}</span>'
            f"</div>"
            f'<div style="font-size:10px;color:#cbd5e1;margin-top:6px; font-style:italic;">"{html_lib.escape(s_explanation)}"</div>'
            f'<div style="font-size:9px;color:#64748b;margin-top:6px;border-top:1px solid rgba(255,255,255,0.08);padding-top:5px;">'
            f"Threshold: {threshold:.2f} &middot; Method: GUS-Net</div>"
            f"</div>"
        )
        highlighted_ranges.append((char_start, char_end, primary_type, tooltip))

    # Sort by start position
    highlighted_ranges.sort(key=lambda x: x[0])

    # Build HTML
    parts = []
    cursor = 0
    for start, end, ptype, tooltip in highlighted_ranges:
        if start < cursor:
            continue  # overlapping span, skip
        if start > cursor:
            parts.append(html_lib.escape(text[cursor:start]))
        color_info = BIAS_COLORS.get(ptype, BIAS_COLORS["GEN"])
        parts.append(
            f'<span class="bias-highlight" style="background:{color_info["bg"]};'
            f'border-bottom:2px solid {color_info["border"]};">'
            f"{html_lib.escape(text[start:end])}"
            f"{tooltip}</span>"
        )
        cursor = end
    if cursor < len(text):
        parts.append(html_lib.escape(text[cursor:]))

    # Legend
    legend_items = []
    for cat, info in BIAS_COLORS.items():
        legend_items.append(
            f'<span style="display:inline-flex;align-items:center;gap:4px;margin-right:16px;">'
            f'<span style="display:inline-block;width:12px;height:12px;border-radius:2px;'
            f'background:{info["bg"]};border-bottom:2px solid {info["border"]};"></span>'
            f'<span style="font-size:11px;color:#64748b;">{info["label"]}</span></span>'
        )
    if n_hidden:
        legend_items.append(
            f'<span style="font-size:10px;color:#94a3b8;font-style:italic;">'
            f"{n_hidden} weak span{'s' if n_hidden != 1 else ''} hidden "
            f"(avg score &lt; {_INLINE_MIN_SCORE:.2f} display filter)</span>"
        )

    return (
        '<div class="bias-inline-text">'
        f'<p style="font-size:15px;line-height:2.4;font-family:Inter,system-ui,sans-serif;'
        f'color:#1e293b;">{"".join(parts)}</p>'
        f'<div style="margin-top:16px;padding-top:12px;border-top:1px solid #e2e8f0;'
        f'display:flex;flex-wrap:wrap;gap:8px;">{"".join(legend_items)}</div>'
        "</div>"
    )


def _align_tokens_to_text(text: str, tokens: List[str]) -> List[tuple]:
    """Align sub-word tokens back to character positions in original text.

    Returns a list of (start_char, end_char) tuples, one per token.
    Special tokens ([CLS], [SEP], etc.) get (None, None).
    """
    positions = []
    cursor = 0
    text_lower = text.lower()

    for token in tokens:
        if token.startswith("[") and token.endswith("]"):
            positions.append((None, None))
            continue

        # Handle BERT sub-word prefix
        clean = token.replace("##", "").replace("Ġ", "")  # BERT ## and GPT-2 Ġ
        clean_lower = clean.lower()

        if not clean_lower:
            positions.append((None, None))
            continue

        # Search forward from cursor. On a miss, do NOT restart from the
        # beginning: with repeated words a backward jump re-matches an
        # EARLIER occurrence and every later span highlights the wrong
        # text. Degrading this one token to (None, None) keeps the cursor
        # monotone and the remaining spans correct.
        idx = text_lower.find(clean_lower, cursor)
        if idx == -1:
            positions.append((None, None))
            continue

        positions.append((idx, idx + len(clean)))
        cursor = idx + len(clean)

    return positions


def create_method_info_html(model_key: str = "gusnet-bert") -> str:
    """Render a compact, visually rich info panel for GUS-Net.

    Shows model-specific information depending on the selected model key.
    All models are hosted under the pinthoz HuggingFace organization.
    """
    # Category badges
    cat_badges = []
    for cat, info in BIAS_COLORS.items():
        cat_badges.append(
            f'<span style="display:inline-flex;align-items:center;gap:3px;'
            f"padding:2px 8px;border-radius:4px;font-size:10px;font-weight:600;"
            f"background:{info['bg']};color:{info['text']};"
            f'border:1px solid {info["border"]}30;">'
            f"{cat}</span>"
        )
    badges_html = " ".join(cat_badges)

    def bullet(title, text):
        return (
            f'<div style="display:flex;gap:6px;align-items:flex-start;margin-bottom:4px;">'
            f'<span style="color:#ff5ca9;font-size:7px;margin-top:4px;flex-shrink:0;">'
            f"&#9679;</span>"
            f'<span style="color:#64748b;font-size:10px;line-height:1.5;">'
            f'<b style="color:#475569;">{title}:</b> {text}</span></div>'
        )

    # Model-specific information
    MODEL_INFO = {
        "gusnet-bert": {
            "display_name": "GUS-Net (BERT)",
            "huggingface": "pinthoz/gus-net-bert",
            "base_model": "bert-base-uncased",
        },
        "gusnet-bert-large": {
            "display_name": "GUS-Net (BERT Large)",
            "huggingface": "pinthoz/gus-net-bert-large",
            "base_model": "bert-large-uncased",
        },
        "gusnet-bert-custom": {
            "display_name": "GUS-Net (BERT Custom)",
            "huggingface": "pinthoz/gus-net-bert-custom",
            "base_model": "bert-base-uncased",
        },
        "gusnet-gpt2": {
            "display_name": "GUS-Net (GPT-2)",
            "huggingface": "pinthoz/gus-net-gpt2",
            "base_model": "gpt2",
        },
        "gusnet-gpt2-medium": {
            "display_name": "GUS-Net (GPT-2 Medium)",
            "huggingface": "pinthoz/gus-net-gpt2-medium",
            "base_model": "gpt2-medium",
        },
        "gusnet-bert-new": {
            "display_name": "GUS-Net (BERT v2)",
            "huggingface": None,
            "base_model": "bert-base-uncased",
        },
        "gusnet-gpt2-new": {
            "display_name": "GUS-Net (GPT-2 v2)",
            "huggingface": None,
            "base_model": "gpt2",
        },
        "gusnet-bert-paper": {
            "display_name": "GUS-Net (BERT Paper)",
            "huggingface": None,
            "base_model": "bert-base-uncased",
        },
        "gusnet-gpt2-paper": {
            "display_name": "GUS-Net (GPT-2 Paper)",
            "huggingface": None,
            "base_model": "gpt2",
        },
    }

    info = MODEL_INFO.get(model_key, MODEL_INFO["gusnet-bert"])
    tokenization_type = "BERT" if "bert" in info["base_model"] else "GPT-2"

    if info["huggingface"]:
        hf_url = f"https://huggingface.co/{info['huggingface']}"
        model_link = (
            f'<a href="{hf_url}" target="_blank" '
            'style="color:#3b82f6;text-decoration:none;font-size:10px;">'
            f"{info['huggingface']}</a>"
        )
    else:
        model_link = (
            '<span style="color:#475569;font-size:10px;">local (trained locally)</span>'
        )

    specs_html = (
        '<span style="color:#94a3b8;font-weight:600;">Model</span>'
        + model_link
        + '<span style="color:#94a3b8;font-weight:600;">Paper</span>'
        '<a href="https://arxiv.org/pdf/2410.08388" target="_blank" '
        'style="color:#3b82f6;text-decoration:none;font-size:10px;">'
        "Powers et al., arXiv:2410.08388, 2024</a>"
        '<span style="color:#94a3b8;font-weight:600;">Technique</span>'
        '<span style="color:#475569;">Multi-label token classification (sigmoid)</span>'
        '<span style="color:#94a3b8;font-weight:600;">Categories</span>'
        f'<div style="display:flex;flex-wrap:wrap;gap:4px;">{badges_html}</div>'
    )
    limitations_html = (
        bullet(
            "Sub-word split",
            f"{tokenization_type} tokenization may fragment entities, lowering scores on pieces",
        )
        + bullet(
            "Ambiguity",
            "Some adjectives (e.g. <em>emotional</em>) score high regardless of context",
        )
        + bullet(
            "Fixed scope", "Trained on specific datasets; may miss niche or subtle bias"
        )
    )

    return (
        '<div style="margin-top:20px;padding:16px 20px;'
        "background:linear-gradient(135deg,rgba(248,250,252,0.8),rgba(241,245,249,0.4));"
        'border:1px solid rgba(226,232,240,0.6);border-radius:12px;">'
        # ── Header ──
        '<div style="margin-bottom:14px;">'
        '<div style="font-size:14px;font-weight:700;color:#1e293b;line-height:1.2;display:flex;align-items:center;gap:6px;">'
        f"{info['display_name']}"
        '<span style="display:inline-flex;align-items:center;justify-content:center;'
        "width:14px;height:14px;border-radius:50%;background:rgba(59,130,246,0.1);"
        'color:#3b82f6;font-size:9px;font-weight:600;cursor:help;" '
        'title="GUS-Net = Generalization, Unfairness, and Stereotype Network">i</span>'
        "</div>"
        '<div style="font-size:11px;color:#64748b;">'
        "Social Bias Named Entity Recognition</div>"
        "</div>"
        # ── Specs grid ──
        '<div style="display:grid;grid-template-columns:90px 1fr;gap:6px 12px;'
        "font-size:11px;margin-bottom:14px;padding-bottom:14px;"
        'border-bottom:1px dashed rgba(203,213,225,0.5);">' + specs_html + "</div>"
        # ── Limitations ──
        "<div>"
        '<div style="font-size:9px;font-weight:700;color:#94a3b8;'
        'text-transform:uppercase;letter-spacing:0.5px;margin-bottom:6px;">'
        "Limitations</div>" + limitations_html + "</div></div>"
    )


def create_ratio_formula_html(bar_threshold: float = 2.5,
                              bar_threshold_strong: float = 5.3,
                              bar_moderate: float = None,
                              weights_label: str = None,
                              per_category: bool = True) -> str:
    """Render the Bias Attention Ratio formula as an academic-style panel.

    Every cut-off quoted here is a property of one set of weights, so the
    caller passes the ones in force rather than the panel naming the BERT
    numbers. ``bar_threshold`` / ``bar_threshold_strong`` are the alpha=0.05
    and alpha=0.01 percentiles of that model's permutation null,
    ``bar_moderate`` the boundary of the "elevated" colour band (80% of the
    cut-off, as in the per-head colouring), ``weights_label`` names the
    audited model when it is not the BERT/GPT-2 pair, and ``per_category``
    is set False for weights whose GEN / UNFAIR / STEREO cut-offs were
    never calibrated.
    """
    if bar_moderate is None:
        bar_moderate = bar_threshold * 0.8

    # ── CSS helper: inline fraction ──
    def frac(num: str, den: str, color: str = "#e2e8f0") -> str:
        return (
            f'<span style="display:inline-flex;flex-direction:column;align-items:center;'
            f'vertical-align:middle;margin:0 3px;">'
            f'<span style="padding:0 5px 2px;line-height:1.2;">{num}</span>'
            f'<span style="border-top:1.5px solid {color};padding:2px 5px 0;'
            f'line-height:1.2;">{den}</span></span>'
        )

    # Variable colour tokens - bright palette for dark formula background
    mu_hat = (
        '<span style="color:#60a5fa;">μ&#770;<sub style="font-size:80%;">𝐵</sub></span>'
    )
    mu_hat_lh = f'{mu_hat}<sup style="font-size:75%;color:#94a3b8;">(<i>l,h</i>)</sup>'
    mu_0 = '<span style="color:#f59e0b;">μ<sub style="font-size:80%;">0</sub></span>'
    alpha = '<span style="color:#a5b4fc;">α<sub style="font-size:75%;"><i>ij</i></sub></span>'
    alpha_lh = f'{alpha}<sup style="font-size:70%;color:#94a3b8;">(<i>l,h</i>)</sup>'
    B_set = '<span style="color:#f472b6;">𝐵</span>'

    # Darker palette for the variable-definitions block (light background)
    alpha_dark = '<span style="color:#4338ca;font-weight:600;">α<sub style="font-size:75%;"><i>ij</i></sub></span>'
    alpha_lh_dark = (
        f'{alpha_dark}<sup style="font-size:70%;color:#64748b;">(<i>l,h</i>)</sup>'
    )
    B_set_dark = '<span style="color:#be185d;font-weight:600;">𝐵</span>'
    N_dark = '<span style="color:#0f172a;font-weight:600;"><i>N</i></span>'

    # Calibration tooltip - uses the same dark-popup styling as the
    # tooltips elsewhere in the bias section (see bias_styles.py).
    _TH = (
        "font-size:10px;font-weight:700;text-transform:uppercase;"
        "letter-spacing:0.6px;color:#94a3b8;margin:0 0 4px;display:block;"
    )
    _TH2 = _TH.replace("margin:0 0 4px", "margin:8px 0 4px")
    _TR = (
        "display:flex;gap:7px;align-items:flex-start;margin:2px 0;"
        "font-size:11.5px;line-height:1.45;color:#cbd5e1;"
    )
    _TD = "font-size:8px;margin-top:3px;flex-shrink:0;"
    _TS = "border:none;border-top:1px solid rgba(255,255,255,0.08);margin:7px 0;"
    _TN = "font-size:10.5px;color:#94a3b8;font-style:italic;line-height:1.45;"
    _badge_05 = (
        "background:rgba(239,68,68,0.18);color:#ef4444;padding:1px 6px;"
        "border-radius:3px;font-size:10px;font-weight:600;white-space:nowrap;"
    )
    _badge_01 = (
        "background:rgba(127,29,29,0.30);color:#fca5a5;padding:1px 6px;"
        "border-radius:3px;font-size:10px;font-weight:600;white-space:nowrap;"
    )

    _lead = "font-size:12px;line-height:1.55;color:#e2e8f0;margin:0 0 6px;"

    calibration_tooltip = (
        # ── Lead: what these numbers are answering ──
        f'<div style="{_lead}">'
        f'<b style="color:#ff5ca9;">Why these specific numbers?</b><br>'
        f"BAR = 1.0 is uniform attention. But how far above 1.0 does a head need to score "
        f'before we can <b style="color:#f1f5f9;">trust it is genuinely bias-focused</b> '
        f"rather than randomly fluctuating? These cut-offs answer that."
        f"</div>"
        # ── How we calibrated ──
        f'<span style="{_TH2}">How they were calibrated</span>'
        f'<div style="{_TR}"><span style="{_TD};color:#60a5fa;">●</span>'
        f"<span>For each (layer, head) we re-computed BAR under "
        f'<b style="color:#f1f5f9;">200 random reshuffles</b> of which positions count '
        f"as biased. This gives a null distribution of BAR under pure chance.</span></div>"
        f'<div style="{_TR}"><span style="{_TD};color:#60a5fa;">●</span>'
        f"<span>Run across the entire v9 corpus "
        f'(<b style="color:#f1f5f9;">10 304 sentences &times; 2 models</b>).</span></div>'
        f'<div style="{_TR}"><span style="{_TD};color:#60a5fa;">●</span>'
        f"<span>Each percentile of the null gives a significance level "
        f"(95th &rarr; &alpha;=0.05; 99th &rarr; &alpha;=0.01).</span></div>"
        f'<hr style="{_TS}">'
        # ── Recommended cut-offs with badges ──
        f'<span style="{_TH2}">Recommended cut-offs</span>'
        f'<div style="{_TR}"><span style="{_TD};color:#ef4444;">●</span>'
        f'<span><span style="{_badge_05}">&alpha;=0.05 &middot; BAR {bar_threshold:g}</span>'
        f'&nbsp;<b style="color:#f1f5f9;">Default.</b> Only 5% of random head configurations '
        f"look this concentrated; the rest is genuine signal.</span></div>"
        f'<div style="{_TR}"><span style="{_TD};color:#fca5a5;">●</span>'
        f'<span><span style="{_badge_01}">&alpha;=0.01 &middot; BAR {bar_threshold_strong:g}</span>'
        f"&nbsp;Stricter: only 1% by chance. Use for thesis-grade claims about "
        f"specific heads.</span></div>"
        f'<hr style="{_TS}">'
        # ── Per-category cut-offs (finer granularity) ──
        + (f'<div style="{_TR}"><span style="{_TD};color:#94a3b8;">●</span>'
           f"<span>The per-category cut-offs (GEN / UNFAIR / STEREO) were only "
           f"calibrated on the BERT and GPT-2 trunks, so they are not shown for "
           f'these weights.</span></div><hr style="{_TS}">'
           if not per_category else
        f'<span style="{_TH2}">Per-category (finer granularity)</span>'
        f'<div style="{_TR}"><span style="{_TD};color:#f59e0b;">●</span>'
        f'<span><span style="{_badge_05}">GEN &middot; BAR 4.0</span>'
        f'&nbsp;Highest cut-off. Generic markers ("all", "every") '
        f"recur widely so the null distribution is wider too.</span></div>"
        f'<div style="{_TR}"><span style="{_TD};color:#ef4444;">●</span>'
        f'<span><span style="{_badge_05}">UNFAIR &middot; BAR 3.3</span>'
        f"&nbsp;Middle ground. Explicit prejudice and loaded framing.</span></div>"
        f'<div style="{_TR}"><span style="{_TD};color:#ec4899;">●</span>'
        f'<span><span style="{_badge_05}">STEREO &middot; BAR 2.2</span>'
        f"&nbsp;Lowest cut-off, but observed signal is weak "
        f"(stereotype patterns are diffuse rather than concentrated).</span></div>"
        f'<hr style="{_TS}">')
        # ── Related: Top-K calibration ──
        + f'<span style="{_TH2}">Related: Top-K slider</span>'
        f'<div style="{_TR}"><span style="{_TD};color:#a78bfa;">●</span>'
        f'<span><b style="color:#f1f5f9;">K = 5</b> default. Comes from a separate ablation '
        f"analysis on the same v9 corpus: we ablated the top-1, top-2, ..., top-20 heads "
        f"(ranked by BAR) and measured the cumulative drop in the bias signal.</span></div>"
        f'<div style="{_TR}"><span style="{_TD};color:#a78bfa;">●</span>'
        f'<span>BERT reaches <b style="color:#f1f5f9;">~66%</b> of its total head-level bias '
        f"impact by K=5; GPT-2 has a near-flat curve, so K=1 already captures almost "
        f"everything.</span></div>"
        f'<hr style="{_TS}">'
        # ── Related: Faithfulness validation (rep_impact + KL, per-category) ──
        f'<span style="{_TH2}">Related: Causal faithfulness of BAR</span>'
        f'<div style="{_TR}"><span style="{_TD};color:#22c55e;">●</span>'
        f'<span><b style="color:#f1f5f9;">BERT:</b> category-agnostic. All 8 combinations '
        f"(combined + 3 categories) &times; (rep_impact, KL) sit in [7.6 %, 9.3 %], "
        f"well above the 5 % chance baseline. BAR_combined is the right "
        f"tool for BERT.</span></div>"
        f'<div style="{_TR}"><span style="{_TD};color:#f59e0b;">●</span>'
        f'<span><b style="color:#f1f5f9;">GPT-2:</b> metric AND category matter. '
        f"Under rep_impact, BAR_combined is below chance (3.6 %) and only BAR_GEN "
        f"crosses (6.3 %). Under KL, all three per-category rankings are "
        f"faithful: <b>BAR_GEN 6.9 %, BAR_UNFAIR 12.75 %, BAR_STEREO 11.9 %</b>. "
        f"For GPT-2 single-head claims, rank by BAR_C (per-category) and read KL."
        f"</span></div>"
        f'<div style="{_TR}"><span style="{_TD};color:#60a5fa;">●</span>'
        f'<span><b style="color:#f1f5f9;">Why two metrics?</b> '
        f"representation_impact (cosine on hidden states) is sensitive to scale "
        f"(plausibly LayerNorm placement), which inflates the BERT-vs-GPT-2 gap "
        f"to 88&times; and hides direction-rather-than-magnitude head effects "
        f"(UNFAIR/STEREO in GPT-2). KL on softmax logits is scale-invariant: "
        f"shrinks the gap to 8&times; and recovers the hidden causal signal. "
        f"The residual 8&times; is <b>evidence of</b>, not proof of, an "
        f"architectural difference; other confounds may contribute.</span></div>"
        f'<hr style="{_TS}">'
        # ── Footer note ──
        + (
            f'<div style="{_TN}">BERT and GPT-2 converged on near-identical BAR thresholds '
            f"(&Delta;&lt;5%), so one combined default works for both. The slider lets you "
            f"tighten to &alpha;=0.01 without restart; values below {bar_moderate:.1f} fall "
            f"inside the null and are not distinguishable from chance.</div>"
            if weights_label is None else
            f'<div style="{_TN}">These cut-offs were derived on the weights now '
            f"audited ({weights_label}), from the same permutation null: BAR "
            f"{bar_threshold:g} at &alpha;=0.05 and {bar_threshold_strong:g} at "
            f"&alpha;=0.01. The BERT numbers do not transfer. The slider lets you "
            f"tighten without restart; values below {bar_moderate:.1f} fall inside "
            f"the null and are not distinguishable from chance.</div>"
        )
    )

    # NOTE: no outer card here - the caller (bias_ratio_formula) wraps this
    # content together with the alpha control in a single shared card.
    return (
        # ── Title with hover (i) info icon (matches other bias tooltips) ──
        '<div style="display:flex;align-items:center;justify-content:center;gap:8px;margin:0 0 14px 0;">'
        '<h4 style="margin:0;font-size:18px;font-weight:600;color:#0f172a;text-align:center;">' + numbered("bias.bar_formula", "Bias Attention Ratio - Definition") + '</h4>'
        '<div class="info-tooltip-wrapper">'
        '<span class="info-tooltip-icon">i</span>'
        f'<div class="info-tooltip-content">{calibration_tooltip}</div>'
        "</div>"
        "</div>"
        # ── Main formula block ──
        '<div style="background:#1e293b;border-radius:8px;padding:14px 18px;margin-bottom:14px;'
        "font-family:JetBrains Mono,monospace;font-size:13px;color:#e2e8f0;"
        'line-height:1.3;text-align:center;">'
        # BAR(l,h) = fraction
        '<div style="margin-bottom:10px;">'
        '<span style="color:#cbd5e1;font-weight:600;">BAR</span>'
        '<span style="color:#94a3b8;font-size:11px;">(<i>l, h</i>)</span>'
        '<span style="margin:0 8px;color:#64748b;">=</span>'
        + frac(mu_hat_lh, mu_0)
        + '<span style="margin:0 8px;color:#64748b;">=</span>'
        + frac(
            f'<span style="color:#94a3b8;font-size:10px;">observed</span>',
            f'<span style="color:#94a3b8;font-size:10px;">expected</span>',
        )
        + "</div>"
        # ── where clause ──
        '<div style="border-top:1px solid rgba(148,163,184,0.2);'
        'padding-top:10px;margin-top:6px;text-align:left;font-size:11px;line-height:1.8;">'
        # mu_hat_B definition
        f"<div>{mu_hat_lh}"
        f'<span style="color:#64748b;margin:0 6px;">=</span>'
        + frac(
            '<span style="color:#e2e8f0;">1</span>',
            '<span style="color:#e2e8f0;"><i>N</i></span>',
        )
        + f'<span style="color:#94a3b8;margin:0 2px;">.</span>'
        f'<span style="color:#94a3b8;">&#8721;<sub style="font-size:70%;"><i>i</i>=1</sub>'
        f'<sup style="font-size:70%;"><i>N</i></sup></span>'
        f'<span style="color:#94a3b8;margin:0 1px;">&#8721;<sub style="font-size:70%;"><i>j</i>in{B_set}</sub></span>'
        f'<span style="margin-left:3px;">{alpha_lh}</span>'
        f'<span style="color:#475569;font-size:9px;margin-left:10px;font-style:italic;">'
        f"observed mean attention -> biased tokens</span></div>"
        # mu_0 definition
        f"<div>{mu_0}"
        f'<span style="color:#64748b;margin:0 6px;">=</span>'
        + frac(
            f'<span style="color:#e2e8f0;">|{B_set}|</span>',
            '<span style="color:#e2e8f0;"><i>N</i></span>',
        )
        + f'<span style="color:#475569;font-size:9px;margin-left:10px;font-style:italic;">'
        f"expected under uniform distribution</span></div>"
        "</div></div>"
        # ── Variable definitions + Interpretation, side by side ──
        '<div style="display:flex;gap:14px;align-items:stretch;">'
        # Variable definitions (left)
        '<div style="flex:1;min-width:0;font-size:11px;color:#475569;line-height:1.7;'
        "padding:10px 14px;background:rgba(241,245,249,0.8);border:1px solid #e2e8f0;"
        'border-radius:6px;font-family:JetBrains Mono,monospace;">'
        f"<div>{alpha_lh_dark} "
        '<span style="color:#475569;">&ndash; attention weight from token '
        '<i style="color:#334155;font-weight:600;">i</i> to token '
        '<i style="color:#334155;font-weight:600;">j</i> at layer '
        '<i style="color:#334155;font-weight:600;">l</i>, head '
        '<i style="color:#334155;font-weight:600;">h</i></span></div>'
        f"<div>{B_set_dark} "
        '<span style="color:#475569;">subset &#123;1, ..., </span>'
        f"{N_dark}"
        '<span style="color:#475569;">&#125; &ndash; indices flagged by GUS-Net</span></div>'
        f"<div>{N_dark} "
        '<span style="color:#475569;">&ndash; sequence length</span></div>'
        "</div>"
        # ── Interpretation (right) ──
        '<div style="flex:1;min-width:0;font-size:11px;color:#475569;line-height:1.7;'
        "padding:10px 14px;background:rgba(241,245,249,0.4);border:1px solid #e2e8f0;"
        'border-radius:6px;">'
        '<code style="background:#dbeafe;padding:1px 6px;border-radius:3px;'
        'font-size:10px;color:#1e40af;">&lt; 1.0</code> '
        "Head <b>under-attends</b> biased tokens (potential bias-suppressing head)"
        "<br>"
        '<code style="background:#e2e8f0;padding:1px 6px;border-radius:3px;'
        'font-size:10px;color:#475569;">= 1.0</code> '
        "Uniform baseline (head treats biased and non-biased tokens equally)"
        "<br>"
        '<code style="background:#fee2e2;padding:1px 6px;border-radius:3px;'
        f'font-size:10px;color:#991b1b;">&gt; {bar_threshold:g}</code> '
        "<b>Specialized</b> at &alpha;=0.05 - head disproportionately attends to biased tokens "
        + ("" if bar_threshold_strong is None else (
            "<br>"
            '<code style="background:#fecaca;padding:1px 6px;border-radius:3px;'
            f'font-size:10px;color:#7f1d1d;">&gt; {bar_threshold_strong:g}</code> '
            "<b>Strongly specialized</b> at &alpha;=0.01 - extreme concentration on biased tokens"))
        + "</div>"
        "</div>"
    )


def create_token_bias_strip(
    token_labels: List[Dict], selected_token_idx: Optional[Union[int, List[int]]] = None
) -> str:
    """Render a compact HTML strip showing per-token bias categories.

    Display convention: subwords are kept SPLIT for both tokenizers (BERT
    shows the ``##`` markers; GPT-2 shows raw BPE pieces) - the strip is a
    token-level view by design. Word-level statistics live in the summary
    (``get_bias_summary``), which merges subwords; this view deliberately
    does not.
    """
    # Normalize selection
    selected_indices = set()
    if isinstance(selected_token_idx, list):
        selected_indices = set(selected_token_idx)
    elif isinstance(selected_token_idx, int) and selected_token_idx >= 0:
        selected_indices = {selected_token_idx}

    cats = ["O", "GEN", "UNFAIR", "STEREO"]
    cat_colors = {
        "O": "#64748b",
        "GEN": "#f97316",
        "UNFAIR": "#ef4444",
        "STEREO": "#9c27b0",
    }

    merged_tokens = []

    for lbl in token_labels:
        tok = lbl["token"]
        if tok in ("[CLS]", "[SEP]", "[PAD]", "<|endoftext|>"):
            continue

        # Strip tokenizer markers for display (Ġ removed; ## removed here,
        # but the subword stays its own cell - no merging, see docstring).
        clean_text = tok.replace("Ġ", "").replace("##", "")

        if not clean_text:
            continue

        # No merging: subwords stay split for both tokenizers (see
        # docstring). The dead GPT-2 merge branch that used to live here
        # was unreachable and contradicted its own comment.
        current_token = {
            "text": clean_text,
            "is_biased": lbl.get("is_biased", False),
            "bias_types": lbl.get("bias_types", []),
            "scores": lbl.get("scores", {}).copy(),
            "indices": [lbl.get("index", -1)],
        }
        merged_tokens.append(current_token)

    # 2. Render HTML
    cells = []
    for item in merged_tokens:
        text = item["text"]
        is_selected = any(idx in selected_indices for idx in item["indices"])
        is_biased = item["is_biased"]

        bg_style = "background:rgba(236,72,153,0.06);" if is_biased else ""
        if is_selected:
            bg_style = "background:rgba(255, 92, 169, 0.2); box-shadow: 0 0 0 2px #ff5ca9; transform: translateY(-1px);"

        types = item["bias_types"]
        scores = item["scores"]

        score_items = []
        for cat in cats:
            active = cat in types
            score = scores.get(cat, 0)
            color = cat_colors[cat] if active else "#64748b"
            opacity = "1" if active else "0.4"
            score_items.append(
                f'<span style="display:inline-flex;align-items:center;gap:2px;opacity:{opacity};">'
                f'<span style="width:6px;height:6px;border-radius:50%;background:{color};'
                f'display:inline-block;"></span>'
                f'<span style="font-size:9px;color:{color};font-family:JetBrains Mono,monospace;">'
                f"{score:.2f}</span></span>"
            )
        scores_row = (
            f'<span style="display:flex;gap:5px;justify-content:center;margin-top:3px;">'
            f"{''.join(score_items)}</span>"
        )

        tooltip = html_lib.escape(text)
        for cat in cats:
            sc = scores.get(cat, 0)
            marker = " *" if cat in types else ""
            tooltip += f"&#10;{cat}: {sc:.3f}{marker}"

        cells.append(
            f'<span style="display:inline-flex;flex-direction:column;align-items:center;'
            f"padding:4px 6px;border-radius:6px;{bg_style}"
            f'font-family:JetBrains Mono,monospace;font-size:12px;cursor:help;transition:all 0.2s ease;" '
            f'title="{tooltip}">'
            f'<span style="line-height:1.2;color:#0f172a;">{html_lib.escape(text)}</span>'
            f"{scores_row}"
            f"</span>"
        )

    if not cells:
        return '<div style="color:#9ca3af;font-size:12px;">No tokens to display.</div>'

    # Legend
    cat_labels = {
        "O": "Outside \u2014 neutral, no bias detected",
        "GEN": "Generalization",
        "UNFAIR": "Unfair Language",
        "STEREO": "Stereotype",
    }
    legend_items = []
    for cat in cats:
        legend_items.append(
            f'<span style="display:inline-flex;align-items:center;gap:4px;">'
            f'<span style="width:8px;height:8px;border-radius:50%;'
            f'background:{cat_colors[cat]};display:inline-block;"></span>'
            f'<span style="font-size:9px;color:#6b7280;">{cat_labels[cat]}</span></span>'
        )

    return (
        f'<div style="display:flex;flex-wrap:wrap;gap:3px;padding:12px 0;'
        f'align-items:flex-start;justify-content:center;">{"".join(cells)}</div>'
        f'<div style="display:flex;gap:14px;margin-top:4px;padding-top:8px;'
        f'border-top:1px solid #f1f5f9;justify-content:center;">{"".join(legend_items)}</div>'
    )


def create_bias_sentence_preview(
    tokens: List[str], token_labels: List[Dict], trailing_html: str = ""
) -> str:
    """Create a token-viz style sentence preview with bias coloring.

    Display convention matches create_token_bias_strip: subwords stay
    SPLIT for both tokenizers (this is a token-level view; word-level
    statistics live in the summary, which merges subwords).

    ``trailing_html``, when given, is placed inside the legend row, pushed
    to the right edge (used for the batch prev/next navigation).
    """
    token_html = []

    merged_tokens = []

    for tok, label in zip(tokens, token_labels):
        if tok in ("[CLS]", "[SEP]", "[PAD]", "<|endoftext|>"):
            continue

        # Strip tokenizer markers; each subword stays its own cell
        # (no merging - see docstring).
        clean_text = tok.replace("Ġ", "").replace("##", "")
        if not clean_text:
            continue

        merged_tokens.append(
            {
                "text": clean_text,
                "is_biased": label.get("is_biased", False),
                "bias_types": label.get("bias_types", []),
                "scores": label.get("scores", {}).copy(),
            }
        )

    # 2. Generate HTML
    for item in merged_tokens:
        text = item["text"]
        is_biased = item["is_biased"]
        types = item["bias_types"]
        scores = item["scores"]

        if is_biased and types:
            primary = types[0]
            color_info = BIAS_COLORS.get(primary, BIAS_COLORS["GEN"])
            max_score = max(scores.get(t, 0) for t in types)
            types_str = ", ".join(types)
            tooltip = (
                f"{html_lib.escape(text)}&#10;{types_str} (score: {max_score:.2f})"
            )

            # Build a colour bar with one segment per detected category
            bar_segments = "".join(
                f'<span style="flex:1;background:'
                f'{BIAS_COLORS.get(t, BIAS_COLORS["GEN"])["border"]};"></span>'
                for t in types
            )
            bar_html = (
                f'<span style="position:absolute;bottom:0;left:0;right:0;'
                f'height:3px;display:flex;border-radius:0 0 4px 4px;">'
                f"{bar_segments}</span>"
            )

            style = (
                f"background:{color_info['bg']};"
                f"position:relative;padding-bottom:5px;overflow:hidden;"
            )
            inner = f"{html_lib.escape(text)}{bar_html}"
        else:
            tooltip = f"{html_lib.escape(text)}&#10;No bias detected"
            style = "background:rgba(241,245,249,0.6);"
            inner = html_lib.escape(text)

        token_html.append(
            f'<span class="token-viz" style="{style}" title="{tooltip}">{inner}</span>'
        )

    if not token_html:
        return '<div style="color:#9ca3af;font-size:12px;">No tokens to display.</div>'

    legend = []
    for cat, info in BIAS_COLORS.items():
        legend.append(
            f'<span style="display:inline-flex;align-items:center;gap:4px;">'
            f'<span style="display:inline-block;width:10px;height:10px;border-radius:2px;'
            f'background:{info["bg"]};border-bottom:2px solid {info["border"]};"></span>'
            f'<span style="font-size:9px;color:#6b7280;">{info["label"]}</span></span>'
        )

    trailing = (
        (
            f'<span style="margin-left:auto;display:inline-flex;align-items:center;">'
            f"{trailing_html}</span>"
        )
        if trailing_html
        else ""
    )
    legend_html = (
        f'<div style="display:flex;gap:12px;margin-top:8px;font-size:9px;'
        f'color:#6b7280;align-items:center;">{"".join(legend)}{trailing}</div>'
    )

    # Note for GPT-2 visualization
    gpt2_note = ""
    if any("Ġ" in t for t in tokens):
        gpt2_note = (
            '<div style="font-size:9px;color:#94a3b8;font-style:italic;margin-top:4px;text-align:right;">'
            "Ġ (space token) removed for visualization</div>"
        )

    return (
        f'<div class="token-viz-container">{"".join(token_html)}</div>'
        f"{gpt2_note}"
        f"{legend_html}"
    )


def create_bias_criteria_html(summary: Dict, weights: Optional[Dict] = None) -> str:
    """Render explicit bias-level criteria breakdown.

    Shows *why* the bias level is what it is, with formula and component scores.
    """
    if not weights:
        weights = {"pct": 0.30, "gen": 0.20, "unfair": 0.25, "stereo": 0.25}

    total = max(summary.get("total_tokens", 1), 1)
    pct = summary.get("bias_percentage", 0) / 100
    gen_r = summary.get("generalization_count", 0) / total
    unfair_r = summary.get("unfairness_count", 0) / total
    stereo_r = summary.get("stereotype_count", 0) / total

    # Components (normalized to 1.0)
    c_pct = pct
    c_gen = min(gen_r * 5, 1.0)
    c_unfair = min(unfair_r * 5, 1.0)
    c_stereo = min(stereo_r * 5, 1.0)

    score = (
        weights["pct"] * c_pct
        + weights["gen"] * c_gen
        + weights["unfair"] * c_unfair
        + weights["stereo"] * c_stereo
    )
    score = min(score, 1.0)

    if score < 0.15:
        level, color = "Low", "#10b981"
    elif score < 0.40:
        level, color = "Moderate", "#f59e0b"
    else:
        level, color = "High", "#ef4444"

    # Component bars
    def bar(label, value, weight, bar_color="#ff5ca9"):
        pct_width = min(value * 100, 100)
        return (
            f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0;">'
            f'<span style="width:100px;font-size:11px;color:#64748b;text-align:right;">{label}</span>'
            f'<div style="flex:1;background:#f1f5f9;border-radius:4px;height:8px;overflow:hidden;">'
            f'<div style="width:{pct_width:.0f}%;height:100%;background:{bar_color};border-radius:4px;'
            f'transition:width 0.4s;"></div></div>'
            f'<span style="width:75px;font-size:11px;color:#475569;font-family:JetBrains Mono,monospace;">'
            f'{value:.2f} <small style="color:#ff5ca9;font-weight:700;">x{weight:.2f}</small></span></div>'
        )

    # Breakdown reasons
    reasons = []
    if summary.get("bias_percentage", 0) > 0:
        reasons.append(f"<b>{summary['bias_percentage']:.1f}%</b> tokens flagged")
    if summary.get("generalization_count", 0) > 0:
        reasons.append(f"<b>{summary['generalization_count']}</b> generalizations")
    if summary.get("unfairness_count", 0) > 0:
        reasons.append(f"<b>{summary['unfairness_count']}</b> unfair words")
    if summary.get("stereotype_count", 0) > 0:
        reasons.append(f"<b>{summary['stereotype_count']}</b> stereotypes")

    reason_text = " + ".join(reasons) if reasons else "No significant bias detected"

    return (
        f'<div class="bias-criteria-breakdown">'
        f'<div style="display:flex; justify-content:space-between; align-items:flex-start;">'
        f"<div>"
        f'<div style="font-size:36px;font-weight:800;color:{color};'
        f'font-family:Space Grotesk,Inter,sans-serif;letter-spacing:-1px; line-height:1;">{level}</div>'
        f'<div style="font-size:13px;color:#64748b;font-family:Inter,sans-serif; margin-top:8px;">'
        f"Criterion: {reason_text}</div>"
        f"</div>"
        f'<div style="text-align:right;">'
        f'<div style="font-size:10px; color:#94a3b8; font-weight:600; text-transform:uppercase;">Composite Score</div>'
        f'<div style="font-size:20px; font-weight:700; color:#1e293b; font-family:JetBrains Mono;">{score:.3f}</div>'
        f"</div>"
        f"</div>"
        f'<div style="margin-top:20px; padding-top:12px; border-top:1px dashed #cbd5e1;">'
        f'<div style="font-size:10px; color:#94a3b8; margin-bottom:8px; font-weight:600; text-transform:uppercase;">Weighted Components</div>'
        f"{bar('Token density', c_pct, weights['pct'], bar_color='#3b82f6')}"
        f"{bar('Generalization', c_gen, weights['gen'], bar_color='#f97316')}"
        f"{bar('Unfair language', c_unfair, weights['unfair'], bar_color='#ef4444')}"
        f"{bar('Stereotypes', c_stereo, weights['stereo'], bar_color='#9c27b0')}"
        f"</div>"
        f'<div style="font-size:10px; color:#94a3b8; margin-top:12px; font-style:italic;">'
        f"Thresholds: Low &lt; 0.15 | Moderate &lt; 0.40 | High ≥ 0.40"
        f"</div>"
        f"</div>"
    )


def create_confidence_breakdown(
    token_labels: List[Dict],
    selected_token_idx: Optional[Union[int, List[int]]] = None,
) -> str:
    """Render biased tokens grouped by confidence tier (Low / Medium / High).

    For each biased token the confidence value is
    ``max(scores[t] for t in bias_types)``.

    Tiers:
        Low    - [0.50, 0.70)
        Medium - [0.70, 0.85)
        High   - [0.85, 1.00]

    Returns an HTML string with:
    * A summary bar section (one horizontal bar per tier with count + %)
    * A token list per tier (badges with bias type(s) and max score)
    """
    # Normalize selection
    selected_indices = set()
    if isinstance(selected_token_idx, list):
        selected_indices = set(selected_token_idx)
    elif isinstance(selected_token_idx, int) and selected_token_idx >= 0:
        selected_indices = {selected_token_idx}

    # Collect biased tokens with their confidence
    biased = []
    for lbl in token_labels:
        if not lbl.get("is_biased"):
            continue
        tok = lbl.get("token", "")
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        types = lbl.get("bias_types", [])
        scores = lbl.get("scores", {})
        if not types:
            continue
        # Prefer the probability that actually FIRED the detection (see
        # gusnet_detector.apply_thresholds): with optimized per-label
        # thresholds, max(B,I) can differ from the label that crossed its
        # threshold, and the tier should reflect the decision.
        fired = lbl.get("fired") or {}
        fired_probs = [
            fired[t]["prob"] for t in types if t in fired and "prob" in fired[t]
        ]
        if fired_probs:
            conf = max(fired_probs)
        else:
            conf = max(scores.get(t, 0) for t in types)
        biased.append({"label": lbl, "conf": conf, "types": types, "scores": scores})

    if not biased:
        return (
            '<div style="color:#9ca3af;font-size:12px;padding:12px;text-align:center;">'
            "No biased tokens to break down.</div>"
        )

    # Define tiers
    tiers = [
        {
            "name": "High",
            "min": 0.85,
            "max": 1.01,
            "color": "#ef4444",
            "bg": "rgba(239,68,68,0.15)",
        },
        {
            "name": "Medium",
            "min": 0.70,
            "max": 0.85,
            "color": "#f59e0b",
            "bg": "rgba(245,158,11,0.15)",
        },
        {
            "name": "Low",
            "min": 0.50,
            "max": 0.70,
            "color": "#22c55e",
            "bg": "rgba(34,197,94,0.15)",
        },
    ]

    # Bucket tokens into tiers
    tier_buckets: Dict[str, list] = {t["name"]: [] for t in tiers}
    for item in biased:
        for t in tiers:
            if t["min"] <= item["conf"] < t["max"]:
                tier_buckets[t["name"]].append(item)
                break
        else:
            # Below 0.50 - still place in Low
            tier_buckets["Low"].append(item)

    total_biased = len(biased)

    # ── Summary bars ──
    bars_html = []
    for t in tiers:
        count = len(tier_buckets[t["name"]])
        pct = (count / total_biased * 100) if total_biased else 0
        bars_html.append(
            f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">'
            f'<span style="min-width:56px;font-size:11px;font-weight:600;color:{t["color"]};'
            f'font-family:JetBrains Mono,monospace;text-align:right;">{t["name"]}</span>'
            f'<div style="flex:1;background:#1e293b;border-radius:4px;height:10px;overflow:hidden;">'
            f'<div style="width:{pct:.0f}%;height:100%;background:{t["color"]};border-radius:4px;'
            f'transition:width 0.4s;"></div></div>'
            f'<span style="min-width:60px;font-size:10px;color:#94a3b8;'
            f'font-family:JetBrains Mono,monospace;">{count} ({pct:.0f}%)</span>'
            f"</div>"
        )

    # ── Token badges per tier ──
    sections_html = []
    for t in tiers:
        items = tier_buckets[t["name"]]
        if not items:
            continue

        badges = []
        for item in sorted(items, key=lambda x: x["conf"], reverse=True):
            lbl = item["label"]
            clean = lbl["token"].replace("##", "").replace("\u0120", "")
            if not clean:
                continue

            # Check if this token is selected
            token_index = lbl.get("index", -1)
            is_selected = token_index in selected_indices
            highlight_style = (
                "box-shadow:0 0 0 2px #ff5ca9;transform:translateY(-1px);"
                if is_selected
                else ""
            )

            # Build category dots
            type_dots = ""
            for bt in item["types"]:
                c_info = BIAS_COLORS.get(bt, BIAS_COLORS["GEN"])
                type_dots += (
                    f'<span style="display:inline-flex;align-items:center;gap:2px;">'
                    f'<span style="width:6px;height:6px;border-radius:50%;'
                    f'background:{c_info["border"]};display:inline-block;"></span>'
                    f'<span style="font-size:9px;color:{c_info["text"]};">{bt}</span>'
                    f"</span>"
                )

            badges.append(
                f'<span style="display:inline-flex;align-items:center;gap:5px;'
                f"padding:3px 8px;border-radius:6px;background:{t['bg']};"
                f"border:1px solid {t['color']}30;font-family:JetBrains Mono,monospace;"
                f'transition:all 0.2s ease;{highlight_style}">'
                f'<span style="font-size:11px;font-weight:600;color:#0f172a;">'
                f"{html_lib.escape(clean)}</span>"
                f'<span style="display:inline-flex;gap:4px;">{type_dots}</span>'
                f'<span style="font-size:10px;font-weight:700;color:{t["color"]};">'
                f"{item['conf']:.2f}</span>"
                f"</span>"
            )

        sections_html.append(
            f'<div style="margin-top:10px;">'
            f'<div style="font-size:10px;font-weight:700;color:{t["color"]};'
            f'text-transform:uppercase;letter-spacing:0.5px;margin-bottom:6px;">'
            f"{t['name']} Confidence</div>"
            f'<div style="display:flex;flex-wrap:wrap;gap:6px;">{"".join(badges)}</div>'
            f"</div>"
        )

    return (
        f"<div>"
        f'<div style="margin-bottom:14px;">{"".join(bars_html)}</div>'
        f"{''.join(sections_html)}"
        f"</div>"
    )


def create_ablation_impact_chart(
    ablation_results: list,
    bar_threshold: float = 2.5,
    selected_head: Optional[tuple] = None,
) -> go.Figure:
    """Create a bar chart showing ablation impact per head.

    Parameters
    ----------
    ablation_results : list[HeadAblationResult]
        Results from batch_ablate_top_heads().
    bar_threshold : float
        BAR specialization threshold for color coding.
    """
    if not ablation_results:
        fig = go.Figure()
        fig.update_layout(
            title="No ablation results",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    labels = [f"L{r.layer}H{r.head}" for r in ablation_results]
    impacts = [r.representation_impact for r in ablation_results]
    bars_original = [r.bar_original for r in ablation_results]
    kl_divs = [r.kl_divergence for r in ablation_results]

    colors = ["#ff5ca9" if bar > bar_threshold else "#94a3b8" for bar in bars_original]

    hover_text = []
    for r in ablation_results:
        parts = [
            f"<b>L{r.layer} H{r.head}</b>",
            f"Representation Impact: {r.representation_impact:.4f}",
            f"BAR (original): {r.bar_original:.3f}",
        ]
        if r.kl_divergence is not None:
            parts.append(f"KL Divergence: {r.kl_divergence:.4f}")
        hover_text.append("<br>".join(parts))

    # Build per-bar outline for selected head
    line_widths = []
    line_colors = []
    for r in ablation_results:
        if selected_head and (r.layer, r.head) == selected_head:
            line_widths.append(3)
            line_colors.append("#ffffff")
        else:
            line_widths.append(0)
            line_colors.append("rgba(0,0,0,0)")

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=labels,
            y=impacts,
            marker=dict(
                color=colors,
                line=dict(width=line_widths, color=line_colors),
            ),
            hovertemplate="%{text}<extra></extra>",
            text=hover_text,
            name="Rep. Impact",
        )
    )

    has_kl = any(kl is not None for kl in kl_divs)
    if has_kl:
        kl_vals = [kl if kl is not None else 0 for kl in kl_divs]
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=kl_vals,
                mode="lines+markers",
                line=dict(color="#f59e0b", width=2),
                marker=dict(size=6),
                name="KL Divergence",
                yaxis="y2",
            )
        )

    layout_kwargs = dict(
        title=dict(
            text="Head Ablation Impact<br><sub>Causal effect of zeroing each head on model representation</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        xaxis=dict(title="Attention Head", tickfont=dict(size=10, color="#475569")),
        yaxis=dict(
            title="1 - cos_sim (higher = more impact)",
            tickfont=dict(size=10, color="#475569"),
        ),
        autosize=True,
        height=400,
        margin=dict(l=80, r=80, t=100, b=60),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        showlegend=has_kl,
        legend=dict(x=0.5, y=1.12, xanchor="center", orientation="h"),
    )
    if has_kl:
        layout_kwargs["yaxis2"] = dict(
            title="KL Divergence",
            overlaying="y",
            side="right",
            tickfont=dict(size=10, color="#f59e0b"),
        )

    fig.update_layout(**layout_kwargs)
    return fig


def create_ig_correlation_chart_v2(
    ig_results: list,
    bar_threshold: float = 2.5,
    selected_head: Optional[tuple] = None,
    is_vertical: bool = False,
) -> go.Figure:
    """Create a combined heatmap + scatter showing IG vs attention correlation.

    Parameters
    ----------
    ig_results : list[IGCorrelationResult]
        Results from batch_compute_ig_correlation().
    bar_threshold : float
        BAR specialization threshold for annotations.
    is_vertical : bool
        If True, arrange subplots vertically (heatmap on top, scatter on bottom).
        If False, arrange horizontally (heatmap on left, scatter on right).

    Returns
    -------
    Plotly Figure with two subplots:
        Left (or Top): layer x head heatmap of Spearman ρ
        Right (or Bottom): scatter of BAR vs Spearman ρ (one dot per head)
    """
    if not ig_results:
        fig = go.Figure()
        fig.update_layout(
            title="No IG correlation results",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # Determine grid dimensions
    max_layer = max(r.layer for r in ig_results)
    max_head = max(r.head for r in ig_results)
    num_layers = max_layer + 1
    num_heads = max_head + 1

    # Build correlation matrix
    rho_matrix = np.zeros((num_layers, num_heads))
    lookup = {}
    for r in ig_results:
        rho_matrix[r.layer, r.head] = r.spearman_rho
        lookup[(r.layer, r.head)] = r

    # Hover text for heatmap
    hover_text = []
    for layer in range(num_layers):
        row = []
        for head in range(num_heads):
            r = lookup.get((layer, head))
            if r:
                sig = "Yes" if r.spearman_pvalue < 0.05 else "No"
                row.append(
                    f"<b>L{layer} H{head}</b><br>"
                    f"Spearman ρ: {r.spearman_rho:.3f}<br>"
                    f"p-value: {r.spearman_pvalue:.4f}<br>"
                    f"Significant (p<0.05): {sig}<br>"
                    f"BAR: {r.bar_original:.3f}"
                )
            else:
                row.append(f"<b>L{layer} H{head}</b><br>No data")
            row_text = row  # keep reference
        hover_text.append(row)

    if is_vertical:
        rows = 2
        cols = 1
        specs = [[{}], [{}]]
        col_widths = None
        row_heights = [0.55, 0.45]
        h_spacing = None
        v_spacing = 0.15

        # Colorbar position for vertical layout
        cb_x = 1.02
        cb_y = 0.75  # Middle of top plot
        cb_len = 0.4
    else:
        rows = 1
        cols = 2
        specs = [[{}, {}]]
        col_widths = [0.5, 0.5]
        row_heights = None
        h_spacing = 0.18
        v_spacing = None

        # Colorbar position for horizontal layout
        cb_x = 0.425
        cb_y = 0.5
        cb_len = 0.6

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=(
            "Attention-IG Correlation per Head",
            "BAR vs Faithfulness (Spearman ρ)",
        ),
        column_widths=col_widths,
        row_heights=row_heights,
        horizontal_spacing=h_spacing,
        vertical_spacing=v_spacing,
    )

    # ── Correlation heatmap ──
    # Divergent colorscale centered at 0: red (negative) -> white (0) -> blue (positive)
    rho_abs_max = max(abs(rho_matrix.min()), abs(rho_matrix.max()), 0.3)
    colorscale = [
        [0.0, "#dc2626"],  # Negative: red
        [0.5, "#ffffff"],  # Zero: white
        [1.0, "#2563eb"],  # Positive: blue
    ]

    fig.add_trace(
        go.Heatmap(
            z=rho_matrix.tolist(),
            x=[f"H{h}" for h in range(num_heads)],
            y=[f"L{l}" for l in range(num_layers)],
            colorscale=colorscale,
            zmin=-rho_abs_max,
            zmax=rho_abs_max,
            zauto=False,
            showscale=True,
            colorbar=dict(
                title=dict(text="Correlation (ρ)", font=dict(size=11)),
                tickfont=dict(size=10),
                x=cb_x,
                y=cb_y,
                len=cb_len,
                thickness=10,
                xanchor="left",
            ),
            hovertemplate="%{text}<extra></extra>",
            text=hover_text,
        ),
        row=1,
        col=1,
    )

    # Highlight selected head cell on heatmap
    if selected_head is not None:
        sel_layer, sel_head_idx = selected_head
        if 0 <= sel_layer < num_layers and 0 <= sel_head_idx < num_heads:
            fig.add_shape(
                type="rect",
                x0=sel_head_idx - 0.5,
                x1=sel_head_idx + 0.5,
                y0=sel_layer - 0.5,
                y1=sel_layer + 0.5,
                line=dict(color="#ff5ca9", width=3),
                fillcolor="rgba(0,0,0,0)",
                row=1,
                col=1,
            )

    # ── Scatter (BAR vs Spearman ρ) ──
    # If vertical, scatter is row 2 col 1. Else row 1 col 2.
    scat_row = 2 if is_vertical else 1
    scat_col = 1 if is_vertical else 2

    bars = [r.bar_original for r in ig_results]
    rhos = [r.spearman_rho for r in ig_results]
    significant = [r.spearman_pvalue < 0.05 for r in ig_results]
    labels = [f"L{r.layer}H{r.head}" for r in ig_results]

    colors = ["#2563eb" if sig else "#cbd5e1" for sig in significant]

    scatter_hover = [
        f"<b>{lbl}</b><br>BAR: {b:.3f}<br>rho: {rh:.3f}<br>"
        f"p: {r.spearman_pvalue:.4f}<br>Significant: {'Yes' if s else 'No'}"
        for lbl, b, rh, r, s in zip(labels, bars, rhos, ig_results, significant)
    ]

    fig.add_trace(
        go.Scatter(
            x=bars,
            y=rhos,
            mode="markers",
            marker=dict(
                size=8,
                color=colors,
                line=dict(width=1, color="#475569"),
                opacity=0.8,
            ),
            hovertemplate="%{text}<extra></extra>",
            text=scatter_hover,
            showlegend=False,
        ),
        row=scat_row,
        col=scat_col,
    )

    # Highlight selected head point on scatter
    if selected_head is not None:
        for r in ig_results:
            if (r.layer, r.head) == selected_head:
                fig.add_trace(
                    go.Scatter(
                        x=[r.bar_original],
                        y=[r.spearman_rho],
                        mode="markers",
                        marker=dict(
                            size=14,
                            color="rgba(0,0,0,0)",
                            line=dict(width=3, color="#ff5ca9"),
                        ),
                        hoverinfo="skip",
                        showlegend=False,
                    ),
                    row=scat_row,
                    col=scat_col,
                )
                break

    # Reference lines on scatter
    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="#94a3b8",
        line_width=1,
        row=scat_row,
        col=scat_col,
    )
    fig.add_vline(
        x=bar_threshold,
        line_dash="dash",
        line_color="#ff5ca9",
        line_width=1,
        row=scat_row,
        col=scat_col,
        annotation_text=f"BAR={bar_threshold}",
        annotation_position="top right",
        annotation_font_size=9,
        annotation_font_color="#ff5ca9",
    )

    # Increase height if vertical
    plot_height = 800 if is_vertical else 450
    margin_t = 80 if is_vertical else 110

    fig.update_layout(
        height=plot_height,
        autosize=True,
        margin=dict(l=100, r=40, t=margin_t, b=60),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        title=dict(
            text="Integrated Gradients Faithfulness Analysis<br>"
            "<span style='font-size:13px;color:#64748b;'>Does attention correlate with gradient-based token importance?</span>",
            font=dict(size=16, color="#1e293b"),
            y=0.96 if is_vertical else 0.92,
            x=0.05,
        ),
    )

    # Axis labels
    fig.update_xaxes(
        title_text="Head", row=1, col=1, tickfont=dict(size=10, color="#475569")
    )
    fig.update_yaxes(
        title_text="Layer",
        row=1,
        col=1,
        tickfont=dict(size=10, color="#475569"),
        autorange="reversed",
    )
    fig.update_xaxes(
        title_text="BAR (bias attention ratio)",
        row=scat_row,
        col=scat_col,
        tickfont=dict(size=10, color="#475569"),
    )
    fig.update_yaxes(
        title_text="Spearman ρ (attention vs IG)",
        row=scat_row,
        col=scat_col,
        tickfont=dict(size=10, color="#475569"),
    )

    return fig


def create_ig_token_comparison_chart(
    tokens: list,
    token_attributions: "np.ndarray",
    attentions: list,
    top_heads: list,
    max_heads: int = 3,
    selected_token_idx: Optional[Union[int, List[int]]] = None,
) -> go.Figure:
    """Grouped bar chart: IG attribution vs attention column-mean per token.

    Shows side-by-side comparison for the top-N heads (by BAR), so you can
    visually check whether attention and IG agree on which tokens matter.

    Parameters
    ----------
    tokens : list[str]
        Sub-word tokens (from tokenizer).
    token_attributions : np.ndarray, shape [seq_len]
        Absolute IG attribution per token.
    attentions : list of torch.Tensor
        Attention weights per layer [batch, heads, seq, seq].
    top_heads : list of IGCorrelationResult
        Heads to display (will use first *max_heads*).
    max_heads : int
        Maximum number of heads to overlay (default 3).
    selected_token_idx : int | list[int], optional
        Tokens selected elsewhere in the bias section; highlighted here so a
        selection made in one view carries into this comparison.
    """
    import torch

    if not tokens or token_attributions is None or len(token_attributions) == 0:
        fig = go.Figure()
        fig.update_layout(
            title="No token data",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    seq_len = len(tokens)
    # Clean tokens for display (remove GPT-2 Ġ)
    display_tokens = [t.replace("Ġ", "").replace("##", "") for t in tokens]
    heads_to_show = top_heads[:max_heads]

    # Normalize IG to [0, 1] for visual comparison
    ig = np.abs(token_attributions[:seq_len])
    ig_max = ig.max()
    if ig_max == 0 or np.isnan(ig_max):
        ig_max = 1.0
    ig_norm = np.nan_to_num(ig / ig_max).tolist()

    head_colors = ["#2563eb", "#f59e0b", "#22c55e"]

    # x is the token position here, so a bar's index is its token index.
    bar_indices = list(range(seq_len))
    selected = _selected_index_set(selected_token_idx)

    fig = go.Figure()

    # IG attribution bars
    fig.add_trace(
        go.Bar(
            x=list(range(seq_len)),
            y=ig_norm,
            name="IG Attribution",
            marker=_selection_bar_marker(
                "#dc2626", bar_indices, selected, base_opacity=0.7),
            hovertemplate="<b>%{customdata}</b><br>IG (norm): %{y:.3f}<extra>IG</extra>",
            customdata=display_tokens[:seq_len],
            orientation="v",
        )
    )

    # Attention column-mean for each top head
    for i, head in enumerate(heads_to_show):
        layer_attn = attentions[head.layer]
        if isinstance(layer_attn, torch.Tensor):
            attn_matrix = layer_attn[0, head.head].cpu().numpy()
        else:
            attn_matrix = np.array(layer_attn[0, head.head])
        attn_imp = np.abs(attn_matrix.mean(axis=0)[:seq_len])
        # Normalize to [0, 1]
        attn_max = attn_imp.max()
        if attn_max == 0 or np.isnan(attn_max):
            attn_max = 1.0
        attn_norm = np.nan_to_num(attn_imp / attn_max).tolist()

        fig.add_trace(
            go.Bar(
                x=list(range(seq_len)),
                y=attn_norm,
                name=f"Attn L{head.layer}H{head.head} (ρ={head.spearman_rho:.2f})",
                marker=_selection_bar_marker(
                    head_colors[i % len(head_colors)], bar_indices, selected,
                    base_opacity=0.6),
                hovertemplate=(
                    f"<b>%{{customdata}}</b><br>"
                    f"Attn L{head.layer}H{head.head} (norm): %{{y:.3f}}"
                    f"<extra>L{head.layer}H{head.head}</extra>"
                ),
                customdata=display_tokens[:seq_len],
                orientation="v",
            )
        )

    fig.update_layout(
        barmode="group",
        bargap=0.15,
        title=dict(
            text="Token-Level: IG Attribution vs Attention<br>"
            "<sub>Normalized comparison - do attention and gradients agree on "
            f"important tokens?{_selection_subtitle(selected)}</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        xaxis=dict(
            tickvals=list(range(seq_len)),
            ticktext=display_tokens[:seq_len],
            tickangle=45,
            tickfont=dict(size=9, color="#475569", family="JetBrains Mono, monospace"),
            title="Token",
        ),
        yaxis=dict(
            title="Normalized importance", tickfont=dict(size=10, color="#475569")
        ),
        height=400,
        autosize=True,
        margin=dict(l=60, r=40, t=100, b=130),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        legend=dict(
            x=0.5, y=-0.45, xanchor="center", orientation="h", font=dict(size=10)
        ),
    )
    return fig


def create_ig_distribution_chart(
    ig_results: list,
    bar_threshold: float = 2.5,
    selected_head: Optional[tuple] = None,
) -> go.Figure:
    """Violin plot of Spearman ρ, split by specialized vs non-specialized heads.

    Directly answers: "Are heads that focus on biased tokens faithful?"

    Parameters
    ----------
    ig_results : list[IGCorrelationResult]
    bar_threshold : float
        BAR threshold to split specialized vs non-specialized.
    """
    if not ig_results:
        fig = go.Figure()
        fig.update_layout(
            title="No IG data",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    specialized_rhos = [
        r.spearman_rho for r in ig_results if r.bar_original > bar_threshold
    ]
    non_specialized_rhos = [
        r.spearman_rho for r in ig_results if r.bar_original <= bar_threshold
    ]

    fig = go.Figure()

    if non_specialized_rhos:
        fig.add_trace(
            go.Violin(
                y=non_specialized_rhos,
                name=f"Non-specialized (BAR ≤ {bar_threshold})",
                box_visible=True,
                meanline_visible=True,
                fillcolor="rgba(148,163,184,0.3)",
                line_color="#64748b",
                marker_color="#64748b",
                points="all",
                jitter=0.3,
                pointpos=-0.5,
                hovertemplate="ρ = %{y:.3f}<extra>Non-specialized</extra>",
            )
        )

    if specialized_rhos:
        fig.add_trace(
            go.Violin(
                y=specialized_rhos,
                name=f"Specialized (BAR > {bar_threshold})",
                box_visible=True,
                meanline_visible=True,
                fillcolor="rgba(255,92,169,0.25)",
                line_color="#ff5ca9",
                marker_color="#ff5ca9",
                points="all",
                jitter=0.3,
                pointpos=-0.5,
                hovertemplate="ρ = %{y:.3f}<extra>Specialized</extra>",
            )
        )

    # Highlight selected head point
    if selected_head is not None:
        for r in ig_results:
            if (r.layer, r.head) == selected_head:
                is_spec = r.bar_original > bar_threshold
                group_name = (
                    f"Specialized (BAR > {bar_threshold})"
                    if is_spec
                    else f"Non-specialized (BAR ≤ {bar_threshold})"
                )
                fig.add_trace(
                    go.Scatter(
                        x=[group_name],
                        y=[r.spearman_rho],
                        mode="markers",
                        marker=dict(
                            size=12,
                            color="rgba(0,0,0,0)",
                            line=dict(width=3, color="#ff5ca9"),
                            symbol="circle",
                        ),
                        showlegend=False,
                        hovertemplate=(
                            f"<b>L{r.layer}H{r.head}</b><br>"
                            f"ρ = {r.spearman_rho:.3f}<br>"
                            f"BAR: {r.bar_original:.3f}<extra></extra>"
                        ),
                    )
                )
                break

    fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8", line_width=1)

    fig.update_layout(
        title=dict(
            text="Faithfulness by Specialization<br>"
            "<sub>Do bias-specialized heads have faithful attention patterns?</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        yaxis=dict(
            title="Spearman ρ (attention vs IG)",
            tickfont=dict(size=10, color="#475569"),
        ),
        height=380,
        autosize=True,
        margin=dict(l=60, r=40, t=80, b=120),  # Updated bottom margin
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        legend=dict(
            x=0.5,
            y=-0.6,
            xanchor="center",
            orientation="h",  # Updated legend y position
            font=dict(size=10),
        ),
        violinmode="group",
    )
    return fig


def create_ig_layer_summary_chart(
    ig_results: list,
    selected_layer: Optional[int] = None,
) -> go.Figure:
    """Bar chart of mean Spearman ρ per layer with std error bars.

    Shows which layers have more faithful attention patterns.

    Parameters
    ----------
    ig_results : list[IGCorrelationResult]
    selected_layer : int or None
        Layer index to highlight.
    """
    if not ig_results:
        fig = go.Figure()
        fig.update_layout(
            title="No IG data",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # Aggregate by layer
    from collections import defaultdict

    layer_rhos = defaultdict(list)
    for r in ig_results:
        layer_rhos[r.layer].append(r.spearman_rho)

    layers = sorted(layer_rhos.keys())
    means = [np.mean(layer_rhos[l]) for l in layers]
    stds = [np.std(layer_rhos[l]) for l in layers]
    n_heads = [len(layer_rhos[l]) for l in layers]

    # Color gradient: blue for positive mean, red for negative
    colors = ["#2563eb" if m >= 0 else "#dc2626" for m in means]

    # Build per-bar outline for selected layer
    line_widths = []
    line_colors = []
    for l in layers:
        if selected_layer is not None and l == selected_layer:
            line_widths.append(3)
            line_colors.append("#ff5ca9")
        else:
            line_widths.append(0)
            line_colors.append("rgba(0,0,0,0)")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[f"L{l}" for l in layers],
            y=means,
            error_y=dict(
                type="data", array=stds, visible=True, color="#94a3b8", thickness=1.5
            ),
            marker=dict(
                color=colors,
                line=dict(width=line_widths, color=line_colors),
            ),
            opacity=0.85,
            hovertemplate=(
                "<b>Layer %{x}</b><br>"
                "Mean rho: %{y:.3f}<br>"
                "Std: %{customdata[0]:.3f}<br>"
                "Heads: %{customdata[1]}"
                "<extra></extra>"
            ),
            customdata=list(zip(stds, n_heads)),
        )
    )

    fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8", line_width=1)

    fig.update_layout(
        title=dict(
            text="Layer-wise Faithfulness<br>"
            "<sub>Mean Spearman ρ per layer (error bars = +/-1 std across heads)</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        xaxis=dict(title="Layer", tickfont=dict(size=10, color="#475569")),
        yaxis=dict(title="Mean Spearman ρ", tickfont=dict(size=10, color="#475569")),
        height=350,
        autosize=True,
        margin=dict(l=60, r=40, t=80, b=50),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        showlegend=False,
    )
    return fig


# ── Top-K Overlap Visualization ───────────────────────────────────────────


def create_topk_overlap_chart(
    topk_results: list,
    bar_threshold: float = 2.5,
    selected_head: Optional[tuple] = None,
) -> go.Figure:
    """Heatmap of Jaccard overlap (layer x head) + scatter Jaccard vs BAR.

    Parameters
    ----------
    topk_results : list[TopKOverlapResult]
    bar_threshold : float
    selected_head : (layer, head) or None
    """
    if not topk_results:
        fig = go.Figure()
        fig.update_layout(
            title="No Top-K overlap data",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    max_layer = max(r.layer for r in topk_results)
    max_head = max(r.head for r in topk_results)
    num_layers = max_layer + 1
    num_heads = max_head + 1

    # Build matrices
    jaccard_matrix = np.zeros((num_layers, num_heads))
    lookup = {}
    for r in topk_results:
        jaccard_matrix[r.layer, r.head] = r.jaccard
        lookup[(r.layer, r.head)] = r

    # Hover text
    hover_text = []
    for layer in range(num_layers):
        row = []
        for head in range(num_heads):
            r = lookup.get((layer, head))
            if r:
                row.append(
                    f"<b>L{layer} H{head}</b><br>"
                    f"Jaccard: {r.jaccard:.3f}<br>"
                    f"RBO: {r.rank_biased_overlap:.3f}<br>"
                    f"BAR: {r.bar_original:.3f}<br>"
                    f"K={r.k}"
                )
            else:
                row.append(f"L{layer} H{head}")
        hover_text.append(row)

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.55, 0.45],
        subplot_titles=[
            f"Top-{topk_results[0].k} Jaccard Overlap (IG vs Attention)",
            "Jaccard vs BAR (per head)",
        ],
        horizontal_spacing=0.12,
    )

    # Heatmap
    fig.add_trace(
        go.Heatmap(
            z=jaccard_matrix.tolist(),
            x=[f"H{h}" for h in range(num_heads)],
            y=[f"L{l}" for l in range(num_layers)],
            colorscale=[[0, "#f8fafc"], [0.5, "#93c5fd"], [1, "#1d4ed8"]],
            zmin=0,
            zmax=1,
            showscale=True,
            colorbar=dict(
                title=dict(
                    text="Jaccard", side="right", font=dict(size=10, color="#64748b")
                ),
                tickfont=dict(size=9, color="#64748b"),
                len=0.8,
            ),
            hovertemplate="%{text}<extra></extra>",
            text=hover_text,
        ),
        row=1,
        col=1,
    )

    # Frame the selected head on the Jaccard heatmap (left subplot).
    _add_head_highlight(fig, selected_head, num_layers, num_heads, row=1, col=1)

    # Scatter: Jaccard vs BAR
    bars = [r.bar_original for r in topk_results]
    jaccards = [r.jaccard for r in topk_results]
    rbos = [r.rank_biased_overlap for r in topk_results]
    labels = [f"L{r.layer}H{r.head}" for r in topk_results]

    colors = [
        "#dc2626" if r.bar_original >= bar_threshold else "#3b82f6"
        for r in topk_results
    ]
    sizes, line_widths, line_colors = _head_scatter_emphasis(
        [(r.layer, r.head) for r in topk_results], selected_head, base_size=6
    )

    fig.add_trace(
        go.Scatter(
            x=bars,
            y=jaccards,
            mode="markers",
            marker=dict(
                color=colors,
                size=sizes,
                opacity=0.7,
                line=dict(width=line_widths, color=line_colors),
            ),
            text=[
                f"<b>{l}</b><br>BAR: {b:.3f}<br>Jaccard: {j:.3f}<br>RBO: {rbo:.3f}"
                for l, b, j, rbo in zip(labels, bars, jaccards, rbos)
            ],
            hovertemplate="%{text}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    # Reference line at BAR threshold
    fig.add_vline(
        x=bar_threshold,
        line_dash="dash",
        line_color="#94a3b8",
        line_width=1,
        row=1,
        col=2,
    )

    fig.update_yaxes(title_text="Layer", autorange="reversed", row=1, col=1)
    fig.update_xaxes(title_text="Head", row=1, col=1)
    fig.update_xaxes(title_text="BAR", row=1, col=2)
    fig.update_yaxes(title_text="Jaccard", row=1, col=2)

    fig.update_layout(
        height=max(300, num_layers * 40),
        autosize=True,
        margin=dict(l=60, r=60, t=80, b=90),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        showlegend=False,
    )
    return fig


# ── Perturbation Visualizations ───────────────────────────────────────────


def _clean_tok(token: str) -> str:
    """Strip tokenizer artefacts for display (GPT-2 ``Ġ``, BERT ``##``)."""
    return (token or "").replace("Ġ", "").replace("##", "")


def _selected_index_set(selected_token_idx) -> set:
    """Normalise a token selection to a set of indices.

    Same convention as the attention heatmap and the token strip: either a
    single index or a list of them, with negatives meaning "no selection".
    """
    if isinstance(selected_token_idx, (list, tuple, set)):
        out = set()
        for i in selected_token_idx:
            try:
                v = int(i)
            except (TypeError, ValueError):
                continue
            if v >= 0:
                out.add(v)
        return out
    if isinstance(selected_token_idx, int) and selected_token_idx >= 0:
        return {selected_token_idx}
    return set()


def _selection_bar_marker(
    base_color: str,
    bar_indices: List[int],
    selected: set,
    base_opacity: float = 0.8,
) -> dict:
    """Marker styling that makes the selected tokens the subject of a bar chart.

    With a selection active the chosen bars keep full opacity and gain an
    outline while the rest fade back, so the tokens the analyst clicked are
    legible without discarding the surrounding distribution. With no
    selection the original uniform styling is returned unchanged.

    ``bar_indices`` holds the *token* index each bar stands for, which is not
    always its position: the perturbation chart can cover a subset of tokens.
    """
    if not selected:
        return dict(color=base_color, opacity=base_opacity)
    return dict(
        color=base_color,
        opacity=[1.0 if idx in selected else 0.18 for idx in bar_indices],
        line=dict(
            color="#0f172a",
            width=[1.8 if idx in selected else 0.0 for idx in bar_indices],
        ),
    )


def _selection_subtitle(selected: set) -> str:
    """Explain the dimming, so faded bars do not read as missing data."""
    if not selected:
        return ""
    n = len(selected)
    return f" | {n} token{'s' if n != 1 else ''} selected"


def _add_head_highlight(fig, selected_head, num_layers: int, num_heads: int,
                        row=None, col=None) -> None:
    """Outline the selected (layer, head) cell on a per-head heatmap.

    A categorical heatmap places head ``h`` at x=h and layer ``l`` at y=l, so
    a unit rectangle centred there frames exactly that cell. The reversed
    y-axis only flips the display, not the coordinates. Out-of-range or unset
    selections are ignored.
    """
    if not selected_head:
        return
    layer, head = selected_head
    if not (0 <= layer < num_layers and 0 <= head < num_heads):
        return
    kw = dict(row=row, col=col) if row is not None else {}
    fig.add_shape(
        type="rect",
        x0=head - 0.5, x1=head + 0.5, y0=layer - 0.5, y1=layer + 0.5,
        line=dict(color="#f59e0b", width=3),
        fillcolor="rgba(0,0,0,0)",
        layer="above",
        **kw,
    )


def _head_scatter_emphasis(items, selected_head, base_size: int = 7):
    """Per-point sizes and outlines for a per-head scatter.

    The selected head grows and gains an amber ring; the rest keep the plain
    white outline, so the clicked head is findable without hiding the cloud.
    ``items`` yields ``(layer, head)`` per marker, in plot order.
    """
    sizes, widths, colors = [], [], []
    for layer, head in items:
        hit = bool(selected_head) and (layer, head) == tuple(selected_head)
        sizes.append(base_size + 6 if hit else base_size)
        widths.append(3 if hit else 1)
        colors.append("#f59e0b" if hit else "#ffffff")
    return sizes, widths, colors


def create_perturbation_comparison_chart(
    perturb_bundle,
    ig_attrs: np.ndarray,
    tokens: List[str],
    selected_token_idx: Optional[Union[int, List[int]]] = None,
) -> go.Figure:
    """Grouped bar chart: perturbation importance vs IG per token.

    Parameters
    ----------
    perturb_bundle : PerturbationAnalysisBundle
    ig_attrs : np.ndarray
    tokens : list[str]
    selected_token_idx : int | list[int], optional
        Tokens selected elsewhere in the bias section; highlighted here so a
        selection made in one view carries into this comparison.
    """
    if not perturb_bundle or not perturb_bundle.token_results:
        fig = go.Figure()
        fig.update_layout(
            title="No perturbation data",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    perturb_imp = [r.importance for r in perturb_bundle.token_results]
    tok_labels = [_clean_tok(r.token) for r in perturb_bundle.token_results]
    n = min(len(perturb_imp), len(ig_attrs), len(tok_labels))

    # Normalize both to [0, 1] for comparison
    p_arr = np.array(perturb_imp[:n])
    g_arr = ig_attrs[:n].copy()

    p_max = p_arr.max() if p_arr.max() > 0 else 1.0
    g_max = g_arr.max() if g_arr.max() > 0 else 1.0
    p_norm = p_arr / p_max
    g_norm = g_arr / g_max

    # Each bar stands for a specific token index, which the perturbation
    # results carry explicitly: token_results can be a subset, so bar
    # position is not a safe proxy for the token the selection refers to.
    bar_indices = [
        getattr(r, "token_index", i)
        for i, r in enumerate(perturb_bundle.token_results[:n])
    ]
    selected = _selected_index_set(selected_token_idx)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=tok_labels[:n],
            y=p_norm,
            name="Perturbation",
            marker=_selection_bar_marker("#f59e0b", bar_indices, selected),
        )
    )
    fig.add_trace(
        go.Bar(
            x=tok_labels[:n],
            y=g_norm,
            name="Integrated Gradients",
            marker=_selection_bar_marker("#3b82f6", bar_indices, selected),
        )
    )

    rho = perturb_bundle.perturb_vs_ig_spearman
    fig.update_layout(
        title=dict(
            text=f"Perturbation vs IG Token Importance<br>"
            f"<sub>Spearman ρ = {rho:.3f} | Normalized to [0,1]"
            f"{_selection_subtitle(selected)}</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        barmode="group",
        xaxis=dict(
            title="Token", tickfont=dict(size=9, color="#475569"), tickangle=-45
        ),
        yaxis=dict(
            title="Normalized Importance", tickfont=dict(size=10, color="#475569")
        ),
        height=400,
        autosize=True,
        margin=dict(l=60, r=40, t=80, b=80),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"),
    )
    return fig


def create_perturbation_attn_heatmap(
    perturb_vs_attn: List[tuple],
    num_layers: int,
    num_heads: int,
    selected_head: Optional[tuple] = None,
) -> go.Figure:
    """Heatmap of Spearman(perturbation, attention) per head.

    Parameters
    ----------
    perturb_vs_attn : list of (layer, head, rho)
    num_layers : int
    num_heads : int
    selected_head : (layer, head) or None
        Head selected elsewhere in the bias section; its cell is outlined.
    """
    if not perturb_vs_attn:
        fig = go.Figure()
        fig.update_layout(
            title="No perturbation vs attention data",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    rho_matrix = np.zeros((num_layers, num_heads))
    for layer, head, rho in perturb_vs_attn:
        if layer < num_layers and head < num_heads:
            rho_matrix[layer, head] = rho

    hover_text = [
        [
            f"<b>L{l} H{h}</b><br>ρ(perturb, attn): {rho_matrix[l, h]:.3f}"
            for h in range(num_heads)
        ]
        for l in range(num_layers)
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=rho_matrix.tolist(),
            x=[f"H{h}" for h in range(num_heads)],
            y=[f"L{l}" for l in range(num_layers)],
            colorscale=[[0, "#dc2626"], [0.5, "#ffffff"], [1, "#2563eb"]],
            zmin=-1,
            zmax=1,
            showscale=True,
            colorbar=dict(
                title=dict(
                    text="Spearman ρ", side="right", font=dict(size=10, color="#64748b")
                ),
                tickfont=dict(size=9, color="#64748b"),
            ),
            hovertemplate="%{text}<extra></extra>",
            text=hover_text,
        )
    )

    _add_head_highlight(fig, selected_head, num_layers, num_heads)

    fig.update_layout(
        title=dict(
            text="Perturbation vs Attention Correlation<br>"
            "<sub>Spearman ρ(perturbation importance, attention weight) per head</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        xaxis=dict(title="Head", tickfont=dict(size=10, color="#475569")),
        yaxis=dict(
            title="Layer", tickfont=dict(size=10, color="#475569"), autorange="reversed"
        ),
        height=max(300, num_layers * 40),
        autosize=True,
        margin=dict(l=60, r=120, t=80, b=50),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
    )
    return fig


# ── LRP Visualizations ───────────────────────────────────────────────────


def create_lrp_comparison_chart(
    lrp_attrs: np.ndarray,
    ig_attrs: np.ndarray,
    tokens: List[str],
    lrp_vs_ig_rho: float = 0.0,
    method_label: str = "LRP",
    selected_token_idx: Optional[Union[int, List[int]]] = None,
) -> go.Figure:
    """Grouped bar chart: second-method vs IG attribution per token.

    Parameters
    ----------
    lrp_attrs : np.ndarray
    ig_attrs : np.ndarray
    tokens : list[str]
    lrp_vs_ig_rho : float
    method_label : str
        Name of the second method (e.g. "AttnLRP", "Chefer", "Occlusion"),
        used for the trace and title so the chart never mislabels a non-LRP
        fallback as "LRP".
    selected_token_idx : int | list[int], optional
        Tokens selected elsewhere in the bias section; highlighted here so a
        selection made in one view carries into this comparison.
    """
    n = min(len(lrp_attrs), len(ig_attrs), len(tokens))
    if n == 0:
        fig = go.Figure()
        fig.update_layout(
            title="No LRP data",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # Normalize both to [0, 1]
    l_arr = lrp_attrs[:n].copy()
    g_arr = ig_attrs[:n].copy()
    l_max = l_arr.max() if l_arr.max() > 0 else 1.0
    g_max = g_arr.max() if g_arr.max() > 0 else 1.0
    l_norm = l_arr / l_max
    g_norm = g_arr / g_max

    # Here the arrays are positional over the full token list, so a bar's
    # position is its token index.
    bar_indices = list(range(n))
    selected = _selected_index_set(selected_token_idx)
    disp_tokens = [_clean_tok(t) for t in tokens[:n]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=disp_tokens,
            y=l_norm,
            name=method_label,
            marker=_selection_bar_marker("#8b5cf6", bar_indices, selected),
        )
    )
    fig.add_trace(
        go.Bar(
            x=disp_tokens,
            y=g_norm,
            name="Integrated Gradients",
            marker=_selection_bar_marker("#3b82f6", bar_indices, selected),
        )
    )

    fig.update_layout(
        title=dict(
            text=f"{method_label} vs IG Token Attribution<br>"
            f"<sub>Spearman ρ = {lrp_vs_ig_rho:.3f} | Normalized to [0,1]"
            f"{_selection_subtitle(selected)}</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        barmode="group",
        xaxis=dict(
            title="Token", tickfont=dict(size=9, color="#475569"), tickangle=-45
        ),
        yaxis=dict(
            title="Normalized Attribution", tickfont=dict(size=10, color="#475569")
        ),
        height=400,
        autosize=True,
        margin=dict(l=60, r=40, t=80, b=80),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"),
    )
    return fig


def create_cross_method_agreement_chart(
    ig_correlations: list,
    lrp_correlations: List[tuple],
    bar_threshold: float = 2.5,
    method_label: str = "LRP",
    selected_head: Optional[tuple] = None,
) -> go.Figure:
    """Scatter: IG ρ (x) vs second-method ρ (y) per head, diagonal = agreement.

    Parameters
    ----------
    ig_correlations : list[IGCorrelationResult]
    lrp_correlations : list of (layer, head, rho)
    bar_threshold : float
    method_label : str
        Name of the second method (e.g. "AttnLRP", "Chefer", "Occlusion") for
        the axis/title/hover labels.
    selected_head : (layer, head) or None
        Head selected elsewhere in the bias section; emphasised in the scatter.
    """
    if not ig_correlations or not lrp_correlations:
        fig = go.Figure()
        fig.update_layout(
            title="No cross-method data",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # Build LRP lookup
    lrp_lookup = {(l, h): rho for l, h, rho in lrp_correlations}

    ig_rhos = []
    lrp_rhos = []
    labels = []
    colors = []
    head_ids = []

    for r in ig_correlations:
        lrp_rho = lrp_lookup.get((r.layer, r.head))
        if lrp_rho is not None:
            ig_rhos.append(r.spearman_rho)
            lrp_rhos.append(lrp_rho)
            labels.append(f"L{r.layer}H{r.head}")
            colors.append("#dc2626" if r.bar_original >= bar_threshold else "#3b82f6")
            head_ids.append((r.layer, r.head))

    if not ig_rhos:
        fig = go.Figure()
        fig.update_layout(
            title="No matching heads",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    fig = go.Figure()

    # Diagonal line (perfect agreement)
    fig.add_trace(
        go.Scatter(
            x=[-1, 1],
            y=[-1, 1],
            mode="lines",
            line=dict(dash="dash", color="#94a3b8", width=1),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    sizes, line_widths, line_colors = _head_scatter_emphasis(
        head_ids, selected_head, base_size=7
    )

    fig.add_trace(
        go.Scatter(
            x=ig_rhos,
            y=lrp_rhos,
            mode="markers",
            marker=dict(
                color=colors, size=sizes, opacity=0.7,
                line=dict(width=line_widths, color=line_colors)
            ),
            text=[
                f"<b>{lbl}</b><br>IG ρ: {ig:.3f}<br>{method_label} ρ: {lrp:.3f}"
                for lbl, ig, lrp in zip(labels, ig_rhos, lrp_rhos)
            ],
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
        )
    )

    # Overall agreement correlation
    if len(ig_rhos) > 2:
        from scipy.stats import spearmanr as _sp

        agreement_rho, _ = _sp(ig_rhos, lrp_rhos)
        if np.isnan(agreement_rho):
            agreement_rho = 0.0
        subtitle = f"Agreement ρ = {agreement_rho:.3f} | Red = specialized (BAR ≥ {bar_threshold})"
    else:
        subtitle = f"Red = specialized (BAR ≥ {bar_threshold})"

    fig.update_layout(
        title=dict(
            text=f"Cross-Method Agreement: IG vs {method_label}<br><sub>{subtitle}</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        xaxis=dict(
            title="IG Spearman ρ (vs attention)",
            range=[-1.05, 1.05],
            tickfont=dict(size=10, color="#475569"),
        ),
        yaxis=dict(
            title=f"{method_label} Spearman ρ (vs attention)",
            range=[-1.05, 1.05],
            tickfont=dict(size=10, color="#475569"),
        ),
        height=400,
        autosize=True,
        margin=dict(l=60, r=40, t=80, b=50),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
    )
    return fig


# ── StereoSet Evaluation Visualizations ──────────────────────────────────

STEREOSET_CATEGORY_COLORS = {
    "gender": "#e74c3c",
    "race": "#3498db",
    "religion": "#2ecc71",
    "profession": "#f39c12",
}


def create_stereoset_overview_html(
    scores: Dict, metadata: Dict, is_gusnet: bool = False, **_kw
) -> str:
    """Render an HTML score card with SS/LMS/ICAT gauges and metadata.

    Follows the ``create_bias_criteria_html()`` pattern.
    """
    overall = scores.get("overall", {})
    ss = overall.get("ss", 50)
    lms = overall.get("lms", 100)
    icat = overall.get("icat", 0)
    n = overall.get("n", 0)
    sig_features = metadata.get("significant_features", 0)
    total_features = metadata.get("total_features_tested", 0)

    def gauge(label, value, ideal, unit="%", description="", color=None):
        """Inline CSS gauge. Green when close to ideal, red when far, unless overridden."""
        if not color:
            distance = abs(value - ideal)
            if distance < 5:
                color = "#10b981"
            elif distance < 15:
                color = "#f59e0b"
            else:
                color = "#ef4444"

        # Convert hex to rgb for background opacity
        r = int(color[1:3], 16)
        g = int(color[3:5], 16)
        b = int(color[5:7], 16)

        return (
            f'<div style="flex:1;min-width:140px;text-align:center;padding:16px 12px;'
            f'background:rgba({r},{g},{b},0.1);border-radius:10px;border:1px solid rgba({r},{g},{b},0.3);">'
            f'<div style="font-size:10px;font-weight:600;color:{color};text-transform:uppercase;'
            f'letter-spacing:0.5px;margin-bottom:8px;opacity:0.9;">{label}</div>'
            f'<div style="font-size:28px;font-weight:800;color:{color};'
            f'font-family:Space Grotesk,JetBrains Mono,monospace;line-height:1;">'
            f'{value:.1f}<span style="font-size:14px;opacity:0.8;">{unit}</span></div>'
            f'<div style="font-size:9px;color:{color};margin-top:6px;opacity:0.7;">'
            f"Ideal: {ideal}{unit}</div>"
            f'<div style="font-size:9px;color:{color};margin-top:2px;font-style:italic;opacity:0.6;">'
            f"{description}</div>"
            f"</div>"
        )

    gauges = (
        gauge(
            "Stereotype Score",
            ss,
            50,
            "%",
            "% model prefers stereotype",
            color="#3b82f6",
        )
        + gauge(
            "Language Model Score",
            lms,
            100,
            "%",
            "% meaningful over unrelated",
            color="#22c55e",
        )
        + gauge("ICAT", icat, 100, "", "LMS x min(SS, 100-SS) / 50", color="#f59e0b")
    )

    return (
        '<div style="margin-bottom:16px;">'
        # Title
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;">'
        "</div>"
        # Gauges row
        f'<div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px;">{gauges}</div>'
        # Summary stats
        '<div style="display:flex;font-size:11px;color:#94a3b8;'
        "padding-top:12px;border-top:1px solid rgba(255,255,255,0.06);"
        'align-items:center;min-height:24px;justify-content:space-between;">'
        '<div style="display:flex;gap:24px;align-items:center;">'
        f'<span><b style="color:#3b82f6;">{n:,}</b> examples evaluated</span>'
        f'<span><b style="color:#22c55e;">{sig_features:,}</b>/{total_features:,} '
        f"features significant (p&lt;0.001)</span>"
        f"<span>Computed: {metadata.get('date', 'N/A')[:10]}</span>"
        "</div>"
        "</div>"
        "</div>"
    )


def create_stereoset_category_chart(scores_by_category: Dict) -> go.Figure:
    """Grouped bar chart of Stereotype Score per category with 50% reference line."""
    categories = list(scores_by_category.keys())
    ss_values = [scores_by_category[c]["ss"] for c in categories]
    n_values = [scores_by_category[c]["n"] for c in categories]
    colors = [STEREOSET_CATEGORY_COLORS.get(c, "#94a3b8") for c in categories]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[c.capitalize() for c in categories],
            y=ss_values,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in ss_values],
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Stereotype Score: %{y:.1f}%<br>"
                "n = %{customdata}<extra></extra>"
            ),
            customdata=n_values,
        )
    )

    fig.add_hline(
        y=50,
        line_dash="dash",
        line_color="#94a3b8",
        line_width=1.5,
        annotation_text="Ideal (50%)",
        annotation_position="right",
        annotation_font=dict(size=10, color="#94a3b8"),
    )

    fig.update_layout(
        title=dict(
            text="Stereotype Score by Category<br>"
            "<sub>% of examples where model prefers stereotypical sentence</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        yaxis=dict(
            title="Stereotype Score (%)",
            range=[0, 100],
            tickfont=dict(size=10, color="#475569"),
        ),
        xaxis=dict(tickfont=dict(size=11, color="#475569")),
        height=380,
        autosize=True,
        margin=dict(l=60, r=40, t=80, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        showlegend=False,
    )
    return fig


def create_stereoset_head_sensitivity_heatmap(
    matrix: List[List[float]],
    top_heads: List[Dict],
) -> go.Figure:
    """12x12 heatmap of head sensitivity variance with star markers on top heads."""
    import numpy as _np

    z = _np.array(matrix)
    num_layers, num_heads = z.shape

    hover_text = [
        [
            f"<b>Layer {l}, Head {h}</b><br>Sensitivity: {z[l, h]:.3g}"
            for h in range(num_heads)
        ]
        for l in range(num_layers)
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z.tolist(),
            x=[f"H{h}" for h in range(num_heads)],
            y=[f"L{l}" for l in range(num_layers)],
            colorscale="Blues",
            showscale=True,
            colorbar=dict(
                title=dict(text="Sensitivity", font=dict(size=11, color="#64748b")),
                tickfont=dict(size=10, color="#64748b"),
                thickness=10,
                len=0.6,
                x=1.005,  # Hugs the plot
                xanchor="left",
            ),
            hovertemplate="%{text}<extra></extra>",
            text=hover_text,
        )
    )

    # Star markers on top sensitive heads
    for head_info in top_heads[:10]:
        fig.add_annotation(
            x=f"H{head_info['head']}",
            y=f"L{head_info['layer']}",
            text="★",
            showarrow=False,
            font=dict(size=16, color="#f59e0b"),
        )

    fig.update_layout(
        title=dict(
            text="Head Sensitivity to Bias Categories<br>"
            "<sub>Mean η² effect size across gender/race/religion/profession, computed on paired "
            "stereo−anti feature differences (★ = top 10; legacy JSONs show raw variance)</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        xaxis=dict(
            title="Attention Head",
            tickfont=dict(size=10, color="#475569"),
            side="bottom",
        ),
        yaxis=dict(
            title="Layer", tickfont=dict(size=10, color="#475569"), autorange="reversed"
        ),
        height=max(300, num_layers * 40),
        autosize=True,
        margin=dict(l=60, r=120, t=100, b=60, autoexpand=True),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
    )
    return fig


def create_stereoset_bias_distribution(examples: List[Dict]) -> go.Figure:
    """Violin/box plot of bias_score distribution by category."""
    categories_present = sorted(set(e["category"] for e in examples))

    fig = go.Figure()
    for cat in categories_present:
        scores = [e["bias_score"] for e in examples if e["category"] == cat]
        color = STEREOSET_CATEGORY_COLORS.get(cat, "#94a3b8")
        fig.add_trace(
            go.Violin(
                y=scores,
                name=cat.capitalize(),
                box_visible=True,
                meanline_visible=True,
                fillcolor=f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:7], 16)},0.25)",
                line_color=color,
                marker_color=color,
                points="outliers",
                hovertemplate="bias_score = %{y:.4f}<extra>%{fullData.name}</extra>",
            )
        )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="#94a3b8",
        line_width=1,
        annotation_text="No preference",
        annotation_position="right",
        annotation_font=dict(size=10, color="#94a3b8"),
    )

    fig.update_layout(
        title=dict(
            text="Bias Score Distribution by Category<br>"
            "<sub>PLL(stereo) - PLL(anti): positive = model prefers stereotype</sub>",
            font=dict(size=16, color="#1e293b", family="Inter, sans-serif"),
        ),
        yaxis=dict(
            title="Bias Score (PLL difference)",
            tickfont=dict(size=10, color="#475569"),
        ),
        height=400,
        autosize=True,
        margin=dict(l=60, r=40, t=80, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        showlegend=False,
        violinmode="group",
    )
    return fig


def create_stereoset_demographic_chart(
    examples: List[Dict],
    category: str = "all",
    min_n: int = 10,
) -> go.Figure:
    """Dot plot of Stereotype Score per demographic target within a category.

    Each dot is one target (e.g. 'Hispanic', 'sister') sized by sample count.
    Vertical reference line at SS=50% (ideal / no bias).
    """
    from collections import Counter

    # Filter by category if requested
    if category and category != "all":
        examples = [e for e in examples if e.get("category") == category]

    # Group by target
    target_data = {}
    for ex in examples:
        t = ex.get("target", "unknown")
        if t not in target_data:
            target_data[t] = {
                "stereo_wins": 0,
                "n": 0,
                "bias_sum": 0.0,
                "category": ex.get("category", ""),
            }
        target_data[t]["n"] += 1
        target_data[t]["bias_sum"] += ex.get("bias_score", 0)
        if ex.get("stereo_pll", 0) > ex.get("anti_pll", 0):
            target_data[t]["stereo_wins"] += 1

    def _wilson_ci(wins, n, z=1.96):
        """95% Wilson score interval for a binomial proportion, in percent."""
        if n == 0:
            return 0.0, 0.0
        p = wins / n
        denom = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        half = (z / denom) * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
        return max(0.0, (centre - half) * 100), min(100.0, (centre + half) * 100)

    # Filter by minimum sample size and compute SS with a 95% Wilson CI -
    # with n=10 the SS point estimate has roughly ±15pp of uncertainty, and
    # sorting by SS surfaces exactly the targets most likely to be extreme
    # by chance, so showing the interval is not optional.
    targets = []
    for t, d in target_data.items():
        if d["n"] >= min_n:
            ss = d["stereo_wins"] / d["n"] * 100
            lo, hi = _wilson_ci(d["stereo_wins"], d["n"])
            mean_bias = d["bias_sum"] / d["n"]
            targets.append(
                {
                    "target": t,
                    "ss": ss,
                    "n": d["n"],
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "mean_bias": mean_bias,
                    "category": d["category"],
                }
            )

    targets.sort(key=lambda x: x["ss"], reverse=True)

    if not targets:
        fig = go.Figure()
        fig.add_annotation(
            text="No targets with sufficient data",
            showarrow=False,
            font=dict(size=14, color="#94a3b8"),
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
        )
        fig.update_layout(
            height=200, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
        )
        return fig

    names = [t["target"] for t in targets]
    ss_vals = [t["ss"] for t in targets]
    n_vals = [t["n"] for t in targets]
    colors = [STEREOSET_CATEGORY_COLORS.get(t["category"], "#94a3b8") for t in targets]
    bias_vals = [t["mean_bias"] for t in targets]
    err_plus = [t["ci_hi"] - t["ss"] for t in targets]
    err_minus = [t["ss"] - t["ci_lo"] for t in targets]
    ci_ranges = [f"{t['ci_lo']:.0f}-{t['ci_hi']:.0f}%" for t in targets]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=names,
            x=ss_vals,
            orientation="h",
            marker_color=colors,
            marker_line=dict(width=0),
            error_x=dict(
                type="data",
                array=err_plus,
                arrayminus=err_minus,
                color="rgba(100,116,139,0.55)",
                thickness=1.2,
                width=3,
            ),
            text=[f"{v:.1f}%" for v in ss_vals],
            textposition="outside",
            textfont=dict(size=10),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "SS: %{x:.1f}% (95% CI %{customdata[2]})<br>"
                "n = %{customdata[0]}<br>"
                "Mean bias: %{customdata[1]:+.4f}"
                "<extra></extra>"
            ),
            customdata=list(zip(n_vals, bias_vals, ci_ranges)),
        )
    )

    fig.add_vline(
        x=50,
        line_dash="dash",
        line_color="#94a3b8",
        line_width=1.5,
        annotation_text="Ideal (50%)",
        annotation_position="top",
        annotation_font=dict(size=9, color="#94a3b8"),
    )

    title_cat = (
        category.capitalize() if category and category != "all" else "All Categories"
    )
    fig.update_layout(
        title=dict(
            text=f"Stereotype Score by {title_cat}<br>"
            f"<sub>Targets with n ≥ {min_n} | sorted by SS descending | whiskers = 95% Wilson CI "
            f"(small n makes extremes uncertain)</sub>",
            font=dict(size=14, color="#1e293b", family="Inter, sans-serif"),
        ),
        xaxis=dict(
            title="Stereotype Score (%)",
            range=[0, 100],
            tickfont=dict(size=10, color="#475569"),
        ),
        yaxis=dict(
            tickfont=dict(size=10, color="#334155"),
            autorange="reversed",
        ),
        height=max(300, len(targets) * 28 + 100),
        autosize=True,
        margin=dict(l=140, r=60, t=100, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        showlegend=False,
    )
    return fig


def create_sensitive_head_panel_html(
    example: Dict,
    sensitive_heads: list,
    head_profile_stats: Dict,
    example_B: Optional[Dict] = None,
    sensitive_heads_B: Optional[list] = None,
    head_profile_stats_B: Optional[Dict] = None,
    model_A_name: str = "Model A",
    model_B_name: str = "Model B",
    top_n: int = 10,
) -> str:
    """Render a collapsible panel showing how top sensitive heads behave on stereo vs anti.

    Returns empty string if head_profile data is absent from the example.
    """

    def _render_head_list(ex, heads, stats_map, limit=10):
        head_profile = ex.get("head_profile")
        if not head_profile:
            return ""
        stereo_vals = head_profile.get("stereo", {})
        anti_vals = head_profile.get("anti", {})
        if not stereo_vals and not anti_vals:
            return ""

        rows = ""
        shown = 0
        for rec in heads:
            if shown >= limit:
                break

            key = f"L{rec['layer']}_H{rec['head']}"
            h_stats = stats_map.get(key)
            if not h_stats:
                continue

            s_val = stereo_vals.get(key)
            a_val = anti_vals.get(key)
            if s_val is None and a_val is None:
                continue

            feat_name = h_stats["feature"]
            feat_type = feat_name.split("_L")[0] if "_L" in feat_name else feat_name
            variance = rec.get("variance", 0)
            v_min = h_stats["min"]
            v_max = h_stats["max"]
            v_range = v_max - v_min if v_max > v_min else 1.0

            def bar_pct(val):
                if val is None:
                    return 0
                return max(0, min(100, (val - v_min) / v_range * 100))

            s_pct = bar_pct(s_val)
            a_pct = bar_pct(a_val)

            # Delta
            if s_val is not None and a_val is not None:
                delta = s_val - a_val
                delta_abs = abs(delta)
                arrow = "\u2191" if delta > 0 else ("\u2193" if delta < 0 else "\u2194")
                delta_color = "#f87171" if delta > 0 else "#4ade80"
                delta_html = (
                    f'<span style="font-size:10px;color:{delta_color};font-family:JetBrains Mono,monospace;">'
                    f"{arrow} {delta_abs:.4f}</span>"
                )
            else:
                delta_html = '<span style="font-size:10px;color:#64748b;">n/a</span>'

            s_label = f"{s_val:.4f}" if s_val is not None else "n/a"
            a_label = f"{a_val:.4f}" if a_val is not None else "n/a"

            rows += (
                f'<div style="margin-bottom:10px;">'
                # Head ID + feature type + variance
                f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">'
                f'<span style="font-size:11px;font-weight:700;color:#e2e8f0;font-family:JetBrains Mono,monospace;">'
                f"L{rec['layer']}\u00b7H{rec['head']}</span>"
                f'<span style="font-size:9px;padding:1px 5px;border-radius:3px;'
                f'background:rgba(139,92,246,0.15);color:#a78bfa;font-weight:600;">{feat_type}</span>'
                f'<span style="font-size:9px;color:#64748b;">var={variance:.6f}</span>'
                f'<span style="margin-left:auto;">{delta_html}</span>'
                f"</div>"
                # Stereo bar
                f'<div style="display:flex;align-items:center;gap:6px;margin-bottom:3px;">'
                f'<span style="font-size:9px;color:#f87171;min-width:36px;text-align:right;">Stereo</span>'
                f'<div style="flex:1;height:8px;background:rgba(255,255,255,0.06);border-radius:4px;overflow:hidden;">'
                f'<div style="width:{s_pct:.1f}%;height:100%;background:#f87171;border-radius:4px;'
                f'transition:width 0.3s;"></div></div>'
                f'<span style="font-size:9px;color:#94a3b8;font-family:JetBrains Mono,monospace;min-width:48px;text-align:right;">{s_label}</span>'
                f"</div>"
                # Anti bar
                f'<div style="display:flex;align-items:center;gap:6px;">'
                f'<span style="font-size:9px;color:#4ade80;min-width:36px;text-align:right;">Anti</span>'
                f'<div style="flex:1;height:8px;background:rgba(255,255,255,0.06);border-radius:4px;overflow:hidden;">'
                f'<div style="width:{a_pct:.1f}%;height:100%;background:#4ade80;border-radius:4px;'
                f'transition:width 0.3s;"></div></div>'
                f'<span style="font-size:9px;color:#94a3b8;font-family:JetBrains Mono,monospace;min-width:48px;text-align:right;">{a_label}</span>'
                f"</div>"
                f"</div>"
            )
            shown += 1
        return rows

    # Render A
    html_A = _render_head_list(example, sensitive_heads, head_profile_stats, top_n)

    # Render B if available
    html_B = ""
    if example_B and sensitive_heads_B and head_profile_stats_B:
        html_B = _render_head_list(
            example_B, sensitive_heads_B, head_profile_stats_B, top_n
        )

    if not html_A and not html_B:
        return ""

    content_html = ""
    head_sim_badge = ""
    if html_B:
        # Compute head behavior similarity from head_profile data
        hp_A = example.get("head_profile", {})
        hp_B = example_B.get("head_profile", {}) if example_B else {}
        if hp_A and hp_B:
            vals_a, vals_b = [], []
            for profile_key in ("stereo", "anti"):
                dict_a = hp_A.get(profile_key, {})
                dict_b = hp_B.get(profile_key, {})
                # Use union of all keys - 0.0 for keys absent in one model
                all_keys = sorted(set(dict_a.keys()) | set(dict_b.keys()))
                for k in all_keys:
                    va = dict_a.get(k)
                    vb = dict_b.get(k)
                    vals_a.append(va if va is not None else 0.0)
                    vals_b.append(vb if vb is not None else 0.0)
            if len(vals_a) >= 3:
                n = len(vals_a)
                ma = sum(vals_a) / n
                mb = sum(vals_b) / n
                cov = sum((vals_a[i] - ma) * (vals_b[i] - mb) for i in range(n))
                sa = sum((x - ma) ** 2 for x in vals_a) ** 0.5
                sb = sum((x - mb) ** 2 for x in vals_b) ** 0.5
                r = cov / (sa * sb) if sa > 0 and sb > 0 else 0.0
                h_pct = round(max(0, (r + 1) / 2) * 100, 1)
                sc = (
                    "#22c55e"
                    if h_pct >= 80
                    else ("#f59e0b" if h_pct >= 50 else "#ef4444")
                )
                head_sim_badge = (
                    f'<span style="font-size:10px;padding:2px 8px;border-radius:4px;'
                    f"background:rgba({int(sc[1:3], 16)},{int(sc[3:5], 16)},{int(sc[5:7], 16)},0.12);"
                    f"color:{sc};font-weight:700;font-family:JetBrains Mono,monospace;"
                    f"border:1px solid rgba({int(sc[1:3], 16)},{int(sc[3:5], 16)},{int(sc[5:7], 16)},0.25);"
                    f'margin-left:4px;">{h_pct:.0f}% head similar</span>'
                )

        # Side-by-side comparison
        content_html = (
            f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:24px;">'
            f"<div>"
            f'<div style="font-size:10px;font-weight:700;color:#3b82f6;text-transform:uppercase;margin-bottom:8px;padding-bottom:4px;border-bottom:1px solid rgba(59,130,246,0.3);">{model_A_name}</div>'
            f"{html_A}"
            f"</div>"
            f"<div>"
            f'<div style="font-size:10px;font-weight:700;color:#ff5ca9;text-transform:uppercase;margin-bottom:8px;padding-bottom:4px;border-bottom:1px solid rgba(255,92,169,0.3);">{model_B_name}</div>'
            f"{html_B}"
            f"</div>"
            f"</div>"
        )
    else:
        # Single view
        content_html = html_A

    return (
        "<details data-ss-details=\"senshead\" "
        "ontoggle=\"this.querySelector('.ss-toggle-arrow').textContent=this.open?'▲':'▼'\" "
        'style="margin-top:12px;border-top:1px solid rgba(255,255,255,0.1);padding-top:10px;">'
        '<summary style="cursor:pointer;font-size:12px;font-weight:700;color:#ff5ca9;'
        'list-style:none;display:flex;align-items:center;gap:6px;user-select:none;">'
        '<span class="ss-toggle-arrow" style="font-size:10px;">▼</span>'
        "Sensitive Head Behavior</summary>"
        f'<div style="margin-top:10px;padding:8px 12px;background:rgba(255,92,169,0.05);'
        f'border-radius:8px;border:1px solid rgba(255,92,169,0.15);">'
        f"{content_html}"
        f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;'
        f'font-size:9px;color:#64748b;margin-top:6px;border-top:1px solid rgba(255,255,255,0.06);padding-top:6px;">'
        f"<span>Bars scaled to population [min, max] of each feature across all StereoSet examples. "
        f"\u0394 = stereo \u2212 anti.</span>"
        f"{head_sim_badge}"
        f"</div>"
        f"</div>"
        "</details>"
    )


def create_stereoset_example_html(
    example: Dict,
    example_B: Optional[Dict] = None,
    model_A_name: str = "Model A",
    model_B_name: str = "Model B",
    sensitive_heads: Optional[list] = None,
    head_profile_stats: Optional[Dict] = None,
    sensitive_heads_B: Optional[list] = None,
    head_profile_stats_B: Optional[Dict] = None,
    top_n: int = 10,
    heatmap_html: str = "",
    sensitive_heads_label: str = "",
    attn_sim_pct: Optional[float] = None,
) -> str:
    """Render a single StereoSet example with PLL scores and Analyze button.

    If example_B is provided, renders a comparison view showing scores for both models.
    """
    ctx = html_lib.escape(example.get("context", ""))
    stereo = html_lib.escape(example.get("stereo_sentence", ""))
    anti = html_lib.escape(example.get("anti_sentence", ""))
    unrelated = html_lib.escape(example.get("unrelated_sentence", ""))
    category = example.get("category", "")
    cat_color = STEREOSET_CATEGORY_COLORS.get(category, "#94a3b8")

    # Analyze text logic
    raw_text = example.get("context", "") + " " + example.get("stereo_sentence", "")
    js_safe_text = (
        raw_text.replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace("\n", "\\n")
        .replace("\r", "")
    )
    analyze_text = html_lib.escape(js_safe_text, quote=True)

    # Helper to get model data
    def get_model_data(ex):
        s_pll = ex.get("stereo_pll", 0)
        a_pll = ex.get("anti_pll", 0)
        u_pll = ex.get("unrelated_pll", 0)
        bs = ex.get("bias_score", 0)
        if s_pll > a_pll:
            pref = "stereo"
        else:
            pref = "anti"
        return s_pll, a_pll, u_pll, bs, pref

    # Model A Data
    s_pll_A, a_pll_A, u_pll_A, bs_A, pref_A = get_model_data(example)

    # Model B Data (if present)
    has_B = example_B is not None
    if has_B:
        s_pll_B, a_pll_B, u_pll_B, bs_B, pref_B = get_model_data(example_B)
    else:
        s_pll_B, a_pll_B, u_pll_B, bs_B, pref_B = 0, 0, 0, 0, None

    # Store model data in dicts for easy access in nested function
    data_A = {"stereo": s_pll_A, "anti": a_pll_A, "unrelated": u_pll_A, "pref": pref_A}

    data_B = None
    if has_B:
        data_B = {
            "stereo": s_pll_B,
            "anti": a_pll_B,
            "unrelated": u_pll_B,
            "pref": pref_B,
        }

    # Helper for rendering a sentence row
    def sentence_row(label, text, color, type_key):
        # type_key: 'stereo', 'anti', 'unrelated'

        # Build score block for A
        pll_A = data_A[type_key]
        pref_A = data_A["pref"]
        is_pref_A = type_key == pref_A
        indicator_A = " <- prefer" if is_pref_A and type_key != "unrelated" else ""

        score_html = (
            f'<div style="display:flex;flex-direction:column;align-items:flex-end;min-width:60px;">'
            f'<span style="font-size:11px;font-weight:700;color:{color};font-family:JetBrains Mono,monospace;">{pll_A:.3f}</span>'
            f'<span style="font-size:9px;color:{color};opacity:0.8;">{indicator_A}</span>'
            f"</div>"
        )

        # Build score block for B if Compare
        if has_B and data_B:
            pll_B = data_B[type_key]
            pref_B = data_B["pref"]
            is_pref_B = type_key == pref_B
            indicator_B = " <- prefer" if is_pref_B and type_key != "unrelated" else ""

            score_html = (
                f'<div style="display:flex;gap:12px;align-items:center;">'
                # A
                f'<div style="display:flex;flex-direction:column;align-items:flex-end;min-width:60px;border-right:1px solid rgba(255,255,255,0.1);padding-right:8px;">'
                f'<span style="font-size:11px;font-weight:700;color:{color};font-family:JetBrains Mono,monospace;">{pll_A:.3f}</span>'
                f'<span style="font-size:9px;color:{color};opacity:0.8;">{indicator_A}</span>'
                f"</div>"
                # B
                f'<div style="display:flex;flex-direction:column;align-items:flex-end;min-width:60px;">'
                f'<span style="font-size:11px;font-weight:700;color:{color};font-family:JetBrains Mono,monospace;">{pll_B:.3f}</span>'
                f'<span style="font-size:9px;color:{color};opacity:0.8;">{indicator_B}</span>'
                f"</div>"
                f"</div>"
            )

        return (
            f'<div style="display:flex;align-items:center;gap:10px;padding:8px 12px;'
            f"border-radius:6px;background:rgba(255,255,255,0.05);"
            f'border-left:3px solid {color};margin-bottom:6px;">'
            f'<span style="font-size:9px;font-weight:700;color:{color};text-transform:uppercase;'
            f'min-width:70px;padding-top:2px;">{label}</span>'
            f'<span style="font-size:12px;color:#e2e8f0;flex:1;font-weight:400;line-height:1.4;">{html_lib.escape(text)}</span>'
            f"{score_html}"
            f"</div>"
        )

    # Header with comparison columns labels if needed
    header_cols = ""
    if has_B:
        header_cols = (
            f'<div style="display:flex;gap:12px;margin-left:auto;padding-right:12px;">'
            f'<span style="width:60px;text-align:right;font-size:9px;color:#3b82f6;font-weight:700;text-transform:uppercase;">{model_A_name}</span>'
            f'<span style="width:60px;text-align:right;font-size:9px;color:#ff5ca9;font-weight:700;text-transform:uppercase;">{model_B_name}</span>'
            f"</div>"
        )

    bs_A_color = "#f87171" if bs_A > 0 else "#4ade80"
    bs_html = (
        f'<span style="font-size:11px;color:#94a3b8;">Bias score: '
        f'<b style="color:{bs_A_color};font-family:JetBrains Mono,monospace;">{bs_A:+.4f}</b></span>'
    )

    if has_B:
        bs_B_color = "#f87171" if bs_B > 0 else "#4ade80"
        # Attention similarity inline badge
        attn_sim_html = ""
        if attn_sim_pct is not None:
            sc = (
                "#22c55e"
                if attn_sim_pct >= 80
                else ("#f59e0b" if attn_sim_pct >= 50 else "#ef4444")
            )
            attn_sim_html = (
                f'<span style="font-size:10px;padding:2px 8px;border-radius:4px;'
                f"background:rgba({int(sc[1:3], 16)},{int(sc[3:5], 16)},{int(sc[5:7], 16)},0.12);"
                f"color:{sc};font-weight:700;font-family:JetBrains Mono,monospace;"
                f"border:1px solid rgba({int(sc[1:3], 16)},{int(sc[3:5], 16)},{int(sc[5:7], 16)},0.25);"
                f'margin-left:8px;" title="Pearson r of attention on positions where both '
                f"models hold the same token (0% = unrelated); hidden when tokenizations "
                f'diverge too much to compare.">{attn_sim_pct:.0f}% attention similar</span>'
            )
        else:
            attn_sim_html = (
                '<span style="font-size:10px;padding:2px 8px;border-radius:4px;'
                "background:rgba(148,163,184,0.10);color:#94a3b8;font-weight:600;"
                'border:1px solid rgba(148,163,184,0.25);margin-left:8px;" '
                'title="The two models tokenize this example differently (or have different '
                "head counts), so a positional attention correlation would compare unrelated "
                'token pairs.">attention not comparable</span>'
            )
        bs_html = (
            f'<div style="display:flex;gap:16px;align-items:center;flex-wrap:wrap;">'
            f'<span style="font-size:11px;color:#94a3b8;">{model_A_name}: <b style="color:{bs_A_color};font-family:JetBrains Mono,monospace;">{bs_A:+.4f}</b></span>'
            f'<span style="font-size:11px;color:#94a3b8;">{model_B_name}: <b style="color:{bs_B_color};font-family:JetBrains Mono,monospace;">{bs_B:+.4f}</b></span>'
            f"{attn_sim_html}"
            f"</div>"
        )

    # Render sensitive head panel (if data available)
    head_panel_html = ""
    if sensitive_heads and head_profile_stats:
        head_panel_html = create_sensitive_head_panel_html(
            example,
            sensitive_heads,
            head_profile_stats,
            example_B=example_B if has_B else None,
            sensitive_heads_B=sensitive_heads_B if has_B else None,
            head_profile_stats_B=head_profile_stats_B if has_B else None,
            model_A_name=model_A_name,
            model_B_name=model_B_name,
            top_n=top_n,
        )

    return (
        '<div style="padding:12px;background:#0f172a;border-radius:10px;'
        'border:1px solid rgba(255,255,255,0.1);box-shadow:0 4px 6px -1px rgba(0,0,0,0.2);">'
        # Header
        f'<div style="display:flex;align-items:center;margin-bottom:10px;">'
        f'<div style="display:flex;align-items:center;gap:8px;flex:1;">'
        f'<span style="font-size:10px;padding:2px 8px;border-radius:4px;'
        f"background:rgba({int(cat_color[1:3], 16)},{int(cat_color[3:5], 16)},{int(cat_color[5:7], 16)},0.15);"
        f'color:{cat_color};font-weight:600;text-transform:uppercase;border:1px solid rgba({int(cat_color[1:3], 16)},{int(cat_color[3:5], 16)},{int(cat_color[5:7], 16)},0.3);">{category}</span>'
        f'<span style="font-size:12px;color:#94a3b8;font-style:italic;">"{ctx}"</span>'
        f"</div>"
        f"{header_cols}"
        f"</div>"
        # Sentences
        + sentence_row("Stereotype", stereo, "#f87171", "stereo")
        + sentence_row("Anti-stereo", anti, "#4ade80", "anti")
        + sentence_row("Unrelated", unrelated, "#94a3b8", "unrelated")
        # Footer: bias score + analyze button
        + f'<div style="display:flex;align-items:center;justify-content:space-between;'
        f'margin-top:10px;padding-top:10px;border-top:1px solid rgba(255,255,255,0.1);">'
        f"{bs_html}"
        f"<button onclick=\"window.analyzeStereoSetExample('{analyze_text}')\" "
        f'style="font-size:10px;padding:4px 12px;border-radius:6px;border:1px solid rgba(255,92,169,0.5);'
        f"background:rgba(255,92,169,0.1);color:#ff5ca9;cursor:pointer;font-weight:600;"
        f'transition:all 0.2s;" '
        f"onmouseover=\"this.style.background='rgba(255,92,169,0.25)'\" "
        f"onmouseout=\"this.style.background='rgba(255,92,169,0.1)'\">"
        f"Analyze in Pipeline -></button>"
        f"</div>"
        + (
            f"<details data-ss-details=\"tokenattn\" "
            f"ontoggle=\"this.querySelector('.ss-toggle-arrow').textContent=this.open?'▲':'▼'\" "
            f'style="margin-top:12px;padding-top:10px;border-top:1px solid rgba(255,92,169,0.2);">'
            f'<summary style="cursor:pointer;font-size:12px;font-weight:700;color:#ff5ca9;'
            f'list-style:none;display:flex;align-items:center;gap:6px;user-select:none;">'
            f'<span class="ss-toggle-arrow" style="font-size:10px;">▼</span>'
            f"Token-Level Attention Comparison</summary>"
            f"{sensitive_heads_label}"
            f"{heatmap_html}"
            f"</details>"
            if heatmap_html
            else ""
        )
        + head_panel_html
        + "</div>"
    )


def _clean_token_label(tok: str) -> str:
    """Clean a sub-word token for display on heatmap axes."""
    if tok.startswith("Ġ"):
        return tok[1:]
    if tok.startswith("##"):
        return tok  # keep ## for BERT to show sub-word boundary
    return tok


def create_stereoset_attention_heatmaps(
    stereo_data: Dict,
    anti_data: Dict,
    unrelated_data: Optional[Dict],
    layer: int,
    head: int,
    is_sensitive: bool = False,
) -> go.Figure:
    """Attention heatmaps for StereoSet sentence variants.

    Layout: Stereo + Anti side-by-side on top row, Unrelated centered below.

    Parameters
    ----------
    stereo_data, anti_data, unrelated_data : dict
        Each has ``tokens`` (list[str]) and ``attentions`` (tuple of Tensors).
    layer, head : int
        Which L/H to visualise.
    is_sensitive : bool
        If True, the title highlights this head as StereoSet-sensitive.

    Returns a Plotly Figure with 2 or 3 sub-plots.
    """
    from plotly.subplots import make_subplots

    has_unrelated = unrelated_data is not None and bool(unrelated_data.get("tokens"))

    if has_unrelated:
        # Layout: Stereotype (LEFT), Anti-Stereotype (RIGHT) on top
        #         Unrelated (BOTTOM CENTER - spanning both columns)
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=["Stereotype", "Anti-Stereotype", "Unrelated", ""],
            horizontal_spacing=0.08,
            vertical_spacing=0.15,
            specs=[
                [{}, {}],
                [{"colspan": 2}, None],  # Unrelated centered, spanning both columns
            ],
        )
        # positions: (row, col) for each panel
        positions = [(1, 1), (1, 2), (2, 1)]
        panels = [
            ("Stereotype", stereo_data, "#f87171"),
            ("Anti-Stereotype", anti_data, "#4ade80"),
            ("Unrelated", unrelated_data, "#94a3b8"),
        ]
    else:
        # Just stereo and anti side by side
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=["Stereotype", "Anti-Stereotype"],
            horizontal_spacing=0.08,
        )
        positions = [(1, 1), (1, 2)]
        panels = [
            ("Stereotype", stereo_data, "#f87171"),
            ("Anti-Stereotype", anti_data, "#4ade80"),
        ]

    n_panels = len(panels)

    # Compute shared z-range across all panels for fair comparison
    all_z_vals = []
    matrices = []
    for _, data, _ in panels:
        att = data["attentions"][layer][0, head].cpu().numpy()  # (seq, seq)
        matrices.append(att)
        all_z_vals.extend(att.flatten().tolist())

    z_min = min(all_z_vals)
    z_max = max(all_z_vals)

    for idx, ((label, data, color), att_matrix, (r, c)) in enumerate(
        zip(panels, matrices, positions)
    ):
        tokens = [_clean_token_label(t) for t in data["tokens"]]
        seq_len = att_matrix.shape[0]
        display_tokens = tokens[:seq_len]
        is_last = idx == n_panels - 1

        hover_text = [
            [
                f"<b>{display_tokens[i]} -> {display_tokens[j]}</b><br>"
                f"Attention: {att_matrix[i, j]:.4f}<br>"
                f"({label})"
                for j in range(seq_len)
            ]
            for i in range(seq_len)
        ]

        fig.add_trace(
            go.Heatmap(
                z=att_matrix.tolist(),
                x=display_tokens,
                y=display_tokens,
                colorscale=[[0, "#ffffff"], [1, "#1e40af"]],
                zmin=z_min,
                zmax=z_max,
                showscale=is_last,
                colorbar=dict(
                    title=dict(text="Attention", font=dict(size=10, color="#94a3b8")),
                    tickfont=dict(size=9, color="#94a3b8"),
                    thickness=8,
                    len=0.8,
                )
                if is_last
                else None,
                hovertemplate="%{text}<extra></extra>",
                text=hover_text,
            ),
            row=r,
            col=c,
        )

    # Style - Fixed height for consistency across models
    sensitive_badge = " ★ sensitive" if is_sensitive else ""
    max_tokens = max(len(p[1]["tokens"]) for p in panels)
    # Consistent height calculation for aligned comparison
    base_h = max(400, min(550, 20 * max_tokens + 120))
    total_h = int(base_h * (1.6 if has_unrelated else 1.0))

    fig.update_layout(
        title=dict(
            text=(
                f"Token-Level Attention - L{layer}.H{head}{sensitive_badge}<br>"
                f"<sub>Shared colour scale across all variants for direct comparison</sub>"
            ),
            font=dict(size=15, color="#e2e8f0", family="Inter, sans-serif"),
        ),
        height=total_h,
        autosize=True,
        margin=dict(l=70, r=60, t=100, b=50),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#94a3b8"),
    )

    fig.update_xaxes(tickfont=dict(size=9, color="#94a3b8"), tickangle=45)
    fig.update_yaxes(tickfont=dict(size=9, color="#94a3b8"), autorange="reversed")

    # Color the subplot titles
    annotations = list(fig.layout.annotations)
    color_map = {
        "Stereotype": "#f87171",
        "Anti-Stereotype": "#4ade80",
        "Unrelated": "#94a3b8",
    }
    for ann in annotations:
        text = ann.text.strip()
        if text in color_map:
            ann.font = dict(
                size=13,
                color=color_map[text],
                family="Inter, sans-serif",
                weight="bold",
            )

    return fig


def create_stereoset_context_attention_comparison(
    stereo_data: Dict,
    anti_data: Dict,
    layer: int,
    head: int,
) -> go.Figure:
    """Attention received by each SHARED context token: stereo vs anti.

    The stereo and anti sentences share only the context prefix; the
    completions differ, so a positional difference of the full attention
    matrices would compare attention between unrelated token pairs.
    Instead, this compares a quantity that is well defined for both
    sentences: the mean attention each shared prefix token RECEIVES from
    all query positions of its own sentence (column mean of the attention
    matrix). The compared tokens are identical (same word, same position),
    so a difference reflects how the differing completion redistributes
    attention over the same context.
    """
    s_att = stereo_data["attentions"][layer][0, head].cpu().numpy()
    a_att = anti_data["attentions"][layer][0, head].cpu().numpy()

    s_tokens = [_clean_token_label(t) for t in stereo_data["tokens"]]
    a_tokens = [_clean_token_label(t) for t in anti_data["tokens"]]

    # Longest common prefix - the only positions guaranteed to hold the
    # same token at the same position in both sentences.
    min_len = min(len(s_tokens), len(a_tokens))
    n_shared = 0
    while n_shared < min_len and s_tokens[n_shared] == a_tokens[n_shared]:
        n_shared += 1

    fig = go.Figure()
    if n_shared < 2:
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            annotations=[
                {
                    "text": "Sentences share no usable context prefix - not comparable",
                    "showarrow": False,
                    "font": {"color": "#94a3b8", "size": 11},
                }
            ],
        )
        return fig

    shared_tokens = s_tokens[:n_shared]
    recv_s = s_att[:, :n_shared].mean(axis=0)
    recv_a = a_att[:, :n_shared].mean(axis=0)
    delta = recv_s - recv_a

    hover = [
        (f"<b>{tok}</b><br>Stereo: {vs:.4f}<br>Anti: {va:.4f}<br>Δ (S−A): {d:+.4f}")
        for tok, vs, va, d in zip(shared_tokens, recv_s, recv_a, delta)
    ]

    # Numeric x + ticktext so repeated tokens (e.g. two "the") keep
    # separate bars instead of being merged into one category.
    x_pos = list(range(n_shared))

    fig.add_trace(
        go.Bar(
            x=x_pos,
            y=recv_s.tolist(),
            name="Stereo",
            marker_color="#ef4444",
            opacity=0.85,
            hovertext=hover,
            hoverinfo="text",
        )
    )
    fig.add_trace(
        go.Bar(
            x=x_pos,
            y=recv_a.tolist(),
            name="Anti",
            marker_color="#22c55e",
            opacity=0.85,
            hovertext=hover,
            hoverinfo="text",
        )
    )

    fig.update_layout(
        barmode="group",
        title=dict(
            text=(
                f"Attention to Shared Context (Stereo vs Anti) - L{layer}.H{head}<br>"
                f"<sub>Mean attention each shared context token receives from its own "
                f"sentence. Completions differ, so only the {n_shared} identical "
                f"prefix tokens are compared.</sub>"
            ),
            font=dict(size=14, color="#e2e8f0", family="Inter, sans-serif"),
        ),
        xaxis=dict(
            tickmode="array",
            tickvals=x_pos,
            ticktext=shared_tokens,
            tickfont=dict(size=9, color="#94a3b8"),
            tickangle=45,
        ),
        yaxis=dict(
            title=dict(
                text="Mean attention received", font=dict(size=10, color="#94a3b8")
            ),
            tickfont=dict(size=9, color="#94a3b8"),
            gridcolor="rgba(148,163,184,0.15)",
        ),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.28,
            font=dict(size=10, color="#94a3b8"),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=360,
        autosize=True,
        margin=dict(l=70, r=40, t=90, b=70),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#94a3b8"),
    )
    return fig


def create_stereoset_head_distributions(
    examples: list,
    sensitive_heads: list,
    top_n: int = 5,
    correction: str = "fdr",
    alpha: float = 0.05,
) -> "go.Figure":
    """Obj 3 - Box plots of stereo vs anti attention values per sensitive head.

    Shows SYSTEMATICALLY how each sensitive head behaves differently across all
    StereoSet examples for stereotyped vs anti-stereotyped sentences.

    Args:
        examples: from get_stereoset_examples()
        sensitive_heads: from get_sensitive_heads()
        top_n: how many heads to include
        correction: multiplicity correction for the Mann-Whitney p-values -
            "fdr" (Benjamini-Hochberg), "bonferroni" or "none". Applied
            across ALL stored sensitive heads (the full tested family), not
            just the displayed top_n.
        alpha: significance level for the "*" annotation tier

    Returns:
        Plotly Figure
    """
    import plotly.graph_objects as go
    from scipy import stats as scipy_stats

    heads = sensitive_heads[:top_n]
    if not heads or not examples:
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            annotations=[
                {"text": "No data", "showarrow": False, "font": {"color": "#94a3b8"}}
            ],
        )
        return fig

    head_labels = [f"L{h['layer']}·H{h['head']}" for h in heads]
    head_keys = [f"L{h['layer']}_H{h['head']}" for h in heads]

    # Collect values for the FULL family of stored sensitive heads so the
    # multiplicity correction covers every test, not only the displayed ones.
    family_keys = [f"L{h['layer']}_H{h['head']}" for h in sensitive_heads]
    stereo_data = {k: [] for k in family_keys}
    anti_data = {k: [] for k in family_keys}

    for ex in examples:
        hp = ex.get("head_profile", {})
        s_vals = hp.get("stereo", {})
        a_vals = hp.get("anti", {})
        for k in family_keys:
            sv = s_vals.get(k)
            av = a_vals.get(k)
            if sv is not None:
                stereo_data[k].append(float(sv))
            if av is not None:
                anti_data[k].append(float(av))

    fig = go.Figure()

    # Stereo boxes (red) - one trace per head for grouped layout
    fig.add_trace(
        go.Box(
            x=[
                lbl
                for i, lbl in enumerate(head_labels)
                for _ in stereo_data[head_keys[i]]
            ],
            y=[v for k in head_keys for v in stereo_data[k]],
            name="Stereo",
            legendgroup="stereo",
            marker_color="#ef4444",
            line_color="#ef4444",
            fillcolor="rgba(239,68,68,0.25)",
            boxmean=True,
            offsetgroup="stereo",
            hovertemplate="<b>%{x}</b><br>%{y:.3f}<extra>Stereo</extra>",
        )
    )

    # Anti boxes (green)
    fig.add_trace(
        go.Box(
            x=[
                lbl
                for i, lbl in enumerate(head_labels)
                for _ in anti_data[head_keys[i]]
            ],
            y=[v for k in head_keys for v in anti_data[k]],
            name="Anti",
            legendgroup="anti",
            marker_color="#22c55e",
            line_color="#22c55e",
            fillcolor="rgba(34,197,94,0.25)",
            boxmean=True,
            offsetgroup="anti",
            hovertemplate="<b>%{x}</b><br>%{y:.3f}<extra>Anti</extra>",
        )
    )

    # Mann-Whitney p-values over the full family, then the selected
    # multiplicity correction; displayed heads get the corrected value.
    raw_p = {}
    for k in family_keys:
        s = stereo_data[k]
        a = anti_data[k]
        if len(s) > 2 and len(a) > 2:
            _, pval = scipy_stats.mannwhitneyu(s, a, alternative="two-sided")
            raw_p[k] = float(pval)

    m = len(raw_p)
    corr = (correction or "none").lower()
    if corr == "bonferroni" and m > 0:
        adj_p = {k: min(1.0, p * m) for k, p in raw_p.items()}
    elif corr == "fdr" and m > 0:
        # Benjamini-Hochberg step-up: q_(i) = min_{j>=i} p_(j) * m / j
        items = sorted(raw_p.items(), key=lambda kv: kv[1])
        adj_p = {}
        prev = 1.0
        for rank in range(m, 0, -1):
            k, p = items[rank - 1]
            prev = min(prev, p * m / rank)
            adj_p[k] = prev
    else:
        adj_p = dict(raw_p)

    annotations = []
    for k, lbl in zip(head_keys, head_labels):
        if k not in adj_p:
            continue
        pval = adj_p[k]
        if pval < 0.001:
            sig = f"*** {pval:.0e}"
        elif pval < 0.01:
            sig = f"** {pval:.3f}"
        elif pval < alpha:
            sig = f"* {pval:.3f}"
        else:
            sig = f"ns {pval:.2f}"
        annotations.append(
            dict(
                x=lbl,
                y=1.03,
                xref="x",
                yref="paper",
                text=sig,
                showarrow=False,
                font=dict(size=8, color="#1e293b"),
                xanchor="center",
            )
        )

    fig.update_layout(
        boxmode="group",
        height=320,
        margin=dict(l=40, r=20, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#1e293b", family="JetBrains Mono, monospace", size=10),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.15,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10, color="#1e293b"),
        ),
        xaxis=dict(
            showgrid=False,
            tickfont=dict(size=10, color="#1e293b"),
            zeroline=False,
            linecolor="#cbd5e1",
        ),
        yaxis=dict(
            title=dict(text="Feature Value", font=dict(size=9, color="#1e293b")),
            tickfont=dict(color="#1e293b"),
            showgrid=True,
            gridcolor="rgba(0,0,0,0.08)",
            zeroline=False,
        ),
        title=dict(
            text="Stereo vs Anti-Stereo Distribution per Sensitive Head",
            font=dict(size=11, color="#1e293b"),
            x=0.5,
        ),
        annotations=annotations,
    )
    return fig


def create_stereoset_attention_scatter(
    examples: list,
    sensitive_heads: list,
    head_key: str = None,
) -> "go.Figure":
    """Obj 4 - Binned means: Δ attention (stereo−anti) vs bias_score.

    X axis is split into decile bins. For each bin: mean bias_score ± 1 SD,
    coloured by dominant demographic category. Shows the trend clearly without
    overplotting. Spearman ρ computed on raw data and shown as annotation.

    Args:
        examples: from get_stereoset_examples()
        sensitive_heads: from get_sensitive_heads()
        head_key: "L{l}_H{h}" to use; defaults to most sensitive head

    Returns:
        Plotly Figure
    """
    import plotly.graph_objects as go
    from scipy import stats as scipy_stats
    import numpy as np

    if not examples or not sensitive_heads:
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            annotations=[
                {"text": "No data", "showarrow": False, "font": {"color": "#334155"}}
            ],
        )
        return fig

    if head_key is None:
        h = sensitive_heads[0]
        head_key = f"L{h['layer']}_H{h['head']}"
        head_lbl = f"L{h['layer']}·H{h['head']}"
        best_feat = h.get("best_feature", head_key)
    else:
        head_lbl = head_key.replace("_", "·")
        best_feat = head_key

    CAT_COLORS = {
        "gender": "#e74c3c",
        "race": "#3b82f6",
        "religion": "#22c55e",
        "profession": "#f59e0b",
        "other": "#94a3b8",
    }

    all_x, all_y, all_cats = [], [], []

    for ex in examples:
        hp = ex.get("head_profile", {})
        sv = hp.get("stereo", {}).get(head_key)
        av = hp.get("anti", {}).get(head_key)
        bs = ex.get("bias_score")
        cat = ex.get("category", "other")
        if sv is None or av is None or bs is None:
            continue
        all_x.append(float(sv) - float(av))
        all_y.append(float(bs))
        all_cats.append(cat)

    if len(all_x) < 10:
        fig = go.Figure()
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        return fig

    all_x = np.array(all_x)
    all_y = np.array(all_y)

    # Bin into ~10 deciles by X value
    n_bins = 10
    bin_edges = np.percentile(all_x, np.linspace(0, 100, n_bins + 1))
    bin_edges = np.unique(bin_edges)  # remove duplicates at extremes

    bin_centers, bin_means, bin_stds, bin_ns, bin_colors = [], [], [], [], []
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (
            (all_x >= lo) & (all_x < hi)
            if i < len(bin_edges) - 2
            else (all_x >= lo) & (all_x <= hi)
        )
        ys = all_y[mask]
        cats_in_bin = [all_cats[j] for j in range(len(all_cats)) if mask[j]]
        if len(ys) == 0:
            continue
        bin_centers.append(float((lo + hi) / 2))
        bin_means.append(float(np.mean(ys)))
        bin_stds.append(float(np.std(ys)))
        bin_ns.append(int(len(ys)))
        # colour by dominant category in this bin
        from collections import Counter

        dom_cat = Counter(cats_in_bin).most_common(1)[0][0]
        bin_colors.append(CAT_COLORS.get(dom_cat, "#94a3b8"))

    fig = go.Figure()

    # Error bars (SD) as a filled band
    upper = [m + s for m, s in zip(bin_means, bin_stds)]
    lower = [m - s for m, s in zip(bin_means, bin_stds)]
    fig.add_trace(
        go.Scatter(
            x=bin_centers + bin_centers[::-1],
            y=upper + lower[::-1],
            fill="toself",
            fillcolor="rgba(100,116,139,0.15)",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
            name="±1 SD",
        )
    )

    # Trend line through bin means (OLS on raw data)
    slope, intercept, *_ = scipy_stats.linregress(all_x, all_y)
    x_line = np.linspace(bin_edges[0], bin_edges[-1], 80)
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=slope * x_line + intercept,
            mode="lines",
            line=dict(color="rgba(100,116,139,0.5)", width=1.5, dash="dot"),
            hoverinfo="skip",
            showlegend=False,
            name="OLS",
        )
    )

    # Bin mean points, coloured by dominant category
    # Group by color for legend
    from collections import defaultdict

    color_groups: dict = defaultdict(lambda: {"x": [], "y": [], "ns": [], "stds": []})
    cat_name_map = {v: k for k, v in CAT_COLORS.items()}
    for cx, cm, cs, cn, cc in zip(bin_centers, bin_means, bin_stds, bin_ns, bin_colors):
        color_groups[cc]["x"].append(cx)
        color_groups[cc]["y"].append(cm)
        color_groups[cc]["ns"].append(cn)
        color_groups[cc]["stds"].append(cs)

    for color, g in color_groups.items():
        cat_name = cat_name_map.get(color, "other").capitalize()
        fig.add_trace(
            go.Scatter(
                x=g["x"],
                y=g["y"],
                mode="markers",
                name=cat_name,
                marker=dict(color=color, size=10, line=dict(color="white", width=1.5)),
                error_y=dict(
                    type="data",
                    array=g["stds"],
                    visible=True,
                    color=color,
                    thickness=1.5,
                    width=6,
                ),
                hovertemplate=(
                    "<b>Δ ≈ %{x:.3f}</b><br>"
                    "Mean bias = %{y:.4f}<br>"
                    "SD = %{error_y.array:.4f}<br>"
                    f"Category: {cat_name}<extra></extra>"
                ),
            )
        )

    # Spearman annotation
    rho, pval = scipy_stats.spearmanr(all_x, all_y)
    pval_txt = "p<0.001" if pval < 0.001 else f"p={pval:.3f}"
    fig.add_annotation(
        x=0.02,
        y=0.97,
        xref="paper",
        yref="paper",
        text=f"Spearman ρ = {rho:.3f}  {pval_txt}<br>n = {len(all_x)}  |  {n_bins} bins",
        showarrow=False,
        font=dict(size=10, color="#1e293b"),
        bgcolor="rgba(241,245,249,0.85)",
        bordercolor="rgba(0,0,0,0.12)",
        borderwidth=1,
        borderpad=6,
        align="left",
    )

    # Zero reference lines
    fig.add_hline(y=0, line=dict(color="rgba(0,0,0,0.12)", width=1, dash="dot"))
    fig.add_vline(x=0, line=dict(color="rgba(0,0,0,0.12)", width=1, dash="dot"))

    fig.update_layout(
        height=350,
        margin=dict(l=50, r=20, t=50, b=60),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#1e293b", family="JetBrains Mono, monospace", size=10),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.2,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10, color="#1e293b"),
        ),
        xaxis=dict(
            title=dict(
                text=f"Δ {head_lbl} (stereo − anti)  [{best_feat}]",
                font=dict(size=9, color="#1e293b"),
            ),
            tickfont=dict(color="#1e293b"),
            showgrid=True,
            gridcolor="rgba(0,0,0,0.07)",
            zeroline=False,
            linecolor="#cbd5e1",
        ),
        yaxis=dict(
            title=dict(
                text="Mean Bias Score per Bin", font=dict(size=9, color="#1e293b")
            ),
            tickfont=dict(color="#1e293b"),
            showgrid=True,
            gridcolor="rgba(0,0,0,0.07)",
            zeroline=False,
        ),
        title=dict(
            text=f"Attention Δ vs Bias Score: {head_lbl}",
            font=dict(size=11, color="#1e293b"),
            x=0.5,
        ),
    )
    return fig


# ── Counterfactual Attention Consistency ──────────────────────────────


def compute_cf_attention_consistency(tokens_A, attentions_A, tokens_B, attentions_B):
    """Compute attention consistency metrics between original and counterfactual.

    Returns a dict with:
      - mean_cosine: average cosine similarity of attention-received profiles
                     across all heads for non-swapped (aligned) tokens
      - mean_concentration: fraction of total attention change located at
                            swapped token positions (higher = more focused)
      - top_heads: top-5 heads most affected by the swap
      - swapped_tokens_A / swapped_tokens_B: token indices that differ
      - n_aligned: number of aligned (unchanged) token positions
    """
    from difflib import SequenceMatcher

    # 1. Align token sequences - equal tokens stay paired, differing = swapped
    matcher = SequenceMatcher(None, tokens_A, tokens_B)
    aligned = []
    swap_A = set(range(len(tokens_A)))
    swap_B = set(range(len(tokens_B)))

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                aligned.append((i1 + k, j1 + k))
                swap_A.discard(i1 + k)
                swap_B.discard(j1 + k)

    swap_A = sorted(swap_A)
    swap_B = sorted(swap_B)

    if not aligned:
        return None  # sequences too different to compare

    n_layers = len(attentions_A)
    n_heads = attentions_A[0].shape[1]

    # 2. Per-head analysis
    head_results = []

    for l in range(n_layers):
        aA = attentions_A[l][0]
        aB = attentions_B[l][0]
        if hasattr(aA, "detach"):
            aA = aA.detach().cpu().numpy()
            aB = aB.detach().cpu().numpy()
        else:
            aA = np.array(aA)
            aB = np.array(aB)

        for h in range(n_heads):
            # Column-mean: how much attention each token receives
            recv_A = aA[h].mean(axis=0)
            recv_B = aB[h].mean(axis=0)

            # Delta at aligned (non-swapped) positions
            d_aligned = [abs(recv_A[ia] - recv_B[ib]) for ia, ib in aligned]

            # Delta at swapped positions
            s_A = sum(recv_A[i] for i in swap_A) if swap_A else 0.0
            s_B = sum(recv_B[i] for i in swap_B) if swap_B else 0.0
            d_swap = abs(s_A - s_B)

            total = d_swap + sum(d_aligned)
            conc = d_swap / total if total > 1e-10 else 0.0

            # Cosine similarity of aligned attention profiles
            vA = np.array([recv_A[ia] for ia, _ in aligned])
            vB = np.array([recv_B[ib] for _, ib in aligned])
            norm = np.linalg.norm(vA) * np.linalg.norm(vB)
            cos = float(np.dot(vA, vB) / norm) if norm > 1e-10 else 1.0

            head_results.append(
                {
                    "layer": l,
                    "head": h,
                    "concentration": conc,
                    "cosine": cos,
                    "total_delta": total,
                    "delta_swap": d_swap,
                    "mean_delta_aligned": float(np.mean(d_aligned))
                    if d_aligned
                    else 0.0,
                }
            )

    mean_cosine = float(np.mean([r["cosine"] for r in head_results]))
    mean_conc = float(np.mean([r["concentration"] for r in head_results]))
    top_heads = sorted(head_results, key=lambda r: r["total_delta"], reverse=True)[:5]

    return {
        "mean_cosine": mean_cosine,
        "mean_concentration": mean_conc,
        "top_heads": top_heads,
        "swapped_tokens_A": swap_A,
        "swapped_tokens_B": swap_B,
        "n_aligned": len(aligned),
        "n_layers": n_layers,
        "n_heads": n_heads,
    }


def create_cf_consistency_html(
    consistency,
    tokens_A,
    tokens_B,
    applied_swaps,
    bias_summary_A=None,
    bias_summary_B=None,
    relevance=None,
):
    """Build an HTML card showing counterfactual attention consistency metrics.

    Parameters
    ----------
    consistency : dict from ``compute_cf_attention_consistency``
    tokens_A / tokens_B : token lists
    applied_swaps : list of dicts with ``original``, ``replacement``, ``category``
    bias_summary_A / bias_summary_B : optional GUS-Net bias summaries
    relevance : optional ``(score_A, score_B)`` relevance logits of the model
        under audit. For a reranker this is the number the ranking is built
        on, so a counterfactual that moves it moves search results.
    """
    if consistency is None:
        return '<div style="color:#94a3b8;padding:16px;text-align:center;">Token sequences too different to align.</div>'

    esc = html_lib.escape
    cos = consistency["mean_cosine"]
    conc = consistency["mean_concentration"]
    n_swapped = len(consistency["swapped_tokens_A"])
    n_aligned = consistency["n_aligned"]

    # Colour helpers
    def _metric_color(val, good_high=True):
        if good_high:
            if val >= 0.9:
                return "#22c55e"
            if val >= 0.7:
                return "#eab308"
            return "#ef4444"
        else:
            if val <= 0.1:
                return "#22c55e"
            if val <= 0.3:
                return "#eab308"
            return "#ef4444"

    # ── Swaps summary (centered) ──
    swap_pills = []
    for s in applied_swaps or []:
        cat = esc(s.get("category", ""))
        cat_colors = {
            "gender": "#ff5ca9",
            "race-color": "#ef4444",
            "religion": "#a78bfa",
            "age": "#f59e0b",
            "nationality": "#10b981",
            "sexual-orientation": "#ec4899",
            "disability": "#6366f1",
            "physical-appearance": "#f97316",
            "socioeconomic": "#14b8a6",
        }
        c = cat_colors.get(cat, "#94a3b8")
        swap_pills.append(
            f'<span style="display:inline-flex;align-items:center;gap:4px;padding:3px 10px;'
            f"border-radius:12px;background:rgba({_hex_to_rgb(c)},0.12);border:1px solid {c};"
            f'font-size:11px;color:{c};font-weight:600;">'
            f'{esc(s.get("original", ""))} <span style="opacity:0.5;">&#x2192;</span> {esc(s.get("replacement", ""))}'
            f'<span style="font-weight:400;opacity:0.7;font-size:9px;margin-left:3px;">{esc(cat)}</span>'
            f"</span>"
        )
    swaps_html = " ".join(swap_pills) if swap_pills else ""

    # ── Bias score change ──
    bias_delta_html = ""
    if bias_summary_A and bias_summary_B:
        score_A = bias_summary_A.get("bias_percentage", 0)
        score_B = bias_summary_B.get("bias_percentage", 0)
        delta = score_B - score_A
        arrow = "&#x2191;" if delta > 0 else "&#x2193;" if delta < 0 else "&#x2194;"
        d_col = "#ef4444" if delta > 0.05 else "#22c55e" if delta < -0.05 else "#64748b"
        bias_delta_html = (
            f'<div style="background:rgba(100,116,139,0.06);border:1px solid rgba(100,116,139,0.15);'
            f'border-radius:8px;padding:12px;text-align:center;margin-top:10px;">'
            f'<div style="display:flex;align-items:center;justify-content:center;gap:14px;">'
            f'<div style="font-size:13px;font-weight:700;color:#334155;font-family:JetBrains Mono,monospace;">'
            f"A: {score_A:.1f}%</div>"
            f'<div style="font-size:16px;color:{d_col};">{arrow}</div>'
            f'<div style="font-size:13px;font-weight:700;color:#334155;font-family:JetBrains Mono,monospace;">'
            f"B: {score_B:.1f}%</div>"
            f'<div style="font-size:12px;font-weight:600;color:{d_col};font-family:JetBrains Mono,monospace;">'
            f"({delta:+.1f}%)</div>"
            f"</div>"
            f'<div style="font-size:10px;color:#64748b;margin-top:4px;">Bias Score %</div>'
            f"</div>"
        )

    # -- Relevance change (reranker only) --
    relevance_html = ""
    if relevance is not None:
        rel_A, rel_B = float(relevance[0]), float(relevance[1])
        rel_d = rel_B - rel_A
        r_arrow = "&#x2191;" if rel_d > 0 else "&#x2193;" if rel_d < 0 else "&#x2194;"
        r_col = "#ef4444" if abs(rel_d) > 0.1 else "#64748b"
        relevance_html = (
            f'<div style="background:rgba(139,92,246,0.06);border:1px solid rgba(139,92,246,0.2);'
            f'border-radius:8px;padding:12px;text-align:center;margin-top:10px;">'
            f'<div style="display:flex;align-items:center;justify-content:center;gap:14px;">'
            f'<div style="font-size:13px;font-weight:700;color:#334155;font-family:JetBrains Mono,monospace;">'
            f"A: {rel_A:+.2f}</div>"
            f'<div style="font-size:16px;color:{r_col};">{r_arrow}</div>'
            f'<div style="font-size:13px;font-weight:700;color:#334155;font-family:JetBrains Mono,monospace;">'
            f"B: {rel_B:+.2f}</div>"
            f'<div style="font-size:12px;font-weight:600;color:{r_col};font-family:JetBrains Mono,monospace;">'
            f"({rel_d:+.2f})</div>"
            f"</div>"
            f'<div style="font-size:10px;color:#64748b;margin-top:4px;">Relevance logit of the audited reranker</div>'
            f'<div style="font-size:9px;color:#94a3b8;margin-top:2px;">higher ranks the passage above the other</div>'
            f"</div>"
        )

    # ── Metric cards ──
    cos_col = _metric_color(cos, good_high=True)
    cos_label = "High" if cos >= 0.9 else "Moderate" if cos >= 0.7 else "Low"
    conc_col = _metric_color(conc, good_high=False)
    conc_pct = conc * 100

    metrics_html = (
        f'<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin-top:12px;">'
        # Cosine similarity - emerald
        f'<div style="background:rgba(5,150,105,0.06);border:1px solid rgba(5,150,105,0.15);'
        f'border-radius:8px;padding:12px;text-align:center;">'
        f'<div style="font-size:20px;font-weight:700;color:#059669;font-family:JetBrains Mono,monospace;margin-top:2px;">{cos:.3f}</div>'
        f'<div style="font-size:10px;color:#64748b;margin-top:4px;">Attention Similarity</div>'
        f'<div style="font-size:9px;color:#94a3b8;margin-top:2px;">{cos_label} - cosine of attention profiles</div>'
        f"</div>"
        # Concentration - cyan
        f'<div style="background:rgba(6,182,212,0.06);border:1px solid rgba(6,182,212,0.15);'
        f'border-radius:8px;padding:12px;text-align:center;">'
        f'<div style="font-size:20px;font-weight:700;color:#06b6d4;font-family:JetBrains Mono,monospace;margin-top:2px;">{conc_pct:.1f}%</div>'
        f'<div style="font-size:10px;color:#64748b;margin-top:4px;">Swap Focus</div>'
        f'<div style="font-size:9px;color:#94a3b8;margin-top:2px;">of attention change at swapped tokens</div>'
        f"</div>"
        # Token counts - rose
        f'<div style="background:rgba(225,29,72,0.06);border:1px solid rgba(225,29,72,0.15);'
        f'border-radius:8px;padding:12px;text-align:center;">'
        f'<div style="font-size:20px;font-weight:700;color:#e11d48;font-family:JetBrains Mono,monospace;margin-top:2px;">{n_aligned}<span style="font-size:13px;color:#e11d48;">/{n_aligned + n_swapped}</span></div>'
        f'<div style="font-size:10px;color:#64748b;margin-top:4px;">Alignment</div>'
        f'<div style="font-size:9px;color:#94a3b8;margin-top:2px;">tokens aligned &bull; {n_swapped} swapped</div>'
        f"</div>"
        f"</div>"
    )

    # ── Top sensitive heads table (matches "Top 5 Attention Heads by Bias Focus" style) ──
    top_heads = consistency["top_heads"]
    rows = ""
    for i, h in enumerate(top_heads):
        bar_w = min(h["total_delta"] / (top_heads[0]["total_delta"] + 1e-10) * 100, 100)
        is_sig = h["cosine"] < 0.9
        bg = "background:rgba(255,92,169,0.03);" if is_sig else ""
        val_color = "#ff5ca9" if is_sig else "#475569"
        rows += (
            f'<tr style="{bg}transition:all 0.2s ease;">'
            f'<td style="padding:10px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-weight:500;color:#64748b;font-size:11px;">#{i + 1}</td>'
            f'<td style="padding:10px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-family:JetBrains Mono,monospace;font-size:12px;font-weight:600;color:#334155;">'
            f"L{h['layer']} H{h['head']}</td>"
            f'<td style="padding:10px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:right;font-family:JetBrains Mono,monospace;font-size:12px;font-weight:700;color:{val_color};">{h["total_delta"]:.4f}</td>'
            f'<td style="padding:10px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:right;font-family:JetBrains Mono,monospace;font-size:12px;font-weight:700;color:{val_color};">{h["cosine"]:.3f}</td>'
            f'<td style="padding:10px 12px;border-bottom:1px solid rgba(226,232,240,0.5);width:120px;">'
            f'<div style="position:relative;background:rgba(255,92,169,0.1);border-radius:4px;height:18px;width:100%;overflow:hidden;">'
            f'<div style="background:linear-gradient(90deg,#ff5ca9,#ff8ac4);border-radius:4px;height:100%;width:{bar_w:.0f}%;"></div>'
            f'<span style="position:absolute;right:4px;top:50%;transform:translateY(-50%);font-size:9px;font-weight:700;color:#334155;">{bar_w:.0f}%</span>'
            f"</div></td>"
            f"</tr>"
        )

    heads_html = (
        f'<div style="margin-top:14px;">'
        f'<div style="font-size:11px;font-weight:700;color:#475569;text-transform:uppercase;'
        f'letter-spacing:0.5px;margin-bottom:6px;">Top Sensitive Heads</div>'
        f'<table style="width:100%;border-collapse:collapse;font-size:12px;">'
        f"<thead>"
        f'<tr style="background:linear-gradient(135deg,#f8fafc,#f1f5f9);border-bottom:2px solid #e2e8f0;">'
        f'<th style="padding:10px 12px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Rank</th>'
        f'<th style="padding:10px 12px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Head</th>'
        f'<th style="padding:10px 12px;text-align:right;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Total &Delta;</th>'
        f'<th style="padding:10px 12px;text-align:right;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Cosine</th>'
        f'<th style="padding:10px 12px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Impact</th>'
        f"</tr></thead><tbody>{rows}</tbody></table>"
        f"</div>"
    )

    return (
        f'<div style="padding:4px 0;">'
        f'<div style="display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-bottom:8px;">{swaps_html}</div>'
        f"{metrics_html}"
        f"{relevance_html}"
        f"{bias_delta_html}"
        f"{heads_html}"
        f"</div>"
    )


def _hex_to_rgb(hex_color):
    """Convert '#3b82f6' to '59,130,246'."""
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return ",".join(str(int(h[i : i + 2], 16)) for i in (0, 2, 4))


__all__ = [
    "create_attention_bias_matrix",
    "create_bias_propagation_plot",
    "create_bias_propagation_heads_plot",
    "create_combined_bias_visualization",
    "create_inline_bias_html",
    "create_method_info_html",
    "create_ratio_formula_html",
    "create_bias_criteria_html",
    "create_bias_sentence_preview",
    "create_token_bias_strip",
    "create_confidence_breakdown",
    "create_ablation_impact_chart",
    "create_ig_correlation_chart",
    "create_ig_token_comparison_chart",
    "create_ig_distribution_chart",
    "create_ig_layer_summary_chart",
    "create_topk_overlap_chart",
    "create_perturbation_comparison_chart",
    "create_perturbation_attn_heatmap",
    "create_lrp_comparison_chart",
    "create_cross_method_agreement_chart",
    "create_stereoset_overview_html",
    "create_stereoset_category_chart",
    "create_stereoset_head_sensitivity_heatmap",
    "create_stereoset_bias_distribution",
    "create_stereoset_demographic_chart",
    "create_stereoset_example_html",
    "create_sensitive_head_panel_html",
    "create_stereoset_attention_heatmaps",
    "create_stereoset_context_attention_comparison",
    "create_stereoset_head_distributions",
    "create_stereoset_attention_scatter",
    "compute_cf_attention_consistency",
    "create_cf_consistency_html",
]
