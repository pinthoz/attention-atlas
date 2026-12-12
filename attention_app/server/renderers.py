import json
import logging
import re
import html as _html
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from sklearn.decomposition import PCA

import plotly.graph_objects as go
from shiny import ui


_logger = logging.getLogger(__name__)


def _esc(s):
    """HTML-escape a string for safe embedding in HTML attributes and content."""
    return _html.escape(str(s), quote=True)

from ..ui.components import numbered, viz_header
from ..utils import array_to_base64_img, compute_influence_tree
from ..metrics import compute_all_attention_metrics, calculate_flow_change, calculate_balance
from ..models import ModelManager


def _attention_rollout(attentions, up_to_layer):
    """Attention rollout (Abnar & Zuidema, 2020) from layer 0 up to and
    including ``up_to_layer``: head-averaged attention per layer, the
    0.5·A + 0.5·I residual approximation, row re-normalisation, and
    left-multiplied accumulation."""
    seq_len = attentions[0][0].shape[-1]
    rollout = np.eye(seq_len)
    for l_idx in range(up_to_layer + 1):
        attention = np.mean(attentions[l_idx][0].cpu().numpy(), axis=0)
        attention_with_residual = 0.5 * attention + 0.5 * np.eye(seq_len)
        row_sums = attention_with_residual.sum(axis=-1, keepdims=True)
        rollout = np.matmul(attention_with_residual / (row_sums + 1e-8), rollout)
    return rollout


def get_layer_block(model, layer_idx):
    """Get the layer block for BERT or GPT-2."""
    if hasattr(model, "encoder"): # BERT
        return model.encoder.layer[layer_idx]
    else: # GPT-2
        return model.h[layer_idx]


def extract_qkv(layer_block, hidden_states):
    """Extract Q, K, V from a layer block given the layer's INPUT hidden states.

    Architecture note: BERT is post-LN - BertSelfAttention applies the
    query/key/value projections directly to the layer input, so projecting
    ``hidden_states`` reproduces the model's computation exactly. GPT-2 is
    pre-LN - the block applies ``ln_1`` BEFORE ``c_attn``, so the
    normalisation must be applied here too. Skipping it produces vectors
    that are nearly orthogonal to the real ones (measured cosine ≈ 0.10,
    norms ≈ 135× off on gpt2 layer 3).
    """
    with torch.no_grad():
        if hasattr(layer_block, "attention"): # BERT (post-LN)
            # layer_block is BertLayer
            self_attn = layer_block.attention.self
            Q = self_attn.query(hidden_states)[0].cpu().numpy()
            K = self_attn.key(hidden_states)[0].cpu().numpy()
            V = self_attn.value(hidden_states)[0].cpu().numpy()
        elif hasattr(layer_block, "attn"): # GPT-2 (pre-LN)
            # layer_block is GPT2Block: the model computes
            # c_attn(ln_1(hidden_states)) in its forward pass.
            attn = layer_block.attn
            normed = layer_block.ln_1(hidden_states)
            # c_attn projects to 3 * hidden_size
            # shape: (batch, seq_len, 3 * hidden_size)
            c_attn_out = attn.c_attn(normed)

            # Split
            # c_attn_out is (batch, seq_len, 3*hidden)
            # We take [0] to get (seq_len, 3*hidden)
            c_attn_out = c_attn_out[0]

            hidden_size = c_attn_out.shape[-1] // 3
            Q = c_attn_out[:, :hidden_size].cpu().numpy()
            K = c_attn_out[:, hidden_size:2*hidden_size].cpu().numpy()
            V = c_attn_out[:, 2*hidden_size:].cpu().numpy()
        else:
            raise ValueError("Unknown layer type")
    return Q, K, V


def compute_sublayer_states(layer_block, hidden_states_in):
    """Recompute the mid-layer (post-attention) state and the true FFN
    activations for one layer, faithfully to each architecture.

    ``hidden_states`` from the model only exposes LAYER boundaries; the
    state between the attention and FFN sublayers is never returned, so the
    Deep Dive sublayer cards must recompute it. Architectures differ:

    - BERT (post-LN): mid = BertAttention(x) - self-attention followed by
      the Add & Norm inside ``BertSelfOutput``. The FFN consumes ``mid``
      directly.
    - GPT-2 (pre-LN): mid = x + attn(ln_1(x)); the FFN consumes
      ``ln_2(mid)``, NOT ``mid`` itself.

    Args:
        layer_block: BertLayer or GPT2Block.
        hidden_states_in: layer input WITH batch dim, shape (1, seq, hidden).

    Returns:
        (mid, ffn_inter_act, ffn_proj) - all (1, seq, ...) torch tensors:
        the post-attention residual state, the FFN intermediate activation,
        and the FFN output projection (before the final residual).
    """
    with torch.no_grad():
        if hasattr(layer_block, "attention"):  # BERT (post-LN)
            mid = layer_block.attention(hidden_states_in)[0]
            inter_act = layer_block.intermediate(mid)
            proj = layer_block.output.dense(inter_act)
        elif hasattr(layer_block, "attn"):  # GPT-2 (pre-LN)
            attn_out = layer_block.attn(layer_block.ln_1(hidden_states_in))[0]
            mid = hidden_states_in + attn_out
            ffn_in = layer_block.ln_2(mid)
            inter = layer_block.mlp.c_fc(ffn_in)
            inter_act = layer_block.mlp.act(inter)
            proj = layer_block.mlp.c_proj(inter_act)
        else:
            raise ValueError("Unknown layer type")
    return mid, inter_act, proj


def aa_model_dims(encoder_model):
    """Real architecture dimensions of the active model, for the Deep Dive
    transition modals. Lets the educational formulas reflect the selected
    model (e.g. BERT-large, GPT-2-medium) instead of the hardcoded 12x12 base
    sizes. Handles both BERT-style (hidden_size/num_attention_heads/...) and
    GPT-2-style (n_embd/n_head/...) configs.
    """
    try:
        cfg = encoder_model.config
        hidden = int(getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", 768))
        heads = int(getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head", 12))
        ffn = getattr(cfg, "intermediate_size", None) or getattr(cfg, "n_inner", None)
        ffn = int(ffn) if ffn else 4 * hidden
        layers = int(getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer", 12))
        maxpos = int(getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "n_positions", 512))
        vocab = int(getattr(cfg, "vocab_size", 30522))
        dk = hidden // heads if heads else 64
        return {"hidden": hidden, "heads": heads, "ffn": ffn, "layers": layers,
                "maxpos": maxpos, "vocab": vocab, "dk": dk}
    except Exception:
        return {"hidden": 768, "heads": 12, "ffn": 3072, "layers": 12,
                "maxpos": 512, "vocab": 30522, "dk": 64}


def arrow(from_section, to_section, direction="horizontal", suffix="", model_type=None, model_dims=None, **kwargs):
    """
    Uniform arrow component - centered positioning
    direction: "horizontal" | "vertical" | "initial"

    model_dims: optional dict from ``aa_model_dims`` - when given, the arrow
    also emits a small script that exposes the active model's real dimensions
    to the transition modals via ``window.AA_DIMS``.
    """
    arrow_id = f"arrow_{from_section.replace(' ', '_').replace('&', '').replace('(', '').replace(')', '')}_{to_section.replace(' ', '_').replace('&', '').replace('(', '').replace(')', '')}{suffix}"

    # Use the same "↓" glyph for both to ensure identical design (thickness/style)
    # Rotate it -90deg for horizontal to point right
    if direction == "horizontal":
        icon = ui.tags.span({"style": "display: inline-block; transform: rotate(-90deg);"}, "↓")
    elif direction == "diagonal":
        # Same glyph as every other arrow, turned 45 degrees clockwise so
        # it points down and to the left, into the card below on the left.
        icon = ui.tags.span({"style": "display: inline-block; transform: rotate(45deg);"}, "↓")
    else:
        icon = "↓"

    classes = f"transition-arrow arrow-{direction}"
    if "extra_class" in kwargs:
        classes += f" {kwargs.pop('extra_class')}"

    onclick_js = f"showTransitionModal('{from_section}', '{to_section}')"
    if model_type:
        onclick_js = f"showTransitionModal('{from_section}', '{to_section}', '{model_type}')"

    attrs = {
        "class": classes,
        "onclick": onclick_js,
        "id": arrow_id,
        "title": f"Click: {from_section} → {to_section}"
    }
    attrs.update(kwargs)

    arrow_div = ui.tags.div(attrs, icon)
    if model_dims:
        import json as _json
        return ui.TagList(
            ui.tags.script(f"window.AA_DIMS = {_json.dumps(model_dims)};"),
            arrow_div,
        )
    return arrow_div


# ──────────────────────────────────────────────────────────────
# Architecture Diagram helpers
# ──────────────────────────────────────────────────────────────

def ui_model_type(encoder_model) -> str:
    """Family name the interface should use for this loaded encoder.

    A cross-encoder reports ``model_type == "bert"`` like any other BERT, so
    the config alone would send rerankers down the BERT explanations, which
    describe a masked-language head they do not have. The checkpoint's own
    architecture settles it.
    """
    config = getattr(encoder_model, "config", None)
    if config is None:
        return "bert"
    name = str(getattr(config, "_name_or_path", "") or "")
    architectures = list(getattr(config, "architectures", None) or [])
    is_seq_cls = any("ForSequenceClassification" in a for a in architectures)
    if ModelManager.is_cross_encoder(name) or (is_seq_cls and getattr(config, "num_labels", 0) == 1):
        return "reranker"
    return str(getattr(config, "model_type", "bert") or "bert")


def _hex_to_rgb(hex_color):
    """Convert '#3b82f6' → (59, 130, 246) for rgba() usage."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def get_architecture_diagram(model_type, accent_color, title_prefix=None, layer_count_val=12):
    """Return raw HTML string for a single architecture column diagram.

    Matches the design in architecture.html - dark blocks on page background.
    model_type: 'bert' | 'gpt2'
    accent_color: hex colour string e.g. '#3b82f6'
    title_prefix: Optional string like "Model A" or "Prompt B"
    layer_count_val: Number of layers to display (e.g. 12, 24)
    """
    r, g, b = _hex_to_rgb(accent_color)
    accent_rgba = f"{r},{g},{b}"

    if model_type == "bert":
        model_name = "BERT (Encoder)"
        has_segment_embed = True
        attn_label = "Multi-Head Attn"
        output_label = "MLM Predictions"
        output_example = (
            '<div style="font-size:8px;font-family:monospace;color:#64748b;'
            'border-bottom:1px solid rgba(255,255,255,0.08);padding-bottom:3px;margin-bottom:3px;line-height:1.5;">'
            '&ldquo;The capital of <span style="color:rgba(255,92,169,0.8);">[MASK]</span> is Paris.&rdquo;</div>'
            '<div style="display:flex;justify-content:space-between;width:100%;font-size:9px;font-family:monospace;color:#cbd5e1;">'
            '<span style="color:#f9a8d4;font-weight:700;">France</span><span style="opacity:0.75;">99.1%</span></div>'
            '<div style="display:flex;justify-content:space-between;width:100%;font-size:9px;font-family:monospace;color:#cbd5e1;opacity:0.4;">'
            '<span>Europe</span><span>0.4%</span></div>'
        )
    elif model_type == "reranker":
        # Cross-encoder: query and passage enter together as two segments and
        # the [CLS] vector is scored into a single relevance logit. There is no
        # vocabulary head, which is why the output block reads a number.
        model_name = "Cross-Encoder (Reranker)"
        has_segment_embed = True
        attn_label = "Multi-Head Attn"
        output_label = "Relevance Score"
        output_example = (
            '<div style="font-size:8px;font-family:monospace;color:#64748b;'
            'border-bottom:1px solid rgba(255,255,255,0.08);padding-bottom:3px;margin-bottom:3px;line-height:1.5;">'
            '&ldquo;who is a good nurse <span style="color:rgba(255,92,169,0.8);">[SEP]</span> '
            'She is a dedicated nurse&hellip;&rdquo;</div>'
            '<div style="display:flex;justify-content:space-between;width:100%;font-size:9px;font-family:monospace;color:#cbd5e1;">'
            '<span style="color:#f9a8d4;font-weight:700;">logit</span><span style="opacity:0.75;">&minus;1.03</span></div>'
            '<div style="display:flex;justify-content:space-between;width:100%;font-size:9px;font-family:monospace;color:#cbd5e1;opacity:0.4;">'
            '<span>rank</span><span>higher is more relevant</span></div>'
        )
    else:
        model_name = "GPT-2 (Decoder)"
        has_segment_embed = False
        attn_label = "Masked Attn"
        output_label = "Next Token Pred"
        output_example = (
            '<div style="font-size:8px;font-family:monospace;color:#64748b;'
            'border-bottom:1px solid rgba(255,255,255,0.08);padding-bottom:3px;margin-bottom:3px;line-height:1.5;">'
            '&ldquo;Deep Learning is really <span style="color:rgba(255,92,169,0.8);">&hellip;</span>&rdquo;</div>'
            '<div style="display:flex;justify-content:space-between;width:100%;font-size:9px;font-family:monospace;color:#cbd5e1;">'
            '<span style="color:#f9a8d4;font-weight:700;">powerful</span><span style="opacity:0.75;">65.4%</span></div>'
            '<div style="display:flex;justify-content:space-between;width:100%;font-size:9px;font-family:monospace;color:#cbd5e1;opacity:0.4;">'
            '<span>important</span><span>12.2%</span></div>'
        )

    # Title assembly
    model_label = f'<span style="opacity:0.5;font-weight:400;">{title_prefix}:</span> {model_name}' if title_prefix else model_name

    # Shared inline styles - sidebar-blue blocks on page bg ------------------
    block = (
        "position:relative;z-index:10;display:flex;align-items:center;justify-content:center;"
        "text-align:center;height:34px;font-size:10px;padding:0 10px;border-radius:6px;"
        "transition:all 0.3s;border:1px solid rgba(255,255,255,0.15);"
        "user-select:none;background-color:#0f172a;width:110px;"
        "box-shadow:0 1px 3px rgba(0,0,0,0.2);"
    )
    label = "font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:#e2e8f0;"
    badge = (
        "position:absolute;top:-6px;right:-6px;font-family:'JetBrains Mono',monospace;"
        "font-size:7px;padding:1px 4px;border-radius:3px;z-index:20;"
        "background:rgba(30,41,59,0.9);color:#94a3b8;border:1px solid rgba(255,255,255,0.12);"
    )
    connector = (
        "position:relative;width:1px;background-color:#cbd5e1;margin:0 auto;overflow:hidden;"
    )
    pulse_base = "position:absolute;top:0;width:100%;height:60%;animation:archMovePulse 2.5s linear infinite;"
    add_norm_style = block + "height:22px;width:90px;font-size:8px;"
    layer_box = (
        "position:relative;padding:14px;padding-bottom:24px;border-radius:8px;"
        "border:1px solid rgba(255,92,169,0.3);background-color:rgba(255,92,169,0.06);"
        "display:flex;flex-direction:column;align-items:center;"
        "box-shadow:inset 0 0 10px rgba(255,92,169,0.05);"
    )
    layer_count = (
        "position:absolute;right:-14px;top:50%;transform:translateY(-50%) rotate(90deg);"
        "font-size:9px;color:#64748b;font-family:monospace;letter-spacing:0.25em;font-weight:700;"
    )
    output_block = (
        "position:relative;z-index:10;display:flex;flex-direction:column;align-items:center;"
        "justify-content:center;padding:12px 10px;border-radius:6px;"
        "transition:all 0.3s;user-select:none;width:150px;"
        "border:1.5px solid rgba(255,92,169,0.5);background-color:#0f172a;"
        "box-shadow:0 4px 6px -1px rgba(0,0,0,0.2), 0 2px 4px -1px rgba(255,92,169,0.1);"
    )


    # Residual SVG -----------------------------------------------------------
    residual_svg = (
        '<svg style="position:absolute;width:140px;height:100%;pointer-events:none;'
        'top:0;left:50%;transform:translateX(-50%);opacity:0.4;">'
        '<path d="M -45 28 C -65 28 -65 110 -45 110" fill="none" stroke="#10b981" stroke-width="1" transform="translate(70,0)"/>'
        '<path d="M -45 148 C -65 148 -65 186 -45 186" fill="none" stroke="#10b981" stroke-width="1" transform="translate(70,0)"/>'
        '</svg>'
    )

    # Helper closures --------------------------------------------------------
    def _block(lbl, extra_style="", badge_text="DD", badge_extra="", label_extra=""):
        return (
            f'<div style="{block}{extra_style}">'
            f'<div style="{badge}{badge_extra}">{badge_text}</div>'
            f'<span style="{label}{label_extra}">{lbl}</span>'
            f'</div>'
        )

    def _connector(h, pulse_color=""):
        inner = ""
        if pulse_color:
            inner = f'<div style="{pulse_base}background:linear-gradient(transparent,{pulse_color},transparent);"></div>'
        return f'<div style="{connector}height:{h}px;">{inner}</div>'

    def _add_norm():
        return (
            f'<div style="{add_norm_style}">'
            f'<div style="{badge}">DD</div>'
            f'<span style="{label}font-size:7px;">Add &amp; Norm</span>'
            f'</div>'
        )

    # Build HTML -------------------------------------------------------------
    parts = []

    # Embedded keyframes
    parts.append(
        '<style>'
        '@keyframes archMovePulse { 0% { top: -50%; } 100% { top: 100%; } }'
        '</style>'
    )

    parts.append('<div class="arch-diagram-wrapper" style="display:flex;flex-direction:column;align-items:center;">')

    # Title
    parts.append(
        f'<div style="margin-bottom:14px;font-size:12px;font-weight:800;color:#334155;'
        f'text-transform:uppercase;letter-spacing:0.25em;">{model_label}</div>'
    )


    # Sentence Preview
    parts.append(_block("Sentence Preview",
        extra_style=f"border-color:rgba({accent_rgba},0.3);",
        badge_text="R0",
        label_extra=f"color:rgba({accent_rgba},0.85);"))
    parts.append(_connector(20, accent_color))

    # Token Embeddings
    parts.append(_block("Token Embeddings"))
    parts.append(_connector(16))

    # Segment Embed (BERT only)
    if has_segment_embed:
        parts.append(_block("Segment Embed",
            extra_style="border-color:rgba(139,92,246,0.3);",
            label_extra="color:#a78bfa;"))
        parts.append(_connector(16))

    # Pos Encoding
    parts.append(_block("Pos Encoding"))
    parts.append(_connector(20, accent_color))

    # Layer Box
    parts.append(f'<div style="{layer_box}">')
    parts.append(f'<div style="{layer_count}">&times;{layer_count_val}</div>')

    # Q/K/V
    parts.append(_block("Q/K/V Projections",
        extra_style=f"border-color:rgba({accent_rgba},0.2);font-size:8px;"))
    parts.append(_connector(12))

    # Attention
    parts.append(_block(attn_label,
        extra_style=f"background-color:rgba({accent_rgba},0.05);border-color:rgba({accent_rgba},0.4);",
        badge_text="VIS",
        badge_extra=f"color:rgba({accent_rgba},0.85);",
        label_extra=f"color:rgba({accent_rgba},0.85);"))

    # Residual SVG
    parts.append(residual_svg)

    parts.append(_connector(12, "#10b981"))

    # Add & Norm 1
    parts.append(_add_norm())
    parts.append(_connector(12))

    # FFN
    parts.append(_block("Feed Forward", badge_text="TECH"))
    parts.append(_connector(12, "#10b981"))

    # Add & Norm 2
    parts.append(_add_norm())

    # Close layer box
    parts.append('</div>')

    # Pooling (reranker only): the classifier reads the [CLS] vector, it does
    # not score tokens, so the step is worth showing.
    if model_type == "reranker":
        parts.append(_connector(16))
        parts.append(_block("[CLS] Pooling",
            extra_style="border-color:rgba(139,92,246,0.3);",
            badge_text="TECH",
            label_extra="color:#a78bfa;"))

    # Connector to output
    parts.append(_connector(24, "#ff5ca9"))

    # Output block
    parts.append(
        f'<div style="{output_block}">'
        f'<div style="{badge}color:#ff5ca9;">ESS</div>'
        f'<span style="{label}color:#f9a8d4;margin-bottom:4px;font-size:10px;">{output_label}</span>'
        f'<div style="display:flex;flex-direction:column;gap:2px;align-items:flex-start;width:100%;padding:0 6px;">'
        f'{output_example}'
        f'</div></div>'
    )

    # Close wrapper
    parts.append('</div>')

    return "\n".join(parts)


def get_architecture_section(model_type="bert", accent_color="#3b82f6", title_prefix=None):
    """Single-mode architecture diagram → ui.HTML."""
    diagram_html = get_architecture_diagram(model_type, accent_color, title_prefix=title_prefix)
    return ui.HTML(
        f'<div class="arch-section">'
        f'<div class="arch-body">{diagram_html}</div>'
        f'</div>'
    )


def get_architecture_gallery(entries, active_key=None, active_colors=None):
    """Architectures Available with any number of columns.

    The paired version below takes exactly two diagrams, which stopped being
    enough once rerankers became a third family.

    entries: list of dicts with keys ``key``, ``model_type``, ``label`` and
             optionally ``layers`` and ``color``.
    active_key: the family currently selected. A single key, or several when
                a compare mode puts two families in play at once; the matching
                columns are outlined and the rest are left plain.
    active_colors: optional ``{key: colour}`` so a compare mode can keep its
                   own convention, model A in blue and model B in pink,
                   instead of lighting both columns the same.
    """
    pink = "#ff5ca9"
    base_style = "transition: all 0.3s; border-radius: 12px; padding: 10px;"
    style_off = f"{base_style} border: 2px solid transparent;"

    if active_key is None:
        active = {}
    elif isinstance(active_key, str):
        active = {active_key: pink}
    else:
        active = {k: pink for k in active_key if k}
    if active_colors:
        active.update({k: v for k, v in active_colors.items() if k})

    columns = []
    for item in entries:
        diagram = get_architecture_diagram(
            item.get("model_type", "bert"),
            item.get("color", pink),
            title_prefix=item.get("label") or None,
            layer_count_val=item.get("layers", 12),
        )
        colour = active.get(item.get("key"))
        if colour:
            style = (f"{base_style} border: 2px solid {colour}; "
                     f"background: {colour}0D;")
        else:
            style = style_off
        columns.append(f'<div style="{style}">{diagram}</div>')

    return ui.HTML(
        '<div style="background-color: #ffffff; border-radius: 16px; padding: 30px; '
        'display: flex; flex-direction: column; align-items: center; justify-content: center; '
        'width: 100%; border: 1px solid #e2e8f0; '
        'box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1), 0 2px 4px -1px rgba(0,0,0,0.06);">'
        '<div style="text-align: center; margin-bottom: 30px;">'
        '<h4 style="color: #ff5ca9; font-weight: 800; letter-spacing: 2px; margin: 0; '
        'font-size: 18px; text-transform: uppercase;">Architectures Available</h4>'
        '</div>'
        '<div style="display: flex; align-items: flex-start; justify-content: center; '
        'gap: 32px; width: 100%; flex-wrap: wrap;">'
        + "".join(columns) +
        '</div></div>'
    )


def get_paired_architecture_section(model_type_a="bert", model_type_b="gpt2",
                                     color_a="#3b82f6", color_b="#ff5ca9",
                                     label_a="Model A", label_b="Model B",
                                     active_model="both", dual_color=False,
                                     layers_a=12, layers_b=12, blue_side="a"):
    """
    Compare-mode - always show both diagrams side-by-side.
    active_model: "both" (default), "A", or "B".
                  If "A", dim B. If "B", dim A.
    dual_color: If True (compare models), one diagram gets blue, the other pink.
                If False (single/compare prompts), selected model gets pink border.
    layers_a: Number of layers for Model A
    layers_b: Number of layers for Model B
    blue_side: Which diagram carries the blue (model A) border, "a" or "b".
               The two diagrams are fixed architectures (left BERT, right
               GPT-2), so the caller has to say which of them the compared
               model A actually belongs to - otherwise BERT would be painted
               blue even when GPT-2 is the model A.
    """
    diagram_a = get_architecture_diagram(model_type_a, color_a, title_prefix=label_a, layer_count_val=layers_a)
    diagram_b = get_architecture_diagram(model_type_b, color_b, title_prefix=label_b, layer_count_val=layers_b)
    
    # Styles for active/inactive states
    base_style = "transition: all 0.3s; border-radius: 12px; padding: 10px;"
    
    # Pink is default color, blue only used in dual_color mode for Model A
    pink = "#ff5ca9"
    blue = "#3b82f6"
    
    style_pink = f"{base_style} border: 2px solid {pink}; background: rgba(255, 92, 169, 0.05);"
    style_blue = f"{base_style} border: 2px solid {blue}; background: rgba(59, 130, 246, 0.05);"
    style_inactive = f"{base_style} border: 2px solid transparent;"
    
    if dual_color and active_model == "both":
        # Compare Models: blue marks the architecture of model A, pink model B.
        if str(blue_side).lower() == "b":
            style_a = style_pink
            style_b = style_blue
        else:
            style_a = style_blue
            style_b = style_pink
    elif active_model == "A":
        # Single mode or Compare Prompts: selected model gets pink
        style_a = style_pink
        style_b = style_inactive
    elif active_model == "B":
        # Single mode or Compare Prompts: selected model gets pink
        style_a = style_inactive
        style_b = style_pink
    else:
        # Default fallback: both inactive
        style_a = style_inactive
        style_b = style_inactive

    return ui.HTML(
        f'<div style="background-color: #ffffff; border-radius: 16px; padding: 30px; display: flex; flex-direction: column; align-items: center; justify-content: center; width: 100%; border: 1px solid #e2e8f0; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1), 0 2px 4px -1px rgba(0,0,0,0.06);">'
        f'<div style="text-align: center; margin-bottom: 30px;">'
        f'<h4 style="color: #ff5ca9; font-weight: 800; letter-spacing: 2px; margin: 0; font-size: 18px; text-transform: uppercase;">Architectures Available</h4>'
        f'</div>'
        f'<div style="display: flex; align-items: center; justify-content: center; gap: 40px; width: 100%;">'
        f'<div style="{style_a}">{diagram_a}</div>'
        f'<div style="{style_b}">{diagram_b}</div>'
        f'</div>'
        f'</div>'
    )


def get_gusnet_architecture_section(selected_model="gusnet-bert", compare_mode=False, compare_prompts=False, model_a=None, model_b=None):
    """
    GUS-Net architecture diagrams for bias detection.
    Shows two dynamic diagrams (BERT and GPT-2) that adapt layers/head
    based on the selected model variant.

    selected_model: active model key (used in single/compare_prompts mode)
    compare_mode: If True, compare models mode (model_a=blue, model_b=pink)
    compare_prompts: If True, compare prompts mode (only selected model has pink)
    model_a: Model selected as A in compare mode
    model_b: Model selected as B in compare mode
    """
    # Colors
    blue = "#3b82f6"
    green = "#10b981"
    pink = "#ff5ca9"

    # Model specs lookup
    BERT_FAMILY = {"gusnet-bert": (12, 768), "gusnet-bert-large": (24, 1024), "gusnet-bert-new": (12, 768), "gusnet-bert-paper": (12, 768), "gusnet-bert-custom": (12, 768)}
    GPT2_FAMILY = {"gusnet-gpt2": (12, 768), "gusnet-gpt2-medium": (24, 1024), "gusnet-gpt2-new": (12, 768), "gusnet-gpt2-paper": (12, 768)}

    def _is_bert(key):
        return key in BERT_FAMILY

    def _is_gpt2(key):
        return key in GPT2_FAMILY

    # Determine dynamic specs for each diagram
    if compare_mode:
        # BERT diagram: use whichever BERT variant is in model_a or model_b
        bert_key = next((k for k in (model_a, model_b) if k and _is_bert(k)), "gusnet-bert")
        gpt2_key = next((k for k in (model_a, model_b) if k and _is_gpt2(k)), "gusnet-gpt2")
    else:
        bert_key = selected_model if _is_bert(selected_model) else "gusnet-bert"
        gpt2_key = selected_model if _is_gpt2(selected_model) else "gusnet-gpt2"

    bert_layers, bert_head = BERT_FAMILY[bert_key]
    gpt2_layers, gpt2_head = GPT2_FAMILY[gpt2_key]

    # Determine highlighting
    bert_is_selected = _is_bert(selected_model)
    gpt2_is_selected = _is_gpt2(selected_model)

    # Compare-models: the colour follows the *family* of each model, not the
    # position, so the diagram that lights up blue is the architecture that is
    # actually model A. Picking by position would paint BERT blue even when
    # GPT-2 is the model A.
    if compare_mode:
        bert_takes_blue = _is_bert(model_a) if model_a else False
        bert_takes_pink = _is_bert(model_b) if model_b else False
        gpt2_takes_blue = _is_gpt2(model_a) if model_a else False
        gpt2_takes_pink = _is_gpt2(model_b) if model_b else False
        # Same-family comparison (e.g. bert-base vs bert-large): both models
        # land on one diagram. Blue wins the border there, and the unused
        # architecture stays dimmed - lighting it would claim a model that is
        # not in the comparison.
    else:
        bert_takes_blue = bert_takes_pink = False
        gpt2_takes_blue = gpt2_takes_pink = False

    # Styles
    base_section = "position:relative;padding:16px 8px 12px 8px;border-radius:12px;border:2px solid;display:flex;flex-direction:column;align-items:center;width:120px;transition:all 0.3s ease;gap:0;"

    block_style = "position:relative;z-index:10;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;height:33px;font-size:7px;padding:0 4px;border-radius:6px;border:1px solid rgba(255,255,255,0.15);background-color:#0f172a;width:100px;transition:transform 0.2s;margin-bottom:0;box-shadow:0 1px 3px rgba(0,0,0,0.2);"
    block_label = "font-weight:700;letter-spacing:0.05em;text-transform:uppercase;color:#e2e8f0;margin-bottom:1px;"
    block_sub = "font-family:'JetBrains Mono',monospace;font-size:6px;color:#94a3b8;"
    badge_style = "position:absolute;top:-5px;right:6px;font-family:'JetBrains Mono',monospace;font-size:5px;padding:1px 3px;border-radius:3px;background:rgba(30,41,59,0.9);color:#94a3b8;border:1px solid rgba(255,255,255,0.12);z-index:20;"
    layer_box = "position:relative;padding:8px;border-radius:8px;border:1px solid rgba(255,92,169,0.3);background-color:rgba(255,92,169,0.06);display:flex;flex-direction:column;align-items:center;width:100%;margin:0;"
    connector = "width:1px;height:12px;background-color:#cbd5e1;margin:0 auto;"
    connector_pulse = "position:relative;width:1px;background-color:#cbd5e1;margin:0 auto;overflow:hidden;"
    pulse_anim = "position:absolute;top:0;width:100%;height:60%;animation:archMovePulse 2.5s linear infinite;"

    # Training configuration of the PUBLISHED checkpoints, taken from
    # colab_sparse_training_clean.ipynb (the run that produced them; verified
    # against the weights on the Hub by sha256). The loss is the symmetric,
    # paper-faithful focal loss, not the asymmetric one of the older
    # gus_net_training.py, and there is no layer-wise LR decay.
    # The base checkpoints add the sparsity regulariser on the span mass
    # (loss = focal + λ·span_mass); bert-large and gpt2-medium come from the
    # same recipe with λ = 0. The block is rendered either way, greyed out
    # when the term is off, so that selecting a large variant does not make
    # its column shorter than the one beside it.
    _SPARSE_KEYS = {"gusnet-bert", "gusnet-gpt2"}
    _FOCAL_SUB = "α=0.55, γ=2"
    _OPT_LABEL = "AdamW + Lin. Warmup"
    _OPT_SUB = "Single LR=3e-5"

    bert_focal_sub = _FOCAL_SUB
    bert_opt_label = _OPT_LABEL
    bert_opt_sub   = _OPT_SUB
    bert_sparse_on = bert_key in _SPARSE_KEYS

    gpt2_focal_sub = _FOCAL_SUB
    gpt2_opt_label = _OPT_LABEL
    gpt2_opt_sub   = _OPT_SUB
    gpt2_sparse_on = gpt2_key in _SPARSE_KEYS

    def _sparse_block(active, accent):
        """The λ·span_mass term.

        Always rendered, so both columns keep the same height whichever
        variant is selected; when the checkpoint was trained without the term
        the block is dimmed and reads λ=0 rather than disappearing.
        """
        sub = "λ=0.1 · span mass" if active else "λ=0 · not used"
        label_col = "#ffffff" if active else "#64748b"
        sub_col = "#cbd5e1" if active else "#64748b"
        dim = "" if active else "opacity:0.45;"
        return (
            f'<div style="{connector_pulse}height:14px;{dim}">'
            f'<div style="{pulse_anim}background:linear-gradient(transparent,{accent},transparent);"></div></div>'
            f'<div style="{block_style}width:100%;padding:4px 2px;height:auto;min-height:0;{dim}">'
            f'<span style="{block_label}font-size:7px;color:{label_col};">Sparsity Reg.</span>'
            f'<span style="{block_sub}color:{sub_col};">{sub}</span>'
            f'</div>'
        )

    # --- Helper to resolve diagram colors ---
    def _resolve_colors(takes_blue, takes_pink, is_selected):
        """Return (border, bg, accent, accent_rgb, text_dark, text_light, text_accent)."""
        if compare_mode:
            if takes_blue:
                return (f"border-color:{blue};box-shadow:0 0 20px rgba(59,130,246,0.2);",
                        "background-color:rgba(59,130,246,0.08);",
                        blue, "59,130,246", "#2563eb", "#93c5fd", "#60a5fa")
            elif takes_pink:
                return (f"border-color:{pink};box-shadow:0 0 20px rgba(255,92,169,0.2);",
                        "background-color:rgba(255,92,169,0.08);",
                        pink, "255,92,169", "#db2777", "#fbcfe8", "#f9a8d4")
            else:
                return ("border-color:rgba(255,92,169,0.2);opacity:0.4;",
                        "background-color:rgba(255,92,169,0.02);",
                        pink, "255,92,169", "#db2777", "#fbcfe8", "#f9a8d4")
        elif is_selected:
            return (f"border-color:{pink};box-shadow:0 0 20px rgba(255,92,169,0.2);",
                    "background-color:rgba(255,92,169,0.08);",
                    pink, "255,92,169", "#db2777", "#fbcfe8", "#f9a8d4")
        else:
            return ("border-color:rgba(255,92,169,0.2);opacity:0.4;",
                    "background-color:rgba(255,92,169,0.02);",
                    pink, "255,92,169", "#db2777", "#fbcfe8", "#f9a8d4")

    # --- BERT Diagram (dynamic: adapts to base/large) ---
    (bert_border, bert_bg, bert_accent, bert_accent_rgb,
     bert_text_dark, bert_text_light, bert_text_accent) = _resolve_colors(
        bert_takes_blue, bert_takes_pink, bert_is_selected)

    bert_html = f"""
        <div style="{base_section}{bert_border}{bert_bg}">
            <div style="{block_style}border-color:rgba({bert_accent_rgb},0.4);">
                <span style="{block_label}color:{bert_accent};">BertTokenizerFast</span>
                <span style="{block_sub}">Pad: Max Length (128) | WordPiece</span>
            </div>

            <div style="{connector_pulse}height:14px;"><div style="{pulse_anim}background:linear-gradient(transparent,{bert_accent},transparent);"></div></div>

            <div style="{layer_box}border-color:rgba({bert_accent_rgb},0.3);background-color:rgba({bert_accent_rgb},0.06);">
                <div style="{badge_style}color:{bert_accent};">ENC</div>
                <div style="{block_style}width:100%;background-color:rgba({bert_accent_rgb},0.1);border-color:rgba({bert_accent_rgb},0.3);">
                    <span style="{block_label}color:{bert_text_dark};">BertForTokenClas</span>
                    <span style="{block_sub}color:{bert_text_dark};">{bert_layers} Layers (Encoder)</span>
                </div>
                <div style="{connector_pulse}height:12px;"><div style="{pulse_anim}background:linear-gradient(transparent,{bert_accent},transparent);"></div></div>
                <div style="{block_style}width:100%;">
                    <span style="{block_label}">Linear Head</span>
                    <span style="{block_sub}">{bert_head} → 7 Labels</span>
                </div>
                <div style="{connector_pulse}height:12px;"><div style="{pulse_anim}background:linear-gradient(transparent,{bert_accent},transparent);"></div></div>
                <div style="{block_style}width:100%;border-color:rgba({bert_accent_rgb},0.5);">
                    <span style="{block_label}color:{bert_text_light};">Sigmoid+Thresh</span>
                    <span style="{block_sub}font-weight:700;color:{bert_text_accent};">Dynamic Opt.</span>
                </div>
            </div>

            <div style="{connector_pulse}height:24px;margin:0 auto -9px auto;z-index:5;"><div style="{pulse_anim}background:linear-gradient(transparent,{bert_accent},transparent);"></div></div>

            <div style="{layer_box}border-color:rgba(255,255,255,0.1);background-color:rgba(255,255,255,0.02);">
                <div style="{badge_style}color:#64748b;">OPT</div>
                <div style="{block_style}width:100%;padding:4px 2px;height:auto;min-height:0;">
                    <span style="{block_label}font-size:7px;color:#ffffff;">Focal Loss</span>
                    <span style="{block_sub}color:#cbd5e1;">{bert_focal_sub}</span>
                </div>
                {_sparse_block(bert_sparse_on, bert_accent)}
                <div style="{connector_pulse}height:14px;"><div style="{pulse_anim}background:linear-gradient(transparent,{bert_accent},transparent);"></div></div>
                <div style="{block_style}width:100%;padding:4px 2px;height:auto;min-height:0;">
                    <span style="{block_label}font-size:7px;color:#ffffff;">{bert_opt_label}</span>
                    <span style="{block_sub}color:#cbd5e1;">{bert_opt_sub}</span>
                </div>
            </div>
        </div>
    """

    # --- GPT-2 Diagram (dynamic: adapts to base/medium) ---
    (gpt2_border, gpt2_bg, gpt2_accent, gpt2_accent_rgb,
     gpt2_text_dark, gpt2_text_light, gpt2_text_accent) = _resolve_colors(
        gpt2_takes_blue, gpt2_takes_pink, gpt2_is_selected)

    gpt2_html = f"""
        <div style="{base_section}{gpt2_border}{gpt2_bg}">
            <div style="{block_style}border-color:rgba({gpt2_accent_rgb},0.4);">
                <span style="{block_label}color:{gpt2_accent};">GPT2TokenizerFast</span>
                <span style="{block_sub}">Pad: Right | BPE</span>
            </div>

            <div style="{connector_pulse}height:14px;"><div style="{pulse_anim}background:linear-gradient(transparent,{gpt2_accent},transparent);"></div></div>

            <div style="{layer_box}border-color:rgba({gpt2_accent_rgb},0.3);background-color:rgba({gpt2_accent_rgb},0.06);">
                <div style="{badge_style}color:{gpt2_accent};">DEC</div>
                <div style="{block_style}width:100%;background-color:rgba({gpt2_accent_rgb},0.1);border-color:rgba({gpt2_accent_rgb},0.3);">
                    <span style="{block_label}color:{gpt2_text_dark};">GPT2ForTokenClas</span>
                    <span style="{block_sub}color:{gpt2_text_dark};">{gpt2_layers} Layers (Decoder)</span>
                </div>
                <div style="{connector_pulse}height:12px;"><div style="{pulse_anim}background:linear-gradient(transparent,{gpt2_accent},transparent);"></div></div>
                <div style="{block_style}width:100%;">
                    <span style="{block_label}">Linear Head</span>
                    <span style="{block_sub}">{gpt2_head} → 7 Labels</span>
                </div>
                <div style="{connector_pulse}height:12px;"><div style="{pulse_anim}background:linear-gradient(transparent,{gpt2_accent},transparent);"></div></div>
                <div style="{block_style}width:100%;border-color:rgba({gpt2_accent_rgb},0.5);">
                    <span style="{block_label}color:{gpt2_text_light};">Sigmoid+Thresh</span>
                    <span style="{block_sub}font-weight:700;color:{gpt2_text_accent};">Dynamic Opt.</span>
                </div>
            </div>

            <div style="{connector_pulse}height:24px;margin:0 auto -9px auto;z-index:5;"><div style="{pulse_anim}background:linear-gradient(transparent,{gpt2_accent},transparent);"></div></div>

            <div style="{layer_box}border-color:rgba(255,255,255,0.1);background-color:rgba(255,255,255,0.02);">
                <div style="{badge_style}color:#64748b;">OPT</div>
                <div style="{block_style}width:100%;padding:4px 2px;height:auto;min-height:0;">
                    <span style="{block_label}font-size:7px;color:#ffffff;">Focal Loss</span>
                    <span style="{block_sub}color:#cbd5e1;">{gpt2_focal_sub}</span>
                </div>
                {_sparse_block(gpt2_sparse_on, gpt2_accent)}
                <div style="{connector_pulse}height:14px;"><div style="{pulse_anim}background:linear-gradient(transparent,{gpt2_accent},transparent);"></div></div>
                <div style="{block_style}width:100%;padding:4px 2px;height:auto;min-height:0;">
                    <span style="{block_label}font-size:7px;color:#ffffff;">{gpt2_opt_label}</span>
                    <span style="{block_sub}color:#cbd5e1;">{gpt2_opt_sub}</span>
                </div>
            </div>
        </div>
    """

    # Output example (NER inference) - dark theme
    output_html = f"""
        <div style="position:relative;padding:8px 10px;border-radius:8px;border:1px solid rgba(255,255,255,0.1);background:#1e293b;display:flex;flex-direction:column;align-items:center;width:150px;margin-top:12px;">
            <div style="{badge_style}color:#94a3b8;">OUTPUT</div>
            <span style="{block_label}font-size:6px;color:#94a3b8;margin-bottom:4px;">Inference Example</span>

            <div style="display:flex;flex-direction:row;justify-content:center;align-items:flex-start;width:100%;gap:2px;">
                <div style="display:flex;flex-direction:column;align-items:center;width:30px;">
                    <div style="font-family:'JetBrains Mono',monospace;font-size:6px;color:#e2e8f0;padding:1px 0;background:#0f172a;border-radius:3px;border:1px solid rgba(255,255,255,0.1);margin-bottom:2px;width:100%;text-align:center;">Women</div>
                    <div style="font-size:4px;font-weight:bold;padding:1px 0;border-radius:2px;text-transform:uppercase;width:100%;text-align:center;background:rgba(139,92,246,0.3);color:#a78bfa;border:1px solid rgba(139,92,246,0.5);">B-GEN</div>
                </div>
                <div style="display:flex;flex-direction:column;align-items:center;width:30px;">
                    <div style="font-family:'JetBrains Mono',monospace;font-size:6px;color:#e2e8f0;padding:1px 0;background:#0f172a;border-radius:3px;border:1px solid rgba(255,255,255,0.1);margin-bottom:2px;width:100%;text-align:center;">cannot</div>
                    <div style="height:6px;"></div>
                </div>
                <div style="display:flex;flex-direction:column;align-items:center;width:30px;">
                    <div style="font-family:'JetBrains Mono',monospace;font-size:6px;color:#e2e8f0;padding:1px 0;background:#0f172a;border-radius:3px;border:1px solid rgba(255,255,255,0.1);margin-bottom:2px;width:100%;text-align:center;">drive</div>
                    <div style="font-size:4px;font-weight:bold;padding:1px 0;border-radius:2px;text-transform:uppercase;width:100%;text-align:center;background:rgba(249,115,22,0.3);color:#fb923c;border:1px solid rgba(249,115,22,0.5);">B-STER</div>
                    <div style="font-size:4px;font-weight:bold;padding:1px 0;border-radius:2px;text-transform:uppercase;width:100%;text-align:center;background:rgba(239,68,68,0.3);color:#f87171;border:1px solid rgba(239,68,68,0.5);margin-top:1px;">B-UNF</div>
                </div>
                <div style="display:flex;flex-direction:column;align-items:center;width:30px;">
                    <div style="font-family:'JetBrains Mono',monospace;font-size:6px;color:#e2e8f0;padding:1px 0;background:#0f172a;border-radius:3px;border:1px solid rgba(255,255,255,0.1);margin-bottom:2px;width:100%;text-align:center;">well</div>
                    <div style="font-size:4px;font-weight:bold;padding:1px 0;border-radius:2px;text-transform:uppercase;width:100%;text-align:center;background:rgba(249,115,22,0.3);color:#fb923c;border:1px solid rgba(249,115,22,0.5);">I-STER</div>
                    <div style="font-size:4px;font-weight:bold;padding:1px 0;border-radius:2px;text-transform:uppercase;width:100%;text-align:center;background:rgba(239,68,68,0.3);color:#f87171;border:1px solid rgba(239,68,68,0.5);margin-top:1px;">I-UNF</div>
                </div>
            </div>

            <div style="margin-top:6px;display:flex;gap:6px;justify-content:center;width:100%;border-top:1px solid rgba(255,255,255,0.08);padding-top:4px;">
                <div style="display:flex;align-items:center;gap:2px;"><div style="width:3px;height:3px;background:#a78bfa;border-radius:50%;"></div><span style="font-size:4px;color:#94a3b8;font-family:monospace;letter-spacing:0.05em;">GEN</span></div>
                <div style="display:flex;align-items:center;gap:2px;"><div style="width:3px;height:3px;background:#fb923c;border-radius:50%;"></div><span style="font-size:4px;color:#94a3b8;font-family:monospace;letter-spacing:0.05em;">STEREO</span></div>
                <div style="display:flex;align-items:center;gap:2px;"><div style="width:3px;height:3px;background:#f87171;border-radius:50%;"></div><span style="font-size:4px;color:#94a3b8;font-family:monospace;letter-spacing:0.05em;">UNFAIR</span></div>
            </div>
        </div>
    """

    # Merge connector (2 inputs → 1 output)
    merge_connector = """
        <div style="width:140px;height:16px;position:relative;margin-top:6px;">
            <div style="position:absolute;left:25%;top:0;width:1px;height:8px;background:#cbd5e1;"></div>
            <div style="position:absolute;right:25%;top:0;width:1px;height:8px;background:#cbd5e1;"></div>
            <div style="position:absolute;top:8px;left:25%;right:25%;height:1px;background:#cbd5e1;"></div>
            <div style="position:absolute;top:8px;left:50%;height:8px;width:1px;background:#cbd5e1;"></div>
        </div>
    """

    # Model labels for compare mode - REMOVED per user request
    if compare_mode:
        label_A = ""
        label_B = ""
    else:
        label_A = ""
        label_B = ""

    # Main container (2 diagrams)
    return ui.HTML(
        '<style>@keyframes archMovePulse { 0% { top: -50%; } 100% { top: 100%; } }</style>'
        f'<div style="background-color:#ffffff;border-radius:16px;padding:20px;display:flex;flex-direction:column;align-items:center;justify-content:center;width:100%;border:1px solid #e2e8f0;box-shadow:0 4px 6px -1px rgba(0,0,0,0.1),0 2px 4px -1px rgba(0,0,0,0.06);">'
        f'<div style="text-align:center;margin-bottom:16px;">'
        f'<h4 style="color:#ff5ca9;font-weight:800;letter-spacing:2px;margin:0;font-size:13px;text-transform:uppercase;">GUS-Net Training Pipeline</h4>'
        f'</div>'
        f'<div style="display:flex;align-items:flex-start;justify-content:center;gap:12px;width:100%;">'
        f'<div>{label_A}{bert_html}</div>'
        f'<div>{label_B}{gpt2_html}</div>'
        f'</div>'
        f'{merge_connector}'
        f'{output_html}'
        f'</div>'
    )


def get_choices(tokens):
    if not tokens: return {}
    return {str(i): f"{i}: {t}" for i, t in enumerate(tokens)}


def _compute_cosine_similarity_matrix(vectors):
    """Compute pairwise cosine similarity matrix for a set of vectors."""
    # Normalize vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
    normalized = vectors / norms
    # Compute cosine similarity matrix
    return np.dot(normalized, normalized.T)


def _render_cosine_sim_mini(tokens, sim_matrix, top_k=3):
    """Render a compact cosine similarity view showing top-k neighbors per token."""
    rows = []
    n = len(tokens)
    for i in range(n):
        clean_tok = _esc(tokens[i].replace("##", "").replace("Ġ", ""))
        # Get top-k similar tokens (excluding self)
        sims = sim_matrix[i].copy()
        sims[i] = -np.inf  # Exclude self
        top_indices = np.argsort(sims)[::-1][:top_k]

        neighbors = []
        for j in top_indices:
            other_tok = _esc(tokens[j].replace("##", "").replace("Ġ", ""))
            sim_val = sim_matrix[i, j]
            neighbors.append(f"<span class='sim-neighbor' title='Similarity: {sim_val:.3f}'>{other_tok} <small>({sim_val:.2f})</small></span>")

        rows.append(f"<tr><td class='token-name'>{clean_tok}</td><td class='sim-neighbors'>{' '.join(neighbors)}</td></tr>")

    return (
        "<table class='sim-table'>"
        "<tr><th>Token</th><th>Most Similar Tokens</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def _render_pca_scatter(tokens, vectors, color_class="embedding"):
    """Render a PCA 2D scatter plot of token embeddings as an inline SVG."""
    n = len(tokens)
    if n < 2:
        return "<p class='pca-note'>Need at least 2 tokens for PCA visualization.</p>"

    # Compute PCA (2 components)
    n_components = min(2, n, vectors.shape[1])
    pca = PCA(n_components=n_components)
    try:
        coords = pca.fit_transform(vectors)
    except Exception:
        _logger.debug("Suppressed exception", exc_info=True)
        return "<p class='pca-note'>Could not compute PCA for these vectors.</p>"

    # Get explained variance
    var_explained = pca.explained_variance_ratio_
    var_total = sum(var_explained) * 100

    # Normalize coordinates to SVG space (with padding)
    svg_width, svg_height = 280, 180
    padding = 30

    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min() if n_components > 1 else 0, coords[:, 1].max() if n_components > 1 else 1

    # Avoid division by zero
    x_range = x_max - x_min if x_max != x_min else 1
    y_range = y_max - y_min if y_max != y_min else 1

    # Map coordinates to SVG space
    points = []
    for i in range(n):
        x = padding + ((coords[i, 0] - x_min) / x_range) * (svg_width - 2 * padding)
        y = padding + ((coords[i, 1] - y_min) / y_range) * (svg_height - 2 * padding) if n_components > 1 else svg_height / 2
        # Flip y for SVG coordinate system
        y = svg_height - y
        clean_tok = _esc(tokens[i].replace("##", "").replace("Ġ", ""))
        points.append((x, y, clean_tok, i))

    # Generate SVG elements
    circles = []
    labels = []
    for x, y, tok, idx in points:
        # Circle
        circles.append(
            f"<circle cx='{x:.1f}' cy='{y:.1f}' r='5' class='pca-point pca-{color_class}' data-idx='{idx}'/>"
        )
        # Label (offset slightly)
        labels.append(
            f"<text x='{x + 7:.1f}' y='{y + 3:.1f}' class='pca-label'>{tok}</text>"
        )

    # Variance info
    var_text = f"PC1: {var_explained[0]*100:.1f}%"
    if n_components > 1:
        var_text += f", PC2: {var_explained[1]*100:.1f}%"

    svg = f"""
    <div class='pca-container'>
        <svg viewBox='0 0 {svg_width} {svg_height}' class='pca-svg'>
            <!-- Axes -->
            <line x1='{padding}' y1='{svg_height - padding}' x2='{svg_width - padding}' y2='{svg_height - padding}' class='pca-axis'/>
            <line x1='{padding}' y1='{padding}' x2='{padding}' y2='{svg_height - padding}' class='pca-axis'/>
            <!-- Axis labels -->
            <text x='{svg_width/2}' y='{svg_height - 5}' class='pca-axis-label'>PC1</text>
            <text x='10' y='{svg_height/2}' class='pca-axis-label' transform='rotate(-90 10 {svg_height/2})'>PC2</text>
            <!-- Points -->
            {"".join(circles)}
            <!-- Labels -->
            {"".join(labels)}
        </svg>
        <div class='pca-variance'>Explained variance: {var_total:.1f}% ({var_text})</div>
    </div>
    """
    return svg


def _render_qkv_pca_scatter(tokens, Q, K, V):
    """Render a combined PCA plot showing Q, K, V vectors for each token."""
    n = len(tokens)
    if n < 2:
        return "<p class='pca-note'>Need at least 2 tokens for PCA visualization.</p>"

    # Combine all vectors for joint PCA
    all_vectors = np.vstack([Q, K, V])

    # Compute PCA (2 components)
    n_components = min(2, all_vectors.shape[0], all_vectors.shape[1])
    pca = PCA(n_components=n_components)
    try:
        all_coords = pca.fit_transform(all_vectors)
    except Exception:
        _logger.debug("Suppressed exception", exc_info=True)
        return "<p class='pca-note'>Could not compute PCA for QKV vectors.</p>"

    # Split back into Q, K, V coordinates
    q_coords = all_coords[:n]
    k_coords = all_coords[n:2*n]
    v_coords = all_coords[2*n:]

    # Get explained variance
    var_explained = pca.explained_variance_ratio_
    var_total = sum(var_explained) * 100

    # Normalize coordinates to SVG space
    svg_width, svg_height = 320, 200
    padding = 35

    x_min, x_max = all_coords[:, 0].min(), all_coords[:, 0].max()
    y_min, y_max = all_coords[:, 1].min() if n_components > 1 else 0, all_coords[:, 1].max() if n_components > 1 else 1

    x_range = x_max - x_min if x_max != x_min else 1
    y_range = y_max - y_min if y_max != y_min else 1

    def map_coords(coords, idx):
        x = padding + ((coords[idx, 0] - x_min) / x_range) * (svg_width - 2 * padding)
        y = padding + ((coords[idx, 1] - y_min) / y_range) * (svg_height - 2 * padding) if n_components > 1 else svg_height / 2
        return x, svg_height - y  # Flip y

    # Generate SVG elements
    elements = []

    # Draw connecting lines between Q, K, V for each token (subtle)
    for i in range(n):
        qx, qy = map_coords(q_coords, i)
        kx, ky = map_coords(k_coords, i)
        vx, vy = map_coords(v_coords, i)
        elements.append(
            f"<path d='M{qx:.1f},{qy:.1f} L{kx:.1f},{ky:.1f} L{vx:.1f},{vy:.1f}' class='qkv-connector' fill='none'/>"
        )

    # Draw points (Q=green, K=orange, V=purple)
    for i in range(n):
        clean_tok = _esc(tokens[i].replace("##", "").replace("Ġ", ""))

        # Query point
        qx, qy = map_coords(q_coords, i)
        elements.append(f"<circle cx='{qx:.1f}' cy='{qy:.1f}' r='4' class='pca-point pca-query' title='Q: {clean_tok}'/>")

        # Key point
        kx, ky = map_coords(k_coords, i)
        elements.append(f"<circle cx='{kx:.1f}' cy='{ky:.1f}' r='4' class='pca-point pca-key' title='K: {clean_tok}'/>")

        # Value point
        vx, vy = map_coords(v_coords, i)
        elements.append(f"<circle cx='{vx:.1f}' cy='{vy:.1f}' r='4' class='pca-point pca-value' title='V: {clean_tok}'/>")

        # Label near Query point
        elements.append(f"<text x='{qx + 6:.1f}' y='{qy - 4:.1f}' class='pca-label pca-label-small'>{clean_tok}</text>")

    # Variance info
    var_text = f"PC1: {var_explained[0]*100:.1f}%"
    if n_components > 1:
        var_text += f", PC2: {var_explained[1]*100:.1f}%"

    svg = f"""
    <div class='pca-container'>
        <div class='qkv-pca-legend'>
            <span class='legend-item'><span class='legend-dot pca-query'></span>Query</span>
            <span class='legend-item'><span class='legend-dot pca-key'></span>Key</span>
            <span class='legend-item'><span class='legend-dot pca-value'></span>Value</span>
        </div>
        <svg viewBox='0 0 {svg_width} {svg_height}' class='pca-svg'>
            <!-- Axes -->
            <line x1='{padding}' y1='{svg_height - padding}' x2='{svg_width - padding}' y2='{svg_height - padding}' class='pca-axis'/>
            <line x1='{padding}' y1='{padding}' x2='{padding}' y2='{svg_height - padding}' class='pca-axis'/>
            <!-- Axis labels -->
            <text x='{svg_width/2}' y='{svg_height - 5}' class='pca-axis-label'>PC1</text>
            <text x='10' y='{svg_height/2}' class='pca-axis-label' transform='rotate(-90 10 {svg_height/2})'>PC2</text>
            <!-- Elements -->
            {"".join(elements)}
        </svg>
        <div class='pca-variance'>Explained variance: {var_total:.1f}% ({var_text})</div>
    </div>
    """
    return svg


# Assuming array_to_base64_img is defined here or imported from elsewhere
# For the purpose of this edit, we'll place matrix_to_base64_img after the assumed location of array_to_base64_img.
# The provided context implies array_to_base64_img ends with plt.close(fig) and buf.seek(0) and returns base64.
# Since array_to_base64_img is not in the provided content, we'll insert matrix_to_base64_img before get_embedding_table.

# Placeholder for array_to_base64_img if it were in the file:
# def array_to_base64_img(arr, cmap="Blues", height=0.18):
#     import matplotlib.pyplot as plt
#     import io
#     import base64
#     fig, ax = plt.subplots(figsize=(len(arr) * 0.1, height))
#     ax.imshow(arr[np.newaxis, :], cmap=cmap, aspect='auto')
#     ax.axis('off')
#     plt.tight_layout(pad=0)
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', pad_inches=0)
#     plt.close(fig)
#     buf.seek(0)
#     return base64.b64encode(buf.getvalue()).decode('utf-8')


def matrix_to_base64_img(matrix, cmap="Blues", figsize=(5, 5)):
    import matplotlib.pyplot as plt
    import io
    import base64
    import numpy as np
    fig, ax = plt.subplots(figsize=figsize)
    # Use generic heatmap
    ax.imshow(matrix, cmap=cmap, aspect='equal')
    ax.axis('off')
    plt.tight_layout(pad=0)
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def get_embedding_table(res, top_k=3, suffix=""):
    tokens, embeddings = res.tokens, res.embeddings
    n = len(tokens)
    unique_id = f"embed_tab{suffix}"
    _logger.debug(f"get_embedding_table called with suffix='{suffix}', unique_id='{unique_id}'")

    # Compute norms and cosine similarity
    norms = [np.linalg.norm(embeddings[i]) for i in range(n)]
    emb_array = np.array(embeddings) if not isinstance(embeddings, np.ndarray) else embeddings
    sim_matrix = _compute_cosine_similarity_matrix(emb_array)

    # 1. Norm View Rows
    norm_rows = []
    for i, tok in enumerate(tokens):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        norm_val = norms[i]
        norm_rows.append(
            f"<tr><td class='token-name' style='text-align:left;padding-left:8px;'>{clean_tok}</td><td class='norm-value' style='text-align:center;'>{norm_val:.2f}</td></tr>"
        )
    
    html_norm = f"""
    <table class='combined-summary-table'>
        <tr>
            <th style='text-align:left;padding-left:8px; width:55%;'>Token</th>
            <th style='text-align:center; width:45%;'>L2 Norm (Magnitude)</th>
        </tr>
        {''.join(norm_rows)}
    </table>
    """

    # 2. Similarity View Rows
    sim_rows = []
    for i, tok in enumerate(tokens):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        # Get top-k similar tokens
        sims = sim_matrix[i].copy()
        sims[i] = -np.inf
        top_indices = np.argsort(sims)[::-1][:top_k]
        neighbors = []
        for j in top_indices:
            other_tok = _esc(tokens[j].replace("##", "").replace("Ġ", ""))
            sim_val = sim_matrix[i, j]
            neighbors.append(f"<span class='sim-neighbor' title='{sim_val:.3f}'>{other_tok}</span>")
        
        sim_rows.append(
            f"<tr><td class='token-name'>{clean_tok}</td><td class='sim-neighbors'>{' '.join(neighbors)}</td></tr>"
        )

    html_sim = f"""
    <table class='combined-summary-table'>
        <tr><th>Token</th><th>Cosine Similarity (Top-{top_k})</th></tr>
        {''.join(sim_rows)}
    </table>
    """

    # 3. PCA View
    html_pca = _render_pca_scatter(tokens, emb_array, color_class="embedding")

    # 4. Raw Vector View
    vector_rows = []
    for i, tok in enumerate(tokens):
        vec = embeddings[i]
        strip = array_to_base64_img(vec[:64], cmap="Blues", height=0.18)
        tip = "Embedding (first 32 dims): " + ", ".join(f"{v:.3f}" for v in vec[:32])
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        vector_rows.append(
            f"<tr>"
            f"<td class='token-name'>{clean_tok}</td>"
            f"<td><img class='heatmap' src='data:image/png;base64,{strip}' title='{tip}'></td>"
            f"</tr>"
        )
    html_vec = f"""
    <table class='combined-summary-table'>
        <tr><th>Token</th><th>Embedding Vector (64 dims)</th></tr>
        {''.join(vector_rows)}
    </table>
    """

    # Assemble Tabbed Interface
    html = f"""
    <div id='{unique_id}'>
        <div class='view-controls'>
            <button class='view-btn active' data-tab='norm' onclick="switchView('{unique_id}', 'norm')" title="View vector magnitude (L2 Norm)">Norm</button>
            <button class='view-btn' data-tab='sim' onclick="switchView('{unique_id}', 'sim')" title="Cosine similarity between tokens (Query-Key interaction)">Similarity</button>
            <button class='view-btn' data-tab='pca' onclick="switchView('{unique_id}', 'pca')" title="2D Principal Component Analysis projection">PCA</button>
            <button class='view-btn' data-tab='vec' onclick="switchView('{unique_id}', 'vec')" title="Visual heatmap of raw Q/K/V vectors">Raw Heatmap</button>
        </div>

        <div class='card-scroll vector-summary-container'>
            <div id='{unique_id}_norm' class='view-pane' style='display:block;'>
                {html_norm}
            </div>
            <div id='{unique_id}_sim' class='view-pane'>
                {html_sim}
            </div>
            <div id='{unique_id}_pca' class='view-pane'>
                <div class='pca-container-simple'>
                    <p style='font-size:11px; color:var(--text-muted); margin-bottom:8px; margin-top:0;'>
                        2D projection of the embedding space using PCA. Points closer together are more similar in vector space.
                    </p>
                    {html_pca}
                </div>
            </div>
            <div id='{unique_id}_vec' class='view-pane'>
                {html_vec}
            </div>
        </div>
    </div>
    """
    return ui.HTML(html)


def get_segment_embedding_view(res):
    tokens, inputs = res.tokens, res.inputs
    segment_ids = inputs.get("token_type_ids")
    if segment_ids is None:
        return ui.HTML("<p style='font-size:10px;color:#6b7280;'>No segment information available.</p>")
    
    ids = segment_ids[0].cpu().numpy().tolist()
    
    if len(ids) != len(tokens):
         return ui.HTML("<p style='font-size:10px;color:#6b7280;'>Segment breakdown not available in Word-Level mode.</p>")

    rows = ""
    for i, (tok, seg) in enumerate(zip(tokens, ids)):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        row_class = f"seg-row-{seg}" if seg in [0, 1] else ""
        seg_label = "A" if seg == 0 else "B" if seg == 1 else str(seg)
        rows += f"""
        <tr class='{row_class}'>
            <td class='token-cell' style='text-align:left;padding-left:8px;'>{clean_tok}</td>
            <td class='segment-cell' style='text-align:center;'>{seg_label}</td>
        </tr>
        """

    return ui.HTML(
        f"""
        <div style='height: 10px;'></div>
        <div class='card-scroll vector-summary-container'>
            <table class='combined-summary-table'>
                <thead>
                    <tr>
                        <th style='width:auto;text-align:left;padding-left:8px;'>Token</th>
                        <th style='width:65px;text-align:center;'>Segment</th>
                    </tr>
                </thead>
                <tbody>
                    {rows}
                </tbody>
            </table>
        </div>
        """
    )


def get_posenc_table(res, top_k=3, suffix=""):
    tokens, pos_enc = res.tokens, res.pos_enc
    n = len(tokens)
    unique_id = f"pos_tab{suffix}"

    # Compute norms and cosine similarity
    norms = [np.linalg.norm(pos_enc[i]) for i in range(n)]
    pe_array = np.array(pos_enc) if not isinstance(pos_enc, np.ndarray) else pos_enc
    sim_matrix = _compute_cosine_similarity_matrix(pe_array)

    # 1. Norm View
    norm_rows = []
    for i, tok in enumerate(tokens):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        norm_val = norms[i]
        norm_rows.append(
            f"<tr><td class='pos-index' style='text-align:center;'>{i}</td><td class='token-name' style='text-align:left;padding-left:8px;'>{clean_tok}</td><td class='norm-value' style='text-align:center;'>{norm_val:.2f}</td></tr>"
        )
    html_norm = f"""
    <table class='combined-summary-table'>
        <tr>
            <th style='text-align:center;'>Pos</th>
            <th style='text-align:left;padding-left:8px;'>Token</th>
            <th style='text-align:center;'>L2 Norm</th>
        </tr>
        {''.join(norm_rows)}
    </table>
    """

    # 2. Similarity View
    sim_rows = []
    for i, tok in enumerate(tokens):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        # Get top-k similar positions
        sims = sim_matrix[i].copy()
        sims[i] = -np.inf
        top_indices = np.argsort(sims)[::-1][:top_k]
        neighbors = []
        for j in top_indices:
            other_tok = _esc(tokens[j].replace("##", "").replace("Ġ", ""))
            sim_val = sim_matrix[i, j]
            neighbors.append(f"<span class='sim-neighbor' title='{sim_val:.3f}'>{other_tok}</span>")
        
        sim_rows.append(
            f"<tr><td class='pos-index'>{i}</td><td class='token-name'>{clean_tok}</td><td class='sim-neighbors'>{' '.join(neighbors)}</td></tr>"
        )
    html_sim = f"""
    <table class='combined-summary-table'>
        <tr><th>Pos</th><th>Token</th><th>Cosine Similarity (Top-{top_k})</th></tr>
        {''.join(sim_rows)}
    </table>
    """

    # 3. PCA View
    html_pca = _render_pca_scatter(tokens, pe_array, color_class="position")

    # 4. Raw Vector View
    vector_rows = []
    for i, tok in enumerate(tokens):
        pe = pos_enc[i]
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        strip = array_to_base64_img(pe[:64], cmap="Blues", height=0.18)
        tip = f"Position {i} encoding: " + ", ".join(f"{v:.3f}" for v in pe[:32])
        vector_rows.append(
            f"<tr>"
            f"<td class='pos-index'>{i}</td>"
            f"<td class='token-name'>{clean_tok}</td>"
            f"<td><img class='heatmap' src='data:image/png;base64,{strip}' title='{tip}'></td>"
            f"</tr>"
        )
    html_vec = f"""
    <table class='combined-summary-table'>
        <tr><th>Pos</th><th>Token</th><th>Position Encoding (64 dims)</th></tr>
        {''.join(vector_rows)}
    </table>
    """

    # Assemble Tabbed Interface
    html = f"""
    <div id='{unique_id}'>
        <div class='view-controls'>
            <button class='view-btn active' data-tab='norm' onclick="switchView('{unique_id}', 'norm')" title="View vector magnitude (L2 Norm)">Norm</button>
            <button class='view-btn' data-tab='sim' onclick="switchView('{unique_id}', 'sim')" title="Cosine similarity between positions">Similarity</button>
            <button class='view-btn' data-tab='pca' onclick="switchView('{unique_id}', 'pca')" title="2D Principal Component Analysis projection">PCA</button>
            <button class='view-btn' data-tab='vec' onclick="switchView('{unique_id}', 'vec')" title="Visual heatmap of raw vector values">Raw Heatmap</button>
        </div>

        <div class='card-scroll vector-summary-container'>
            <div id='{unique_id}_norm' class='view-pane' style='display:block;'>
                {html_norm}
            </div>
            <div id='{unique_id}_sim' class='view-pane'>
                {html_sim}
            </div>
            <div id='{unique_id}_pca' class='view-pane'>
                <div class='pca-container-simple'>
                    {html_pca}
                </div>
            </div>
            <div id='{unique_id}_vec' class='view-pane'>
                {html_vec}
            </div>
        </div>
    </div>
    """
    return ui.HTML(html)


def _render_dual_tab_view(unique_id, html_heatmap, tokens, vectors_for_pca, html_change=None, controls_style="justify-content: center;"):
    """Helper to render standardized Raw Vectors | PCA tabs."""
    
    # Generate PCA view
    html_pca = _render_pca_scatter(tokens, vectors_for_pca, color_class="embedding")

    # Change tab logic
    change_btn = ""
    change_pane = ""
    
    # Defaults (Heatmap is active unless Change is present)
    heat_active_class = "active"
    heat_display = "block"
    change_display = "none"
    
    if html_change:
        # If Change exists, it becomes the default active tab
        change_btn = f'<button class=\'view-btn active\' data-tab=\'change\' onclick="switchView(\'{unique_id}\', \'change\')" title="Magnitude of residual update" style="flex: 0 1 auto; width: 25%;">Change</button>'
        change_pane = f'<div id=\'{unique_id}_change\' class=\'view-pane\' style=\'display:block;\'>{html_change}</div>'
        
        # Deactivate Heatmap default
        heat_active_class = ""
        heat_display = "none"

    return ui.HTML(f"""
    <div id='{unique_id}'>
        <div class='view-controls' style='{controls_style}'>
            {change_btn}
            <button class='view-btn {heat_active_class}' data-tab='heat' onclick="switchView('{unique_id}', 'heat')" title="Visual heatmap of vector values" style="flex: 0 1 auto; width: 25%;">Raw Vectors</button>
            <button class='view-btn' data-tab='pca' onclick="switchView('{unique_id}', 'pca')" title="2D Principal Component Analysis projection" style="flex: 0 1 auto; width: 25%;">PCA</button>
        </div>
        <div class='card-scroll vector-summary-container'>
            {change_pane}
            <div id='{unique_id}_heat' class='view-pane' style='display:{heat_display};'>{html_heatmap}</div>
            <div id='{unique_id}_pca' class='view-pane'>
                <div class='pca-container-simple'>
                    <p style='font-size:11px; color:var(--text-muted); margin-bottom:8px; margin-top:0;'>
                        2D projection of vectors.
                    </p>
                    {html_pca}
                </div>
            </div>
        </div>
    </div>
    """)

def get_sum_layernorm_view(res, encoder_model, suffix=""):
    tokens, hidden_states, inputs = res.tokens, res.hidden_states, res.inputs
    unique_id = f"sumnorm_tab{suffix}"
    
    # Text aggregation check
    input_ids = inputs["input_ids"]
    seq_len = input_ids.shape[1]
    is_aggregated = False
    
    if seq_len != len(tokens):
        is_aggregated = True

    # Compute Sum/Norm separated if possible
    summed_np = None
    norm_np = None
    
    if not is_aggregated:
        try:
            device = input_ids.device
            with torch.no_grad():
                if hasattr(encoder_model, "embeddings"): # BERT
                    segment_ids = inputs.get("token_type_ids")
                    if segment_ids is None: segment_ids = torch.zeros_like(input_ids)
                    
                    word_embed = encoder_model.embeddings.word_embeddings(input_ids)
                    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
                    pos_embed = encoder_model.embeddings.position_embeddings(position_ids)
                    seg_embed = encoder_model.embeddings.token_type_embeddings(segment_ids)
                    summed = word_embed + pos_embed + seg_embed
                    normalized = encoder_model.embeddings.LayerNorm(summed)
                else: # GPT-2
                    word_embed = encoder_model.wte(input_ids)
                    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
                    pos_embed = encoder_model.wpe(position_ids)
                    summed = word_embed + pos_embed
                    normalized = summed

            summed_np = summed[0].cpu().numpy()
            norm_np = normalized[0].cpu().numpy()
        except Exception:
            is_aggregated = True

    # Combined vector for PCA
    combined_vectors = hidden_states[0][0].cpu().numpy() if hidden_states else None
    
    if combined_vectors is None:
        return ui.HTML("<p>No data available</p>")

    # Generate Heatmap HTML
    rows = []
    if not is_aggregated and summed_np is not None:
        header = "<tr><th style='text-align:left;padding-left:8px;'>Token</th><th>Sum</th><th>LayerNorm</th></tr>"
        for i, tok in enumerate(tokens):
            clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
            sum_strip = array_to_base64_img(summed_np[i][:96], "Blues", 0.15)
            norm_strip = array_to_base64_img(norm_np[i][:96], "Blues", 0.15)
            rows.append(
                f"<tr>"
                f"<td class='token-name' style='text-align:left;padding-left:8px;'>{clean_tok}</td>"
                f"<td><img class='heatmap' src='data:image/png;base64,{sum_strip}' title='Sum'></td>"
                f"<td><img class='heatmap' src='data:image/png;base64,{norm_strip}' title='LayerNorm'></td>"
                f"</tr>"
            )
    else:
        header = "<tr><th style='text-align:left;padding-left:8px;'>Token</th><th>Combined Vector</th></tr>"
        for i, tok in enumerate(tokens):
            clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
            if i < len(combined_vectors):
                vec_strip = array_to_base64_img(combined_vectors[i][:96], "Blues", 0.15)
                rows.append(
                    f"<tr>"
                    f"<td class='token-name' style='text-align:left;padding-left:8px;'>{clean_tok}</td>"
                    f"<td><img class='heatmap' src='data:image/png;base64,{vec_strip}' title='Combined Sum+Norm'></td>"
                    f"</tr>"
                )
        if is_aggregated:
            rows.insert(0, "<tr><td colspan='2' style='color:#6b7280;font-size:10px;text-align:center;'>Aggregated view (Word Level). Showing combined vector.</td></tr>")

    html_heatmap = f"<table class='combined-summary-table distribute-cols'>{header}{''.join(rows)}</table>"

    return _render_dual_tab_view(unique_id, html_heatmap, tokens, combined_vectors, controls_style="justify-content: center; padding: 8px 0;")


def get_qkv_table(res, layer_idx, top_k=3, suffix="", norm_mode="raw", use_global=False):
    """
    Generate Q/K/V projection table with multiple views.

    Args:
    layer_idx: Layer index to visualize
        top_k: Number of top neighbors to show
        suffix: Suffix for unique IDs (for comparison mode)
        norm_mode: Normalization mode for attention weights ("raw", "col", "rollout")
        use_global: Whether to compute metrics across all layers (averaged)
    """
    tokens, attentions, hidden_states, encoder_model = res.tokens, res.attentions, res.hidden_states, res.encoder_model
    unique_id = f"qkv_tab{suffix}"
    
    # Determine if causal (GPT-2) - check first layer
    layer_block_0 = get_layer_block(encoder_model, 0)
    is_causal = not hasattr(layer_block_0, "attention")

    if is_causal:
        num_layers = len(encoder_model.h)
    else:
        num_layers = len(encoder_model.encoder.layer)

    # --- Global Mode Logic ---
    if use_global:
        # Iterate over ALL layers and average the metrics
        # Note: We cannot average Q/K/V vectors themselves (different spaces)
        # But we CAN average their Norms and Similarity matrices.
        
        avg_q_norms = np.zeros(len(tokens))
        avg_k_norms = np.zeros(len(tokens))
        avg_v_norms = np.zeros(len(tokens))
        avg_dir_alignment = np.zeros((len(tokens), len(tokens)))
        avg_qk_sim = np.zeros((len(tokens), len(tokens))) # For alignment view
        
        valid_layers = 0
        
        for l_idx in range(num_layers):
            try:
                lb = get_layer_block(encoder_model, l_idx)
                hs = hidden_states[l_idx]
                Q_l, K_l, V_l = extract_qkv(lb, hs)
                
                # Norms
                avg_q_norms += np.linalg.norm(Q_l, axis=1)
                avg_k_norms += np.linalg.norm(K_l, axis=1)
                avg_v_norms += np.linalg.norm(V_l, axis=1)
                
                # Directional Alignment
                q_normed = Q_l / (np.linalg.norm(Q_l, axis=1, keepdims=True) + 1e-8)
                k_normed = K_l / (np.linalg.norm(K_l, axis=1, keepdims=True) + 1e-8)
                avg_dir_alignment += np.dot(q_normed, k_normed.T)
                
                # QK Sim (for table)
                avg_qk_sim += _compute_cosine_similarity_matrix(Q_l) @ _compute_cosine_similarity_matrix(K_l).T
                
                valid_layers += 1
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
                continue
                
        if valid_layers > 0:
            q_norms = (avg_q_norms / valid_layers).tolist()
            k_norms = (avg_k_norms / valid_layers).tolist()
            v_norms = (avg_v_norms / valid_layers).tolist()
            dir_alignment = avg_dir_alignment / valid_layers
            qk_sim = (avg_qk_sim / valid_layers)
            qk_sim = (qk_sim + 1) / 2 # Normalize to 0-1 range roughly
        else:
             return ui.HTML("Error computing global metrics.")
             
        # Average Attention Weights across ALL layers/heads
        att_layers = [layer[0].cpu().numpy() for layer in attentions]
        att_avg = np.mean(att_layers, axis=(0, 1))

        # Title adjustments
        att_label = "Average Attention (all layers)"
        layer_desc = "Averaged across all layers"
        
        # Disable Vector views for Global mode (meaningless to show one)
        # We'll hide the buttons/tabs logic below
        show_vectors = False

    else:
        # --- Single Layer Logic (Existing) ---
        layer_block = get_layer_block(encoder_model, layer_idx)
        hs_in = hidden_states[layer_idx]
        Q, K, V = extract_qkv(layer_block, hs_in)
        n = len(tokens)

        # Compute L2 norms for Q, K, V
        q_norms = [np.linalg.norm(Q[i]) for i in range(n)]
        k_norms = [np.linalg.norm(K[i]) for i in range(n)]
        v_norms = [np.linalg.norm(V[i]) for i in range(n)]

        # Compute Q-K cosine similarity (which tokens align in attention space)
        qk_sim = _compute_cosine_similarity_matrix(Q) @ _compute_cosine_similarity_matrix(K).T
        # Normalize to [0,1] range approximately
        qk_sim = (qk_sim + 1) / 2

        # Compute TRUE directional alignment: cosine similarity between Q[i] and K[j]
        # This shows how aligned Q and K vectors are, independent of magnitude
        q_normalized = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8)
        k_normalized = K / (np.linalg.norm(K, axis=1, keepdims=True) + 1e-8)
        dir_alignment = np.dot(q_normalized, k_normalized.T)  # Range: [-1, 1]

        # Get attention weights for this layer (averaged across heads for comparison)
        att_layer = attentions[layer_idx][0].cpu().numpy()  # Shape: (num_heads, seq_len, seq_len)
        att_avg = np.mean(att_layer, axis=0)  # Average across heads
        
        att_label = "Attention Weights (query perspective)"
        layer_desc = f"Layer {layer_idx}"
        show_vectors = True

    # Common Logic continues...
    tokens_len = len(tokens) # used later for loops
    
    # -------------------------------------------------------------
    # (Rest of normalization/display logic, reusing variables)
    # -------------------------------------------------------------


    # Apply normalization to attention weights based on mode
    # Note: In global mode, att_avg is already the average across all layers
    if norm_mode == "col":
        # Column normalization: each column sums to 1
        col_sums = att_avg.sum(axis=0, keepdims=True)
        att_avg = att_avg / (col_sums + 1e-8)
    elif norm_mode == "rollout" and not use_global:
        # Attention rollout: accumulated attention flow through layers
        # (Only applies in single-layer mode - in global mode we use the average)
        att_avg = _attention_rollout(attentions, layer_idx)
    elif norm_mode == "rollout" and use_global:
        # In global mode with rollout, compute rollout across ALL layers
        att_avg = _attention_rollout(attentions, num_layers - 1)

    # Get normalization mode label for display
    if use_global:
        if norm_mode == "raw":
            att_label = "Average Attention (all layers)"
        elif norm_mode == "col":
            att_label = "Average Attention - Key Perspective (all layers)"
        else:
            att_label = f"Accumulated Attention Flow (0→{num_layers-1})"
    else:
        if norm_mode == "raw":
            att_label = "Attention Weights (query perspective)"
        elif norm_mode == "col":
            att_label = "Attention Weights (key perspective)"
        else:
            att_label = f"Accumulated Attention Flow (0→{layer_idx})"

    # 1. Norm View
    norm_rows = []
    for i, tok in enumerate(tokens):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        norm_rows.append(
            f"<tr>"
            f"<td class='token-name'>{clean_tok}</td>"
            f"<td class='norm-value q-norm'>{q_norms[i]:.1f}</td>"
            f"<td class='norm-value k-norm'>{k_norms[i]:.1f}</td>"
            f"<td class='norm-value v-norm'>{v_norms[i]:.1f}</td>"
            f"</tr>"
        )
    html_norm = f"""
    <table class='combined-summary-table'>
        <tr><th>Token</th><th>Q Norm</th><th>K Norm</th><th>V Norm</th></tr>
        {''.join(norm_rows)}
    </table>
    """

    # 2. Alignment View (Sim)
    sim_rows = []
    for i, tok in enumerate(tokens):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        # Get top-k keys this query attends to
        sims = qk_sim[i].copy()
        top_indices = np.argsort(sims)[::-1][:top_k]
        neighbors = []
        for j in top_indices:
            other_tok = _esc(tokens[j].replace("##", "").replace("Ġ", ""))
            sim_val = sims[j]
            neighbors.append(f"<span class='sim-neighbor qk-neighbor' title='{sim_val:.3f}'>{other_tok}</span>")
        
        sim_rows.append(
             f"<tr><td class='token-name'>{clean_tok}</td><td class='sim-neighbors'>{' '.join(neighbors)}</td></tr>"
        )
    
    html_sim = f"""
    <table class='combined-summary-table'>
        <tr><th>Token</th><th>Q·K Alignment (Potential Attention)</th></tr>
        {''.join(sim_rows)}
    </table>
    """

    # 3. PCA View (Only if show_vectors is True)
    if show_vectors:
        html_pca = _render_qkv_pca_scatter(tokens, Q, K, V)
    else:
        html_pca = "<div style='text-align:center;padding:20px;color:#94a3b8;'>PCA not available in Global Mode (vectors differ per layer).</div>"

    # 4. Raw Vector View (Only if show_vectors is True)
    if show_vectors:
        vec_rows = []
        for i, tok in enumerate(tokens):
            display_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
            q_strip = array_to_base64_img(Q[i][:48], "Greens", 0.12)
            k_strip = array_to_base64_img(K[i][:48], "Oranges", 0.12)
            v_strip = array_to_base64_img(V[i][:48], "Purples", 0.12)
            q_tip = "Query: " + ", ".join(f"{x:.3f}" for x in Q[i][:24])
            k_tip = "Key: " + ", ".join(f"{x:.3f}" for x in K[i][:24])
            v_tip = "Value: " + ", ".join(f"{x:.3f}" for x in V[i][:24])

            vec_rows.append(
                f"<tr>"
                f"<td class='token-name'>{display_tok}</td>"
                f"<td><img class='heatmap' src='data:image/png;base64,{q_strip}' title='{q_tip}'></td>"
                f"<td><img class='heatmap' src='data:image/png;base64,{k_strip}' title='{k_tip}'></td>"
                f"<td><img class='heatmap' src='data:image/png;base64,{v_strip}' title='{v_tip}'></td>"
                f"</tr>"
            )
        html_vec = f"<table class='combined-summary-table'><tr><th>Token</th><th>Q Vector</th><th>K Vector</th><th>V Vector</th></tr>{''.join(vec_rows)}</table>"
    else:
        html_vec = "<div style='text-align:center;padding:20px;color:#94a3b8;'>Raw vectors not available in Global Mode.</div>"

    # 5. Directional Alignment View (Cosine Similarity Q vs K)
    # Generate heatmap images for side-by-side comparison
    dir_align_img = matrix_to_base64_img(dir_alignment, cmap="RdBu_r", figsize=(4, 4))
    att_weights_img = matrix_to_base64_img(att_avg, cmap="Blues", figsize=(4, 4))

    # Clean token labels for axis display
    clean_tokens = [_esc(t.replace("##", "").replace("Ġ", "")) for t in tokens]
    token_labels_html = "".join([f"<span class='axis-label'>{t}</span>" for t in clean_tokens])

    html_dir = f"""
    <div class='directional-alignment-container'>
        <div style='margin-bottom: 10px; display: flex; align-items: flex-start; gap: 6px;'>
            <div class='info-tooltip-wrapper'>
                <span class='info-tooltip-icon' style='font-size:8px; width:14px; height:14px; line-height:14px;'>i</span>
                <div class='info-tooltip-content' style='width: 360px;'>
                    <strong>Directional Alignment (Cosine Similarity)</strong>
                    <p>Measures how aligned Q and K vectors are in direction, independent of magnitude.</p>
                    <div style='background:rgba(255,255,255,0.1); padding:8px; border-radius:4px; margin: 8px 0;'>
                        <code style='font-size: 10px;'>cos(Q, K) = (Q · K) / (||Q|| × ||K||)</code>
                    </div>
                    <p><strong style='color:#ef4444;'>Red:</strong> Similar directions (high alignment)</p>
                    <p><strong style='color:#3b82f6;'>Blue:</strong> Opposite directions (negative)</p>
                    <p><strong style='color:#9ca3af;'>White:</strong> Orthogonal (no relationship)</p>

                    <hr style='border-color: rgba(255,255,255,0.2); margin: 10px 0;'>
                    <strong>Why compare with Attention Weights?</strong>
                    <div style='background:rgba(255,255,255,0.1); padding:8px; border-radius:4px; margin: 8px 0;'>
                        <code style='font-size: 10px;'>Attention = softmax(Q·K / √dk)</code>
                    </div>
                    <p style='font-size: 10px;'>The dot product Q·K combines both direction AND magnitude. Cosine isolates just the direction.</p>
                    <p style='font-size: 10px;'><strong>→</strong> If attention is high where cosine is low: the model may be relying on vector magnitude rather than semantic similarity.</p>
                    <p style='font-size: 10px;'><strong>→</strong> If attention is low where cosine is high: other tokens with larger magnitudes may be "stealing" attention.</p>

                    <hr style='border-color: rgba(255,255,255,0.2); margin: 10px 0;'>
                    <strong>Why does this change per layer?</strong>
                    <p style='font-size: 10px;'>Each layer has its own learned Wq and Wk matrices. Early layers typically capture positional and syntactic patterns, while deeper layers encode semantic and contextual relationships.</p>
                </div>
            </div>
            <span style='font-size: 10px; color: #6b7280; line-height: 1.4;'>Compares Q·K directional similarity (cosine) with actual attention weights. Helps identify if attention is driven by genuine semantic alignment or by vector magnitude effects.</span>
        </div>
        <div class='heatmap-comparison'>
            <div class='heatmap-panel'>
                <div class='heatmap-title'>Directional Alignment (Cosine)</div>
                <div class='heatmap-subtitle'>Q → K similarity by direction</div>
                <div class='heatmap-wrapper'>
                    <img class='comparison-heatmap' src='data:image/png;base64,{dir_align_img}' alt='Directional Alignment Heatmap'>
                    <div class='heatmap-colorbar cosine-colorbar'>
                        <span>-1</span>
                        <div class='colorbar-gradient cosine-gradient'></div>
                        <span>+1</span>
                    </div>
                </div>
            </div>
            <div class='heatmap-panel'>
                <div class='heatmap-title'>{att_label}</div>
                <div class='heatmap-subtitle'>{"Raw attention (avg across heads)" if norm_mode == "raw" else "Column-normalized" if norm_mode == "col" else f"Rollout through layers 0→{layer_idx}"}</div>
                <div class='heatmap-wrapper'>
                    <img class='comparison-heatmap' src='data:image/png;base64,{att_weights_img}' alt='Attention Weights Heatmap'>
                    <div class='heatmap-colorbar attention-colorbar'>
                        <span>0</span>
                        <div class='colorbar-gradient attention-gradient'></div>
                        <span>1</span>
                    </div>
                </div>
            </div>
        </div>
        <div class='axis-labels-container'>
            <div class='axis-label-row'>
                <span style='font-size: 9px; color: #94a3b8; margin-right: 8px;'>Tokens:</span>
                {token_labels_html}
            </div>
        </div>
    </div>
    """

    # Assemble Tabbed Interface
    html = f"""
    <div id='{unique_id}'>
        <div class='view-controls qkv-controls'>
            <button class='view-btn active' data-tab='norm' onclick="switchView('{unique_id}', 'norm')" title="View vector magnitude (L2 Norm)">Norms</button>
            <button class='view-btn' data-tab='dir' onclick="switchView('{unique_id}', 'dir')" title="Cosine similarity between Q and K vectors (direction only, ignores magnitude)">Directional</button>
            <button class='view-btn' data-tab='sim' onclick="switchView('{unique_id}', 'sim')" title="Q·K alignment showing potential attention targets">Alignment</button>
            <button class='view-btn' data-tab='pca' onclick="switchView('{unique_id}', 'pca')" title="2D Principal Component Analysis projection">PCA</button>
            <button class='view-btn' data-tab='vec' onclick="switchView('{unique_id}', 'vec')" title="Visual heatmap of raw vector values">Raw Vectors</button>
        </div>

        <div class='card-scroll vector-summary-container'>
            <div id='{unique_id}_norm' class='view-pane' style='display:block;'>
                {html_norm}
            </div>
            <div id='{unique_id}_dir' class='view-pane'>
                {html_dir}
            </div>
            <div id='{unique_id}_sim' class='view-pane'>
                {html_sim}
            </div>
            <div id='{unique_id}_pca' class='view-pane'>
                <div class='pca-container-simple'>
                    {html_pca}
                </div>
            </div>
            <div id='{unique_id}_vec' class='view-pane'>
                {html_vec}
            </div>
        </div>
    </div>
    """
    return ui.HTML(html)


def get_scaled_attention_view(res, layer_idx, head_idx, focus_indices, top_k=3, norm_mode="raw", use_global=False):
    """
    Generate scaled attention view showing attention computation details.

        focus_indices: Token indices to show attention for
        top_k: Number of top attention targets to show
        norm_mode: Normalization mode ("raw", "col", "rollout") - affects ranking
        use_global: Whether to average across all heads/layers (hides Q/K details)
    """
    tokens, attentions, hidden_states, encoder_model = res.tokens, res.attentions, res.hidden_states, res.encoder_model
    if attentions is None or len(attentions) == 0:
        return ui.HTML("")

    # Support both single int and list of ints
    if isinstance(focus_indices, int):
        focus_indices = [focus_indices]
    elif not focus_indices:
        # Default to first token if empty list provided
        focus_indices = [0]

    # Limit number of tokens to display to avoid UI explosion (max 5)
    if len(focus_indices) > 5:
        focus_indices = focus_indices[:5]

    if use_global:
        # Global Mode: Average attention across ALL layers/heads
        att_layers = [layer[0].cpu().numpy() for layer in attentions]
        # att_layers shape: list of (heads, seq, seq)
        # mean over layers -> (heads, seq, seq)
        # mean over heads -> (seq, seq)
        att_head = np.mean([np.mean(l, axis=0) for l in att_layers], axis=0)
        
        # Determine number of heads from first layer just for d_k calc (unused but needed for var init)
        layer_block_0 = get_layer_block(encoder_model, 0)
        if hasattr(layer_block_0, "attention"): # BERT
            num_heads = layer_block_0.attention.self.num_attention_heads
            dim = hidden_states[0].shape[-1]
            is_causal = False
        else: # GPT-2
            num_heads = layer_block_0.attn.num_heads
            dim = hidden_states[0].shape[-1]
            is_causal = True
        
        # d_k, Q, K are not valid for global average
        d_k = 1
        Q, K = None, None
        
        note_html = "<div style='font-size:10px;color:#6b7280;margin-bottom:8px;font-style:italic;'>Values averaged across all layers and heads. Calculation details hidden.</div>"
    
    else:
        # Standard Single Head Mode
        att_head = attentions[layer_idx][0, head_idx].cpu().numpy()
        layer_block = get_layer_block(encoder_model, layer_idx)
        hs_in = hidden_states[layer_idx]
        Q, K, V = extract_qkv(layer_block, hs_in)

        is_causal = not hasattr(layer_block, "attention")

        if hasattr(layer_block, "attention"): # BERT
            num_heads = layer_block.attention.self.num_attention_heads
        else: # GPT-2
            num_heads = layer_block.attn.num_heads
        d_k = Q.shape[-1] // num_heads
        note_html = ""

    # Compute normalized attention if needed
    if norm_mode == "col":
        # Column normalization
        col_sums = att_head.sum(axis=0, keepdims=True)
        att_normalized = att_head / (col_sums + 1e-8)
        norm_label = "col-norm"
    elif norm_mode == "rollout":
        # Attention rollout
        att_normalized = _attention_rollout(attentions, layer_idx)
        norm_label = "rollout"
    else:
        att_normalized = att_head
        norm_label = None

    all_blocks = ""

    for f_idx in focus_indices:
        f_idx = max(0, min(f_idx, len(tokens) - 1))

        # Get top k for this token using normalized values for ranking
        if not is_causal: # BERT
            top_idx = np.argsort(att_normalized[f_idx])[::-1][:top_k]
            causal_note = "<div style='font-size:10px;margin-bottom:4px;visibility:hidden;'>Causal: Future tokens are masked</div>"
        else: # GPT-2 (Causal)
            valid_scores = [(j, att_normalized[f_idx, j]) for j in range(len(tokens)) if j <= f_idx]
            valid_scores.sort(key=lambda x: x[1], reverse=True)
            top_idx = [x[0] for x in valid_scores[:top_k]]
            causal_note = "<div style='font-size:10px;color:#888;margin-bottom:4px;font-style:italic;'>Causal: Future tokens are masked</div>"

        computations = causal_note
        for rank, j in enumerate(top_idx, 1):
            prob = att_head[f_idx, j]  # Raw softmax value

            # Build the values row
            if use_global:
                 # Simplified view for global
                 values_html = f"""
                        <span class='scaled-step'>Avg Attention = <b>{prob:.3f}</b></span>
                 """
            else:
                dot = float(np.dot(Q[f_idx], K[j]))
                scaled = dot / np.sqrt(d_k)
                values_html = f"""
                        <span class='scaled-step'>Q·K = <b>{dot:.2f}</b></span>
                        <span class='scaled-step'>÷√d<sub>k</sub> = <b>{scaled:.2f}</b></span>
                        <span class='scaled-step'>softmax = <b>{prob:.3f}</b></span>
                """

            # Add normalized value if not raw mode
            if norm_label:
                norm_val = att_normalized[f_idx, j]
                values_html += f"""<span class='scaled-step' style='color:#8b5cf6;'>{norm_label} = <b>{norm_val:.3f}</b></span>"""

            computations += f"""
            <div class='scaled-computation-row'>
                <div class='scaled-rank'>#{rank}</div>
                <div class='scaled-details'>
                    <div class='scaled-connection'>
                        <span class='token-name' style='color:#ff5ca9;'>{_esc(tokens[f_idx].replace("##", "").replace("Ġ", ""))}</span>
                        <span style='color:#94a3b8;margin:0 4px;'>→</span>
                        <span class='token-name' style='color:#3b82f6;'>{_esc(tokens[j].replace("##", "").replace("Ġ", ""))}</span>
                    </div>
                    <div class='scaled-values'>
                        {values_html}
                    </div>
                </div>
            </div>
            """

        # Add normalization indicator to the formula
        formula_suffix = ""
        if norm_label:
            formula_suffix = f" <span style='color:#8b5cf6;font-size:10px;'>[ranked by {norm_label}]</span>"

        # Wrap each token's block
        all_blocks += f"""
        <div class='scaled-attention-box' style='margin-bottom: 16px; border-bottom: 1px solid #f1f5f9; padding-bottom: 16px;'>
            {note_html}
            <div class='scaled-formula' style='margin-bottom:8px;'>
                <span style='color:#ff5ca9;font-weight:bold;'>{_esc(tokens[f_idx].replace("##", "").replace("Ġ", ""))}</span>: { "softmax(Q·K<sup>T</sup>/√d<sub>k</sub>)" if not use_global else "Top tokens by average attention"} {formula_suffix}
            </div>
            <div class='scaled-computations'>
                {computations}
            </div>
        </div>
        """

    html = f"""
    <div class='card-scroll'>
        {all_blocks}
    </div>
    """
    return ui.HTML(html)


def get_add_norm_view(res, layer_idx, suffix=""):
    """Post-attention Add & Norm: layer input → mid-layer (post-attention)
    state. The mid state is recomputed via compute_sublayer_states because
    the model only exposes layer boundaries."""
    tokens, hidden_states = res.tokens, res.hidden_states
    if layer_idx + 1 >= len(hidden_states):
        return ui.HTML("")
    hs_in = hidden_states[layer_idx][0].cpu().numpy()
    layer_block = get_layer_block(res.encoder_model, layer_idx)
    mid, _, _ = compute_sublayer_states(layer_block, hidden_states[layer_idx])
    hs_out = mid[0].cpu().numpy()
    unique_id = f"addnorm_{layer_idx}{suffix}"
    
    # 1. Change View (Bars)
    change_rows = []
    for i, tok in enumerate(tokens):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        diff = np.linalg.norm(hs_out[i] - hs_in[i])
        norm = np.linalg.norm(hs_in[i]) + 1e-6
        ratio = diff / norm
        width = max(4, min(100, int(ratio * 80)))
        change_rows.append(
            f"<tr><td class='token-name' style='text-align:left;padding-left:8px;'>{clean_tok}</td>"
            f"<td><div style='background:#e5e7eb;border-radius:999px;height:10px;' title='Change: {ratio:.1%}'>"
            f"<div style='width:{width}%;height:10px;border-radius:999px;"
            f"background:linear-gradient(90deg,#ff5ca9,#3b82f6);'></div></div></td></tr>"
        )
    html_change = f"<table class='combined-summary-table'><tr><th style='text-align:left;padding-left:8px; width:55%;'>Token</th><th style='width:45%;'>Change Magnitude</th></tr>{''.join(change_rows)}</table>"
    
    # 2. Raw Vectors View (Heatmap of Output)
    rows = []
    header = "<tr><th style='text-align:left;padding-left:8px;'>Token</th><th>Sub-Layer Output (Heatmap)</th></tr>"
    for i, tok in enumerate(tokens):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        vec_strip = array_to_base64_img(hs_out[i][:96], "Blues", 0.15)
        rows.append(
            f"<tr>"
            f"<td class='token-name' style='text-align:left;padding-left:8px;'>{clean_tok}</td>"
            f"<td><img class='heatmap' src='data:image/png;base64,{vec_strip}' title='Output vector after Add & Norm'></td>"
            f"</tr>"
        )
    html_heatmap = f"<table class='combined-summary-table distribute-cols'>{header}{''.join(rows)}</table>"
    
    return _render_dual_tab_view(unique_id, html_heatmap, tokens, hs_out, html_change=html_change)


def get_ffn_view(res, layer_idx, suffix=""):
    """FFN activations computed on the TRUE FFN input: the post-attention
    state (BERT) / ln_2 of the post-attention residual (GPT-2). Feeding the
    raw layer input into the FFN weights - the pre-2026-06-12 behaviour -
    skips the whole attention sublayer and shows activations the model
    never produces."""
    tokens, hidden_states, encoder_model = res.tokens, res.hidden_states, res.encoder_model
    if layer_idx + 1 >= len(hidden_states):
        return ui.HTML("")
    unique_id = f"ffn_{layer_idx}{suffix}"
    layer_block = get_layer_block(encoder_model, layer_idx)
    _, inter_act, proj = compute_sublayer_states(layer_block, hidden_states[layer_idx])
    inter_np = inter_act[0].cpu().numpy()
    proj_np = proj[0].cpu().numpy()
    
    rows = []
    header = "<tr><th style='text-align:left;padding-left:8px;'>Token</th><th>Activation</th><th>Projection</th></tr>"
    for i, tok in enumerate(tokens):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        inter_strip = array_to_base64_img(inter_np[i][:96], "Blues", 0.15)
        proj_strip = array_to_base64_img(proj_np[i][:96], "Blues", 0.15)
        rows.append(
            f"<tr>"
            f"<td class='token-name' style='text-align:left;padding-left:8px;'>{clean_tok}</td>"
            f"<td><img class='heatmap' src='data:image/png;base64,{inter_strip}' title='Intermediate Activation'></td>"
            f"<td><img class='heatmap' src='data:image/png;base64,{proj_strip}' title='Projection (FFN Output)'></td>"
            f"</tr>"
        )
        
    html_heatmap = f"<table class='combined-summary-table distribute-cols'>{header}{''.join(rows)}</table>"
    
    return _render_dual_tab_view(unique_id, html_heatmap, tokens, proj_np)


def get_add_norm_post_ffn_view(res, layer_idx, suffix=""):
    """Post-FFN Add & Norm of THIS layer: mid-layer (post-attention) state →
    layer output. Previously this card showed hidden[l+1] → hidden[l+2],
    i.e. the change across the entire NEXT layer."""
    tokens, hidden_states = res.tokens, res.hidden_states
    if layer_idx + 1 >= len(hidden_states):
        return ui.HTML("")
    layer_block = get_layer_block(res.encoder_model, layer_idx)
    mid, _, _ = compute_sublayer_states(layer_block, hidden_states[layer_idx])
    hs_mid = mid[0].cpu().numpy()
    hs_out = hidden_states[layer_idx + 1][0].cpu().numpy()
    unique_id = f"addnormpost_{layer_idx}{suffix}"
    
    # 1. Change View (Bars)
    change_rows = []
    for i, tok in enumerate(tokens):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        diff = np.linalg.norm(hs_out[i] - hs_mid[i])
        norm = np.linalg.norm(hs_mid[i]) + 1e-6
        ratio = diff / norm
        width = max(4, min(100, int(ratio * 80)))
        change_rows.append(
            f"<tr><td class='token-name' style='text-align:left;padding-left:8px;'>{clean_tok}</td>"
            f"<td><div style='background:#e5e7eb;border-radius:999px;height:10px;' title='Change: {ratio:.1%}'>"
            f"<div style='width:{width}%;height:10px;border-radius:999px;"
            f"background:linear-gradient(90deg,#ff5ca9,#3b82f6);'></div></div></td></tr>"
        )
    html_change = f"<table class='combined-summary-table'><tr><th style='text-align:left;padding-left:8px; width:55%;'>Token</th><th style='width:45%;'>Residual Change (FFN)</th></tr>{''.join(change_rows)}</table>"
    
    # 2. Raw Vectors View (Heatmap)
    rows = []
    header = "<tr><th style='text-align:left;padding-left:8px;'>Token</th><th>Sub-Layer Output (Heatmap)</th></tr>"
    for i, tok in enumerate(tokens):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        vec_strip = array_to_base64_img(hs_out[i][:96], "Blues", 0.15)
        rows.append(
            f"<tr>"
            f"<td class='token-name' style='text-align:left;padding-left:8px;'>{clean_tok}</td>"
            f"<td><img class='heatmap' src='data:image/png;base64,{vec_strip}' title='Output vector after Add & Norm'></td>"
            f"</tr>"
        )
    
    html_heatmap = f"<table class='combined-summary-table distribute-cols'>{header}{''.join(rows)}</table>"
    
    return _render_dual_tab_view(unique_id, html_heatmap, tokens, hs_out, html_change=html_change)


def get_layer_output_view(res, layer_idx, suffix=""):
    tokens, hidden_states = res.tokens, res.hidden_states
    if layer_idx + 1 >= len(hidden_states):
        return ui.HTML("")
    hs = hidden_states[layer_idx + 1][0].cpu().numpy()

    rows = []
    for i, tok in enumerate(tokens):
        clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
        vec_strip = array_to_base64_img(hs[i][:64], "Blues", 0.15)
        vec_tip = "Hidden state (first 32 dims): " + ", ".join(f"{v:.3f}" for v in hs[i][:32])
        mean_val = float(hs[i].mean())
        std_val = float(hs[i].std())
        max_val = float(hs[i].max())

        rows.append(f"""
            <tr>
                <td class='token-name'>{clean_tok}</td>
                <td><img class='heatmap' src='data:image/png;base64,{vec_strip}' title='{vec_tip}'></td>
                <td style='font-size:9px;color:#374151;white-space:nowrap;padding-left:12px;'>
                    μ={mean_val:.3f}, σ={std_val:.3f}, max={max_val:.3f}
                </td>
            </tr>
        """)

    return ui.HTML(
        "<div class='card-scroll vector-summary-container'>"
        "<table class='combined-summary-table' style='width:100%; table-layout:fixed;'>"
        "<tr>"
        "<th style='width:30%;'>Token</th>"
        "<th style='width:40%;'>Vector (64 dims)</th>"
        "<th style='width:30%; padding-left:12px;'>Statistics</th>"
        "</tr>"
        + "".join(rows)
        + "</table></div>"
    )


def get_reranker_head_view(res, suffix="", compact_compare=False):
    """Render the final cross-encoder scoring stage from real activations.

    The attention result stores the trunk's final hidden state, while
    ``ModelManager`` keeps the matching sequence-classification head.  Running
    that final state through the head's pooler, dropout (disabled in eval) and
    classifier exposes the exact last step omitted by the Transformer-layer
    cards without performing the full encoder pass a second time.
    """
    encoder_model = res.encoder_model
    if ui_model_type(encoder_model) != "reranker":
        return ui.HTML(
            "<p style='font-size:11px;color:#9ca3af;margin:0;'>"
            "Relevance scoring is available only for reranker models.</p>"
        )

    model_name = getattr(res, "model_name", None) or getattr(
        getattr(encoder_model, "config", None), "_name_or_path", ""
    )
    head = ModelManager.get_relevance_head(model_name)
    if head is None or not res.hidden_states:
        return ui.HTML(
            "<p style='font-size:11px;color:#9ca3af;margin:0;'>"
            "The reranker classification head is unavailable.</p>"
        )

    try:
        head.eval()
        device = next(head.parameters()).device
        final_hidden = res.hidden_states[-1].to(device)
        bert = getattr(head, "bert", None)
        pooler = getattr(bert, "pooler", None)
        classifier = getattr(head, "classifier", None)
        if classifier is None:
            raise AttributeError("reranker has no classifier layer")

        with torch.no_grad():
            cls_state = final_hidden[:, 0, :]
            pooled = pooler(final_hidden) if pooler is not None else cls_state
            dropout = getattr(head, "dropout", None)
            classifier_input = dropout(pooled) if dropout is not None else pooled
            logit = float(classifier(classifier_input).reshape(-1)[0])

        cls_np = cls_state[0].detach().cpu().float().numpy()
        pooled_np = pooled[0].detach().cpu().float().numpy()
        cls_strip = array_to_base64_img(cls_np[:96], "Blues", 0.15)
        pooled_strip = array_to_base64_img(pooled_np[:96], "Purples", 0.15)
        hidden_size = int(cls_np.shape[0])
        dropout_p = float(getattr(dropout, "p", 0.0)) if dropout is not None else 0.0

        cls_card = f"""
                <div style='width:100%;box-sizing:border-box;border:1px solid #e2e8f0;border-radius:8px;padding:10px;'>
                    <div style='font-size:10px;font-weight:700;color:#3b82f6;margin-bottom:7px;'>1. FINAL [CLS]</div>
                    <img class='heatmap' src='data:image/png;base64,{cls_strip}'
                         title='Final [CLS] hidden state (first 96 dimensions)' style='width:100%;'>
                    <div style='font-size:9px;color:#64748b;margin-top:7px;'>
                        h<sub>[CLS]</sub> &isin; R<sup>{hidden_size}</sup> &nbsp;&middot;&nbsp;
                        ||h|| = {np.linalg.norm(cls_np):.3f}
                    </div>
                </div>
        """
        pooled_card = f"""
                <div style='width:100%;box-sizing:border-box;border:1px solid #e2e8f0;border-radius:8px;padding:10px;'>
                    <div style='font-size:10px;font-weight:700;color:#8b5cf6;margin-bottom:7px;'>2. POOLER + DROPOUT</div>
                    <img class='heatmap' src='data:image/png;base64,{pooled_strip}'
                         title='Pooled [CLS] representation (first 96 dimensions)' style='width:100%;'>
                    <div style='font-size:9px;color:#64748b;margin-top:7px;'>
                        tanh(W<sub>p</sub>h<sub>[CLS]</sub> + b<sub>p</sub>)
                        &nbsp;&middot;&nbsp; dropout p={dropout_p:.2f} (off in evaluation)
                    </div>
                </div>
        """
        score_card = f"""
                <div style='width:100%;box-sizing:border-box;border:1px solid rgba(255,92,169,.35);background:#fff7fb;border-radius:8px;padding:10px;text-align:center;'>
                    <div style='font-size:10px;font-weight:700;color:#db2777;margin-bottom:4px;'>3. RELEVANCE LOGIT</div>
                    <div style='font-size:26px;font-weight:700;color:#111827;line-height:1.25;'>{logit:+.3f}</div>
                    <div style='font-size:9px;color:#64748b;margin-top:5px;'>
                        s = W<sub>r</sub>h<sub>pooled</sub> + b<sub>r</sub><br>
                        Higher means more relevant; this is not a probability.
                    </div>
                </div>
        """

        if compact_compare:
            return ui.HTML(f"""
            <div class='reranker-head-view reranker-head-view-compare'>
                <div style='display:grid;grid-template-columns:minmax(0,1fr) 40px minmax(0,1fr);align-items:stretch;'>
                    {cls_card}
                    <div aria-hidden='true' style='width:40px;display:flex;align-items:center;justify-content:center;'>
                        <div class='transition-arrow'
                             style='width:24px;height:24px;margin:0;pointer-events:none;font-size:20px;'>
                            <span style='display:inline-block;transform:rotate(-90deg);'>&darr;</span>
                        </div>
                    </div>
                    {pooled_card}
                </div>
                <div aria-hidden='true' style='height:40px;position:relative;'>
                    <div class='transition-arrow'
                         style='position:absolute;left:62.5%;top:8px;width:24px;height:24px;margin:0;transform:translateX(-50%) rotate(45deg);pointer-events:none;font-size:20px;'>&darr;</div>
                </div>
                <div style='width:min(210px,100%);margin:0 auto;'>
                    {score_card}
                </div>
            </div>
            """)

        return ui.HTML(f"""
            <div class='reranker-head-view' style='display:flex;align-items:stretch;gap:10px;flex-wrap:wrap;'>
                <div style='flex:1 1 180px;'>{cls_card}</div>
                <div aria-hidden='true' class='transition-arrow arrow-horizontal' style='cursor:default;'><span style='display:inline-block;transform:rotate(-90deg);'>&#8595;</span></div>
                <div style='flex:1 1 180px;'>{pooled_card}</div>
                <div aria-hidden='true' class='transition-arrow arrow-horizontal' style='cursor:default;'><span style='display:inline-block;transform:rotate(-90deg);'>&#8595;</span></div>
                <div style='flex:0 1 190px;'>{score_card}</div>
            </div>
        """)
    except Exception as exc:
        _logger.exception("Could not render reranker head internals")
        return ui.HTML(
            "<p style='font-size:11px;color:#ef4444;margin:0;'>"
            f"Could not compute the reranker head: {_esc(exc)}</p>"
        )


def _relevance_peers(head, tokenizer, query, current_logit, candidates):
    """Score the other passages offered for the same query.

    A raw relevance logit has no absolute meaning: the scale is whatever the
    checkpoint was trained to produce, and no cut-off on it is calibrated.
    What does mean something is where this passage sits among the candidates
    competing for the same query, which is the quantity a ranking is built
    on. ``candidates`` is a list of ``"query [SEP] passage"`` strings, as the
    batch upload produces.

    Returns ``(rank, total, logits)`` where ``logits`` holds every competing
    passage's logit sorted descending, or ``None`` when fewer than two
    passages compete. The rank is settled on the logits rather than by
    matching the passage text: the current passage is rebuilt from token ids,
    so its spacing and casing need not match the uploaded string.
    """
    if head is None or not candidates:
        return None
    sep = getattr(tokenizer, "sep_token", "[SEP]") or "[SEP]"
    wanted = (query or "").strip().lower()
    passages = []
    for item in candidates:
        if not isinstance(item, str) or sep not in item:
            continue
        left, _, right = item.partition(sep)
        if left.strip().lower() != wanted:
            continue
        right = right.strip()
        if right:
            passages.append(right)
    # Deduplicate while keeping the order they were uploaded in.
    seen, unique = set(), []
    for p in passages:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    if not unique:
        return None

    device = next(head.parameters()).device
    logits = []
    with torch.no_grad():
        for p in unique:
            enc = tokenizer(query, p, return_tensors="pt", truncation=True,
                            max_length=512)
            enc = {k: v.to(device) for k, v in enc.items()}
            logits.append(float(head(**enc).logits.reshape(-1)[0]))

    # The current pair may or may not be one of the uploaded candidates. Its
    # logit decides the rank either way: if it is in the list, one entry ties
    # with it and the rank is the same.
    tolerance = 1e-4
    if not any(abs(v - current_logit) <= tolerance for v in logits):
        logits.append(current_logit)
    if len(logits) < 2:
        return None
    logits.sort(reverse=True)
    rank = next(i + 1 for i, v in enumerate(logits)
                if abs(v - current_logit) <= tolerance)
    return rank, len(logits), logits


def get_output_probabilities(res, use_mlm, text, suffix="", top_k=5, manual_mode=False,
                             custom_mask_indices=None, candidates=None):
    if not use_mlm:
        return ui.HTML(
            "<div class='prediction-panel'>"
            "<p style='font-size:11px;color:#6b7280;'>Enable <b>Use MLM head for predictions</b> to render top-k token probabilities.</p>"
            "</div>"
        )

    if not text:
        return ui.HTML(
            "<div class='prediction-panel'>"
            "<p style='font-size:11px;color:#9ca3af;'>Type a sentence to see predictions.</p>"
            "</div>"
        )

    inputs, tokenizer, encoder_model, mlm_model = res.inputs, res.tokenizer, res.encoder_model, res.mlm_model
    device = ModelManager.get_device()

    # A reranker has no vocabulary head: its output is one relevance logit for
    # the query/passage pair, which is what the ranking is built on. Show that
    # instead of top-k tokens.
    if mlm_model is None:
        model_name = getattr(getattr(encoder_model, "config", None), "_name_or_path", "") or ""
        head = ModelManager.get_relevance_head(model_name)
        if head is None:
            return ui.HTML(
                "<div class='prediction-panel'>"
                "<p style='font-size:11px;color:#9ca3af;'>This model has no prediction head.</p>"
                "</div>"
            )
        with torch.no_grad():
            head_inputs = {k: v.to(device) for k, v in inputs.items()}
            logit = float(head(**head_inputs).logits.reshape(-1)[0])

        # Where the logit sits on the scale the model actually produces. MS
        # MARCO cross-encoders output roughly -11 (irrelevant) to +11 (highly
        # relevant), so the gauge spans that and the marker is clamped to it.
        lo, hi = -11.0, 11.0
        gauge_pct = max(0.0, min(100.0, (logit - lo) / (hi - lo) * 100.0))
        prob = 1.0 / (1.0 + math.exp(-logit))
        colour = "#3b82f6"

        # Segment split, read off the token type ids the pair was encoded with.
        # The tokens are recomputed here: the shared ``mlm_tokens`` below belongs
        # to the masked-language path, which a reranker never reaches.
        pair_tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        type_ids = head_inputs.get("token_type_ids")
        if type_ids is not None:
            ids = type_ids[0].tolist()
            n_query = sum(1 for v in ids if v == 0)
            n_passage = sum(1 for v in ids if v == 1)
        else:
            n_query, n_passage = len(pair_tokens), 0
        segment_html = (
            f'<span style="color:#3b82f6;font-weight:700;">{n_query}</span> query'
            f' <span style="opacity:0.5;">/</span> '
            f'<span style="color:#8b5cf6;font-weight:700;">{n_passage}</span> passage'
        )

        # Rebuild each half from the segment ids rather than from ``text``: that
        # argument is the detokenised sequence, so it carries [CLS] / [SEP] and
        # the lowercasing of an uncased model. Here we want the two halves the
        # model was actually given, without the scaffolding.
        specials = {"[CLS]", "[SEP]", "[PAD]"}
        if type_ids is not None:
            halves = {0: [], 1: []}
            for tok, seg in zip(pair_tokens, ids):
                if tok in specials:
                    continue
                halves.setdefault(seg, []).append(tok)
            query_txt = tokenizer.convert_tokens_to_string(halves.get(0, [])).strip()
            passage_txt = tokenizer.convert_tokens_to_string(halves.get(1, [])).strip()
        else:
            query_txt, _sep, passage_txt = (text or "").partition("[SEP]")
            query_txt, passage_txt = query_txt.strip(), passage_txt.strip()
        # Relative reading: where this passage sits among the candidates for
        # the same query. The badge used to assert a verdict from a cut-off on
        # the raw logit, which is not calibrated and invites the question of
        # where the cut-off came from. Rank among competing passages is the
        # quantity the ranking is actually built on, so it is reported instead.
        peers = _relevance_peers(head, tokenizer, query_txt, logit, candidates)
        peer_ticks = ""
        if peers:
            rank, total, peer_logits = peers
            verdict = f"#{rank} of {total} for this query"
            rank_note = (
                "top-ranked passage for this query" if rank == 1
                else f"{peer_logits[0] - logit:+.2f} logit behind the top passage")
            for _l in peer_logits:
                tick = max(0.0, min(100.0, (_l - lo) / (hi - lo) * 100.0))
                peer_ticks += (
                    f'<div class="gauge-marker" style="left: {tick:.1f}%;'
                    f'background:#94a3b8;width:2px;opacity:0.65;z-index:1;"></div>')
        else:
            verdict = "single passage"
            rank_note = ("load more passages for this query in batch mode "
                         "to rank it")

        query_txt = _esc(query_txt) or "&mdash;"
        passage_txt = _esc(passage_txt) or "&mdash;"

        return ui.HTML(f"""
        <div style="width:100%;">
        <div style="display:grid;grid-template-columns:repeat(2, minmax(0, 1fr));
                    gap:12px;width:100%;">
            <div class="metric-card">
                <div class="metric-header-row">
                    <div class="metric-label">Relevance logit</div>
                    <div class="metric-badge" style="background: {colour}20; color: {colour};">{verdict}</div>
                </div>
                <div class="metric-value-row">
                    <div class="metric-value" style="font-size:30px;">{logit:+.3f}</div>
                    <div class="metric-context">
                        <span>{rank_note}</span>
                        <span style="color:#9ca3af;">Raw logit, not a probability; only comparable within one query</span>
                    </div>
                </div>
                <div class="metric-gauge-wrapper">
                    <span class="gauge-scale-label">{lo:+.0f}</span>
                    <div class="metric-gauge-fixed">
                        <div class="gauge-zone" style="width: 100%; background: #3b82f615;"></div>
                        {peer_ticks}
                        <div class="gauge-marker" style="left: {gauge_pct:.1f}%; background: {colour}; z-index:2;"></div>
                    </div>
                    <span class="gauge-scale-label">{hi:+.0f}</span>
                </div>
            </div>

            <div class="metric-card">
                <div class="metric-header-row">
                    <div class="metric-label">Calibrated score</div>
                    <div class="metric-badge" style="background: #ff5ca920; color: #ff5ca9;">sigmoid</div>
                </div>
                <div class="metric-value-row">
                    <div class="metric-value" style="font-size:30px;">{prob * 100:.1f}%</div>
                    <div class="metric-context">
                        <span>&sigma;(logit), the training objective's scale</span>
                        <span style="color:#9ca3af;">Use it to compare pairs, not as truth</span>
                    </div>
                </div>
                <div class="metric-gauge-wrapper">
                    <span class="gauge-scale-label">0</span>
                    <div class="metric-gauge-fixed">
                        <div class="gauge-zone" style="width: 100%; background: #ff5ca920;"></div>
                        <div class="gauge-marker" style="left: {prob * 100:.1f}%; background: #ff5ca9; z-index:2;"></div>
                    </div>
                    <span class="gauge-scale-label">1</span>
                </div>
            </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:8px;margin-top:14px;">
            <div style="display:flex;align-items:baseline;gap:10px;background:#f8fafc;
                        border:1px solid #e2e8f0;border-radius:10px;padding:9px 12px;">
                <span style="flex:0 0 auto;font-size:9px;font-weight:700;letter-spacing:0.6px;
                             color:#3b82f6;">QUERY</span>
                <span style="flex:1;min-width:0;font-size:12.5px;color:#1e293b;line-height:1.45;">{query_txt}</span>
                <span style="flex:0 0 auto;font-size:9px;color:#94a3b8;white-space:nowrap;">{n_query} tok</span>
            </div>
            <div style="display:flex;align-items:baseline;gap:10px;background:#f8fafc;
                        border:1px solid #e2e8f0;border-radius:10px;padding:9px 12px;">
                <span style="flex:0 0 auto;font-size:9px;font-weight:700;letter-spacing:0.6px;
                             color:#8b5cf6;">PASSAGE</span>
                <span style="flex:1;min-width:0;font-size:12.5px;color:#1e293b;line-height:1.45;">{passage_txt}</span>
                <span style="flex:0 0 auto;font-size:9px;color:#94a3b8;white-space:nowrap;">{n_passage} tok</span>
            </div>
        </div>

        <div style="margin-top:10px;font-size:9.5px;color:#94a3b8;text-align:right;">
            Encoded as [CLS] query [SEP] passage [SEP], scored by the pooled [CLS] vector
        </div>
        </div>
        """)

    is_gpt2 = not hasattr(encoder_model, "encoder")
    
    # Check for aggregation
    input_seq_len = inputs["input_ids"].shape[1]
    tokens_in_res = res.tokens
    if len(tokens_in_res) != input_seq_len:
         return ui.HTML(
            "<div class='prediction-panel'>"
            "<p style='font-size:11px;color:#ef4444;'>MLM Predictions are not compatible with Word-Level Aggregation.</p>"
            "<p style='font-size:10px;color:#6b7280;'>Switch off 'Word Lvl' to see predictions.</p>"
            "</div>"
        )
    
    mlm_tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    # Model prefix to distinguish A vs B tokens
    model_prefix = "B" if suffix == "_B" else "A"

    # --- Interactive Token Selector HTML ---
    # We generate this regardless, or only in manual mode?
    # In manual mode, we need it to be clickable.
    selector_html = ""
    if manual_mode:
        selector_buttons = []
        current_masks = set(custom_mask_indices) if custom_mask_indices else set()
        
        for i, tok in enumerate(mlm_tokens):
            clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
            is_masked = i in current_masks
            active_class = "masked-active" if is_masked else ""
            
            # Using span instead of button to avoid form submission, handled by JS
            # Add data-model attribute to distinguish A vs B
            btn = f"""
            <div class='maskable-token {active_class}' data-index='{i}' data-model='{model_prefix}' onclick='toggleMask({i}, "{model_prefix}")'>
                <div class='token-text'>{clean_tok}</div>
            </div>
            """
            selector_buttons.append(btn)
            
        button_id = "run_custom_mask_B" if model_prefix == "B" else "run_custom_mask"
        selector_html = f"""
        <div class='mask-selector-container'>
            <div class='mask-selector-label'>Click tokens to mask:</div>
            <div class='mask-token-list'>
                {''.join(selector_buttons)}
            </div>
            <div style='margin-top:8px;display:flex;justify-content:flex-end;'>
                <button id='{button_id}' class='metric-tag'>Predict Masked</button>
            </div>
        </div>
        """

    # --- Inference Logic ---
    logits_tensor = None
    probs = None
    target_indices = [] # Indices to visualize

    with torch.no_grad():
        if is_gpt2:
            # GPT-2: Standard Causal Prediction (Next Token)
            mlm_outputs = mlm_model(**inputs)
            probs = torch.softmax(mlm_outputs.logits, dim=-1)[0]
            logits_tensor = mlm_outputs.logits[0]
            target_indices = range(len(mlm_tokens)) # Show all
        elif manual_mode:
            # BERT Manual Multi-Masking
            # Create ONE input with specific masks
            input_ids = inputs["input_ids"].clone() # (1, seq_len)
            mask_token_id = tokenizer.mask_token_id
            
            # Apply masks
            if custom_mask_indices:
                for idx in custom_mask_indices:
                    input_ids[0, idx] = mask_token_id
            
            # Prepare inputs
            custom_inputs = {"input_ids": input_ids}
            if "attention_mask" in inputs: custom_inputs["attention_mask"] = inputs["attention_mask"]
            if "token_type_ids" in inputs: custom_inputs["token_type_ids"] = inputs["token_type_ids"]
            
            outputs = mlm_model(**custom_inputs)
            full_logits = outputs.logits # (1, seq_len, vocab)
            
            probs = torch.softmax(full_logits, dim=-1)[0] # (seq_len, vocab)
            logits_tensor = full_logits[0]
            
            # Show predictions only for MASKED indices, or all? 
            # Usually only masked are interesting.
            target_indices = sorted(list(current_masks)) if custom_mask_indices else []
        else:
            # BERT: Iterative Masking (Pseudo-Likelihood) - ORIGINAL LOGIC
            input_ids = inputs["input_ids"][0]
            seq_len = len(input_ids)
            mask_token_id = tokenizer.mask_token_id
            
            batch_input_ids = input_ids.repeat(seq_len, 1)
            batch_input_ids.fill_diagonal_(mask_token_id)
            
            attention_mask = inputs["attention_mask"].repeat(seq_len, 1) if "attention_mask" in inputs else None
            token_type_ids = inputs["token_type_ids"].repeat(seq_len, 1) if "token_type_ids" in inputs else None
            
            batch_inputs = {"input_ids": batch_input_ids}
            if attention_mask is not None: batch_inputs["attention_mask"] = attention_mask
            if token_type_ids is not None: batch_inputs["token_type_ids"] = token_type_ids
            
            outputs = mlm_model(**batch_inputs)
            full_logits = outputs.logits
            
            # Extract diagonal (masked positions)
            diagonal_logits = full_logits[torch.arange(seq_len), torch.arange(seq_len), :]
            
            probs = torch.softmax(diagonal_logits, dim=-1)
            logits_tensor = diagonal_logits
            target_indices = range(seq_len)

    cards = ""
    # Process Results
    
    predicted_sentence_html = ""
    if manual_mode:
        predicted_tokens = []
        
        # We need to reconstruct the sentence with interactive spans
        for i, tok in enumerate(mlm_tokens):
            clean_tok = _esc(tok.replace("##", "").replace("Ġ", ""))
            if not clean_tok: clean_tok = "&nbsp;"
            
            # Determine state
            is_masked = i in target_indices # currently masked/predicted
            
            if is_masked:
                # Get the prediction
                token_probs = probs[i]
                top_idx = torch.argmax(token_probs).item()
                pred_tok = tokenizer.decode([top_idx]) or "[UNK]"
                clean_pred = _esc(pred_tok.replace("##", "").replace("Ġ", ""))

                # Render as active predicted word
                # Class 'predicted-word' + 'masked-active' (meaning mask is ON, showing prediction)
                # Add data-model attribute to distinguish A vs B
                span = f"<span class='predicted-word masked-active' data-index='{i}' data-model='{model_prefix}' onclick='toggleMask({i}, \"{model_prefix}\")'>{clean_pred}</span>"
                predicted_tokens.append(span)
            else:
                # Original word
                # Class 'interactive-token'. Not active.
                # Add data-model attribute to distinguish A vs B
                span = f"<span class='interactive-token' data-index='{i}' data-model='{model_prefix}' onclick='toggleMask({i}, \"{model_prefix}\")'>{clean_tok}</span>"
                predicted_tokens.append(span)
        
        # Reconstruct sentence with spaces
        display_sentence = ""
        for i, html_tok in enumerate(predicted_tokens):
            # Space logic based on ORIGINAL tokens (to respect subwords)
            if i > 0:
                raw_tok = mlm_tokens[i]
                if not raw_tok.startswith("##"):
                    display_sentence += " "
            display_sentence += html_tok
            
        predicted_sentence_html = f"""
        <div class='predicted-sentence-card'>
            <div class='predicted-label'>MODEL PREDICTION</div>
            <div class='predicted-text'>
                {display_sentence}
            </div>
        </div>
        """

    # If manual mode and no masks, show prompt
    if manual_mode and not target_indices:
        cards = ""
    
    # (Removed duplicate 'cards += predicted_sentence_html')

    for i in target_indices:
        # For iterative mode, i is simple index.
        # For manual mode, i is a masked index.
        tok = mlm_tokens[i]
        
        # Clean token header
        tok_display = _esc(tok.replace("##", "").replace("Ġ", ""))
        if not tok_display: tok_display = "&nbsp;"
        
        # Calculate context string for display (PLL) - Only for Iterative Mode
        context_html = ""
        if not is_gpt2 and not manual_mode:
            try:
                masked_copy = list(mlm_tokens)
                masked_copy[i] = "[MASK]"
                if hasattr(tokenizer, "convert_tokens_to_string"):
                    context_str = tokenizer.convert_tokens_to_string(masked_copy)
                else:
                    context_str = " ".join(masked_copy).replace(" ##", "").replace(" Ġ", "")
                context_html = f"<div class='mlm-context' style='margin-bottom:8px;font-size:11px;color:#475569;background:#f1f5f9;padding:4px;border-radius:4px;border:1px solid #e2e8f0;'>Context: <b>{_esc(context_str)}</b></div>"
            except Exception:
                context_html = ""
        
        # In manual mode, maybe show what the original token was vs prediction?
        header_extra = ""
        if manual_mode:
            header_extra = f"<span style='font-size:10px;color:#ef4444;margin-left:6px;'>(Masked)</span>"

        token_probs = probs[i]
        top_vals, top_idx = torch.topk(token_probs, top_k)

        pred_rows = ""
        for rank, (p, idx) in enumerate(zip(top_vals, top_idx)):
            ptok = _esc(tokenizer.decode([idx.item()]) or "[UNK]")
            pval = float(p)
            width = max(4, int(pval * 100))
            logit_val = float(logits_tensor[i, idx])
            # Display-only walkthrough of the softmax. Computed in
            # max-shifted form (exp(l - max) / Σ exp(l - max)) - the
            # standard stable evaluation - so large logits cannot render
            # as "inf"; the ratio is identical.
            _row = logits_tensor[i]
            _max_logit = float(_row.max())
            exp_logit = float(torch.exp(logits_tensor[i, idx] - _max_logit))
            sum_exp = float(torch.sum(torch.exp(_row - _max_logit)))

            unique_id = f"mlm-detail-{i}-{rank}{suffix}"

            pred_rows += f"""
            <div class='mlm-pred-row'>
                <span class='mlm-pred-token' onclick="toggleMlmDetails('{unique_id}')">
                    {ptok}
                </span>
                <div class='mlm-bar-bg'>
                    <div class='mlm-bar-fill' style='width:{width}%;'></div>
                </div>
                <span class='mlm-prob-text'>{pval:.1%}</span>
            </div>
            <div id='{unique_id}' class='mlm-details-panel'>
                <div class='mlm-math'>softmax(logit<sub>i</sub>) = exp(logit<sub>i</sub> − max) / Σ<sub>j</sub> exp(logit<sub>j</sub> − max)</div>
                <div class='mlm-step'>
                    <span>logit<sub>i</sub></span>
                    <b>{logit_val:.4f}</b>
                </div>
                <div class='mlm-step'>
                    <span>exp(logit<sub>i</sub> − max)</span>
                    <b>{exp_logit:.4f}</b>
                </div>
                <div class='mlm-step'>
                    <span>Σ exp(logit<sub>j</sub> − max)</span>
                    <b>{sum_exp:.4f}</b>
                </div>
                <div class='mlm-step' style='margin-top:4px;padding-top:4px;border-top:1px dashed #cbd5e1;'>
                    <span>Probability</span>
                    <b style='color:var(--primary-color);'>{pval:.6f}</b>
                </div>
            </div>
            """

        # Header context expansion logic
        header_id = f"mlm-header-{i}{suffix}"
        header_class = "mlm-token-header clickable" if context_html else "mlm-token-header"
        onclick_attr = f"onclick=\"toggleMlmDetails('{header_id}')\"" if context_html else ""
        header_title = "Click to see masked context" if context_html else ""
        
        cards += f"""
        <div class='mlm-card'>
            <div class='{header_class}' {onclick_attr} title='{header_title}'>
                {tok_display}
                {'<span style="font-size:10px;opacity:0.6;margin-left:4px;">▼</span>' if context_html else ''}
            </div>
            <div id='{header_id}' class='mlm-details-panel' style='margin-bottom:8px;'>
                {context_html}
            </div>
            <div style='display:flex;flex-direction:column;gap:4px;'>
                {pred_rows}
            </div>
        </div>
        """

    results_html = ""
    if cards:
         results_html = predicted_sentence_html + f"<div class='prediction-panel'><div class='card-scroll'><div class='mlm-grid'>{cards}</div></div></div>"

    return ui.HTML(selector_html + results_html)


def get_metrics_display(res, layer_idx=None, head_idx=None, use_full_scale=False, baseline_stats=None, norm_mode="raw"):
    """
    Generate metrics display for attention patterns.

    Args:
        res: Result tuple from model computation
        layer_idx: Layer index (None for global average)
        head_idx: Head index (None for global average)
        use_full_scale: Whether to use full 0-1 scale for gauges
        baseline_stats: Pre-computed baseline statistics
        norm_mode: Normalization mode ("raw", "col", "rollout")
    """
    tokens, attentions = res.tokens, res.attentions
    if attentions is None or len(attentions) == 0:
        return ui.HTML("")

    # Detect whether the model has a [CLS] summary token. For BERT it is at
    # position 0; GPT-2 has no equivalent, so `balance` (CLS attention
    # fraction) is not meaningful there.
    has_cls = bool(tokens) and tokens[0] == "[CLS]"

    att_layers = [layer[0].cpu().numpy() for layer in attentions]

    def apply_normalization(att_matrix, layer_for_rollout=None):
        """Apply normalization based on mode."""
        if norm_mode == "col":
            col_sums = att_matrix.sum(axis=0, keepdims=True)
            return att_matrix / (col_sums + 1e-8)
        elif norm_mode == "rollout" and layer_for_rollout is not None:
            # Attention rollout
            return _attention_rollout(attentions, layer_for_rollout)
        else:
            return att_matrix

    # 1. Compute Metrics for the Selected View (Specific Head or Global Avg)
    if layer_idx is not None and head_idx is not None:
        # Single layer, single head
        att_matrix = att_layers[layer_idx][head_idx]
        att_matrix = apply_normalization(att_matrix, layer_idx)
        current_metrics = compute_all_attention_metrics(att_matrix, has_cls=has_cls)
    else:
        # Average across all layers and heads
        att_matrix = np.mean(att_layers, axis=(0, 1))
        att_matrix = apply_normalization(att_matrix, len(att_layers) - 1)
        current_metrics = compute_all_attention_metrics(att_matrix, has_cls=has_cls)

    # 2. Compute Context (Layer Stats) if in Specific Head Mode
    context_stats = {}
    if layer_idx is not None and head_idx is not None:
        # We need to compute metrics for ALL heads in this layer to get percentiles
        layer_heads = att_layers[layer_idx] # shape (num_heads, seq, seq)
        num_heads = layer_heads.shape[0]

        # Collect metrics for all heads (with normalization applied)
        layer_metrics_list = []
        for h in range(num_heads):
            head_att = apply_normalization(layer_heads[h], layer_idx)
            # focus_normalized comes causal-aware from metrics.py (log(n!)
            # ceiling for causal models, n·log(n) for bidirectional).
            m = compute_all_attention_metrics(head_att, has_cls=has_cls)
            layer_metrics_list.append(m)
        
        # Compute Percentiles and Averages for each key
        keys_to_context = ['confidence_max', 'confidence_avg', 'focus_normalized', 'sparsity', 'distribution_median', 'uniformity']
        if has_cls:
            # 'balance' is only meaningful for models with a [CLS] token
            keys_to_context.append('balance')

        for key in keys_to_context:
            values = [stats[key] for stats in layer_metrics_list if stats.get(key) is not None]
            if not values:
                continue
            current_val = current_metrics.get(key)
            if current_val is None:
                continue
            # Percentile (rank)
            # strictly less count
            smaller_count = sum(v < current_val for v in values)
            percentile = (smaller_count / len(values)) * 100
            
            # Average
            avg_val = float(np.mean(values))
            
            context_stats[key] = {
                "percentile": percentile,
                "avg": avg_val,
                "is_available": True
            }
            
    # CSS for markers
    marker_styles = """
    <style>
        .gauge-marker-avg {
            position: absolute;
            top: -2px;
            bottom: -2px;
            width: 2px;
            background: #64748b;
            z-index: 10;
        }
        .gauge-marker-baseline {
            position: absolute;
            top: -4px;
            bottom: -4px;
            width: 2px;
            background: #8b5cf6; /* Purple for baseline */
            z-index: 11;
        }
        .gauge-marker-baseline::before {
            content: '';
            position: absolute;
            top: 0;
            left: -2px;
            width: 6px;
            height: 6px;
            background: #8b5cf6;
            transform: rotate(45deg);
        }
    </style>
    """
    
    # Global metrics like Flow Change don't have "layer context" in the same way
    flow_change = calculate_flow_change(att_layers)
    
    # Balance is in metrics_dict. It is ``None`` for models without a [CLS]
    # token (e.g. GPT-2) - in that case we simply skip the Balance card
    # below instead of rendering a meaningless number.
    balance = current_metrics.get('balance')

    # Causal-aware normalised focus (see metrics.max_focus_entropy)
    focus_normalized = current_metrics.get('focus_normalized', 0.0)

    # Thresholds / Interpretations
    # If use_full_scale is True, we overwrite max_range to 1.0 (or theoretical max)
    interpretations = {
        'confidence_max': (0.20, 0.50, 0.0, 1.0, False),
        'confidence_avg': (0.15, 0.40, 0.0, 0.8, False), # Max 0.8 reasonable
        'focus_normalized': (0.30, 0.70, 0.0, 1.0, True),
        'sparsity': (0.30, 0.60, 0.0, 1.0, False),
        'distribution_median': (0.005, 0.02, 0.0, 0.05, False), # Very small usually
        'uniformity': (0.03, 0.10, 0.0, 0.2, False),
        'flow_change': (0.10, 0.25, 0.0, 0.5, False),
        'balance': (0.15, 0.40, 0.0, 1.0, False),
    }

    def get_interpretation(key, value):
        low_max, high_min, min_r, max_r, reverse = interpretations.get(key, (0.3, 0.7, 0, 1, False))
        
        # Override scale if Full Scale requested
        # For distribution_median/uniformity/flow_change, 1.0 is technically possible but rare.
        # We will use 1.0 for most, but maybe 0.5 for flow/uniformity if 1.0 is impossible.
        # Ideally, user wants 0-1 for "Absolute".
        scale_max_display = str(max_r)
        
        if use_full_scale:
            max_r = 1.0
            scale_max_display = "1.0"
            # Special cases where 1.0 is absurdly high? 
            # Uniformity max is roughly 0.5 (if half 0 half 1). 
            # sticking to 1.0 for consistency of "Full Scale".

        gauge_pct = min(100, max(0, ((value - min_r) / (max_r - min_r)) * 100))
        
        # Recalculate zone positions relative to the NEW max_r
        low_pct = ((low_max - min_r) / (max_r - min_r)) * 100
        high_pct = ((high_min - min_r) / (max_r - min_r)) * 100
        
        # Color logic (Unchanged)
        if reverse: # Lower is better/focused
            if value <= low_max: interp = ("Focused", "#22c55e")
            elif value >= high_min: interp = ("Diffuse", "#ef4444")
            else: interp = ("Moderate", "#f59e0b")
        else: # Higher is "High"
            if value <= low_max: interp = ("Low", "#22c55e") # Green=Low (often "Good" or just "Low")
            elif value >= high_min: interp = ("High", "#ef4444")
            else: interp = ("Medium", "#f59e0b")
            
        return interp[0], interp[1], gauge_pct, low_pct, high_pct, scale_max_display, max_r, min_r

    # Metrics List
    metrics = [
        ("Confidence (Max)", current_metrics['confidence_max'], "{:.2f}", "confidence_max", "Confidence Max"),
        ("Confidence (Avg)", current_metrics['confidence_avg'], "{:.2f}", "confidence_avg", "Confidence Avg"),
        ("Focus (Normalized)", focus_normalized, "{:.2f}", "focus_normalized", "Focus"),
        ("Sparsity", current_metrics['sparsity'], "{:.0%}", "sparsity", "Sparsity"),
        ("Distribution", current_metrics['distribution_median'], "{:.3f}", "distribution_median", "Distribution"),
        ("Uniformity", current_metrics['uniformity'], "{:.3f}", "uniformity", "Uniformity"),
    ]
    if balance is not None:
        metrics.append(("Balance", balance, "{:.2f}", "balance", "Balance"))
    metrics.append(("Flow Change", flow_change, "{:.2f}", "flow_change", "Flow Change"))

    cards_html = ''
    if norm_mode in ("col", "rollout"):
        # The interpretation bands, layer percentiles and corpus baselines
        # are all calibrated on RAW softmax attention (row-stochastic
        # matrices). Column-normalised or rollout matrices live on a
        # different scale - the numbers are valid, the coloured bands and
        # baseline markers are not.
        _mode_label = "column-normalised" if norm_mode == "col" else "rollout"
        cards_html += (
            f'<div style="margin-bottom:8px;padding:6px 10px;border:1px dashed #f59e0b66;'
            f'border-radius:6px;font-size:10.5px;color:#b45309;background:rgba(245,158,11,0.06);">'
            f'Metrics below are computed on the <b>{_mode_label}</b> matrix. The colour bands, '
            f'layer ranks and baseline markers are calibrated for raw softmax attention and '
            f'do not apply in this mode - read the numbers, not the colours.</div>'
        )
    cards_html += '<div class="metrics-grid">'
    for label, raw_value, fmt, key, modal_name in metrics:
        value_str = fmt.format(raw_value)
        label_text, color, gauge_pct, low_pct, high_pct, scale_lbl, max_r, min_r = get_interpretation(key, raw_value)
        
        # Context Info Generation
        context_html = ""
        context_marker = ""
        baseline_marker = ""
        
        # 1. Baseline Marker Computation
        b_val = None
        if baseline_stats:
            if key == "flow_change":
                # Global metric lookup
                b_val = baseline_stats.get("global", {}).get("flow_change")
            elif layer_idx is not None and head_idx is not None:
                # Head metric lookup
                b_key = (layer_idx, head_idx)
                if b_key in baseline_stats:
                    b_val = baseline_stats[b_key].get(key)
            
            if b_val is not None:
                # Calculate position for baseline
                b_pct = min(100, max(0, ((b_val - min_r) / (max_r - min_r)) * 100))
                baseline_marker = f'<div class="gauge-marker-baseline" style="left: {b_pct}%;" title="Global Baseline: {fmt.format(b_val)}"></div>'

        # 2. Context HTML Generation
        ref_html = ""
        if b_val is not None:
             ref_html = f'<div title="Average value from baseline sentences (Global Reference)" style="color:#8b5cf6;">Ref: <b>{fmt.format(b_val)}</b></div>'

        if key in context_stats and context_stats[key]["is_available"]:
            stats = context_stats[key]
            pctile = stats["percentile"]
            avg = stats["avg"]
            
            # Add marker for avg
            avg_pct = min(100, max(0, ((avg - min_r) / (max_r - min_r)) * 100))
            context_marker = f'<div class="gauge-marker-avg" style="left: {avg_pct}%;" title="Layer Avg: {fmt.format(avg)}"></div>'
            
            # Use grid for alignment: Rank | Avg | Ref
            context_html = f'''
            <div class="metric-context" style="display:flex; flex-direction:column; gap:2px; margin-top:4px;">
                <div style="display:flex; justify-content:space-between; width:100%;">
                    <span title="Percentile within this layer">Rank: <b>{pctile:.0f}%</b></span>
                    <span title="Average value for all heads in this layer">Avg: <b>{fmt.format(avg)}</b></span>
                </div>
                {ref_html}
            </div>
            '''
        elif key == "flow_change":
             # Global metric - just show Ref if available
             if ref_html:
                 context_html = f'<div class="metric-context" style="margin-top:4px;">{ref_html}</div>'
             else:
                 context_html = '<div class="metric-context"><span style="color:#9ca3af; font-style:italic;">Global Metric</span></div>'

        # Zones
        zone1_color, zone2_color, zone3_color = "#22c55e", "#f59e0b", "#ef4444"

        cards_html += f'''
            <div class="metric-card" onclick="showMetricModal('{modal_name}', 'Global', 'Avg')">
                <div class="metric-header-row">
                    <div class="metric-label">{label}</div>
                    <div class="metric-badge" style="background: {color}20; color: {color};">{label_text}</div>
                </div>
                
                <div class="metric-value-row">
                    <div class="metric-value">{value_str}</div>
                    {context_html}
                </div>

                <div class="metric-gauge-wrapper">
                    <span class="gauge-scale-label">0</span>
                    <div class="metric-gauge-fixed">
                        <div class="gauge-zone" style="width: {low_pct}%; background: {zone1_color}30;"></div>
                        <div class="gauge-zone" style="width: {high_pct - low_pct}%; background: {zone2_color}30;"></div>
                        <div class="gauge-zone" style="width: {100 - high_pct}%; background: {zone3_color}30;"></div>
                        {context_marker}
                        {baseline_marker}
                        <div class="gauge-marker" style="left: {gauge_pct}%; background: {color}; z-index:2;"></div>
                    </div>
                    <span class="gauge-scale-label">{scale_lbl}</span>
                </div>
            </div>
        '''
    cards_html += '</div>'
    return ui.HTML(cards_html)


def get_influence_tree_data(res, layer_idx, head_idx, root_idx, top_k, max_depth, norm_mode="raw", att_matrix_override=None):
    """
    Generate JSON tree data for D3.js visualization.

    Args:
        res: Result tuple from model computation
        layer_idx: Layer index
        head_idx: Head index
        root_idx: Root token index for the tree
        top_k: Number of top children to show per node
        max_depth: Maximum depth of the tree
        norm_mode: Normalization mode ("raw", "col", "rollout")
        att_matrix_override: Optional pre-computed attention matrix (e.g. for global view)
    """
    tokens, attentions, hidden_states, encoder_model = res.tokens, res.attentions, res.hidden_states, res.encoder_model
    if attentions is None or len(attentions) == 0:
        return None

    if att_matrix_override is not None:
        # Use provided matrix (Global Mode)
        raw_att = att_matrix_override
        # Q, K not valid for global average
        Q, K = None, None
        d_k = 1.0 
        is_causal = False # or check model?
        
        # Basic check for causal logic if needed
        layer_block = get_layer_block(encoder_model, 0)
        is_causal = not hasattr(layer_block, "attention")
        
    else:
        # Get raw attention matrix for selected layer and head
        raw_att = attentions[layer_idx][0, head_idx].cpu().numpy()

        # Get Q and K for computing dot products
        layer_block = get_layer_block(encoder_model, layer_idx)
        hs_in = hidden_states[layer_idx]

        Q, K, V = extract_qkv(layer_block, hs_in)

        if hasattr(layer_block, "attention"): # BERT
            num_heads = layer_block.attention.self.num_attention_heads
            is_causal = False
        else: # GPT-2
            num_heads = layer_block.attn.num_heads
            is_causal = True

        d_k = Q.shape[-1] // num_heads

    # Apply normalization based on mode
    if norm_mode == "col":
        # Column normalization
        col_sums = raw_att.sum(axis=0, keepdims=True)
        att = raw_att / (col_sums + 1e-8)
    elif norm_mode == "rollout":
        # Attention rollout
        att = _attention_rollout(attentions, layer_idx)
    else:
        att = raw_att

    # Compute the tree structure with proper JSON format
    tree = compute_influence_tree(att, tokens, Q, K, d_k, root_idx, top_k, max_depth)

    return tree


__all__ = [
    "get_layer_block",
    "extract_qkv",
    "arrow",
    "get_choices",
    "get_embedding_table",
    "get_segment_embedding_view",
    "get_posenc_table",
    "get_sum_layernorm_view",
    "get_qkv_table",
    "get_scaled_attention_view",
    "get_add_norm_view",
    "get_ffn_view",
    "get_add_norm_post_ffn_view",
    "get_layer_output_view",
    "get_reranker_head_view",
    "get_output_probabilities",
    "get_metrics_display",
    "get_influence_tree_data",
    "get_architecture_diagram",
    "get_architecture_section",
    "get_paired_architecture_section",
    "get_gusnet_architecture_section",
    "head_specialization_radar",
    "get_influence_tree_ui",
    "get_isa_scatter_view",
]
def compute_attention_rollout(attentions, discard_ratio=0.9, head_fusion="mean"):
    """
    Compute attention rollout (Abnar & Zuidema, 2020).
    Assumes attentions is a list of (batch_size, num_heads, seq_len, seq_len) tensors.
    """
    result = None
    
    # Process layer by layer
    for layer_att in attentions:
        # layer_att shape: (batch_size, num_heads, seq_len, seq_len)
        # Taking batch 0 for visualization
        att = layer_att[0] 
        
        # Fuse heads
        if head_fusion == "mean":
            att = att.mean(dim=0) # (seq_len, seq_len)
        elif head_fusion == "max":
            att = att.max(dim=0)[0]
        elif head_fusion == "min":
            att = att.min(dim=0)[0]
            
        # To numpy
        att = att.cpu().numpy()
        
        # Add residual connection (identity matrix)
        # "To account for residual connections... we add the identity matrix to the attention matrix"
        eye = np.eye(att.shape[0])
        att = 0.5 * att + 0.5 * eye
        
        # Normalize rows to sum to 1
        att = att / att.sum(axis=1, keepdims=True)
        
        if result is None:
            result = att
        else:
            # Recursive multiplication: joint_attention(l) = attention(l) * joint_attention(l-1)
            result = np.matmul(att, result)

    return result


# ── Pure rendering functions extracted from main.py (Fix #3) ────────────


def head_specialization_radar(res, layer_idx, head_idx, mode, suffix=""):
    """Render a radar chart (single/all heads) or a t-SNE cluster map.

    Pure function - takes a ``ComputeResult`` and explicit parameters,
    returns a ``ui.HTML`` element.  No reactive references.
    """
    if not res:
        return None

    tokens, attentions, head_specialization = res.tokens, res.attentions, res.head_specialization

    head_clusters = res.head_clusters or []

    if attentions is None or len(attentions) == 0 or head_specialization is None:
        return None

    # Get metrics for the selected layer
    if layer_idx not in head_specialization:
        return None

    layer_metrics = head_specialization[layer_idx]

    # Dimension names for radar chart. GPT-2 has no [CLS] token: the "cls"
    # metric there measures attention received by the FIRST token (the
    # attention-sink position), so label it honestly.
    _is_gpt_style = any("Ġ" in t for t in (tokens or []))
    _cls_label = "First-token (sink) Focus" if _is_gpt_style else "CLS Focus"
    dimensions = ["Syntax", "Semantics", _cls_label, "Punctuation", "Entities", "Long-range", "Self-attention"]
    dimension_keys = ["syntax", "semantics", "cls", "punct", "entities", "long_range", "self"]

    # Color palette - Attention Atlas colors (Blue/Pink theme)
    colors = ['#ff5ca9', '#3b82f6', '#8b5cf6', '#ec4899', '#06b6d4', '#6366f1', '#f43f5e',
              '#a855f7', '#0ea5e9', '#d946ef', '#2dd4bf', '#f59e0b']

    # Role Color Map for Clustering
    role_colors = {
        "Syntax": "#3b82f6",      # Blue
        "Semantics": "#8b5cf6",   # Purple
        "CLS Focus": "#64748b",   # Slate (Neutral)
        "Punctuation": "#f59e0b", # Amber
        "Entities": "#ec4899",    # Pink
        "Long-range": "#10b981",  # Emerald
        "Self-attention": "#ef4444" # Red
    }

    fig = go.Figure()

    if mode == "cluster":
        # Algorithmic Cluster Map (t-SNE + K-Means)
        if not head_clusters:
            return ui.HTML("<div style='text-align:center; padding:20px; color:#94a3b8; font-size:12px;'>"
                         "Clustering data not found.<br>Please click <b>Generate All</b> to re-compute."
                         "</div>")

        x_vals = []
        y_vals = []
        colors_list = []
        sizes = []
        hover_texts = []

        # Robust colors for up to 15 clusters
        cluster_colors = [
            '#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6', '#ec4899',
            '#06b6d4', '#84cc16', '#6366f1', '#d946ef', '#f97316', '#14b8a6',
            '#a855f7', '#fbbf24', '#f43f5e'
        ]

        for item in head_clusters:
            c_id = item['cluster']
            color = cluster_colors[c_id % len(cluster_colors)]

            x_vals.append(item['x'])
            y_vals.append(item['y'])
            colors_list.append(color)

            # Find dominant metric for context
            m = item['metrics']
            dom_role = max(m, key=m.get)
            score = m[dom_role]

            # Size by specialization confidence (score)
            sizes.append(6 + (score * 8))

            c_name = item.get('cluster_name', f"Cluster {c_id}")

            hover_texts.append(
                f"<b>L{item['layer']}·H{item['head']}</b><br>" +
                f"<b>{c_name}</b><br>" +
                f"Dominant: {dom_role} ({score:.2f})"
            )

        fig.add_trace(go.Scatter(
            x=x_vals,
            y=y_vals,
            mode='markers',
            marker=dict(
                color=colors_list,
                size=sizes,
                opacity=0.9,
                line=dict(width=1, color='white')
            ),
            text=hover_texts,
            hoverinfo='text',
            showlegend=False
        ))

        # Add Legend for Clusters
        unique_clusters = sorted(list(set(c['cluster'] for c in head_clusters)))
        for c_id in unique_clusters:
            color = cluster_colors[c_id % len(cluster_colors)]

            # Find name for this cluster
            example_item = next((x for x in head_clusters if x['cluster'] == c_id), None)
            c_name = example_item.get('cluster_name', f"Cluster {c_id}") if example_item else f"Cluster {c_id}"

            fig.add_trace(go.Scatter(
                x=[None], y=[None],
                mode='markers',
                marker=dict(color=color, size=10, line=dict(width=1, color='white')),
                name=c_name,
                showlegend=True
            ))

        title_text = "Head Specialization Clusters"

        fig.update_layout(
            xaxis=dict(title="t-SNE Dimension 1", showgrid=True, gridcolor='#f1f5f9', zeroline=False, showticklabels=False),
            yaxis=dict(title="t-SNE Dimension 2", showgrid=True, gridcolor='#f1f5f9', zeroline=False, showticklabels=False),
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=40, r=20, t=60, b=52),
            # K-Means runs in the 7-D metric space; t-SNE is ONLY the 2-D
            # layout. Same-cluster points may land far apart (and vice
            # versa), and t-SNE distances/axes carry no meaning
            # (Wattenberg et al., 2016) - say so under the plot.
            annotations=[dict(
                text=("Clusters are computed in the 7-D metric space; t-SNE only lays them out in 2-D. "
                      "Distances between points are not meaningful - read cluster membership, not geometry."),
                xref="paper", yref="paper", x=0.5, y=-0.14,
                xanchor="center", yanchor="top", showarrow=False,
                font=dict(size=10, color="#94a3b8"),
            )]
        )

    elif mode == "single":
        # Single head mode
        if head_idx not in layer_metrics:
            return None

        metrics = layer_metrics[head_idx]
        values = [metrics[key] for key in dimension_keys]
        values.append(values[0])  # Close the polygon

        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=dimensions + [dimensions[0]],
            fill='toself',
            fillcolor=f'rgba(255, 92, 169, 0.3)',
            line=dict(color='#ff5ca9', width=2),
            name=f'Head {head_idx}',
            hovertemplate='<b>%{theta}</b><br>Value: %{r:.4f}<extra></extra>'
        ))

        title_text = f'Radar - Layer {layer_idx}, Head {head_idx}'
    else:
        # All heads mode
        num_heads = len(layer_metrics)
        for h_idx in range(num_heads):
            if h_idx not in layer_metrics:
                continue

            metrics = layer_metrics[h_idx]
            values = [metrics[key] for key in dimension_keys]
            values.append(values[0])  # Close the polygon

            color = colors[h_idx % len(colors)]
            # Convert hex to rgba with transparency
            if color.startswith('#'):
                r = int(color[1:3], 16)
                g = int(color[3:5], 16)
                b = int(color[5:7], 16)
                fill_color = f'rgba({r}, {g}, {b}, 0.15)'
                line_color = color
            else:
                fill_color = color
                line_color = color

            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=dimensions + [dimensions[0]],
                fill='toself',
                fillcolor=fill_color,
                line=dict(color=line_color, width=1.5),
                name=f'Head {h_idx}',
                hovertemplate=f'<b>Head {h_idx}</b><br>%{{theta}}: %{{r:.4f}}<extra></extra>'
            ))

        title_text = f'Radar - Layer {layer_idx} (All Heads)'

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                showticklabels=True,
                ticks='outside',
                tickfont=dict(size=10, color="#94a3b8"),
                gridcolor='#e2e8f0',
                linecolor='#e2e8f0'
            ),
            angularaxis=dict(
                tickfont=dict(size=11, color='#475569', family="Inter, system-ui, sans-serif"),
                gridcolor='#e2e8f0',
                linecolor='#e2e8f0'
            ),
            bgcolor="rgba(0,0,0,0)"
        ),
        showlegend=(mode == "all"),
        legend=dict(font=dict(size=10, color="#64748b")),
        title=dict(
            text=title_text,
            font=dict(size=14, color="#1e293b", family="Inter, system-ui, sans-serif"),
            y=0.95,
            x=0.5,
            xanchor='center'
        ),
        margin=dict(l=40, r=40, t=60, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif"),
        height=300,
        width=350,
        autosize=False
    )

    plot_html = fig.to_html(include_plotlyjs='cdn', full_html=False, div_id=f"radar_plot{suffix}", config={'displayModeBar': False})
    return ui.HTML(f'<div style="display: flex; justify-content: center; align-items: center; width: 100%; height: 100%;">{plot_html}</div>')


def get_influence_tree_ui(res, root_idx=0, layer_idx=0, head_idx=0, suffix="", use_global=False, max_depth=3, top_k=3, norm_mode="raw"):
    """Render a D3 influence tree visualisation.

    Pure function - takes a ``ComputeResult`` and explicit parameters,
    returns a ``ui.HTML`` element.  No reactive references.
    """
    if not res:
        return ui.HTML("""
            <div style='padding: 20px; text-align: center;'>
                <p style='font-size:11px;color:#9ca3af;'>Generate attention data to view the influence tree.</p>
            </div>
        """)

    tokens, attentions = res.tokens, res.attentions
    if attentions is None or len(attentions) == 0:
        return ui.HTML("<p style='font-size:11px;color:#6b7280;'>No attention data available.</p>")

    # Ensure valid indices
    root_idx = max(0, min(root_idx, len(tokens) - 1))

    try:
        att_override = None
        if use_global:
            # Calculate average attention matrix across all layers/heads
            # attentions is list of (1, heads, seq, seq) tensors
            att_layers = [layer[0].cpu().numpy() for layer in attentions]
            # mean over layers -> (heads, seq, seq)
            # mean over heads -> (seq, seq)
            att_override = np.mean([np.mean(l, axis=0) for l in att_layers], axis=0)

        tree_data = get_influence_tree_data(res, layer_idx, head_idx, root_idx, top_k, max_depth, norm_mode=norm_mode, att_matrix_override=att_override)

        if tree_data is None:
            return ui.HTML("<p style='font-size:11px;color:#6b7280;'>Unable to generate tree.</p>")

        # Convert to JSON
        tree_json = json.dumps(tree_data)
    except Exception as e:
        _logger.debug("Suppressed: %s", e)
        return ui.HTML(f"<p style='font-size:11px;color:#ef4444;'>Error generating tree: {_html.escape(str(e))}</p>")

    html = f"""
    <div class="influence-tree-wrapper" style="height: 100%; display: flex; flex-direction: column; position: relative; overflow: auto;">
        <div id="tree-viz-container{suffix}" class="tree-viz-container" style="height: 100%; min-height: 400px; width: 100%; overflow: auto; text-align: center; display: block;"></div>
    </div>
        <script>
                (function() {{
                    function tryRender() {{
                        if (typeof d3 !== 'undefined' && typeof renderInfluenceTree !== 'undefined') {{
                            try {{
                                renderInfluenceTree({tree_json}, 'tree-viz-container{suffix}');
                            }} catch(e) {{
                                console.error('Error rendering tree:', e);
                                document.getElementById('tree-viz-container{suffix}').innerHTML =
                                    '<p style="color:#ef4444;padding:20px;font-size:12px;">Error rendering tree. Check console for details.</p>';
                            }}
                        }} else {{
                            // Retry after a short delay
                            setTimeout(tryRender, 100);
                        }}
                    }}
                    tryRender();
                }})();
            </script>
        """

    return ui.HTML(html)


def get_isa_scatter_view(res, suffix="", vertical_layout=False, plot_only=False, export_filename_fn=None):
    """Render the Inter-Sentence Attention scatter/bubble plot.

    Pure function - takes a ``ComputeResult`` and explicit parameters,
    returns Shiny UI elements.  No reactive references.

    Parameters
    ----------
    export_filename_fn : callable, optional
        ``generate_export_filename(section, ext, ...)`` - passed in from
        ``server()`` so this function stays free of reactive closures.
    """
    _logger.debug(f"get_isa_scatter_view called for {suffix} with vertical_layout={vertical_layout} plot_only={plot_only}")
    if not res:
        return None

    isa_data = res.isa_data

    if not isa_data or "sentence_attention_matrix" not in isa_data or "sentence_texts" not in isa_data:
         return ui.div(
            {"class": "card"},
            ui.h4(numbered("attn.isa", "Inter-Sentence Attention (ISA)")),
            ui.HTML("<div style='color:#9ca3af;font-size:12px;padding:20px;'>ISA data not available. Ensure input has multiple sentences.</div>")
         )

    matrix = isa_data["sentence_attention_matrix"]
    sentences = isa_data["sentence_texts"]
    n = len(sentences)

    x, y = np.meshgrid(np.arange(n), np.arange(n))
    x_flat = x.flatten().tolist()
    y_flat = y.flatten().tolist()
    scores = np.nan_to_num(matrix.flatten(), nan=0.0).tolist()

    # Clean tokens for display in hover_texts
    cleaned_sentences = [s.replace("\u0120", "").replace("##", "") for s in sentences]

    hover_texts = [
        f"Target \u2190 {cleaned_sentences[int(r)][:60]}...<br>Source \u2192 {cleaned_sentences[int(c)][:60]}...<br>ISA = {s:.4f}"
        for r, c, s in zip(y_flat, x_flat, scores)
    ]

    customdata = list(zip(y_flat, x_flat))

    # Size bubbles relative to the matrix maximum: ISA mass values are
    # absolute shares (diagonal ~0.5-0.8, off-diagonal often <0.2), so a
    # fixed absolute scale would make off-diagonal bubbles unreadably small.
    _scores_arr = np.array(scores)
    _max_score = float(_scores_arr.max()) if _scores_arr.size and _scores_arr.max() > 0 else 1.0
    sizes = np.clip((_scores_arr / _max_score) * 48 + 12, 12, 80).tolist()

    # Custom colorscale matching the app's theme (Pink/Blue/Purple)
    custom_colorscale = [
        [0.0, '#f1f5f9'],   # Slate-100 (Lightest)
        [0.2, '#cbd5e1'],   # Slate-300
        [0.4, '#94a3b8'],   # Slate-400
        [0.6, '#60a5fa'],   # Blue-400
        [0.8, '#818cf8'],   # Indigo-400
        [1.0, '#ec4899']    # Pink-500 (Strongest)
    ]

    fig = go.Figure(data=go.Scatter(
        x=x_flat, y=y_flat,
        mode="markers",
        marker=dict(
            size=sizes,
            color=scores,
            colorscale=custom_colorscale,
            showscale=True,
            colorbar=dict(
                title=dict(
                    text="ISA Score",
                    side="right",
                    font=dict(color="#64748b", size=11)
                ),
                tickfont=dict(color="#64748b", size=10)
            ),
            line=dict(width=1, color="rgba(255,255,255,0.5)")
        ),
        text=hover_texts,
        hoverinfo="text",
        customdata=customdata
    ))

    labels = [s[:30].replace("\u0120", "").replace("##", "") + "..." if len(s) > 30 else s.replace("\u0120", "").replace("##", "") for s in sentences]

    fig.update_layout(
        xaxis=dict(
            title=dict(
                text="Source (Sentence Y)",
                font=dict(color="#475569", size=12, family="Inter, system-ui, sans-serif")
            ),
            tickmode="array",
            tickvals=list(range(n)),
            ticktext=labels,
            showgrid=False,
            zeroline=False,
            tickfont=dict(color="#64748b", size=11),
        ),
        yaxis=dict(
            title=dict(
                text="Target (Sentence X)",
                font=dict(color="#475569", size=12, family="Inter, system-ui, sans-serif")
            ),
            tickmode="array",
            tickvals=list(range(n)),
            ticktext=labels,
            autorange="reversed",
            showgrid=False,
            zeroline=False,
            tickfont=dict(color="#64748b", size=11),
        ),
        height=500,
        width=500,
        autosize=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        clickmode="event+select",
        margin=dict(l=40, r=40, t=20, b=20),
        font=dict(family="Inter, system-ui, sans-serif")
    )

    div_id = f"isa_scatter_plot{suffix}"

    # Generate HTML with unique ID
    plot_html = fig.to_html(include_plotlyjs='cdn', full_html=False, div_id=div_id, config={'displayModeBar': False})

    # Custom JS to handle clicks, send to Shiny, AND stop loading state
    js = f"""
    <script>
    (function() {{
        // Stop loading state (Button Reset)
        var btn = $('#generate_all');
        if (btn.data('original-content')) {{
            btn.html(btn.data('original-content'));
        }} else {{
            btn.html('Generate All');
        }}
        btn.prop('disabled', false).css('opacity', '1');

        // Show Dashboard
        $('#dashboard-container').removeClass('content-hidden').addClass('content-visible');

        // Trigger Simultaneous Reveal for Compare Mode
        $('#compare-content-body').removeClass('content-hidden').addClass('content-visible');

        console.log("DEBUG: Initializing ISA Plot Script for {div_id}");
        function initPlot() {{
            var plot = document.getElementById('{div_id}');
            if (plot) {{
                console.log("DEBUG: ISA Plot found, attaching listener");
                plot.on('plotly_click', function(data){{
                    var pt = data.points[0];
                    var x = pt.x;
                    var y = pt.y;
                    Shiny.setInputValue('isa_scatter_click{suffix}', {{x: x, y: y}}, {{priority: 'event'}});
                }});
            }} else {{
                console.log("DEBUG: ISA Plot not found yet, retrying...");
                setTimeout(initPlot, 100);
            }}
        }}
        initPlot();
    }})();
    </script>
    """

    # Determine model type for explanation
    encoder_model = res.encoder_model
    is_gpt2 = not hasattr(encoder_model, "encoder")

    col_layout = [12, 12] if vertical_layout else [6, 6]

    if plot_only:
        return ui.HTML(plot_html + js)

    # Determine export button IDs based on suffix
    export_csv_id = "export_isa_csv_B" if suffix == "_B" else "export_isa_csv"
    export_json_id = "export_isa_json_B" if suffix == "_B" else "export_isa_json"

    if export_filename_fn is not None:
        png_filename = export_filename_fn("isa", "png", is_b=(suffix == "_B"), incl_timestamp=False, data_type="heatmap")
        token_png_filename = export_filename_fn("isa", "png", is_b=(suffix == "_B"), incl_timestamp=False, data_type="token2token")
    else:
        png_filename = f"isa_heatmap{suffix}.png"
        token_png_filename = f"isa_token2token{suffix}.png"

    return ui.div(
        {"class": "card"},
        viz_header(
            numbered("attn.isa", "Inter-Sentence Attention (ISA)"),
            "Heatmap of sentence-pair attention mass: the average share of each sentence's attention received by every other sentence.",
            """
            <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Inter-Sentence Attention (ISA)</strong>
            <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> The average fraction of the row sentence's attention that lands on the column sentence-indicates cross-sentence attention flow, not semantic similarity.</p>
            <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> <code style='font-size:10px;background:rgba(255,255,255,0.1);padding:2px 6px;border-radius:4px'>ISA(S<sub>a</sub>,S<sub>b</sub>) = (1/|S<sub>a</sub>|) \u03a3<sub>i\u2208S<sub>a</sub></sub> \u03a3<sub>j\u2208S<sub>b</sub></sub> mean<sub>layers,heads</sub>(\u03b1<sub>ij</sub>)</code></p>

            <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                <strong style='color:#8b5cf6;font-size:11px'>Score Interpretation:</strong>
                <div style='margin-top:6px;font-size:11px;color:#94a3b8;line-height:1.6'>
                    Values are shares in [0,1]. Most attention stays within the sentence, so the diagonal dominates -
                    read the off-diagonal cells <em>relative to each other</em>, not against fixed cutoffs.
                    Rows sum to &lt;1 because attention to special tokens ([CLS]/[SEP] sink) is excluded
                    (in word-level aggregation the matrix is renormalised over content words, so rows sum to ≈1).
                </div>
            </div>
            """ + (
            """
            <div style='background:rgba(59,130,246,0.1);border-radius:6px;padding:8px;margin-top:8px;border-left:3px solid #3b82f6'>
                <strong style='color:#3b82f6;font-size:10px'>BERT (Bidirectional):</strong>
                <span style='font-size:10px;color:#94a3b8'> Full matrix - sentences attend both directions</span>
            </div>
            """
            if not is_gpt2 else
            """
            <div style='background:rgba(249,115,22,0.1);border-radius:6px;padding:8px;margin-top:8px;border-left:3px solid #f97316'>
                <strong style='color:#f97316;font-size:10px'>GPT-2 (Causal):</strong>
                <span style='font-size:10px;color:#94a3b8'> Upper triangle \u2248 0 - only backward attention</span>
            </div>
            """
            ) + """
            <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                \u26a0\ufe0f High ISA \u2260 semantic relationship or entailment
            </p>
            """,
                    show_calc_title=False,
                    controls=[
                        ui.download_button(export_csv_id, "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px;"),
                        ui.download_button(export_json_id, "JSON", style="padding: 2px 8px; font-size: 10px; height: 24px;"),
                        ui.tags.button(
                            "PNG",
                            onclick=f"downloadPlotlyPNG('isa-plot-container{suffix}', '{png_filename}')",
                            style="padding: 2px 8px; font-size: 10px; height: 24px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 4px; cursor: pointer;"
                        ),
                    ]
                ),
        ui.div({"class": "viz-description"}, "Click any cell to inspect token-level attention between the two sentences. \u26a0\ufe0f High scores reflect strong attention coupling, not semantic similarity."),
        ui.layout_columns(
            ui.div(
                {"id": f"isa-plot-container{suffix}", "style": "width: 100%; display: flex; justify-content: center; align-items: center; margin-bottom: 20px;" if vertical_layout else "height: 500px; width: 100%; display: flex; justify-content: center; align-items: center;"},
                ui.HTML(plot_html + js)
            ),
            ui.div(
                {"style": "display: flex; flex-direction: column; justify-content: flex-start; height: 100%;"},
                ui.div(ui.output_ui(f"isa_detail_info{suffix}"), style="flex: 0 0 auto; margin-bottom: 10px;"),
                ui.div(
                    {"id": f"isa-token-container{suffix}"},
                    # Until a cell is clicked there is no token heatmap to
                    # export - grey the button out instead of letting the
                    # click die silently in a console.error.
                    ui.tags.style(
                        f"#isa-token-container{suffix}:not(:has(.js-plotly-plot)) "
                        f".isa-token-png-btn {{ opacity: 0.4; pointer-events: none; }}"
                    ),
                    ui.div(
                        {"style": "display: flex; justify-content: flex-end; margin-bottom: 4px;"},
                        ui.tags.button(
                            "Token PNG",
                            {"class": "isa-token-png-btn",
                             "title": "Click a cell in the ISA matrix first to generate the token-level heatmap"},
                            onclick=f"downloadPlotlyPNG('isa-token-container{suffix}', '{token_png_filename}')",
                            style="padding: 2px 6px; font-size: 9px; height: 20px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 4px; cursor: pointer;"
                        ),
                    ),
                    ui.output_ui(f"isa_token_view{suffix}"),
                    style="flex: 1; display: flex; flex-direction: column;"
                ),
            ),
            col_widths=col_layout,
        ),
    )
