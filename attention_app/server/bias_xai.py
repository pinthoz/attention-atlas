"""XAI analysis renderers: ablation, IG, perturbation, LRP.

Extracted from bias_handlers.py to reduce monolith size.
Each renderer displays results from a specific explainability method.
"""

import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np
from shiny import render, ui, reactive

from ..ui.components import numbered

from ..models import ModelManager
from ..bias.head_ablation import batch_ablate_top_heads, HeadAblationResult
from ..bias.integrated_gradients import (
    batch_compute_ig_correlation, IGCorrelationResult, IGAnalysisBundle,
    TopKOverlapResult,
    batch_compute_perturbation, PerturbationAnalysisBundle,
    batch_compute_lrp, LRPAnalysisBundle,
)
from ..bias import (
    create_ablation_impact_chart,
    create_ig_correlation_chart_v2,
    create_ig_token_comparison_chart,
    create_ig_distribution_chart,
    create_ig_layer_summary_chart,
    create_topk_overlap_chart,
    create_perturbation_comparison_chart,
    create_perturbation_attn_heatmap,
    create_lrp_comparison_chart,
    create_cross_method_agreement_chart,
)

from .bias_helpers import _deferred_plotly, _wrap_card, _chart_with_png_btn, _source_badge_html, _attn_source_label, visible_errors
from .bias_styles import (
    BTN_STYLE_CSV as _BTN_STYLE_CSV, BTN_STYLE_PNG as _BTN_STYLE_PNG,
    TH as _TH, TR as _TR, TD as _TD, TC as _TC, TS as _TS,
    TBG as _TBG, TBR as _TBR, TBA as _TBA, TBB as _TBB, TBP as _TBP,
    TN as _TN,
    requires_detections_html as _requires_detections,
)
from .bias_exports import (
    csv_ablation as _csv_ablation_fn,
    csv_ig_correlation as _csv_ig_correlation_fn,
    csv_topk_overlap as _csv_topk_overlap_fn,
    csv_perturbation as _csv_perturbation_fn,
    csv_lrp as _csv_lrp_fn,
    csv_perturb_attn as _csv_perturb_attn_fn,
)

_logger = logging.getLogger(__name__)


# ── Spearman rho magnitude bands (Cohen 1988) ────────────────────────────
# Standard literature convention for interpreting correlation magnitude.
# Used to colour the |rho| values in the IG correlation table.
_RHO_BANDS = [
    (0.7, "very strong"),
    (0.5, "strong"),
    (0.3, "moderate"),
    (0.0, "weak"),
]


def _rho_color_and_label(rho: float) -> tuple:
    """Pick a colour intensity and magnitude label for a Spearman rho.

    Sign chooses the colour family (positive=blue, negative=red); magnitude
    chooses the shade (light=weak, dark=very strong) per Cohen (1988).
    Returns ``(hex_colour, magnitude_label)``.
    """
    mag = abs(rho)
    if mag >= 0.7:
        label, idx = "very strong", 3
    elif mag >= 0.5:
        label, idx = "strong", 2
    elif mag >= 0.3:
        label, idx = "moderate", 1
    else:
        label, idx = "weak", 0
    pos_shades = ["#93c5fd", "#60a5fa", "#2563eb", "#1d4ed8"]
    neg_shades = ["#fca5a5", "#f87171", "#dc2626", "#991b1b"]
    return (pos_shades if rho >= 0 else neg_shades)[idx], label


# ── Calibrated faithfulness thresholds ───────────────────────────────────
# Empirical permutation-null thresholds from the faithfulness calibration
# on the full v9 corpus. BERT: 2026-06-06 run. GPT-2: re-calibrated
# 2026-06-12 with the CORRECTED head-ablation mechanism (the previous run
# zeroed a post-c_proj slice, not the head - see THRESHOLDS_CALIBRATION.md
# §21). Per-model because BERT and GPT-2 operate at different scales.
# Both metrics are stored: representation_impact (cosine-distance on hidden
# states; sensitive to LayerNorm scaling) and KL divergence on LM-head
# logits (scale-invariant via softmax).
#
# Post-correction picture (combined masks): GPT-2 BAR ranking is marginally
# faithful under both metrics (rep 5.90%, KL 6.55% > a=0.05); the strong
# signal is per-category - UNFAIR/STEREO reach 11-13% under KL and 8.6-10.1%
# under rep_impact (see §16 + §21 addendum).
IMPACT_THRESHOLDS = {
    # Base pretrained encoders (attention source = "base"). Calibrated with
    # the legacy pooled-norm target.
    "bert-base-uncased": {
        "high": 0.0093,        # null p95, alpha=0.05
        "very_high": 0.0190,   # null p99, alpha=0.01
        "obs_above_alpha_05_pct": 9.37,
        "kl_high": 0.0224,         # KL null p95
        "kl_very_high": 0.0747,    # KL null p99
        "kl_obs_above_alpha_05_pct": 8.77,
    },
    "gpt2": {
        "high": 0.000965,      # null p95, alpha=0.05 (2026-06-12 re-run)
        "very_high": 0.00756,  # null p99, alpha=0.01
        "obs_above_alpha_05_pct": 5.90,
        "kl_high": 0.0433,         # KL null p95
        "kl_very_high": 0.3079,    # KL null p99
        "kl_obs_above_alpha_05_pct": 6.55,
    },
    # GUS-Net fine-tuned trunks (attention source = "gusnet"). Re-calibrated
    # 2026-07-08 on the full v9 corpus (thresholds_analysis --faithfulness
    # --encoders gusnet); files: dataset/thresholds_results/faithfulness/
    # gusnet_{bert,gpt2}.json. These MUST be used when the ablation deltas
    # come from the fine-tuned trunk: applying the base-encoder floor there
    # was the T1 mismatch (base GPT-2 high=0.000965 is ~20x too low for the
    # GUS-Net GPT-2 trunk, whose null p95 is 0.0194).
    "gusnet-bert": {
        # Re-calibrated 2026-07-20 on the sparse-clean trunk (5439 sentences);
        # file: dataset/thresholds_results/faithfulness/gusnet_bert_sparse-clean.json
        "high": 0.0149,        # null p95, alpha=0.05
        "very_high": 0.0261,   # null p99, alpha=0.01
        "obs_above_alpha_05_pct": 11.04,
        "kl_high": 0.0195,         # KL null p95
        "kl_very_high": 0.0341,    # KL null p99
        "kl_obs_above_alpha_05_pct": 9.90,
    },
    "gusnet-gpt2": {
        # Re-calibrated 2026-07-21 on the sparse-CLEAN trunk (5444 sentences);
        # file: dataset/thresholds_results/faithfulness/gusnet_gpt2_sparse-clean.json
        # The floor moved a lot across retrains of this same repo id: the
        # paper-clean trunk gave high=0.0194 and the raw-corpus sparse trunk
        # 0.0465, against 0.0033 here. The representation_impact floor is a
        # property of the specific weights, not of the architecture, so it has
        # to be re-derived whenever pinthoz/gus-net-gpt2 is republished.
        "high": 0.0033,        # null p95, alpha=0.05
        "very_high": 0.0165,   # null p99, alpha=0.01
        "obs_above_alpha_05_pct": 7.26,
        "kl_high": 0.0682,         # KL null p95
        "kl_very_high": 0.1824,    # KL null p99
        "kl_obs_above_alpha_05_pct": 8.59,
    },
}


def _get_impact_thresholds(model_name: str) -> dict:
    """Return the calibrated ablation-impact thresholds for the attention
    model that produced the deltas.

    The noise floor depends on the TRUNK the attentions came from, not just
    the architecture: the GUS-Net fine-tuned trunk has a materially higher
    floor than the pretrained base encoder (see IMPACT_THRESHOLDS). GUS-Net
    attention results carry a ``pinthoz/gus-net-*`` model_name; base results
    carry ``bert-base-uncased`` / ``gpt2``. Falls back to BERT-base when the
    model is unknown."""
    name = (model_name or "").lower()
    is_gpt2 = "gpt2" in name
    if "gus-net" in name or "gusnet" in name:
        return IMPACT_THRESHOLDS["gusnet-gpt2" if is_gpt2 else "gusnet-bert"]
    return IMPACT_THRESHOLDS["gpt2" if is_gpt2 else "bert-base-uncased"]


def _resolve_bias_target_model(res: dict):
    """Full GUS-Net ``*ForTokenClassification`` model for the attribution target.

    Faithfulness is only meaningful relative to a decision, so IG /
    perturbation / LRP attribute the GUS-Net detected-bias evidence instead
    of the legacy pooled-norm - but ONLY when the attentions in ``res`` come
    from the GUS-Net encoder trunk (attention source "gusnet", where
    model_name is a ``pinthoz/gus-net-*`` id). In "base" mode the attention
    maps belong to the pretrained encoder while the gradients would flow
    through the fine-tuned trunk - a model mismatch - so we fall back to the
    pooled-norm target and the bundles' ``target`` field says so.

    Returns the model or ``None`` (fallback).
    """
    bias_key = res.get("bias_model_key")
    model_name = str(res.get("model_name", ""))
    # Audited reranker: attribute the relevance logit, which is the decision
    # the ranking is built on, instead of the detector's bias evidence.
    if ModelManager.is_cross_encoder(model_name):
        try:
            return ModelManager.get_relevance_head(model_name)
        except Exception:
            _logger.warning("Could not load the reranker head for attribution",
                            exc_info=True)
            return None
    if not bias_key or "gus-net" not in model_name:
        return None
    from ..bias.gusnet_detector import GusNetDetector, MODEL_REGISTRY
    key = str(bias_key)
    if key not in MODEL_REGISTRY:
        # Aliases: underscore variants, and the ensemble (whose attentions
        # come from model A's trunk).
        key = {"gusnet-ensemble": "gusnet-bert"}.get(key, key.replace("_", "-"))
    if key not in MODEL_REGISTRY:
        return None
    try:
        _tok, model = GusNetDetector._load_model(key, ModelManager.get_device())
        return model
    except Exception:
        _logger.warning(
            "Could not load GUS-Net target model %s - falling back to the "
            "pooled-norm attribution target.", key, exc_info=True)
        return None


def _kl_color(kl: float, thresholds: dict) -> str:
    """Pick a colour for KL divergence using the same 3-band scheme."""
    if kl >= thresholds["kl_very_high"]:
        return "#b91c1c"
    if kl >= thresholds["kl_high"]:
        return "#ff5ca9"
    return "#64748b"


def _render_live_elbow_block(
    live_elbow: Optional[int],
    slider_k: int,
    global_default: int,   # kept for backward-compat; unused now
    is_gpt2: bool,
    n_heads: Optional[int] = None,
) -> str:
    """Render the per-sentence elbow comparison block shown above the
    ablation chart. Shows two values side-by-side (live elbow / slider K)
    and a one-line interpretation of how the user's slider choice
    compares to the elbow for THIS sentence."""
    if live_elbow is None:
        # Two different reasons produce no elbow, and they need different
        # explanations. The elbow is the point where an extra head stops
        # adding impact, so it is only defined once at least two heads have
        # been ablated: with Top-K = 1 there is a single row and nothing to
        # compare against - not a lack of impact.
        if n_heads is not None and n_heads < 2:
            body = (
                'The elbow marks where an extra head stops adding impact, so it '
                f'needs at least two ablated heads. Top-K is set to <b>{slider_k}</b>, '
                'so only one head is shown. Raise Top-K to 2 or more to see where '
                'the cumulative impact levels off.'
            )
        else:
            body = (
                'The elbow is unavailable because every ablated head changed the '
                'representation by essentially zero, so there is no impact curve to '
                'find a plateau on.'
            )
        return (
            '<div style="margin-bottom:14px;padding:10px 14px;text-align:center;'
            'font-size:11px;color:#94a3b8;line-height:1.5;border:1px dashed #e2e8f0;'
            'border-radius:8px;">'
            f'<b>*</b>&nbsp;{body}'
            '</div>'
        )

    def _pill(label: str, value: str, accent: str, tone_bg: str) -> str:
        return (
            f'<div style="display:flex;flex-direction:column;align-items:center;'
            f'background:{tone_bg};padding:8px 16px;border-radius:8px;min-width:90px;'
            f'border:1px solid {accent}33;">'
            f'<span style="font-size:9px;font-weight:700;color:{accent};'
            f'text-transform:uppercase;letter-spacing:0.7px;line-height:1.1;">'
            f'{label}</span>'
            f'<span style="font-family:JetBrains Mono,monospace;font-size:18px;'
            f'font-weight:700;color:{accent};margin-top:2px;">{value}</span>'
            f'</div>'
        )

    diff = live_elbow - slider_k
    if diff == 0:
        note = (
            f"The slider <b>matches</b> this sentence's elbow. "
            f"You are seeing exactly the heads that carry the impact."
        )
    elif diff < 0:
        # Elbow is lower than slider - user is showing more heads than needed.
        excess = -diff
        note = (
            f"The slider shows <b>{excess}</b> more head{'s' if excess > 1 else ''} "
            f"than this sentence needs. Real signal flattens at K={live_elbow}; "
            f"rows {live_elbow + 1}..{slider_k} each contribute &lt;5% of the total."
        )
    else:
        # Elbow is higher than slider - user is missing signal.
        missing = diff
        note = (
            f"The slider is <b>{missing}</b> below this sentence's elbow. "
            f"K={live_elbow} captures the full impact; the slider hides "
            f"rows {slider_k + 1}..{live_elbow} that still matter."
        )

    metric_note = (
        "Elbow computed on <b>KL divergence</b> (the preferred causal metric "
        "for GPT-2; it shows the per-category signal more strongly than "
        "representation_impact)."
        if is_gpt2 else
        "Elbow computed on <b>representation_impact</b>."
    )
    return (
        '<div style="margin-bottom:14px;text-align:center;">'
        '<div style="display:inline-flex;gap:10px;align-items:stretch;">'
        + _pill("Live elbow", str(live_elbow), "#16a34a", "rgba(22,163,74,0.10)")
        + _pill("Slider K", str(slider_k), "#3b82f6", "rgba(59,130,246,0.10)")
        + '</div>'
        + f'<div style="margin-top:8px;font-size:11px;color:#64748b;line-height:1.5;">'
        f'<b>*</b>&nbsp;{note} {metric_note}</div>'
        + '</div>'
    )


def _compute_live_elbow(results_data, marginal_pct: float = 0.05,
                        use_kl: bool = False) -> Optional[int]:
    """Compute the per-sentence Top-K elbow.

    Heuristic identical to ``run_topk_ablation``: rank heads by BAR
    descending, accumulate the per-head impact in that order, then
    return the smallest K beyond which each additional head contributes
    less than ``marginal_pct`` of the K=N total. Returns ``None`` when
    the curve is empty or all impacts are zero.

    ``use_kl=True`` accumulates ``|kl_divergence|`` instead of
    ``|representation_impact|``. For GPT-2 this is the preferred metric:
    the faithfulness calibration (THRESHOLDS_CALIBRATION.md sections 14,
    16 and the §21 mechanism-corrected re-run) shows KL carries the
    per-category causal signal more strongly than representation_impact.
    Falls back to representation_impact per head when KL is unavailable.
    """
    if not results_data:
        return None
    ranked = sorted(results_data, key=lambda r: r.bar_original, reverse=True)
    running = 0.0
    cumulative = []
    for r in ranked:
        if use_kl and getattr(r, "kl_divergence", None) is not None:
            val = abs(r.kl_divergence)
        else:
            val = abs(getattr(r, "representation_impact", 0.0) or 0.0)
        running += val
        cumulative.append(running)
    total = cumulative[-1]
    if total <= 0 or len(cumulative) < 2:
        return None
    for k in range(2, len(cumulative) + 1):
        marginal = cumulative[k - 1] - cumulative[k - 2]
        if marginal < marginal_pct * total:
            return k - 1
    return len(cumulative)


def _impact_color(impact: float, thresholds: dict) -> str:
    """Pick a colour for representation_impact in the ablation table.
    Three bands: dark red (alpha=0.01), pink (alpha=0.05), grey (below)."""
    if impact >= thresholds["very_high"]:
        return "#b91c1c"   # rose-700 (very high impact)
    if impact >= thresholds["high"]:
        return "#ff5ca9"   # pink-500 (high impact)
    return "#64748b"       # slate-500 (within null distribution)


def _faithfulness_section_note(body: str):
    """Mirror of bias_ui.section_note so the panel intro can be gated server-side."""
    return ui.p(
        body,
        style=(
            "font-size: 12px; line-height: 1.5; color: #f8fafc; "
            "margin: 0 0 18px 0; padding: 0 0 10px 0; "
            "border-bottom: 2px solid #ff5ca9; text-align: center;"
        ),
    )


def _faithfulness_subsection_header(title: str, body: str | None = None):
    """Mirror of bias_ui.subsection_header so each header can be gated server-side."""
    nodes = [
        ui.h5(
            title,
            style="margin: 0 0 4px 0; font-size: 14px; font-weight: 700; color: #f8fafc; letter-spacing: 0.2px;",
        )
    ]
    if body:
        nodes.append(
            ui.p(
                body,
                style="margin: 0; font-size: 12px; line-height: 1.5; color: #94a3b8;",
            )
        )
    return ui.div({"style": "margin: 16px 0 6px 0;"}, *nodes)


def register_xai_handlers(
    input, output,
    ablation_results, ablation_results_B, ablation_running,
    ig_results, ig_results_B, ig_running,
    perturbation_results, perturbation_results_B, perturbation_running,
    lrp_results, lrp_results_B, lrp_running,
    active_bias_compare_models, active_bias_compare_prompts,
    bias_results_B_rv,
    bias_results_rv,
    _get_attn_source_mode,
    _get_bias_model_label,
    _resolve_faithfulness_results,
    _bar_default,
):
    """Wire up ablation / IG / perturbation / LRP renderers and exports.

    ``_bar_default`` returns the calibrated BAR cut-off for whatever source is
    active. It must be used for every fallback: the cut-off is weight-specific
    (2.50 BERT, 1.62 MiniLM L-6, 1.81 MiniLM L-12), so a literal 2.50 here
    would silently mark reranker heads as unspecialized.
    """

    def _has_detected_tokens(container_suffix: str = "") -> bool:
        """Whether the detector actually flagged a token on this side.

        The "requires detections" empty state asserts that the detector
        found nothing, so it may only be shown when that is true. A missing
        analysis bundle is a different state entirely: the tokens exist, the
        method simply has not been computed yet.
        """
        res = (bias_results_B_rv.get() if container_suffix == "_B"
               else bias_results_rv.get())
        if not res:
            return False
        if res.get("bias_spans"):
            return True
        return any(lbl.get("is_biased") for lbl in (res.get("token_labels") or []))

    def _empty_or_silent(what: str, container_suffix: str = ""):
        """Empty state for a dependent faithfulness block.

        Explains the dependency only when it is the real reason; otherwise
        renders nothing rather than claiming a detection failure that did
        not happen.
        """
        if _has_detected_tokens(container_suffix):
            return None
        return _requires_detections(what)

    def _selected_head():
        """The (layer, head) selected in the bias toolbar, or None.

        The same hidden selects drive every per-head view, so the four
        cross-method charts highlight whichever head the analyst clicked.
        """
        try:
            return (int(input.bias_attn_layer()), int(input.bias_attn_head()))
        except Exception:
            return None

    def _read_token_sel(input_id: str) -> list:
        try:
            raw = getattr(input, input_id)()
        except Exception:
            return []
        if raw is None or raw == "":
            return []
        if isinstance(raw, (int, str)):
            raw = [raw]
        out = []
        for value in raw:
            try:
                idx = int(value)
            except (TypeError, ValueError):
                continue
            if idx >= 0:
                out.append(idx)
        return out

    def _selected_tokens(container_suffix: str = "") -> list:
        """Token indices selected in the bias section, for this side.

        A and B keep independent selections, so the suffix that already
        identifies the rendered side picks the input to read.

        Exception: source-compare shows ONE prompt with two attention
        sources (Base Encoder vs GUS-Net), so both columns share token
        indices, but a click only marks the clicked side and - unlike
        compare-models, which mirrors A->B in JS - it is not propagated.
        In that mode the two columns' selections are merged, so selecting a
        token highlights both. Compare-prompts is left independent because
        its two prompts do not share indices.
        """
        is_B = container_suffix == "_B"
        own = _read_token_sel(
            "bias_selected_tokens_B" if is_B else "bias_selected_tokens_A")
        try:
            source_compare = (
                not active_bias_compare_models.get()
                and not active_bias_compare_prompts.get()
                and _get_attn_source_mode("bias_attn_source") == "compare"
            )
        except Exception:
            source_compare = False
        if source_compare:
            other = _read_token_sel(
                "bias_selected_tokens_A" if is_B else "bias_selected_tokens_B")
            return list(dict.fromkeys(own + other))
        return own

    # ── Gated panel copy ─────────────────────────────────────────────────
    # The Faithfulness Validation intro note and per-method subsection
    # headers are rendered server-side so they only appear once their
    # corresponding analysis has been computed, instead of showing all the
    # explanatory text up front above empty white plot areas.
    @output
    @render.ui
    def faithfulness_intro_note():
        ready = bool(
            ig_results.get() or ablation_results.get()
            or perturbation_results.get() or lrp_results.get()
        )
        if not ready:
            # Every block in this panel renders only once its own analysis
            # exists, so with nothing computed the panel body is empty and the
            # accordion looks like it refuses to open. Say why instead: with no
            # detected tokens there is nothing for any of these methods to
            # attribute, which is a dependency rather than a failure.
            res = bias_results_rv.get()
            if res is not None and not any(
                lbl.get("is_biased") for lbl in (res.get("token_labels") or [])
            ):
                return ui.HTML(_requires_detections("Faithfulness validation"))
            return None
        if _auditing_reranker():
            return _faithfulness_section_note(
                "This section organizes the internal validation evidence for the reranker audit. "
                "Every method here attributes over the relevance logit, the score the ranking is "
                "built on. It asks whether attention to the tokens GUS-Net flagged is only "
                "visually plausible or whether it aligns with gradient-based attributions, "
                "perturbation tests, and causal interventions on that score."
            )
        return _faithfulness_section_note(
            "This section organizes the internal validation evidence for the bias analysis. "
            "It asks whether attention is only visually plausible or whether it aligns with "
            "gradient-based attributions, perturbation tests, and causal interventions."
        )

    def _auditing_reranker() -> bool:
        """Whether the audited model is the cross-encoder reranker.

        The attribution targets change with it: IG, perturbation and LRP
        attribute over the relevance logit instead of the detector's evidence,
        and ablation reports its effect on that logit. The copy has to follow,
        or the panel describes a decision the model is not making.
        """
        try:
            return _get_attn_source_mode("bias_attn_source") == "audited"
        except Exception:
            return False

    @output
    @render.ui
    def ig_section_header():
        if ig_running.get() or not ig_results.get():
            return None
        if _auditing_reranker():
            return _faithfulness_subsection_header(
                numbered("bias.ig", "Gradient Agreement"),
                "Integrated Gradients is used as the primary attribution baseline, targeting the "
                "reranker's relevance logit (which input tokens push this passage up or down the "
                "ranking). The baseline keeps the query and blanks the passage body, so the "
                "contrast is this query with an empty passage. These outputs show whether heads "
                "that focus on the tokens GUS-Net flagged also align with gradient-based token "
                "importance for the ranking decision.",
            )
        return _faithfulness_subsection_header(
            numbered("bias.ig", "Gradient Agreement"),
            "Integrated Gradients is used as the primary attribution baseline, targeting the "
            "GUS-Net detected-bias evidence (which input tokens drive the bias detections). "
            "These outputs show whether heads that focus on biased tokens also align with "
            "gradient-based token importance for that decision.",
        )

    @output
    @render.ui
    def rank_pills_selector():
        """Standalone 'Rank heads by' pill bar, placed between IG and Causal
        Head Intervention. Gated on ablation results so it only appears once
        the analysis has been computed."""
        if ablation_running.get() or not ablation_results.get():
            return None
        try:
            _rank_by = str(input.bias_ablation_rank_by())
        except Exception:
            _rank_by = "combined"
        _pill_specs = [
            ("combined", "Combined", "all biased", "#ff5ca9", "rgba(255,92,169,0.14)", "#ff5ca933"),
            ("GEN", "GEN", "generalisation", "#f59e0b", "rgba(245,158,11,0.14)", "#f59e0b33"),
            ("UNFAIR", "UNFAIR", "unfair language", "#ef4444", "rgba(239,68,68,0.14)", "#ef444433"),
            ("STEREO", "STEREO", "stereotype", "#a78bfa", "rgba(167,139,250,0.14)", "#a78bfa33"),
        ]
        _pills = ""
        for _val, _label, _sub, _col, _bg, _bd in _pill_specs:
            _active = " active" if _rank_by == _val else ""
            _onclick = (
                "Shiny.setInputValue('bias_ablation_rank_by','" + _val + "',{priority:'event'});"
                "this.parentNode.querySelectorAll('.ablation-pill').forEach(function(p){p.classList.remove('active');});"
                "this.classList.add('active');"
            )
            _pills += (
                f'<div class="ablation-pill{_active}" data-value="{_val}" '
                f'title="BAR_{_val} ranking" '
                f'style="--pill-color:{_col};--pill-bg:{_bg};--pill-border:{_bd};" '
                f'onclick="{_onclick}">'
                f'<span class="ablation-pill-label">{_label}</span>'
                f'<span class="ablation-pill-sub">{_sub}</span>'
                f'</div>'
            )
        return ui.div(
            {"style": (
                "display:flex;justify-content:center;align-items:center;"
                "gap:12px;margin:0 auto;padding:6px 18px;"
                "background:rgba(30,41,59,0.65);border-radius:8px;"
                "border:1px solid rgba(148,163,184,0.12);"
                "backdrop-filter:blur(6px);flex-wrap:wrap;"
                "max-width:fit-content;"
            )},
            ui.HTML(
                '<span style="font-size:10px;font-weight:700;color:#94a3b8;'
                'text-transform:uppercase;letter-spacing:0.7px;white-space:nowrap;">Rank heads by</span>'
                f'<div style="display:inline-flex;gap:8px;align-items:stretch;">{_pills}</div>'
            ),
        )

    @output
    @render.ui
    def ablation_section_header():
        if ablation_running.get() or not ablation_results.get():
            return None
        if _auditing_reranker():
            return _faithfulness_subsection_header(
                numbered("bias.ablation", "Causal Head Intervention"),
                "Head ablation tests whether heads that appear bias-focused actually matter when "
                "removed. Two quantities are reported and they need not agree: Impact and KL "
                "measure how far the internal representation moves, while Δ Score measures how "
                "far the relevance logit moves, which is the decision the ranking is built on. "
                "This is the most directly causal part of the validation panel.",
            )
        return _faithfulness_subsection_header(
            numbered("bias.ablation", "Causal Head Intervention"),
            "Head ablation tests whether heads that appear bias-focused actually change the model "
            "representation when removed. This is the most directly causal part of the validation panel.",
        )

    @output
    @render.ui
    def perturbation_section_header():
        if perturbation_running.get() or not perturbation_results.get():
            return None
        return _faithfulness_subsection_header(
            numbered("bias.perturbation", "Perturbation and Minimality"),
            "Perturbation analysis checks whether token importance is stable under masking or removal. "
            "This helps test whether the model truly depends on the same content that the explanations highlight.",
        )

    @output
    @render.ui
    def lrp_section_header():
        if lrp_running.get() or not lrp_results.get():
            return None
        return _faithfulness_subsection_header(
            numbered("bias.lrp", "Cross-Validation With LRP"),
            "This final block tests convergent validity. If AttnLRP (Achtibat et al., 2024) agrees with "
            "Integrated Gradients, the faithfulness claim becomes more robust than relying on a single "
            "baseline. Transformer-LRP (Chefer et al., 2021) is available as a second option you can switch to.",
        )

    @output
    @render.ui
    @visible_errors("Causal Head Intervention (ablation)")
    def ablation_results_display():
        running = ablation_running.get()
        results_A = ablation_results.get()

        if running or not results_A:
            return None
        
        results_B = ablation_results_B.get()
        res_A_ctx, res_B_ctx, resolved_show_comparison = _resolve_faithfulness_results()
        show_comparison = resolved_show_comparison and results_B

        try: bar_threshold = float(input.bias_bar_threshold())
        except Exception: bar_threshold = _bar_default()

        # Get selected head for highlighting
        selected_head = None
        try:
            sel_l = int(input.bias_attn_layer())
            sel_h = int(input.bias_attn_head())
            selected_head = (sel_l, sel_h)
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

        def _render_ablation_single(results_data, container_suffix=""):
            if not results_data:
                return _empty_or_silent("Causal head intervention", container_suffix)

            # Pick calibrated thresholds from the attention model that
            # produced THESE deltas. The faithfulness context carries the
            # right model_name per column: in source-compare mode "_B" is the
            # GUS-Net trunk (pinthoz/gus-net-*) and "_A" the base encoder; in
            # single mode res_A_ctx already reflects the active source. Base
            # and GUS-Net floors differ (and BERT vs GPT-2 by ~20x), so this
            # must not fall back to the global model selector.
            _ctx = res_B_ctx if container_suffix == "_B" else res_A_ctx
            model_name = (_ctx or {}).get("model_name")
            if not model_name:
                try:
                    model_name = input.model_name() or "bert-base-uncased"
                except Exception:
                    model_name = "bert-base-uncased"
            thresholds = _get_impact_thresholds(model_name)
            is_gpt2 = "gpt2" in model_name.lower()

            # Active head-ranking variant (set by the dropdown above the card).
            try:
                rank_by = str(input.bias_ablation_rank_by())
            except Exception:
                rank_by = "combined"

            # Per-sentence Top-K elbow: smallest K beyond which each
            # additional BAR-ranked head contributes <5% of the K=N total.
            # This is the same heuristic the global calibration uses but
            # computed on the current sentence's data, so the user sees
            # how concentrated the bias signal is HERE vs the corpus
            # average shown by the slider.
            # GPT-2 uses the KL metric for the elbow: it carries the
            # per-category causal signal more strongly than
            # representation_impact (calibration MD §14/§16/§21).
            live_elbow = _compute_live_elbow(results_data, use_kl=is_gpt2)
            try:
                slider_k = int(input.bias_top_k())
            except Exception:
                slider_k = 5
            # Calibrated corpus elbows: BERT K=5 (§11); GPT-2 K=3 - re-run
            # 2026-06-12 with the corrected ablation mechanism (was K=1
            # under the old mechanism, which over-concentrated the impact
            # in the single top head; see MD §21).
            global_default = 3 if is_gpt2 else 5
            elbow_block_html = _render_live_elbow_block(
                live_elbow, slider_k, global_default, is_gpt2,
                n_heads=len(results_data) if results_data else 0,
            )
            # When a per-category ranking is active, say so explicitly: the
            # BAR column below is then BAR_C, not the combined value.
            if rank_by in ("GEN", "UNFAIR", "STEREO"):
                elbow_block_html = (
                    f'<div style="margin-bottom:10px;text-align:center;'
                    f'font-size:11.5px;color:#16a34a;font-weight:600;">'
                    f'Heads ranked by BAR_{rank_by} (category-specific). '
                    f'The BAR column shows BAR_{rank_by} values; sentences '
                    f'without {rank_by} tokens fall back to the combined ranking.'
                    f'</div>'
                ) + elbow_block_html

            fig = create_ablation_impact_chart(results_data, bar_threshold=bar_threshold, selected_head=selected_head)
            c_id = f"ablation-chart-container{container_suffix}"
            chart_html = _deferred_plotly(fig, c_id)

            # A reranker's decision is the relevance logit, so the ablation
            # also reports how far removing the head moves it. The column
            # only appears when there is such a logit: for BERT and GPT-2
            # every value would be N/A.
            has_relevance = any(
                getattr(r, "relevance_delta", None) is not None
                for r in results_data
            )
            # KL is taken over the language-model distribution, and a
            # cross-encoder has no such head, so every cell would read N/A.
            # The column and its thresholds are dropped rather than shown
            # empty, the same way Delta Score is dropped for BERT and GPT-2.
            has_kl = any(
                getattr(r, "kl_divergence", None) is not None
                for r in results_data
            )

            table_rows = []
            for rank, r in enumerate(results_data, 1):
                impact_color = _impact_color(r.representation_impact, thresholds)
                kl_color = (
                    _kl_color(r.kl_divergence, thresholds)
                    if r.kl_divergence is not None else "#64748b"
                )
                kl_cell = f"{r.kl_divergence:.4f}" if r.kl_divergence is not None else "N/A"
                kl_td = (
                    f'<td style="padding:8px 7px;border-bottom:1px solid '
                    f'rgba(226,232,240,0.5);text-align:right;font-family:JetBrains Mono,'
                    f'monospace;font-size:12px;font-weight:700;color:{kl_color};">{kl_cell}</td>'
                ) if has_kl else ""
                specialized = "Yes" if r.bar_original > bar_threshold else "No"
                row_bg = "background:rgba(255,92,169,0.12);" if selected_head and (r.layer, r.head) == selected_head else ""
                rel_cell = ""
                if has_relevance:
                    rel = getattr(r, "relevance_delta", None)
                    if rel is None:
                        rel_txt, rel_color = "N/A", "#94a3b8"
                    else:
                        # Signed on purpose: a head whose removal raises the
                        # score was pushing the passage down, the opposite
                        # reading from one whose removal lowers it.
                        rel_txt = f"{rel:+.3f}"
                        rel_color = "#ff5ca9" if abs(rel) >= 0.1 else "#64748b"
                    rel_cell = (
                        f'<td style="padding:8px 7px;border-bottom:1px solid rgba(226,232,240,0.5);'
                        f'text-align:right;font-family:JetBrains Mono,monospace;font-size:12px;'
                        f'font-weight:700;color:{rel_color};">{rel_txt}</td>'
                    )
                table_rows.append(
                    f'<tr style="{row_bg}">'
                    f'<td style="padding:8px 7px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-size:11px;color:#64748b;">#{rank}</td>'
                    f'<td style="padding:8px 7px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-family:JetBrains Mono,monospace;font-size:12px;font-weight:600;color:#334155;">L{r.layer}</td>'
                    f'<td style="padding:8px 7px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-family:JetBrains Mono,monospace;font-size:12px;font-weight:600;color:#334155;">H{r.head}</td>'
                    f'<td style="padding:8px 7px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:right;font-family:JetBrains Mono,monospace;font-size:13px;font-weight:700;color:{impact_color};">{r.representation_impact:.4f}</td>'
                    f'{kl_td}'
                    f'{rel_cell}'
                    f'<td style="padding:8px 7px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:right;font-family:JetBrains Mono,monospace;font-size:12px;color:#475569;">{r.bar_original:.3f}</td>'
                    f'<td style="padding:8px 7px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-size:11px;">{specialized}</td>'
                    f'</tr>'
                )

            kl_header = (
                '<th style="padding:8px 7px;text-align:right;font-size:10px;font-weight:700;'
                'color:#475569;text-transform:uppercase;letter-spacing:0.2px;">KL Div</th>'
            ) if has_kl else ""

            rel_header = (
                '<th style="padding:8px 7px;text-align:right;font-size:10px;font-weight:700;'
                'color:#475569;text-transform:uppercase;letter-spacing:0.2px;">&Delta; Score</th>'
            ) if has_relevance else ""

            table_html = (
                '<div style="overflow-x:auto;">'
                '<table style="width:100%;border-collapse:collapse;font-size:12px;margin-top:16px;">'
                '<thead>'
                '<tr style="background:linear-gradient(135deg,#f8fafc,#f1f5f9);border-bottom:2px solid #e2e8f0;">'
                '<th style="padding:8px 7px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.2px;">Rank</th>'
                '<th style="padding:8px 7px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.2px;">Layer</th>'
                '<th style="padding:8px 7px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.2px;">Head</th>'
                '<th style="padding:8px 7px;text-align:right;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.2px;">Impact</th>'
                f'{kl_header}'
                f'{rel_header}'
                '<th style="padding:8px 7px;text-align:right;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.2px;">BAR</th>'
                '<th style="padding:8px 7px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.2px;">Specialized</th>'
                '</tr>'
                '</thead>'
                f'<tbody>{"".join(table_rows)}</tbody>'
                '</table>'
                '</div>'
            )

            # Plain-text threshold note (no card) with an asterisk prefix.
            # Same line-height as table text so it reads as a footnote.
            legend_html = (
                f'<div style="margin-top:10px;font-size:11px;color:#64748b;line-height:1.6;text-align:center;">'
                f'<b>*</b>&nbsp;Impact thresholds for <code style="font-family:JetBrains Mono,monospace;'
                f'color:#334155;">{model_name}</code> (empirical permutation null on v9): '
                f'<span style="color:{_impact_color(thresholds["high"], thresholds)};font-weight:700;'
                f'font-family:JetBrains Mono,monospace;">&ge; {thresholds["high"]:.4f}</span> '
                f'high impact (&alpha;=0.05) &middot; '
                f'<span style="color:{_impact_color(thresholds["very_high"], thresholds)};font-weight:700;'
                f'font-family:JetBrains Mono,monospace;">&ge; {thresholds["very_high"]:.4f}</span> '
                f'very high impact (&alpha;=0.01).'
                f'</div>'
                + ("" if not has_kl else
                   f'<div style="margin-top:4px;font-size:11px;color:#64748b;line-height:1.6;text-align:center;">'
                   f'<b>*</b>&nbsp;KL divergence thresholds (scale-invariant alternative): '
                   f'<span style="color:{_kl_color(thresholds["kl_high"], thresholds)};font-weight:700;'
                   f'font-family:JetBrains Mono,monospace;">&ge; {thresholds["kl_high"]:.4f}</span> '
                   f'high (&alpha;=0.05) &middot; '
                   f'<span style="color:{_kl_color(thresholds["kl_very_high"], thresholds)};font-weight:700;'
                   f'font-family:JetBrains Mono,monospace;">&ge; {thresholds["kl_very_high"]:.4f}</span> '
                   f'very high (&alpha;=0.01).'
                   f'</div>')
            )
            if has_relevance:
                legend_html += (
                    '<div style="margin-top:4px;font-size:11px;color:#64748b;line-height:1.6;text-align:center;">'
                    '<b>*</b>&nbsp;<b>&Delta; Score</b> is the change in the reranker&rsquo;s relevance '
                    'logit when the head is zeroed (ablated &minus; original). '
                    + ('Impact and KL measure the representation' if has_kl
                       else 'Impact measures the representation') +
                    '; &Delta; Score measures the decision the ranking is built on, so the '
                    'two orderings need not agree.'
                    '</div>'
                )
            warning_html = ""
            if is_gpt2 and rank_by == "combined":
                # Numbers from the 2026-06-12 re-calibration with the
                # corrected head-ablation mechanism (MD §16 addendum / §21).
                warning_html = (
                    '<div style="margin-top:8px;font-size:11px;color:#78350f;line-height:1.6;text-align:center;">'
                    '<b>*</b>&nbsp;<b>Caveat for GPT-2:</b> the combined BAR ranking is only '
                    'marginally faithful (5.9 % &gt; &alpha;=0.05 under '
                    '<code style="font-family:JetBrains Mono,monospace;color:#78350f;">'
                    'representation_impact</code>, 6.6 % under '
                    '<code style="font-family:JetBrains Mono,monospace;color:#78350f;">KL</code>) '
                    'because it mixes incompatible category signals. The per-category rankings '
                    'are where the causal signal lives: <b>BAR_UNFAIR 11.4 %</b> and '
                    '<b>BAR_STEREO 12.8 %</b> under KL (8.6 % / 10.1 % under representation_impact), '
                    'with BAR_GEN at chance (5.5 %). For single-head causal claims in GPT-2: '
                    'switch the <b>Rank heads by</b> selector above to a per-category ranking '
                    '(BAR_C) and prefer the KL Div column, which shows the signal more strongly.'
                    '</div>'
                )
            elif is_gpt2:
                warning_html = (
                    '<div style="margin-top:8px;font-size:11px;color:#166534;line-height:1.6;text-align:center;">'
                    f'<b>*</b>&nbsp;You are using the <b>BAR_{rank_by}</b> per-category ranking, the '
                    'recommended setup for GPT-2 single-head causal claims. '
                    + ('Prefer the <b>KL Div</b> column: both metrics show the per-category '
                       'signal, but KL shows it more strongly (UNFAIR 11.4 % / STEREO 12.8 % '
                       'vs 8.6 % / 10.1 % under representation_impact).' if has_kl else
                       'The KL comparison behind this advice needs a language head, which '
                       'the audited model does not have, so read the Impact column.')
                    + '</div>'
                )

            return ui.div(
                ui.HTML(elbow_block_html),
                ui.HTML(chart_html),
                ui.HTML(table_html),
                ui.HTML(legend_html),
                ui.HTML(warning_html) if warning_html else None,
            )

        faith_src = _get_attn_source_mode("bias_attn_source")
        _faith_label = _attn_source_label(faith_src)
        _faith_badge = _source_badge_html(_faith_label) if faith_src != "compare" else ""

        header_args = (
            numbered("bias.ablation_results", f"Head Ablation Results{_faith_badge}"),
            "Causal test: zero out each head's output and measure how much the model's representation changes.",
            f"<span style='{_TH}'>Method: Head Ablation (Michel et al., 2019)</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
            f"<span>Zero out one head at a time and measure output change to assess causal importance</span></div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Metrics</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
            f"<span><span style='{_TBB}'>Impact</span>&nbsp;<span style='{_TC}'>1 − cos_sim(H_orig, H_ablated)</span>"
            f"&nbsp;with 0 meaning no effect and 1 meaning complete change</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>●</span>"
            f"<span><span style='{_TBP}'>KL Div</span>&nbsp;<span style='{_TC}'>KL(P_orig ‖ P_ablated)</span>"
            f"&nbsp;capturing the shift in output distribution</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#ff5ca9;'>●</span>"
            f"<span><span style='{_TBR}'>Δ Score</span>&nbsp;<span style='{_TC}'>logit_ablated − logit_orig</span>"
            f"&nbsp;for rerankers only: the effect on the relevance decision rather than on the "
            f"representation. Shown as a column when a reranker is the audited model.</span></div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Faithfulness patterns</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>●</span>"
            f"<span><span style='{_TBG}'>High BAR + High Impact</span>&nbsp;True mechanism: specialized <b>and</b> causal</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#f59e0b;'>●</span>"
            f"<span><span style='{_TBA}'>High BAR + Low Impact</span>&nbsp;Epiphenomenon: attends to bias but does not drive the output</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
            f"<span><span style='{_TBB}'>Low BAR + High Impact</span>&nbsp;General head: influential but not bias-specific</span></div>"
            f"<hr style='{_TS}'>"
            f"<div style='{_TN}'>Ablation is useful, but not sufficient on its own. Cross-reference it with Integrated Gradients for convergent validity.</div>"
        )

        if show_comparison:
            src_mode = _get_attn_source_mode("bias_attn_source")
            if src_mode == "compare":
                lbl_A, lbl_B = "Base Encoder", "GUS-Net"
            elif active_bias_compare_prompts.get():
                lbl_A, lbl_B = "Prompt A", "Prompt B"
            else:
                lbl_A, lbl_B = "Model A", "Model B"
            h_A = (numbered("bias.ablation_results", f"Head Ablation Results{_source_badge_html(lbl_A)}"), header_args[1], header_args[2])
            h_B = (numbered("bias.ablation_results", f"Head Ablation Results{_source_badge_html(lbl_B)}"), header_args[1], header_args[2])
            return ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(_render_ablation_single(results_A, "_A"), *h_A,
                           style="border: 2px solid #3b82f6; height: 100%;",
                           controls=[
                               ui.download_button("export_ablation_csv", "CSV", style=_BTN_STYLE_CSV),
                               ui.tags.button("PNG", onclick="downloadPlotlyPNG('ablation-chart-container_A', 'ablation_impact_A.png')", style=_BTN_STYLE_PNG),
                           ]),
                _wrap_card(_render_ablation_single(results_B, "_B"), *h_B,
                           style="border: 2px solid #ff5ca9; height: 100%;",
                           controls=[
                               ui.download_button("export_ablation_csv_B", "CSV", style=_BTN_STYLE_CSV),
                               ui.tags.button("PNG", onclick="downloadPlotlyPNG('ablation-chart-container_B', 'ablation_impact_B.png')", style=_BTN_STYLE_PNG),
                           ]),
            )

        return _wrap_card(
            _render_ablation_single(results_A),
            *header_args,
            controls=[
                ui.download_button("export_ablation_csv", "CSV", style=_BTN_STYLE_CSV),
                ui.tags.button("PNG", onclick="downloadPlotlyPNG('ablation-chart-container', 'ablation_impact.png')", style=_BTN_STYLE_PNG),
            ],
        )

    @render.download(filename="ablation_results.csv")
    def export_ablation_csv():
        results = ablation_results.get()
        if not results:
            yield "No ablation data"; return
        yield _csv_ablation_fn(results)

    @render.download(filename="ablation_results_B.csv")
    def export_ablation_csv_B():
        results = ablation_results_B.get()
        if not results:
            yield "No ablation data"; return
        yield _csv_ablation_fn(results)

    # ── Integrated Gradients handlers ─────────────────────────────────

    @reactive.effect
    async def compute_ig():
        """Automatically run IG correlation when bias analysis is complete."""
        res_A, res_B, show_comparison = _resolve_faithfulness_results()
        if not res_A:
            return

        ig_running.set(True)
        ig_results.set(None)
        ig_results_B.set(None)

        try:
            # Helper for single computation config
            def _prepare_ig_args(r):
                text = r["text"]
                attentions = r.get("attentions")
                metrics = r.get("attention_metrics", [])
                if not attentions or not metrics: return None

                model_name = r.get("model_name", "bert-base-uncased")
                is_g = "gpt2" in model_name
                tokenizer, encoder_model, _ = ModelManager.get_model(model_name)
                target_model = _resolve_bias_target_model(r)

                # The bias-evidence target sums sigmoids, which saturate:
                # the IG path integral needs more steps to converge there
                # (measured residual at 30 steps ≈ 68%, at 64 ≈ 3%).
                n_steps = 64 if target_model is not None else 30
                return (encoder_model, tokenizer, text, list(attentions),
                        metrics, is_g, n_steps, target_model)

            args_A = _prepare_ig_args(res_A)

            args_B = _prepare_ig_args(res_B) if show_comparison and res_B else None
            
            loop = asyncio.get_running_loop()
            # Use max_workers=1 to prevent OOM/concurrency issues with heavy IG computation
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut_A = None
                if args_A:
                    fut_A = loop.run_in_executor(
                        pool,
                        batch_compute_ig_correlation,
                        *args_A
                    )
                
                fut_B = None
                if args_B:
                    fut_B = loop.run_in_executor(
                        pool,
                        batch_compute_ig_correlation,
                        *args_B
                    )
                
                if fut_A:
                    res_val_A = await fut_A
                    ig_results.set(res_val_A)
                
                if fut_B:
                    res_val_B = await fut_B
                    ig_results_B.set(res_val_B)

        except Exception:
            _logger.exception("IG error")
        finally:
            ig_running.set(False)

    @output
    @render.ui
    def ig_results_display():
        try:
            return _ig_results_display_impl()
        except Exception as e:
            _logger.exception("Error rendering IG results")
            return ui.div(f"Error rendering IG results: {e}", style="color:red; padding:10px; border:1px solid red;")

    def _ig_results_display_impl():
        running = ig_running.get()
        bundle_A = ig_results.get()

        if running or not bundle_A:
            return None
            
        bundle_B = ig_results_B.get()
        res_A_ctx, res_B_ctx, resolved_show_comparison = _resolve_faithfulness_results()
        show_comparison = resolved_show_comparison and bundle_B

        try: bar_threshold = float(input.bias_bar_threshold())
        except Exception: bar_threshold = _bar_default()

        # Get selected head/layer for highlighting
        selected_head = None
        selected_layer = None
        try:
            sel_l = int(input.bias_attn_layer())
            sel_h = int(input.bias_attn_head())
            selected_head = (sel_l, sel_h)
            selected_layer = sel_l
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

        try: top_k = int(input.bias_top_k())
        except Exception: top_k = 5

        # Multiplicity mode from the floating toolbar (shared with the
        # head-survival and StereoSet cards)
        try: correction = str(input.bias_correction() or "fdr").lower()
        except Exception: correction = "fdr"
        try: alpha = float(input.bias_alpha())
        except Exception: alpha = 0.05

        def _render_ig_single(bundle, container_suffix="", context_results=None):
            if not bundle:
                return _empty_or_silent(
                    "Gradient agreement (Integrated Gradients)", container_suffix)
            
            # Unpack bundle
            if isinstance(bundle, IGAnalysisBundle):
                results = bundle.correlations
                token_attrs = bundle.token_attributions
                tokens = bundle.tokens
            else:
                results = bundle
                token_attrs = None
                tokens = None
            
            # ── Chart 1: Correlation heatmap + BAR scatter ──
            # Vertical stack in compare mode to save horizontal space
            fig1 = create_ig_correlation_chart_v2(
                results, 
                bar_threshold=bar_threshold, 
                selected_head=selected_head,
                is_vertical=show_comparison
            )
            # Adjust container height based on layout
            chart1_height = "800px" if show_comparison else "450px"
            cid1 = f"ig-chart-container{container_suffix}"
            cid2 = f"ig-token-chart-container{container_suffix}"
            cid3 = f"ig-dist-chart-container{container_suffix}"
            cid4 = f"ig-layer-chart-container{container_suffix}"

            chart1_html = _deferred_plotly(fig1, cid1, height=chart1_height)

            # ── Chart 2: Token-level IG vs Attention comparison ──
            chart2_html = ""
            attentions = None
            if context_results and context_results.get("attentions"):
                attentions = context_results["attentions"]
            elif not show_comparison:
                 attentions = res_A_ctx.get("attentions") if res_A_ctx else None

            if token_attrs is not None and tokens and attentions:
                top_bar_heads = sorted(results, key=lambda r: r.bar_original, reverse=True)[:3]
                try:
                    fig2 = create_ig_token_comparison_chart(
                        tokens, token_attrs, list(attentions), top_bar_heads,
                        selected_token_idx=_selected_tokens(container_suffix),
                    )
                    _token_csv_id = "export_ig_token_comparison_csv_B" if container_suffix == "_B" else "export_ig_token_comparison_csv"
                    csv_btn = ui.download_button(_token_csv_id, "CSV", style=_BTN_STYLE_CSV)
                    
                    chart2_html = _chart_with_png_btn(
                        _deferred_plotly(fig2, cid2, height="400px"),
                        cid2, 
                        f"ig_token_comparison{container_suffix}",
                        controls=[str(csv_btn)]
                    )
                except Exception as e:
                     chart2_html = f"<div>Error generating token chart: {e}</div>"

            # ── Chart 3: Distribution violin ──
            fig3 = create_ig_distribution_chart(results, bar_threshold=bar_threshold, selected_head=selected_head)
            chart3_html = (
                f'<div>'
                f'<div style="display:flex;justify-content:flex-end;margin-bottom:2px;">'
                f'<button onclick="downloadPlotlyPNG(\'{cid3}\', \'ig_distribution{container_suffix}.png\')" style="{_BTN_STYLE_PNG}">PNG</button>'
                f'</div>'
                + _deferred_plotly(fig3, cid3)
                + '</div>'
            )

            # ── Chart 4: Layer-wise mean faithfulness ──
            fig4 = create_ig_layer_summary_chart(results, selected_layer=selected_layer)
            chart4_html = (
                f'<div>'
                f'<div style="display:flex;justify-content:flex-end;margin-bottom:2px;">'
                f'<button onclick="downloadPlotlyPNG(\'{cid4}\', \'ig_layer_summary{container_suffix}.png\')" style="{_BTN_STYLE_PNG}">PNG</button>'
                f'</div>'
                + _deferred_plotly(fig4, cid4)
                + '</div>'
            )

            # ── Summary stats ──
            # Significance follows the toolbar correction/α controls
            # (default BH-FDR): with ~144 heads, ~α·144 raw p<α hits are
            # expected by chance, so raw counts overstate.
            def _q(r):
                return getattr(r, "spearman_qvalue", None)
            has_q = all(_q(r) is not None for r in results)
            m = len(results)

            def _is_significant(r):
                if correction == "bonferroni":
                    return r.spearman_pvalue * m < alpha
                if correction == "none" or not has_q:
                    return r.spearman_pvalue < alpha
                return _q(r) < alpha

            sig_results = [r for r in results if _is_significant(r)]
            n_raw_sig = sum(1 for r in results if r.spearman_pvalue < alpha)
            raw_note = (f"raw p&lt;{alpha:g}: {n_raw_sig} "
                        f"(≈{alpha * m:.0f} expected by chance)")
            if correction == "bonferroni":
                sig_label = f"Significant (Bonferroni, α={alpha:g})"
                sig_note = raw_note
            elif correction == "none":
                sig_label = f"Significant (raw p&lt;{alpha:g}, uncorrected)"
                sig_note = (f"≈{alpha * m:.0f} expected by chance - "
                            f"switch the toolbar to FDR or Bonf")
            elif has_q:
                sig_label = f"Significant (FDR q&lt;{alpha:g})"
                sig_note = raw_note
            else:
                sig_label = f"Significant (raw p&lt;{alpha:g}, uncorrected)"
                sig_note = "no FDR data - re-run the analysis"
            mean_rho = np.mean([r.spearman_rho for r in results])
            n_positive = sum(1 for r in sig_results if r.spearman_rho > 0)
            n_negative = sum(1 for r in sig_results if r.spearman_rho < 0)

            summary_html = (
                f'<div style="display:flex;gap:16px;margin-top:16px;flex-wrap:wrap;">'
                f'<div style="flex:1;min-width:120px;padding:12px;background:rgba(37,99,235,0.06);border:1px solid rgba(37,99,235,0.15);border-radius:8px;text-align:center;">'
                f'<div style="font-size:20px;font-weight:700;color:#2563eb;font-family:JetBrains Mono,monospace;">{mean_rho:.3f}</div>'
                f'<div style="font-size:10px;color:#64748b;margin-top:4px;">Mean Spearman ρ</div></div>'
                f'<div style="flex:1;min-width:120px;padding:12px;background:rgba(34,197,94,0.06);border:1px solid rgba(34,197,94,0.15);border-radius:8px;text-align:center;">'
                f'<div style="font-size:20px;font-weight:700;color:#22c55e;font-family:JetBrains Mono,monospace;">{len(sig_results)}/{len(results)}</div>'
                f'<div style="font-size:10px;color:#64748b;margin-top:4px;">{sig_label}</div>'
                f'<div style="font-size:9px;color:#94a3b8;margin-top:2px;">{sig_note}</div></div>'
                f'<div style="flex:1;min-width:120px;padding:12px;background:rgba(245,158,11,0.06);border:1px solid rgba(245,158,11,0.15);border-radius:8px;text-align:center;">'
                f'<div style="font-size:20px;font-weight:700;color:#f59e0b;font-family:JetBrains Mono,monospace;">{n_positive}+ / {n_negative}-</div>'
                f'<div style="font-size:10px;color:#64748b;margin-top:4px;">Positive / Negative</div></div>'
                f'</div>'
            )

            # ── Attribution-target + IG-completeness transparency line ──
            # (see integrated_gradients module docstring: faithfulness is
            # only defined relative to a prediction)
            _target = getattr(bundle, "target", None) if isinstance(bundle, IGAnalysisBundle) else None
            _delta = getattr(bundle, "convergence_delta", None) if isinstance(bundle, IGAnalysisBundle) else None
            if _target == "relevance-logit":
                _t_html = ('<span style="color:#7c3aed;font-weight:600;">reranker relevance logit</span> '
                           '(attributions explain the query-passage ranking score)')
            elif _target == "gusnet-bias-logits":
                _t_html = ('<span style="color:#16a34a;font-weight:600;">GUS-Net bias logits</span> '
                           '(attributions explain the detected-bias evidence)')
            elif _target == "pooled-norm":
                _t_html = ('<span style="color:#d97706;font-weight:600;">pooled-norm (legacy fallback)</span> '
                           '- a geometric quantity, not a model decision; agreement here does '
                           'NOT validate the bias explanations')
            else:
                _t_html = None
            if _t_html is not None:
                _d_html = ""
                if _delta is not None:
                    _d_color = "#dc2626" if _delta > 0.05 else "#64748b"
                    _d_html = (f' &middot; IG completeness residual: '
                               f'<span style="color:{_d_color};font-weight:600;">{_delta * 100:.1f}%</span>'
                               + (' (&gt;5% even after automatic step escalation '
                                  '- treat attribution rankings as approximate)' if _delta > 0.05 else ''))
                summary_html += (
                    f'<div style="font-size:10.5px;color:#94a3b8;margin-top:8px;text-align:center;">'
                    f'Attribution target: {_t_html}{_d_html}</div>'
                )

            # ── Top-K table ──
            top_heads = sorted(results, key=lambda r: abs(r.spearman_rho), reverse=True)[:top_k]
            table_rows = []
            for rank, r in enumerate(top_heads, 1):
                rho_color, rho_label = _rho_color_and_label(r.spearman_rho)
                r_q = _q(r)
                # Star = significant under the toolbar correction/α (falls
                # back to raw p for stale bundles without q-values).
                _is_sig = _is_significant(r)
                sig_badge = '<span style="color:#22c55e;font-weight:600;">★</span>' if _is_sig else ""
                q_cell = f"{r_q:.4f}" if r_q is not None else "-"
                specialized = "Yes" if r.bar_original > bar_threshold else "No"
                row_bg = "background:rgba(255,92,169,0.12);" if selected_head and (r.layer, r.head) == selected_head else ""
                table_rows.append(
                    f'<tr style="{row_bg}">'
                    f'<td style="padding:8px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-size:11px;color:#64748b;">#{rank}</td>'
                    f'<td style="padding:8px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-family:JetBrains Mono,monospace;font-size:12px;font-weight:600;color:#334155;">L{r.layer}</td>'
                    f'<td style="padding:8px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-family:JetBrains Mono,monospace;font-size:12px;font-weight:600;color:#334155;">H{r.head}</td>'
                    f'<td style="padding:8px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:right;font-family:JetBrains Mono,monospace;font-size:13px;font-weight:700;color:{rho_color};">{r.spearman_rho:.3f}{sig_badge}'
                    f'<span style="font-size:9px;font-weight:600;color:{rho_color};opacity:0.75;margin-left:6px;text-transform:uppercase;letter-spacing:0.4px;">{rho_label}</span></td>'
                    f'<td style="padding:8px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:right;font-family:JetBrains Mono,monospace;font-size:12px;color:#475569;">{r.spearman_pvalue:.4f}</td>'
                    f'<td style="padding:8px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:right;font-family:JetBrains Mono,monospace;font-size:12px;color:#475569;">{q_cell}</td>'
                    f'<td style="padding:8px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:right;font-family:JetBrains Mono,monospace;font-size:12px;color:#475569;">{r.bar_original:.3f}</td>'
                    f'<td style="padding:8px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-size:11px;">{specialized}</td>'
                    f'</tr>'
                )

            # In compare mode the card is half width and the eight columns
            # do not fit: keep the cells on one line and let the wrapper
            # scroll sideways instead of clipping the last columns.
            table_html = (
                '<div style="overflow-x:auto;max-width:100%;">'
                '<table style="width:100%;border-collapse:collapse;font-size:12px;margin-top:16px;white-space:nowrap;">'
                '<thead>'
                '<tr style="background:linear-gradient(135deg,#f8fafc,#f1f5f9);border-bottom:2px solid #e2e8f0;">'
                '<th style="padding:8px 12px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Rank</th>'
                '<th style="padding:8px 12px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Layer</th>'
                '<th style="padding:8px 12px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Head</th>'
                '<th style="padding:8px 12px;text-align:right;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Spearman ρ</th>'
                '<th style="padding:8px 12px;text-align:right;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">p-value</th>'
                '<th style="padding:8px 12px;text-align:right;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">q (FDR)</th>'
                '<th style="padding:8px 12px;text-align:right;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">BAR</th>'
                '<th style="padding:8px 12px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Specialized</th>'
                '</tr>'
                '</thead>'
                f'<tbody>{"".join(table_rows)}</tbody>'
                '</table>'
                '</div>'
            )
            
            # Cohen (1988) magnitude bands legend + significance star key.
            # Visual: small label above + four flex pills (each is the band
            # value over the band name) + a thin footnote line.
            def _pill(bg_alpha_color: str, text_color: str, value: str, label: str) -> str:
                return (
                    f'<div style="display:flex;flex-direction:column;align-items:center;'
                    f'background:{bg_alpha_color};padding:6px 14px;border-radius:8px;'
                    f'min-width:74px;border:1px solid {text_color}33;">'
                    f'<span style="font-family:JetBrains Mono,monospace;font-size:11px;'
                    f'font-weight:700;color:{text_color};line-height:1.1;">{value}</span>'
                    f'<span style="font-size:9px;font-weight:600;color:{text_color};'
                    f'opacity:0.85;text-transform:uppercase;letter-spacing:0.6px;'
                    f'margin-top:3px;">{label}</span>'
                    f'</div>'
                )
            rho_legend_html = (
                '<div style="margin-top:14px;text-align:center;">'
                # Header label
                '<div style="font-size:10px;font-weight:700;color:#94a3b8;'
                'text-transform:uppercase;letter-spacing:0.7px;margin-bottom:8px;">'
                '|&rho;| magnitude bands &middot; Cohen (1988)'
                '</div>'
                # Pills row
                '<div style="display:inline-flex;gap:8px;align-items:stretch;">'
                + _pill("rgba(147,197,253,0.12)", "#93c5fd", "&lt; 0.3", "weak")
                + _pill("rgba(96,165,250,0.14)", "#60a5fa", "0.3 - 0.5", "moderate")
                + _pill("rgba(37,99,235,0.16)", "#2563eb", "0.5 - 0.7", "strong")
                + _pill("rgba(29,78,216,0.18)", "#1d4ed8", "&ge; 0.7", "very strong")
                + '</div>'
                # Footnote
                '<div style="font-size:10.5px;color:#94a3b8;line-height:1.5;'
                'margin-top:8px;font-style:italic;">'
                'Negative correlations use the same magnitude bands in red. '
                '<span style="color:#22c55e;font-style:normal;font-weight:700;">&#9733;</span> '
                + (
                    f'marks rows significant under Bonferroni (p&middot;{m} &lt; {alpha:g});'
                    if correction == "bonferroni" else
                    f'marks rows with raw p &lt; {alpha:g} (uncorrected);'
                    if (correction == "none" or not has_q) else
                    f'marks rows significant after Benjamini-Hochberg FDR correction (q &lt; {alpha:g});'
                )
                + f' with one test per head, ~{alpha * 100:g}% of heads clear raw p &lt; {alpha:g} by chance alone.'
                '</div>'
                '</div>'
            )

            sections = [
                ui.HTML(chart1_html),
                ui.HTML(summary_html),
                ui.HTML(table_html),
                ui.HTML(rho_legend_html),
            ]

            if chart2_html:
                sections.append(ui.HTML('<div style="margin:24px 0 16px;"></div>'))
                sections.append(ui.HTML(chart2_html))

            sections.append(ui.HTML('<div style="margin:24px 0 16px;"></div>'))
            sections.append(ui.HTML(
                f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">'
                f'{chart3_html}{chart4_html}'
                f'</div>'
            ))

            # ── Chart 5: Top-K Overlap (IG vs Attention) ──
            if isinstance(bundle, IGAnalysisBundle) and bundle.topk_overlaps:
                topk_fig = create_topk_overlap_chart(
                    bundle.topk_overlaps, bar_threshold=bar_threshold,
                    selected_head=selected_head,
                )
                cid5 = f"ig-topk-chart-container{container_suffix}"
                topk_html = _chart_with_png_btn(
                    _deferred_plotly(topk_fig, cid5),
                    cid5, f"ig_topk_overlap{container_suffix}"
                )
                _topk_tooltip = (
                    f"<span style='{_TH}'>What is Top-K Overlap?</span>"
                    f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
                    f"<span>Measures whether the top-K tokens ranked as most important by <b>Integrated Gradients</b> coincide with the top-K tokens ranked by <b>attention weight</b>, per head</span></div>"
                    f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
                    f"<span>If IG and attention agree on which tokens matter most, attention is more likely to be a faithful proxy for the model's reasoning</span></div>"
                    f"<hr style='{_TS}'/>"
                    f"<span style='{_TH}'>Metrics</span>"
                    f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>▪</span>"
                    f"<span><span style='{_TBP}'>Jaccard</span> |IG∩Attn| / |IG∪Attn| for the top-K sets. Range [0, 1]. 1 = perfect overlap, 0 = no overlap.</span></div>"
                    f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>▪</span>"
                    f"<span><span style='{_TBB}'>RBO (p=0.9)</span> Rank-Biased Overlap (Webber et al., 2010), which accounts for rank order. Top-ranked tokens contribute more. Range [0, 1].</span></div>"
                    f"<hr style='{_TS}'/>"
                    f"<span style='{_TH}'>Heatmap reading</span>"
                    f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>▪</span>"
                    f"<span>Each cell = one (layer, head). Colour = Jaccard score. Darker = more overlap with IG.</span></div>"
                    f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>▪</span>"
                    f"<span>Scatter on the right: Jaccard vs BAR (attention specialization). Heads above the trend line are more faithful than their specialization alone would predict.</span></div>"
                    f"<hr style='{_TS}'/>"
                    f"<div style='{_TN}'>K is set to 5 by default. A mean Jaccard &gt; 0.4 across heads suggests attention is a reasonable proxy for token importance (display heuristic, not a calibrated threshold).</div>"
                )
                _topk_section_html = (
                    f'<div style="display:flex;align-items:center;gap:6px;margin-bottom:10px;">'
                    f'<span style="font-size:11px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">{numbered("bias.ig_topk", "Top-K Token Overlap (IG vs Attention)")}</span>'
                    f'<div class="info-tooltip-wrapper">'
                    f'<span class="info-tooltip-icon">i</span>'
                    f'<div class="info-tooltip-content">{_topk_tooltip}</div>'
                    f'</div></div>'
                )
                sections.append(ui.HTML('<hr style="border-color:rgba(100,116,139,0.15);margin:24px 0 16px;">'))
                sections.append(ui.HTML(_topk_section_html))
                sections.append(ui.HTML(topk_html))

                # Summary stats for top-K
                mean_jaccard = np.mean([r.jaccard for r in bundle.topk_overlaps])
                mean_rbo = np.mean([r.rank_biased_overlap for r in bundle.topk_overlaps])
                topk_summary = (
                    f'<div style="display:flex;gap:16px;margin-top:12px;flex-wrap:wrap;">'
                    f'<div style="flex:1;min-width:120px;padding:12px;background:rgba(29,78,216,0.06);border:1px solid rgba(29,78,216,0.15);border-radius:8px;text-align:center;">'
                    f'<div style="font-size:20px;font-weight:700;color:#1d4ed8;font-family:JetBrains Mono,monospace;">{mean_jaccard:.3f}</div>'
                    f'<div style="font-size:10px;color:#64748b;margin-top:4px;">Mean Jaccard</div></div>'
                    f'<div style="flex:1;min-width:120px;padding:12px;background:rgba(139,92,246,0.06);border:1px solid rgba(139,92,246,0.15);border-radius:8px;text-align:center;">'
                    f'<div style="font-size:20px;font-weight:700;color:#8b5cf6;font-family:JetBrains Mono,monospace;">{mean_rbo:.3f}</div>'
                    f'<div style="font-size:10px;color:#64748b;margin-top:4px;">Mean RBO (p=0.9)</div></div>'
                    f'</div>'
                )
                sections.append(ui.HTML(topk_summary))

            return ui.div(*sections)

        faith_src = _get_attn_source_mode("bias_attn_source")
        _faith_label = _attn_source_label(faith_src)
        _ig_faith_badge = _source_badge_html(_faith_label) if faith_src != "compare" else ""

        # The target and the baseline both change with the audited model,
        # so the method tooltip has to follow or it describes a decision
        # the model is not making.
        if _auditing_reranker():
            _ig_setup_html = (
                "Steps=64 &middot; Baseline = the query with the passage body "
                "blanked, so the contrast is this query with an empty passage "
                "&middot; via Captum LayerIntegratedGradients")
            _ig_target_html = (
                "Target F = the reranker's relevance logit - attributions answer "
                "<i>which input tokens push this passage up or down the ranking</i>.")
        else:
            _ig_setup_html = (
                "Steps=64 (bias target; 30 for the pooled-norm fallback) &middot; "
                "Baseline=[PAD] (BERT) / &lt;|endoftext|&gt; (GPT-2) &middot; "
                "via Captum LayerIntegratedGradients")
            _ig_target_html = (
                "Target F = GUS-Net detected-bias evidence (&Sigma; sigmoid of the "
                "bias-label logits) - attributions answer <i>which input tokens "
                "drive the bias detections</i>. Falls back to the pooled hidden-state "
                "norm (labelled under the summary cards) only when the GUS-Net head "
                "is unavailable or the attention source is the base encoder.")

        header_args = (
            numbered("bias.ig_attention", f"Attention vs Integrated Gradients{_ig_faith_badge}"),
            "Faithfulness test: do attention weights agree with gradient-based token importance?",
            f"<span style='{_TH}'>Method: Integrated Gradients (Sundararajan et al., 2017)</span>"
            f"<div style='{_TR};font-family:JetBrains Mono,monospace;font-size:10px;color:#e2e8f0;'>"
            f"IG(x) = (x−x′) × ∫₀¹ ∂F/∂x dα</div>"
            f"<div style='{_TN}; margin-bottom:4px;'>{_ig_setup_html}</div>"
            f"<div style='{_TN}; margin-bottom:4px;'>{_ig_target_html}</div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Faithfulness metric: Spearman ρ(IG, Attention)</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>●</span>"
            f"<span><span style='{_TBG}'>ρ &gt; 0</span>&nbsp;attention aligns with gradient importance, which suggests a <b>faithful</b> signal</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#ef4444;'>●</span>"
            f"<span><span style='{_TBR}'>ρ &lt; 0</span>&nbsp;attention focuses on tokens gradients ignore</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#f59e0b;'>●</span>"
            f"<span><span style='{_TBA}'>★ marker</span>&nbsp;significant under the correction and α selected in the "
            f"floating toolbar (default BH-FDR, q &lt; 0.05) - raw p&lt;0.05 over ~144 heads includes ≈7 chance hits</span></div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Sub-charts</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>▶</span>"
            f"<span><b>Faithfulness by Specialization</b>: is high BAR correlated with high ρ?</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>▶</span>"
            f"<span><b>Layer-wise Faithfulness</b>: does faithfulness vary with depth?</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>▶</span>"
            f"<span><b>Top-K Overlap</b>: Jaccard + RBO on the top-K most important tokens</span></div>"
        )

        if show_comparison:
            # Determine labels for each side
            src_mode = _get_attn_source_mode("bias_attn_source")
            if src_mode == "compare":
                # Source compare: A = Base Encoder, B = GUS-Net
                label_A = "Base Encoder"
                label_B = "GUS-Net"
            elif active_bias_compare_prompts.get():
                label_A = "Prompt A"
                label_B = "Prompt B"
            else:
                label_A = "Model A"
                label_B = "Model B"
            header_A = (
                numbered("bias.ig_attention", f"Attention vs Integrated Gradients{_source_badge_html(label_A)}"),
                header_args[1], header_args[2],
            )
            header_B = (
                numbered("bias.ig_attention", f"Attention vs Integrated Gradients{_source_badge_html(label_B)}"),
                header_args[1], header_args[2],
            )
            # minmax(0, 1fr): a plain 1fr track grows to fit the table's
            # nowrap width, which defeats the table's own horizontal scroll.
            return ui.div(
                {"style": "display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 24px;"},
                _wrap_card(_render_ig_single(bundle_A, "_A", res_A_ctx), *header_A,
                           style="border: 2px solid #3b82f6; height: 100%;",
                            controls=[
                                ui.download_button("export_ig_csv", "CSV", style=_BTN_STYLE_CSV),
                                ui.tags.button("PNG", onclick="downloadPlotlyPNG('ig-chart-container_A', 'ig_correlation_A.png')", style=_BTN_STYLE_PNG),
                            ]),
                _wrap_card(_render_ig_single(bundle_B, "_B", res_B_ctx), *header_B,
                           style="border: 2px solid #ff5ca9; height: 100%;",
                            controls=[
                                ui.download_button("export_ig_csv_B", "CSV", style=_BTN_STYLE_CSV),
                                ui.tags.button("PNG", onclick="downloadPlotlyPNG('ig-chart-container_B', 'ig_correlation_B.png')", style=_BTN_STYLE_PNG),
                            ])
            )

        return _wrap_card(
            _render_ig_single(bundle_A),
            *header_args,
            controls=[
                ui.download_button("export_ig_csv", "CSV", style=_BTN_STYLE_CSV),
                ui.tags.button("PNG", onclick="downloadPlotlyPNG('ig-chart-container', 'ig_correlation.png')", style=_BTN_STYLE_PNG),
            ],
        )

    @render.download(filename="ig_correlation_results.csv")
    def export_ig_csv():
        bundle = ig_results.get()
        if not bundle:
            yield "No IG data"; return
        yield _csv_ig_correlation_fn(bundle)

    @render.download(filename="ig_correlation_results_B.csv")
    def export_ig_csv_B():
        bundle = ig_results_B.get()
        if not bundle:
            yield "No IG data"; return
        yield _csv_ig_correlation_fn(bundle)

    @render.download(filename="topk_overlap_results.csv")
    def export_topk_csv():
        bundle = ig_results.get()
        if not bundle or not isinstance(bundle, IGAnalysisBundle) or not bundle.topk_overlaps:
            yield "No Top-K overlap data"; return
        yield _csv_topk_overlap_fn(bundle)

    @render.download(filename="topk_overlap_results_B.csv")
    def export_topk_csv_B():
        bundle = ig_results_B.get()
        if not bundle or not isinstance(bundle, IGAnalysisBundle) or not bundle.topk_overlaps:
            yield "No Top-K overlap data"; return
        yield _csv_topk_overlap_fn(bundle)

    @render.download(filename="ig_token_comparison.csv")
    def export_ig_token_comparison_csv():
        bundle = ig_results.get()
        res_A, _, _ = _resolve_faithfulness_results()
        if bundle is None or not isinstance(bundle, IGAnalysisBundle) or res_A is None:
            yield "No data"
            return
        
        tokens = bundle.tokens
        ig_attrs = bundle.token_attributions
        attentions = res_A.get("attentions")
        
        # Robust check for empty data
        has_tokens = tokens is not None and len(tokens) > 0
        has_ig = ig_attrs is not None and (not hasattr(ig_attrs, "size") or ig_attrs.size > 0) and (not isinstance(ig_attrs, list) or len(ig_attrs) > 0)
        
        if not has_tokens or not has_ig:
            yield "Missing token data"
            return
            
        # Get top BAR heads for context
        top_bar_heads = sorted(bundle.correlations, key=lambda r: r.bar_original, reverse=True)[:3]
        
        # Header
        header = ["token", "ig_attribution"]
        for h in top_bar_heads:
            header.append(f"attn_L{h.layer}H{h.head}")
        
        yield ",".join(header) + "\n"
        
        # Pre-calculate attention means for top heads (simple column mean)
        attn_means = []
        seq_len = len(tokens)
        
        # Robust check for attentions existence
        has_attentions = attentions is not None and len(attentions) > 0
        
        if has_attentions:
            try:
                for h in top_bar_heads:
                    if h.layer < len(attentions):
                        layer_attn = attentions[h.layer]
                        try:
                            # Try tensor/numpy indexing first
                            if hasattr(layer_attn, "cpu"):
                                attn_matrix = layer_attn[0, h.head].cpu().numpy()
                            elif isinstance(layer_attn, np.ndarray):
                                attn_matrix = layer_attn[0, h.head]
                            else:
                                # List or other structure
                                attn_matrix = np.array(layer_attn[0][h.head])
                                
                            # Column mean (attention received)
                            mean_val = np.abs(attn_matrix.mean(axis=0))
                            
                        except (IndexError, TypeError):
                             # Fallback
                             if isinstance(layer_attn, list):
                                 attn_matrix = np.array(layer_attn[h.head])
                                 mean_val = np.abs(attn_matrix.mean(axis=0))
                             else:
                                 raise

                        # Ensure length matches
                        if len(mean_val) > seq_len:
                            mean_val = mean_val[:seq_len]
                        elif len(mean_val) < seq_len:
                            mean_val = np.pad(mean_val, (0, seq_len - len(mean_val)))
                        attn_means.append(mean_val)
                    else:
                        attn_means.append(np.zeros(seq_len))
            except Exception:
                _logger.exception("CSV Export Error (A)")
                while len(attn_means) < len(top_bar_heads):
                    attn_means.append(np.zeros(seq_len))
        else:
             for _ in top_bar_heads:
                 attn_means.append(np.zeros(seq_len))

        # Data rows
        for i, token in enumerate(tokens):
            row = [token]
            # IG
            row.append(f"{ig_attrs[i]:.6f}" if i < len(ig_attrs) else "0")
            # Attentions
            for means in attn_means:
                val = means[i] if i < len(means) else 0.0
                row.append(f"{val:.6f}")
            yield ",".join(row) + "\n"

    @render.download(filename="ig_token_comparison_B.csv")
    def export_ig_token_comparison_csv_B():
        bundle = ig_results_B.get()
        _, res_B, _ = _resolve_faithfulness_results()
        if bundle is None or not isinstance(bundle, IGAnalysisBundle):
            yield "No data"
            return
            
        tokens = bundle.tokens
        ig_attrs = bundle.token_attributions
        attentions = res_B.get("attentions") if res_B else None
        
        has_tokens = tokens is not None and len(tokens) > 0
        has_ig = ig_attrs is not None and (not hasattr(ig_attrs, "size") or ig_attrs.size > 0) and (not isinstance(ig_attrs, list) or len(ig_attrs) > 0)
        
        if not has_tokens or not has_ig:
            yield "Missing token data"
            return

        # Get top BAR heads for context
        top_bar_heads = sorted(bundle.correlations, key=lambda r: r.bar_original, reverse=True)[:3]
        
        # Header
        header = ["token", "ig_attribution"]
        for h in top_bar_heads:
            header.append(f"attn_L{h.layer}H{h.head}")
        
        yield ",".join(header) + "\n"
        
        # Pre-calculate attention means
        attn_means = []
        seq_len = len(tokens)
        
        has_attentions = attentions is not None and len(attentions) > 0
        
        if has_attentions:
            try:
                for h in top_bar_heads:
                    if h.layer < len(attentions):
                        layer_attn = attentions[h.layer]
                        try:
                            if hasattr(layer_attn, "cpu"):
                                attn_matrix = layer_attn[0, h.head].cpu().numpy()
                            elif isinstance(layer_attn, np.ndarray):
                                attn_matrix = layer_attn[0, h.head]
                            else:
                                attn_matrix = np.array(layer_attn[0][h.head])
                            
                            mean_val = np.abs(attn_matrix.mean(axis=0))
                            
                        except (IndexError, TypeError):
                             if isinstance(layer_attn, list):
                                 attn_matrix = np.array(layer_attn[h.head])
                                 mean_val = np.abs(attn_matrix.mean(axis=0))
                             else:
                                 raise

                        if len(mean_val) > seq_len:
                            mean_val = mean_val[:seq_len]
                        elif len(mean_val) < seq_len:
                            mean_val = np.pad(mean_val, (0, seq_len - len(mean_val)))
                        attn_means.append(mean_val)
                    else:
                        attn_means.append(np.zeros(seq_len))
            except Exception:
                _logger.exception("CSV Export Error (B)")
                while len(attn_means) < len(top_bar_heads):
                    attn_means.append(np.zeros(seq_len))
        else:
             for _ in top_bar_heads:
                 attn_means.append(np.zeros(seq_len))

        # Data rows
        for i, token in enumerate(tokens):
            row = [token]
            # IG
            row.append(f"{ig_attrs[i]:.6f}" if i < len(ig_attrs) else "0")
            # Attentions
            for means in attn_means:
                val = means[i] if i < len(means) else 0.0
                row.append(f"{val:.6f}")
            yield ",".join(row) + "\n"

    # ── Perturbation Analysis handlers ─────────────────────────────────

    @reactive.effect
    async def compute_perturbation():
        """Run perturbation analysis after IG completes."""
        bundle_A = ig_results.get()
        if not bundle_A or not isinstance(bundle_A, IGAnalysisBundle):
            return

        res_A, res_B, show_comparison = _resolve_faithfulness_results()
        if not res_A:
            return

        perturbation_running.set(True)
        perturbation_results.set(None)
        perturbation_results_B.set(None)

        try:
            def _prepare_args(res, bundle):
                text = res["text"]
                attentions = res.get("attentions")
                if not attentions:
                    return None
                model_name = res.get("model_name", "bert-base-uncased")
                is_g = "gpt2" in model_name
                tokenizer, encoder_model, _ = ModelManager.get_model(model_name)
                target_model = _resolve_bias_target_model(res)
                return (encoder_model, tokenizer, text, is_g,
                        bundle.token_attributions, list(attentions), target_model)

            args_A = _prepare_args(res_A, bundle_A)

            args_B = None
            bundle_B = ig_results_B.get()
            if show_comparison and bundle_B and res_B and isinstance(bundle_B, IGAnalysisBundle):
                args_B = _prepare_args(res_B, bundle_B)

            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor(max_workers=1) as pool:
                if args_A:
                    fut_A = loop.run_in_executor(pool, batch_compute_perturbation, *args_A)
                    res_val_A = await fut_A
                    perturbation_results.set(res_val_A)

                if args_B:
                    fut_B = loop.run_in_executor(pool, batch_compute_perturbation, *args_B)
                    res_val_B = await fut_B
                    perturbation_results_B.set(res_val_B)

        except Exception:
            _logger.exception("Perturbation error")
        finally:
            perturbation_running.set(False)

    @output
    @render.ui
    @visible_errors("Perturbation and Minimality")
    def perturbation_results_display():
        running = perturbation_running.get()
        bundle_A = perturbation_results.get()

        if running or not bundle_A:
            return None

        bundle_B = perturbation_results_B.get()
        res_A_ctx, res_B_ctx, resolved_show_comparison = _resolve_faithfulness_results()
        show_comparison = resolved_show_comparison and bundle_B

        # Get IG data for comparison charts
        ig_bundle_A = ig_results.get()
        ig_bundle_B = ig_results_B.get()

        def _render_perturb_single(bundle, ig_bundle, container_suffix="", context_results=None):
            if not bundle:
                return _empty_or_silent("Perturbation and minimality", container_suffix)

            ig_attrs = ig_bundle.token_attributions if ig_bundle and isinstance(ig_bundle, IGAnalysisBundle) else None

            # Summary cards - Cohen 1988 magnitude bands on the rho values.
            rho_ig = bundle.perturb_vs_ig_spearman
            mean_attn_rho = np.mean([r[2] for r in bundle.perturb_vs_attn_spearman]) if bundle.perturb_vs_attn_spearman else 0.0
            max_imp = max(r.importance for r in bundle.token_results) if bundle.token_results else 0.0
            rho_ig_color, rho_ig_label = _rho_color_and_label(rho_ig)
            mean_attn_color, mean_attn_label = _rho_color_and_label(mean_attn_rho)

            def _rho_card(value: float, label: str, color: str, mag_label: str) -> str:
                return (
                    f'<div style="flex:1;min-width:120px;padding:12px;'
                    f'background:{color}14;border:1px solid {color}33;'
                    f'border-radius:8px;text-align:center;">'
                    f'<div style="font-size:20px;font-weight:700;color:{color};'
                    f'font-family:JetBrains Mono,monospace;">{value:.3f}</div>'
                    f'<div style="font-size:9px;font-weight:700;color:{color};'
                    f'opacity:0.75;text-transform:uppercase;letter-spacing:0.5px;'
                    f'margin-top:2px;">{mag_label}</div>'
                    f'<div style="font-size:10px;color:#64748b;margin-top:4px;">'
                    f'{label}</div></div>'
                )

            summary_html = (
                f'<div style="display:flex;gap:16px;margin-top:16px;flex-wrap:wrap;">'
                + _rho_card(rho_ig, "ρ(Perturb, IG)", rho_ig_color, rho_ig_label)
                + _rho_card(mean_attn_rho, "Mean ρ(Perturb, Attn)",
                            mean_attn_color, mean_attn_label)
                + f'<div style="flex:1;min-width:120px;padding:12px;'
                f'background:rgba(34,197,94,0.06);border:1px solid rgba(34,197,94,0.15);'
                f'border-radius:8px;text-align:center;">'
                f'<div style="font-size:20px;font-weight:700;color:#22c55e;'
                f'font-family:JetBrains Mono,monospace;">{max_imp:.4f}</div>'
                f'<div style="font-size:10px;color:#64748b;margin-top:4px;">'
                f'Max Perturbation Impact</div></div>'
                + '</div>'
            )

            sections = [ui.HTML(summary_html)]

            # Chart 1: Perturbation vs IG bar chart
            if ig_attrs is not None:
                fig1 = create_perturbation_comparison_chart(
                    bundle, ig_attrs, bundle.tokens,
                    selected_token_idx=_selected_tokens(container_suffix),
                )
                cid1 = f"perturb-comparison-container{container_suffix}"
                sections.append(ui.HTML(
                    f'<div style="margin-top:20px;">'
                    + _chart_with_png_btn(
                        _deferred_plotly(fig1, cid1, height="400px"),
                        cid1, f"perturbation_vs_ig{container_suffix}"
                    )
                    + '</div>'
                ))

                        # Chart 2: Perturbation vs Attention heatmap
            if bundle.perturb_vs_attn_spearman:
                num_layers = max(r[0] for r in bundle.perturb_vs_attn_spearman) + 1
                num_heads = max(r[1] for r in bundle.perturb_vs_attn_spearman) + 1
                fig2 = create_perturbation_attn_heatmap(
                    bundle.perturb_vs_attn_spearman, num_layers, num_heads,
                    selected_head=_selected_head(),
                )
                cid2 = f"perturb-attn-heatmap-container{container_suffix}"
                _pattn_csv_id = "export_perturb_attn_csv_B" if container_suffix == "_B" else "export_perturb_attn_csv"
                
                # Create CSV button
                csv_btn = ui.download_button(_pattn_csv_id, "CSV", style=_BTN_STYLE_CSV)
                # Render (we rely on ui.download_button returning a Tag which str() converts to HTML)
                # Note: ui.download_button returns a Tag object. We need to render it to string if _chart_with_png_btn expects text.
                # However, _chart_with_png_btn is purely string-based.
                # Since we are inside @render.ui, we can return UI objects or HTML strings.
                # But _chart_with_png_btn returns a string.
                # We need to get the HTML string for the download button.
                # Using str(csv_btn) works for Shiny tags.
                
                sections.append(ui.HTML(
                    _chart_with_png_btn(
                        _deferred_plotly(fig2, cid2),
                        cid2, 
                        f"perturbation_vs_attention{container_suffix}",
                        controls=[str(csv_btn)]
                    )
                ))

            return ui.div(*sections)

        _f_src = _get_attn_source_mode("bias_attn_source")
        _f_lbl = _attn_source_label(_f_src)
        _f_bdg = _source_badge_html(_f_lbl) if _f_src != "compare" else ""

        header_args = (
            numbered("bias.perturbation_results", f"Perturbation Analysis{_f_bdg}"),
            "Model-agnostic validation: how much does removing each token change the score that IG explains?",
            f"<span style='{_TH}'>Method: Leave-one-out erasure (Li et al., 2016)</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
            f"<span>Remove one token at a time by zeroing its attention-mask entry: no token can attend to it "
            f"and it leaves the scored sum. One forward pass per token, first 128 tokens.</span></div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Importance score per token</span>"
            f"<div style='{_TR};font-family:JetBrains Mono,monospace;font-size:10px;color:#e2e8f0;'>"
            f"importance(t) = |F(x) − F(x ∖ t)|</div>"
            f"<div style='{_TN}; margin-bottom:4px;'>F = the same score IG attributes: the GUS-Net bias evidence "
            f"Σ<sub>tokens</sub> Σ<sub>bias labels</sub> sigmoid(logit), or the relevance logit for a reranker. "
            f"With the Base Encoder source there is no detector score, so importance is "
            f"1 − cos_sim(pooled_orig, pooled_without_t).</div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Triangulation metrics</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
            f"<span><span style='{_TBB}'>ρ(Perturb, IG)</span>&nbsp;gradient and occlusion agree on token ranking</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>●</span>"
            f"<span><span style='{_TBP}'>ρ(Perturb, Attn)</span>&nbsp;each head attends to tokens that actually affect output</span></div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Interpretation</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>●</span>"
            f"<span><span style='{_TBG}'>High ρ (all 3)</span>&nbsp;importance is robust, attention is faithful</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#f59e0b;'>●</span>"
            f"<span><span style='{_TBA}'>High Perturb–IG, Low Perturb–Attn</span>&nbsp;model internals correct but attention unfaithful</span></div>"
            f"<hr style='{_TS}'>"
            f"<div style='{_TN}'>No gradient is required, so this works on any architecture. It is a strong cross-validation baseline.</div>"
        )

        if show_comparison:
            _src_m = _get_attn_source_mode("bias_attn_source")
            if _src_m == "compare":
                _lA, _lB = "Base Encoder", "GUS-Net"
            elif active_bias_compare_prompts.get():
                _lA, _lB = "Prompt A", "Prompt B"
            else:
                _lA, _lB = "Model A", "Model B"
            _hA = (numbered("bias.perturbation_results", f"Perturbation Analysis{_source_badge_html(_lA)}"), header_args[1], header_args[2])
            _hB = (numbered("bias.perturbation_results", f"Perturbation Analysis{_source_badge_html(_lB)}"), header_args[1], header_args[2])
            return ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(_render_perturb_single(bundle_A, ig_bundle_A, "_A", res_A_ctx), *_hA,
                           style="border: 2px solid #3b82f6; height: 100%;",
                           controls=[ui.download_button("export_perturbation_csv", "CSV", style=_BTN_STYLE_CSV)]),
                _wrap_card(_render_perturb_single(bundle_B, ig_bundle_B, "_B", res_B_ctx), *_hB,
                           style="border: 2px solid #ff5ca9; height: 100%;",
                           controls=[ui.download_button("export_perturbation_csv_B", "CSV", style=_BTN_STYLE_CSV)])
            )

        return _wrap_card(
            _render_perturb_single(bundle_A, ig_bundle_A),
            *header_args,
            controls=[ui.download_button("export_perturbation_csv", "CSV", style=_BTN_STYLE_CSV)],
        )

    @render.download(filename="perturbation_results.csv")
    def export_perturbation_csv():
        bundle = perturbation_results.get()
        if not bundle:
            yield "No perturbation data"; return
        yield _csv_perturbation_fn(bundle)

    @render.download(filename="perturbation_results_B.csv")
    def export_perturbation_csv_B():
        bundle = perturbation_results_B.get()
        if not bundle:
            yield "No perturbation data"; return
        yield _csv_perturbation_fn(bundle)

    # ── LRP Analysis handlers ─────────────────────────────────────────

    @reactive.effect
    async def compute_lrp():
        """Run LRP analysis after IG completes."""
        bundle_A = ig_results.get()
        if not bundle_A or not isinstance(bundle_A, IGAnalysisBundle):
            return

        res_A, res_B, show_comparison = _resolve_faithfulness_results()
        if not res_A:
            return

        lrp_running.set(True)
        lrp_results.set(None)
        lrp_results_B.set(None)

        try:
            def _prepare_args(res, bundle):
                text = res["text"]
                attentions = res.get("attentions")
                metrics = res.get("attention_metrics", [])
                if not attentions:
                    return None
                model_name = res.get("model_name", "bert-base-uncased")
                is_g = "gpt2" in model_name
                tokenizer, encoder_model, _ = ModelManager.get_model(model_name)
                target_model = _resolve_bias_target_model(res)
                return (encoder_model, tokenizer, text, is_g,
                        bundle.token_attributions, list(attentions), metrics,
                        target_model)

            args_A = _prepare_args(res_A, bundle_A)

            args_B = None
            bundle_B = ig_results_B.get()
            if show_comparison and bundle_B and res_B and isinstance(bundle_B, IGAnalysisBundle):
                args_B = _prepare_args(res_B, bundle_B)

            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor(max_workers=1) as pool:
                if args_A:
                    fut_A = loop.run_in_executor(pool, batch_compute_lrp, *args_A)
                    res_val_A = await fut_A
                    lrp_results.set(res_val_A)

                if args_B:
                    fut_B = loop.run_in_executor(pool, batch_compute_lrp, *args_B)
                    res_val_B = await fut_B
                    lrp_results_B.set(res_val_B)

        except Exception:
            _logger.exception("LRP error")
        finally:
            lrp_running.set(False)

    @output
    @render.ui
    @visible_errors("Cross-Validation with LRP / DeepLift")
    def lrp_results_display():
        running = lrp_running.get()
        bundle_A = lrp_results.get()

        if running or not bundle_A:
            return None

        bundle_B = lrp_results_B.get()
        _, _, resolved_show_comparison = _resolve_faithfulness_results()
        show_comparison = resolved_show_comparison and bundle_B

        ig_bundle_A = ig_results.get()
        ig_bundle_B = ig_results_B.get()

        try:
            bar_threshold = float(input.bias_bar_threshold())
        except Exception:
            bar_threshold = _bar_default()

        def _render_lrp_single(bundle, ig_bundle, container_suffix=""):
            if not bundle:
                return _empty_or_silent("Cross-validation with LRP", container_suffix)

            ig_attrs = ig_bundle.token_attributions if ig_bundle and isinstance(ig_bundle, IGAnalysisBundle) else None
            ig_corrs = ig_bundle.correlations if ig_bundle and isinstance(ig_bundle, IGAnalysisBundle) else []

            # No relevance-propagation method (AttnLRP / Chefer-LRP) could run
            # for this model. Its role - an attribution independent of IG - is
            # already served by the Gradient Agreement (IG) and Perturbation &
            # Minimality panels above, so degrade by REFERENCE rather than
            # duplicating them with a redundant occlusion/IG chart.
            if getattr(bundle, "method", "") == "unavailable":
                return ui.HTML(
                    '<div style="padding:12px 16px;'
                    'background:rgba(100,116,139,0.08);border:1px solid rgba(100,116,139,0.30);'
                    'border-left:4px solid #64748b;border-radius:8px;font-size:12px;'
                    'color:#475569;line-height:1.55;">'
                    '<b>Transformer-LRP is not available for this model.</b> '
                    'Layer-wise relevance propagation could not run here, so this '
                    'cross-check is skipped rather than filled with a duplicate. Its '
                    'purpose - an attribution method independent of Integrated '
                    'Gradients - is already covered by the <b>Gradient Agreement</b> '
                    'and <b>Perturbation &amp; Minimality</b> panels above; rely on '
                    'those for convergent evidence.'
                    '</div>'
                )

            def _rho_card(value: float, label: str, color: str, mag_label: str) -> str:
                return (
                    f'<div style="flex:1;min-width:120px;padding:12px;'
                    f'background:{color}14;border:1px solid {color}33;'
                    f'border-radius:8px;text-align:center;">'
                    f'<div style="font-size:20px;font-weight:700;color:{color};'
                    f'font-family:JetBrains Mono,monospace;">{value:.3f}</div>'
                    f'<div style="font-size:9px;font-weight:700;color:{color};'
                    f'opacity:0.75;text-transform:uppercase;letter-spacing:0.5px;'
                    f'margin-top:2px;">{mag_label}</div>'
                    f'<div style="font-size:10px;color:#64748b;margin-top:4px;">'
                    f'{label}</div></div>'
                )

            _disp_names = {"AttnLRP": "AttnLRP", "Chefer-LRP": "Chefer"}

            # When both LRP variants were computed, offer a selector that switches
            # which one drives the cards and charts, and show both ρ(method, IG)
            # so their agreement with IG is visible at a glance.
            _alt = getattr(bundle, "alt", None)
            _by_method = {bundle.method: bundle}
            if _alt is not None:
                _by_method[_alt.method] = _alt
            try:
                _sel = str(input.bias_lrp_method())
            except Exception:
                _sel = bundle.method
            displayed = _by_method.get(_sel, bundle)

            rho_ig = displayed.lrp_vs_ig_spearman
            mean_attn_rho = np.mean([r[2] for r in displayed.correlations]) if displayed.correlations else 0.0
            rho_ig_color, rho_ig_label = _rho_color_and_label(rho_ig)
            mean_attn_color, mean_attn_label = _rho_color_and_label(mean_attn_rho)

            if _alt is not None:
                _pills = ""
                for mb in (bundle, _alt):
                    _is_active = (mb.method == displayed.method)
                    _bg = "#6d28d9" if _is_active else "#ede9fe"
                    _fg = "#ffffff" if _is_active else "#6d28d9"
                    _oc = ("Shiny.setInputValue('bias_lrp_method','" + mb.method + "',{priority:'event'});")
                    _pills += (
                        f'<div onclick="{_oc}" title="Use {mb.method} for the cards and charts below" '
                        f'style="cursor:pointer;padding:6px 14px;border-radius:8px;background:{_bg};'
                        f'border:1px solid #ddd6fe;display:flex;flex-direction:column;align-items:center;'
                        f'gap:1px;min-width:120px;transition:all 0.15s ease;">'
                        f'<span style="font-size:11px;font-weight:700;color:{_fg};">{_disp_names.get(mb.method, mb.method)}</span>'
                        f'<span style="font-size:10px;color:{_fg};opacity:0.85;font-family:JetBrains Mono,monospace;">'
                        f'&rho;(IG) = {mb.lrp_vs_ig_spearman:.3f}</span></div>'
                    )
                _band1 = _rho_color_and_label(bundle.lrp_vs_ig_spearman)[1]
                _band2 = _rho_color_and_label(_alt.lrp_vs_ig_spearman)[1]
                _agree = ("Both LRP variants agree with IG at a similar level, so the cross-validation is robust to the choice of method."
                          if _band1 == _band2 else
                          "The two LRP variants disagree on how strongly they match IG, so read the agreement with care.")
                _header_block = (
                    '<div style="font-size:10px;font-weight:700;color:#94a3b8;text-transform:uppercase;'
                    'letter-spacing:0.6px;margin:2px 0 6px;text-align:center;">Cross-validate with (click to switch the charts)</div>'
                    f'<div style="display:flex;gap:10px;flex-wrap:wrap;justify-content:center;">{_pills}</div>'
                    f'<div style="font-size:10.5px;color:#64748b;margin-top:8px;font-style:italic;text-align:center;">{_agree}</div>'
                )
            else:
                _method_label = {
                    "AttnLRP": "AttnLRP &middot; Achtibat et al. 2024",
                    "Chefer-LRP": "Chefer-LRP &middot; Chefer et al. 2021",
                }.get(displayed.method, displayed.method)
                _header_block = (
                    f'<div style="display:inline-block;margin-top:4px;padding:3px 10px;'
                    f'background:#ede9fe;border:1px solid #ddd6fe;border-radius:999px;'
                    f'font-size:11px;font-weight:600;color:#6d28d9;">LRP method: {_method_label}</div>'
                )

            _dn = _disp_names.get(displayed.method, "LRP")
            summary_html = (
                _header_block
                + '<div style="display:flex;gap:16px;margin-top:12px;flex-wrap:wrap;">'
                + _rho_card(rho_ig, f"&rho;({_dn}, IG)", rho_ig_color, rho_ig_label)
                + _rho_card(mean_attn_rho, f"Mean &rho;({_dn}, Attn)",
                            mean_attn_color, mean_attn_label)
                + '</div>'
            )

            # Downstream cards/charts use the SELECTED bundle.
            bundle = displayed
            # (The "no genuine LRP" case is handled by an early return above,
            # which points to the IG and Perturbation panels instead of drawing
            # a redundant chart, so every bundle reaching here is a real
            # relevance-propagation result.)

            sections = [ui.HTML(summary_html)]

            # Chart 1: LRP vs IG bar chart
            if ig_attrs is not None:
                fig1 = create_lrp_comparison_chart(
                    bundle.token_attributions, ig_attrs, bundle.tokens,
                    lrp_vs_ig_rho=rho_ig, method_label=_dn,
                    selected_token_idx=_selected_tokens(container_suffix),
                )
                cid1 = f"lrp-comparison-container{container_suffix}"
                sections.append(ui.HTML(
                    f'<div style="margin-top:20px;">'
                    + _chart_with_png_btn(
                        _deferred_plotly(fig1, cid1, height="400px"),
                        cid1, f"lrp_vs_ig{container_suffix}"
                    )
                    + '</div>'
                ))

                        # Chart 2: Cross-method agreement scatter
            if ig_corrs and bundle.correlations:
                fig2 = create_cross_method_agreement_chart(
                    ig_corrs, bundle.correlations, bar_threshold=bar_threshold,
                    method_label=_dn, selected_head=_selected_head(),
                )
                cid2 = f"lrp-agreement-container{container_suffix}"
                _agree_csv_id = "export_cross_method_csv_B" if container_suffix == "_B" else "export_cross_method_csv"
                csv_btn = ui.download_button(_agree_csv_id, "CSV", style=_BTN_STYLE_CSV)
                
                sections.append(ui.HTML(
                    _chart_with_png_btn(
                        _deferred_plotly(fig2, cid2, height="400px"),
                        cid2, 
                        f"cross_method_agreement{container_suffix}",
                        controls=[str(csv_btn)]
                    )
                ))

            return ui.div(*sections)

        _lrp_f_src = _get_attn_source_mode("bias_attn_source")
        _lrp_f_lbl = _attn_source_label(_lrp_f_src)
        _lrp_f_bdg = _source_badge_html(_lrp_f_lbl) if _lrp_f_src != "compare" else ""

        header_args = (
            numbered("bias.lrp_results", f"LRP Cross-Validation{_lrp_f_bdg}"),
            "Convergent validity: does transformer-LRP agree with Integrated Gradients on token importance?",
            f"<span style='{_TH}'>Method: AttnLRP (Achtibat et al., 2024), Chefer et al. (2021) fallback</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
            f"<span>AttnLRP: conservation-preserving layer-wise relevance with transformer-specific rules (via <i>lxt</i>)</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
            f"<span>Chefer: head-averaged (attention &odot; attention-gradient)&#8314; rolled through layers, when <i>lxt</i> is unavailable</span></div>"
            f"<div style='{_TN}; margin-bottom:4px;'>A genuine second method (relevance redistribution), independent of IG. If no LRP variant runs for a model, this cross-check is skipped and the IG and Perturbation panels above carry the convergent evidence instead.</div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Metrics</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
            f"<span><span style='{_TBB}'>ρ(LRP, IG)</span>&nbsp;both gradient methods agree on token importance ranking</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>●</span>"
            f"<span><span style='{_TBP}'>ρ(LRP, Attn)</span>&nbsp;LRP vs per-head attention weights</span></div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Agreement chart (scatter)</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>●</span>"
            f"<span>Points <b>near diagonal</b> = IG and LRP agree on that head's faithfulness</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#ef4444;'>●</span>"
            f"<span>Points <b>off diagonal</b> indicate conflicting signals, so they are worth investigating further</span></div>"
            f"<hr style='{_TS}'>"
            f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>●</span>"
            f"<span><span style='{_TBG}'>Both agree</span>&nbsp;strong convergent evidence, robust faithfulness claim</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#ef4444;'>●</span>"
            f"<span><span style='{_TBR}'>Methods disagree</span>&nbsp;results are implementation-sensitive, so interpret them cautiously</span></div>"
        )

        if show_comparison:
            _src_m = _get_attn_source_mode("bias_attn_source")
            if _src_m == "compare":
                _lA, _lB = "Base Encoder", "GUS-Net"
            elif active_bias_compare_prompts.get():
                _lA, _lB = "Prompt A", "Prompt B"
            else:
                _lA, _lB = "Model A", "Model B"
            _hA = (numbered("bias.lrp_results", f"LRP Cross-Validation{_source_badge_html(_lA)}"), header_args[1], header_args[2])
            _hB = (numbered("bias.lrp_results", f"LRP Cross-Validation{_source_badge_html(_lB)}"), header_args[1], header_args[2])
            return ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(_render_lrp_single(bundle_A, ig_bundle_A, "_A"), *_hA,
                           style="border: 2px solid #3b82f6; height: 100%;",
                           controls=[ui.download_button("export_lrp_csv", "CSV", style=_BTN_STYLE_CSV)]),
                _wrap_card(_render_lrp_single(bundle_B, ig_bundle_B, "_B"), *_hB,
                           style="border: 2px solid #ff5ca9; height: 100%;",
                           controls=[ui.download_button("export_lrp_csv_B", "CSV", style=_BTN_STYLE_CSV)])
            )

        return _wrap_card(
            _render_lrp_single(bundle_A, ig_bundle_A),
            *header_args,
            controls=[ui.download_button("export_lrp_csv", "CSV", style=_BTN_STYLE_CSV)],
        )

    @render.download(filename="lrp_results.csv")
    def export_lrp_csv():
        bundle = lrp_results.get()
        if not bundle:
            yield "No LRP data"; return
        yield _csv_lrp_fn(bundle)

    @render.download(filename="lrp_results_B.csv")
    def export_lrp_csv_B():
        bundle = lrp_results_B.get()
        if not bundle:
            yield "No LRP data"; return
        yield _csv_lrp_fn(bundle)

