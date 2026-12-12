import json
import html as _html
import logging
from datetime import datetime
from pathlib import Path
import asyncio
import functools
import gc
from concurrent.futures import ThreadPoolExecutor

_logger = logging.getLogger(__name__)


from .csv_utils import csv_safe as _csv_safe
from .logic import parse_batch_payload
from .bias_helpers import (
    _GUSNET_TO_ENCODER, _GUSNET_TO_BASE, _GUSNET_DISPLAY_NAMES,
    _clean_gusnet_label,
    _load_gusnet_attention_for_text, _load_base_encoder_attention_for_text,
    _load_audited_model_attention_for_text,
    _deferred_plotly, _wrap_card, _chart_with_png_btn,
    _align_gusnet_to_attention_tokens,
    _get_bias_model_label, _process_raw_bias_result, _build_batch_report,
    visible_errors,
)
from .bias_styles import (
    BTN_STYLE_CSV as _BTN_STYLE_CSV, BTN_STYLE_PNG as _BTN_STYLE_PNG,
    TH as _TH, TR as _TR, TD as _TD, TC as _TC, TS as _TS,
    TBG as _TBG, TBR as _TBR, TBA as _TBA, TBB as _TBB, TBP as _TBP,
    TN as _TN,
    no_detections_html as _no_detections,
    requires_detections_html as _requires_detections,
)
from .bias_xai import register_xai_handlers, _get_impact_thresholds, _resolve_bias_target_model
from .bias_stereoset import register_stereoset_handlers
from .bias_exports import (
    csv_summary as _csv_summary_fn, csv_spans as _csv_spans_fn,
    csv_strip as _csv_strip_fn, csv_confidence as _csv_confidence_fn,
    csv_combined as _csv_combined_fn, csv_matrix as _csv_matrix_fn,
    csv_propagation as _csv_propagation_fn, csv_top_heads as _csv_top_heads_fn,
    csv_ablation as _csv_ablation_fn,
    csv_ig_correlation as _csv_ig_correlation_fn,
    csv_topk_overlap as _csv_topk_overlap_fn,
    csv_perturbation as _csv_perturbation_fn,
    csv_lrp as _csv_lrp_fn,
    csv_stereoset_features as _csv_stereoset_features_fn,
    csv_stereoset_sensitivity as _csv_stereoset_sensitivity_fn,
    csv_stereoset_category as _csv_stereoset_category_fn,
    csv_stereoset_distribution as _csv_stereoset_distribution_fn,
    csv_stereoset_demographic as _csv_stereoset_demographic_fn,
    csv_perturb_attn as _csv_perturb_attn_fn,
    csv_cross_method as _csv_cross_method_fn,
)

import numpy as np


def _detections_present(data) -> bool:
    """Whether the detector flagged at least one token in this result.

    Gate for the "requires detections" empty state, which tells the analyst
    that the detector found nothing. A dependent view can also be empty
    because its own input (attention, propagation) is missing, and saying
    "no tokens were detected" there would be false.
    """
    if not data:
        return False
    if data.get("bias_spans"):
        return True
    return any(lbl.get("is_biased") for lbl in (data.get("token_labels") or []))
import torch
from shiny import ui, render, reactive

from ..models import ModelManager, RERANKER_DEFAULT
from ..utils import get_reproducibility_info
from ..bias import (
    GusNetDetector, EnsembleGusNetDetector,
    AttentionBiasAnalyzer,
    create_attention_bias_matrix,
    create_bias_propagation_plot,
    create_bias_propagation_heads_plot,
    create_combined_bias_visualization,
    create_inline_bias_html,
    create_method_info_html,
    create_ratio_formula_html,
    create_bias_criteria_html,
    create_bias_sentence_preview,
    create_token_bias_strip,
    create_confidence_breakdown,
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
from ..bias.counterfactual import find_swappable_terms, generate_counterfactual, get_swap_for_token
from ..bias.head_ablation import batch_ablate_top_heads, HeadAblationResult
from ..bias.integrated_gradients import (
    batch_compute_ig_correlation, IGCorrelationResult, IGAnalysisBundle,
    TopKOverlapResult,
    batch_compute_perturbation, PerturbationAnalysisBundle,
    batch_compute_lrp, LRPAnalysisBundle,
)
from ..bias.stereoset import (
    load_stereoset_data,
    get_stereoset_scores,
    get_stereoset_examples,
    get_head_sensitivity_matrix,
    get_sensitive_heads,
    get_top_features,
    get_head_profile_stats,
    get_metadata,
    get_gusnet_key,
    compute_model_similarity,
)
from ..bias.visualizations import (
    create_stereoset_overview_html,
    create_stereoset_category_chart,
    create_stereoset_head_sensitivity_heatmap,
    create_stereoset_bias_distribution,
    create_stereoset_example_html,
    create_stereoset_attention_heatmaps,
    create_stereoset_head_distributions,
    create_stereoset_attention_scatter,
)
from ..bias.visualizations import compute_cf_attention_consistency, create_cf_consistency_html
from ..bias.feature_extraction import extract_attention_for_text
from ..ui.bias_ui import create_bias_accordion, create_floating_bias_toolbar
from .interaction_log import note_bias_accordion_rebuilt
from ..ui.components import numbered, viz_header

# Pure helpers, constants, and CSV body functions are now in separate
# modules - imported at the top of this file from bias_helpers,
# bias_styles, and bias_exports.
#

# ── Multiplicity correction for per-head BAR significance (feature 2) ──
# Permutations for the per-prompt, per-head BAR null. The null is alpha- and
# correction-independent, so it is computed once per prompt and cached. 30k
# resolves the Bonferroni tail (p ~ alpha/144) exactly; FDR needs far fewer.
# Measured ~3s once per prompt (no forward pass, reused attention).
_N_PERM_NULL = 30000


def _perm_pvalues(observed, null_2d):
    """Per-head one-sided permutation p-values with add-one smoothing.

    ``observed`` is ``[n_heads]`` and ``null_2d`` is ``[n_perm, n_heads]``.
    Returns ``p_h = (1 + #{null >= obs}) / (1 + n_perm)`` (Phipson & Smyth
    2010), which avoids p = 0 and is slightly conservative at the tail.
    """
    n_perm = null_2d.shape[0]
    ge = (null_2d >= observed[None, :]).sum(axis=0)
    return (1.0 + ge) / (1.0 + n_perm)


def _bh_reject(pvals, alpha):
    """Benjamini-Hochberg FDR control. Returns ``(reject_mask, p_cutoff)``."""
    m = len(pvals)
    sorted_p = np.sort(pvals)
    thresh = alpha * (np.arange(1, m + 1) / m)
    below = sorted_p <= thresh
    if not below.any():
        return np.zeros(m, dtype=bool), 0.0
    p_cut = float(sorted_p[np.max(np.nonzero(below)[0])])  # largest passing rank
    return pvals <= p_cut, p_cut


def _compute_head_pvalues(res):
    """Per-head BAR permutation null + p-values for one analysed result.

    Returns ``None`` (no analysis), or a dict with ``status`` in
    {``no_biased``, ``no_room``, ``ok``}. For ``ok`` it also carries
    ``observed``, ``pvals``, ``n_heads``, ``n_biased``, ``n_perm``. Used for
    both model/prompt A and B (compare mode) via the same code path.
    """
    if not res or not res.get("attentions"):
        return None
    attn = res.get("attention_metrics", [])
    labels = res.get("token_labels", [])
    if not labels:
        return None
    if not attn:
        # The analysis DID run; there are simply no detected tokens, so BAR was
        # never computed for any head. Returning None here would render "Run
        # Analyze Bias", pointing at a button that has already been pressed.
        return {"status": "no_biased"}

    specials = ("[CLS]", "[SEP]", "[PAD]")
    # Exact biased set that produced the observed BAR, so observed and null
    # share the same n_biased.
    biased = list(res.get("biased_indices")
                  or [l["index"] for l in labels if l.get("is_biased")])
    valid = sorted(set(l["index"] for l in labels if l.get("token") not in specials)
                   | set(biased))
    n_biased = len(biased)
    n_heads = len(attn)
    observed = np.array([m.bias_attention_ratio for m in attn], dtype=float)

    if n_biased == 0:
        return {"status": "no_biased", "n_heads": n_heads}

    from ..bias.attention_bias import bar_permutation_null
    null2d = bar_permutation_null(res["attentions"], n_biased, valid,
                                  n_perm=_N_PERM_NULL, flatten=False)
    if getattr(null2d, "size", 0) == 0 or null2d.ndim != 2:
        return {"status": "no_room", "n_heads": n_heads}

    pvals = _perm_pvalues(observed, null2d)
    return {
        "status": "ok",
        "observed": observed,
        "pvals": pvals,
        "n_heads": n_heads,
        "n_biased": n_biased,
        "n_perm": int(null2d.shape[0]),
        # (layer, head) per flat index, so survivors can be named.
        "heads": [(int(m.layer), int(m.head)) for m in attn],
    }


def _alpha_survival_html(data, alpha, correction):
    """Build the head-survival readout (inner HTML) for one result.

    ``data`` is the dict from :func:`_compute_head_pvalues`. ``alpha`` and
    ``correction`` ('none' | 'fdr' | 'bonferroni') come from the toolbar.
    """
    def _m(t):
        return f'<div style="color:#94a3b8;font-size:12px;padding:8px;">{t}</div>'
    if data is None:
        return _m('Run "Analyze Bias" to use the significance control.')
    if data.get("status") == "no_biased":
        return _m('No biased tokens in this prompt, so head specialization is undefined.')
    if data.get("status") == "no_room":
        return _m('Not enough room to permute the bias mask for this prompt.')

    pvals = data["pvals"]
    n_heads = data["n_heads"]
    n_perm = data["n_perm"]

    n_none = int((pvals <= alpha).sum())
    _fdr_reject, _fdr_cut = _bh_reject(pvals, alpha)
    n_fdr = int(_fdr_reject.sum())
    _bonf_cut = alpha / n_heads
    n_bonf = int((pvals <= _bonf_cut).sum())

    if correction == "bonferroni":
        reject = pvals <= _bonf_cut
        corr_label = "Bonferroni"
        cutoff_txt = f'p &le; &alpha;/{n_heads} = <b style="font-family:monospace;color:#334155;">{_bonf_cut:.2g}</b>'
    elif correction == "none":
        reject = pvals <= alpha
        corr_label = "None (per-instance)"
        cutoff_txt = f'p &le; &alpha; = <b style="font-family:monospace;color:#334155;">{alpha:.2g}</b>'
    else:  # fdr (default)
        reject = _fdr_reject
        corr_label = "FDR (Benjamini-Hochberg)"
        cutoff_txt = (f'BH cutoff p &le; <b style="font-family:monospace;color:#334155;">{_fdr_cut:.2g}</b>'
                      if _fdr_cut > 0 else 'BH cutoff: <b style="color:#334155;">none pass</b>')

    n_surv = int(reject.sum())
    frac = (n_surv / n_heads) if n_heads else 0.0
    exp_fp = alpha * n_heads
    alpha_disp = f"{alpha:.2f}" if alpha >= 0.01 else f"{alpha:.3f}"

    def _chip(label, n, active):
        bg = "#ff5ca9" if active else "#f1f5f9"
        col = "#fff" if active else "#64748b"
        return (f'<span style="background:{bg};color:{col};border-radius:999px;'
                f'padding:2px 9px;font-size:10px;font-weight:700;font-family:JetBrains Mono,monospace;">'
                f'{label} {n}</span>')

    chips = (
        _chip("None", n_none, correction == "none")
        + "&nbsp;&rarr;&nbsp;" + _chip("FDR", n_fdr, correction == "fdr")
        + "&nbsp;&rarr;&nbsp;" + _chip("Bonf", n_bonf, correction == "bonferroni")
    )

    if correction == "none":
        note = (f'No multiplicity correction: with {n_heads} heads tested at &alpha; = {alpha_disp}, '
                f'about <b style="color:#dc2626;">{exp_fp:.1f}</b> would pass by chance alone. '
                f'FDR / Bonferroni control for this.')
    elif correction == "fdr":
        note = (f'Benjamini-Hochberg controls the expected <i>false discovery rate</i> at &alpha; = {alpha_disp} '
                f'across all {n_heads} heads (the right default at {n_perm:,} permutations).')
    else:
        note = (f'Bonferroni controls the family-wise error rate (p &le; &alpha;/{n_heads}); the strictest '
                f'view. {n_perm:,} permutations resolve the tail near &alpha;/{n_heads}; an EVT tail fit '
                f'(Knijnenburg et al. 2009) is the lighter alternative if the budget has to drop.')

    # Name the survivors when there are few enough to list, so the analyst
    # (and the Notebook capture) can see *which* heads pass, not just how many.
    surv_ids_html = ""
    heads = data.get("heads")
    if heads and 0 < n_surv <= 6:
        ids = [f"L{heads[i][0]}H{heads[i][1]}" for i in np.nonzero(reject)[0]]
        surv_ids_html = (
            f'<div style="font-size:11px;color:#334155;margin-top:6px;'
            f'font-family:JetBrains Mono,monospace;">'
            f'Surviving heads: <b>{", ".join(ids)}</b></div>'
        )

    return (
        f'<div style="padding:0;margin:0;">'
        f'<div style="display:flex;justify-content:space-between;align-items:baseline;gap:16px;">'
        f'<div><span style="font-size:13px;color:#64748b;">Heads specialized in bias at </span>'
        f'<span style="font-weight:700;color:#0f172a;">&alpha; = {alpha_disp}</span>'
        f'<span style="font-size:11px;color:#94a3b8;"> &middot; {corr_label}</span></div>'
        f'<div style="font-size:28px;font-weight:800;color:#ff5ca9;line-height:1;">{n_surv}'
        f'<span style="font-size:14px;color:#94a3b8;font-weight:600;"> / {n_heads}</span></div>'
        f'</div>'
        f'<div style="font-size:11px;color:#64748b;margin-top:8px;">'
        f'{cutoff_txt} &nbsp;&middot;&nbsp; per-prompt null, {n_perm:,} permutations</div>'
        f'{surv_ids_html}'
        f'<div style="display:flex;align-items:center;gap:4px;margin-top:10px;">{chips}</div>'
        f'<div style="margin-top:10px;height:8px;background:#fee2e2;border-radius:4px;position:relative;overflow:hidden;">'
        f'<div style="position:absolute;left:0;top:0;height:100%;width:{min(frac*100,100):.1f}%;'
        f'background:#ff5ca9;border-radius:4px;"></div></div>'
        f'<div style="font-size:10px;color:#94a3b8;margin-top:8px;font-style:italic;">{note}</div>'
        f'</div>'
    )


def _release_snapshot_bias(snap):
    """Drop references to a bias snapshot's tensors and force a collection.
    Mirrors ``_release_snapshot`` in ``main`` (kept local to avoid a circular
    import - ``main`` imports this module)."""
    if snap is None:
        return
    try:
        if isinstance(snap, dict):
            snap.clear()
    except Exception:
        pass
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


_BIAS_SPECIAL_TOKENS = frozenset({
    "[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]",
    "<s>", "</s>", "<pad>", "<unk>", "<mask>", "<|endoftext|>",
})


def _bias_token_char_spans(tokens, text):
    """Best-effort alignment of subword tokens back to character spans.

    Handles BERT WordPiece (``##`` continuation prefix) and GPT-2 BPE
    (``Ġ`` word-start prefix). Special tokens and any token that cannot
    be located in ``text`` map to ``None``. Comparison is case-insensitive
    so BERT uncased aligns with the original text.
    """
    spans = []
    if not tokens or text is None:
        return [None] * len(tokens or [])
    text_lower = text.lower()
    pos = 0
    for tok in tokens:
        if tok is None or tok in _BIAS_SPECIAL_TOKENS:
            spans.append(None)
            continue
        clean = tok
        if clean.startswith("##"):
            clean = clean[2:]
        elif clean.startswith("Ġ"):  # GPT-2 Ġ marks a leading space
            clean = clean[1:]
        if not clean:
            spans.append(None)
            continue
        target = clean.lower()
        idx = text_lower.find(target, pos)
        if idx < 0:
            spans.append(None)
            continue
        spans.append((idx, idx + len(clean)))
        pos = idx + len(clean)
    return spans


def _bias_build_ab_overlap_map(tokens_a, text_a, tokens_b, text_b):
    """Return ``{idx_a: [idx_b, ...]}`` linking A tokens to B tokens that
    overlap the same character span. Used for compare-models mirroring so
    BERT/GPT-2 sub-tokenisation differences don't drop selections."""
    spans_a = _bias_token_char_spans(tokens_a, text_a)
    spans_b = _bias_token_char_spans(tokens_b, text_b)
    mapping = {}
    for i, sa in enumerate(spans_a):
        if not sa:
            continue
        a_start, a_end = sa
        hits = []
        for j, sb in enumerate(spans_b):
            if not sb:
                continue
            b_start, b_end = sb
            if b_start < a_end and a_start < b_end:
                hits.append(j)
        if hits:
            mapping[i] = hits
    return mapping


def bias_server_handlers(input, output, session):
    """Create server handlers for bias analysis tab."""

    bias_running = reactive.value(False)
    bias_raw_results = reactive.value(None)  # Raw probs (no threshold)
    bias_raw_results_B = reactive.value(None)
    bias_results = reactive.value(None)      # Final labels (after threshold)
    bias_results_B = reactive.value(None)    # For comparison
    bias_history = reactive.Value([])
    ablation_results = reactive.value(None)
    ablation_results_B = reactive.value(None)
    ablation_running = reactive.value(False)
    ig_results = reactive.value(None)
    ig_results_B = reactive.value(None)
    ig_results_base = reactive.value(None)   # IG computed on base encoder
    ig_running = reactive.value(False)
    perturbation_results = reactive.value(None)
    perturbation_results_B = reactive.value(None)
    perturbation_running = reactive.value(False)
    lrp_results = reactive.value(None)
    lrp_results_B = reactive.value(None)
    lrp_running = reactive.value(False)

    # ── Propagation drilldown (layer click → per-head view) ──
    propagation_drilldown_layer = reactive.value(None)   # int or None

    # ── GUS-Net attention cache (computed on demand, keyed by text+model) ──
    _base_attn_cache = reactive.value(None)       # processed result dict
    _base_attn_cache_B = reactive.value(None)
    # ── Reranker attention cache (selected independently in the Bias sidebar) ──
    _audited_attn_cache = reactive.value(None)
    _audited_attn_cache_B = reactive.value(None)
    # Relevance evidence of the last counterfactual comparison, kept so the
    # Notebook can record it without re-running the reranker at capture time.
    _last_relevance = reactive.value(None)

    # ── Batch mode state ──
    batch_sentences = reactive.value([])
    batch_file_name = reactive.value("")
    # Per-sentence processed results of the last batch run, for the
    # prev/next navigation in the Sentence Preview card. Each entry is
    # {"index": position in file, "text": sentence, "processed": result
    # dict of the same shape as bias_results}.
    batch_result_objects = reactive.value([])
    batch_view_idx = reactive.value(0)

    # Snapshots of compare mode state - Updated ONLY on 'Analyze Bias'
    active_bias_compare_models = reactive.Value(False)
    active_bias_compare_prompts = reactive.Value(False)
    
    # Sequential Logic State
    bias_prompt_step = reactive.Value("A")

    # Cached texts for display
    bias_cached_text_A = reactive.value("")
    bias_cached_text_B = reactive.value("")

    # Counterfactual state - stores raw find_swappable_terms() result
    counterfactual_swaps = reactive.value(None)
    cf_applied_swaps = reactive.value(None)  # swaps applied in last CF compare (for consistency card)
    cf_running = reactive.value(False)        # guards against concurrent CF triggers

    # Current thresholds (synced with UI sliders) - will be updated by update_threshold_defaults
    current_thresholds_A = reactive.value({"UNFAIR": 0.5, "GEN": 0.5, "STEREO": 0.5})
    current_thresholds_B = reactive.value({"UNFAIR": 0.5, "GEN": 0.5, "STEREO": 0.5})
    
    # Analysis generation counter - incremented each time analysis completes
    bias_analysis_generation = reactive.value(0)
    bias_last_processed_generation = reactive.value(-1)

    # Snapshot of previous run state - restored when Back is clicked
    bias_snapshot = reactive.value(None)

    # Signature of the (text, model, tokens) most recently reflected in the JS
    # selection sets. Used to decide when to clear client-side token highlights
    # - threshold tweaks re-emit ``bias_results`` without changing tokens, so a
    # blanket clear on every update would wipe valid selections.
    _bias_selection_signature = reactive.value(None)

    @reactive.Effect
    @reactive.event(bias_results, bias_results_B)
    async def _clear_bias_token_selection_on_new_run():
        def _sig(res):
            if not res:
                return None
            return (
                res.get("text"),
                res.get("bias_model_key") or res.get("model_name"),
                tuple(res.get("tokens") or ()),
            )
        new_sig = (_sig(bias_results.get()), _sig(bias_results_B.get()))
        if new_sig == _bias_selection_signature.get():
            return
        _bias_selection_signature.set(new_sig)
        try:
            await session.send_custom_message("bias_clear_token_selection", {})
        except Exception:
            pass

    @reactive.effect
    async def _bias_requires_detections_badge():
        """Flag the dependent panels on their accordion headers.

        Attention x Bias and Faithfulness are computed *against* the detected
        tokens, so with none they have no input at all. Saying so on the
        collapsed header stops the analyst opening a panel and reading the
        resulting emptiness as a broken view. Before any analysis has run
        nothing is claimed either way.
        """
        def _has_detections(res):
            if not res:
                return False
            if res.get("bias_spans"):
                return True
            return any(
                lbl.get("is_biased") for lbl in (res.get("token_labels") or [])
            )

        show = bias_results.get() is not None and not (
            _has_detections(bias_results.get()) or _has_detections(bias_results_B.get())
        )
        try:
            await session.send_custom_message(
                "bias_requires_detections", {"show": bool(show)}
            )
        except Exception:
            pass

    # Style constants (_BTN_STYLE_*, _TH, _TR, etc.) are imported from
    # bias_styles at module level.


    # ── Selection reader helper ─────────────────────────────────────────

    def _read_sel(reader):
        """Read a Shiny reactive input and convert to ``list[int]``.

        Returns ``None`` when the input has not been set yet (first render)
        or is empty.  The broad ``except`` is intentional: Shiny raises
        ``SilentException`` before the first click, and we must not let
        that propagate or the renderer fails silently.
        """
        try:
            sel = reader()
            if not sel:
                return None
            return (
                [int(sel)] if isinstance(sel, (int, str))
                else [int(x) for x in sel if x is not None]
            )
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            return None

    def _map_sel_a_to_b(sel_a, res_a, res_b):
        """Map selected token indices from model A to model B by content.

        In compare-models mode BERT and GPT-2 tokenize the same text
        differently, so the same word lives at different indices.  This
        helper matches by cleaned token text (case-insensitive) and
        returns a list of B indices, or ``None`` if *sel_a* is empty.
        """
        if not sel_a or not res_a or not res_b:
            return None
        toks_a = [t.replace("##", "").replace("\u0120", "").lower()
                  for t in res_a.get("tokens", [])]
        toks_b = [t.replace("##", "").replace("\u0120", "").lower()
                  for t in res_b.get("tokens", [])]
        mapped = []
        used = set()
        for idx_a in sel_a:
            if idx_a >= len(toks_a):
                continue
            word = toks_a[idx_a]
            if not word:
                continue
            for j, tb in enumerate(toks_b):
                if tb == word and j not in used:
                    mapped.append(j)
                    used.add(j)
                    break
        return mapped if mapped else None

    # ── Attention Source helpers ──────────────────────────────────────────

    def _get_attn_source_mode(input_id: str = "bias_attn_source") -> str:
        """Read the current attention source mode from a hidden input.

        Default is ``"gusnet"`` because ``heavy_bias_compute`` loads
        ``_GUSNET_TO_ENCODER`` (the fine-tuned model) as the encoder.
        """
        try:
            if _bias_reranker_enabled():
                return "audited"
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
        try:
            val = getattr(input, input_id)()
            if val in ("base", "gusnet", "compare", "audited"):
                return val
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass
        return "gusnet"

    def _selected_reranker_model() -> str:
        """Reranker selected inside Bias, independent of Attention state."""
        try:
            model_name = input.bias_reranker_model()
        except Exception:
            model_name = RERANKER_DEFAULT
        if not model_name or not ModelManager.is_cross_encoder(model_name):
            return RERANKER_DEFAULT
        return str(model_name)

    def _bias_reranker_enabled() -> bool:
        try:
            value = input.bias_use_reranker()
            return value is True or str(value).strip().lower() in {
                "1", "true", "yes", "on"
            }
        except Exception:
            return False

    def _reranker_compatible_bias_key(model_key: str) -> str:
        """Keep reranker audits on a WordPiece-compatible GUS-Net trunk."""
        if not _bias_reranker_enabled():
            return model_key
        try:
            from ..bias.gusnet_detector import MODEL_REGISTRY
            if MODEL_REGISTRY.get(model_key, {}).get("architecture") == "bert":
                return model_key
        except Exception:
            _logger.debug("Could not validate GUS-Net architecture", exc_info=True)
        return "gusnet-bert"

    def _normalize_attn_source_mode(mode: str) -> str:
        """Passthrough - _get_attn_source_mode already returns a valid value."""
        return mode if mode in ("gusnet", "base", "compare", "audited") else "gusnet"

    def _get_bar_threshold() -> float:
        """Current BAR specialization cut-off from the UI slider.

        Falls back to the cut-off calibrated for the model under audit when
        the input is not available (e.g. outside a reactive context). A flat
        2.5 there would apply the BERT cut-off to a reranker."""
        try:
            with reactive.isolate():
                return float(input.bias_bar_threshold())
        except Exception:
            return _bar_default_for_audited()

    def _get_base_resolved(res, cache_rv):
        """Return a processed base-encoder-attention result.

        ``heavy_bias_compute`` already loads the GUS-Net model as the encoder
        (via ``_GUSNET_TO_ENCODER``), so ``res`` contains **GUS-Net** attentions.
        This helper loads the original pretrained base model (e.g.
        ``bert-base-uncased``) on demand and caches the result.
        """
        if not res:
            return None
        # The cache is plain memoisation, not app state: read it inside
        # isolate() so a renderer that fills the cache on a miss does not
        # register a dependency on it and then invalidate itself mid-render
        # when it calls set() below (that self-invalidation desyncs the
        # client's output-state tracker and re-runs the renderer twice).
        with reactive.isolate():
            cached = cache_rv.get()
        cache_key = (res.get("text"), res.get("bias_model_key"))
        if cached and (cached.get("text"), cached.get("bias_model_key")) == cache_key:
            return cached
        try:
            raw_base = _load_base_encoder_attention_for_text(res["text"], res["bias_model_key"])
            thresholds = raw_base.get("effective_thresholds", {"GEN": 0.5, "UNFAIR": 0.5, "STEREO": 0.5})
            # Mirror the UI's optimized-thresholds toggle so the base-encoder
            # view applies the SAME decision rule as the GUS-Net view -
            # otherwise Base-vs-GUS-Net detection differences can come from
            # the threshold approximation instead of the models.
            try:
                _use_opt = bool(input.bias_use_optimized())
            except Exception:
                _use_opt = True
            processed = _process_raw_bias_result(raw_base, thresholds, use_optimized=_use_opt, bar_threshold=_get_bar_threshold())
            if processed:
                cache_rv.set(processed)
            return processed
        except Exception:
            _logger.exception("[attn-source] Base encoder attention load failed")
            return None

    def _relevance_one(res):
        """Relevance logit of a single analysed text under the Bias reranker.

        Returns ``None`` for anything that is not a reranker, which keeps the
        reading out of the summary for BERT and GPT-2. The text carries the
        pair as ``query [SEP] passage``; a text without the separator is
        scored against an empty query rather than guessed at.
        """
        if not _bias_reranker_enabled():
            return None
        model_name = _selected_reranker_model()
        if not model_name or not ModelManager.is_cross_encoder(model_name):
            return None
        text = (res or {}).get("text") or ""
        if not text:
            return None
        query, sep, passage = text.partition("[SEP]")
        if not sep:
            query, passage = "", text
        try:
            return ModelManager.score_pair(model_name, query.strip(), passage.strip())
        except Exception:
            _logger.exception("[relevance] Could not score the pair with the reranker")
            return None

    def _relevance_pair(res_A, res_B):
        """Relevance logits of both texts under the Bias reranker.

        Returns ``None`` for anything that is not a reranker, which is what
        keeps the row out of the card for BERT and GPT-2.
        """
        if not _bias_reranker_enabled():
            return None
        model_name = _selected_reranker_model()
        if not model_name or not ModelManager.is_cross_encoder(model_name):
            return None

        def _score(res):
            return _relevance_one(res)

        try:
            a, b = _score(res_A), _score(res_B)
        except Exception:
            _logger.exception("[consistency] Could not score the pair with the reranker")
            return None
        if a is None or b is None:
            return None
        return (a, b)

    # BAR specialization cut-offs, one per set of weights. The 2.5 default
    # comes from the v9 permutation null on the BERT trunk; the reranker was
    # recalibrated the same way (full v9 dataset, 200 permutations,
    # alpha=0.05). Applying 2.5 there would mark almost nothing.
    _BAR_DEFAULTS = {
        "cross-encoder/ms-marco-MiniLM-L-6-v2": 1.62,
        "cross-encoder/ms-marco-MiniLM-L-12-v2": 1.81,
    }

    # The 99th percentile of the same permutation null, from
    # dataset/thresholds_results/bar_bsr/thresholds_reranker_full.json.
    _BAR_STRONG_DEFAULTS = {
        "cross-encoder/ms-marco-MiniLM-L-6-v2": 2.71,
        "cross-encoder/ms-marco-MiniLM-L-12-v2": 3.38,
    }

    _BAR_LABELS = {
        "cross-encoder/ms-marco-MiniLM-L-6-v2": "MS MARCO MiniLM L-6",
        "cross-encoder/ms-marco-MiniLM-L-12-v2": "MS MARCO MiniLM L-12",
    }

    def _bar_default_for_audited():
        """Calibrated BAR cut-off for the optional Bias reranker."""
        if not _bias_reranker_enabled():
            return 2.5
        model_name = _selected_reranker_model()
        return _BAR_DEFAULTS.get(str(model_name), 2.5)

    def _bar_strong_for_audited():
        """The alpha=0.01 cut-off for the weights in force."""
        if not _bias_reranker_enabled():
            return 5.3
        return _BAR_STRONG_DEFAULTS.get(str(_selected_reranker_model()), 5.3)

    def _bar_weights_label():
        """Name the audited reranker, or None for the BERT/GPT-2 pair."""
        if not _bias_reranker_enabled():
            return None
        return _BAR_LABELS.get(str(_selected_reranker_model()), "the audited reranker")

    def _bar_threshold_value():
        """The BAR cut-off in force: the slider, else the calibrated default."""
        try:
            return float(input.bias_bar_threshold())
        except Exception:
            return _bar_default_for_audited()

    def _remember_relevance(res_A, res_B):
        """Compute the relevance pair and keep it for the Notebook."""
        pair = _relevance_pair(res_A, res_B)
        if pair is None:
            _last_relevance.set(None)
            return None
        _last_relevance.set({
            "model": _selected_reranker_model(),
            "relevance_a": pair[0],
            "relevance_b": pair[1],
            "relevance_delta": pair[1] - pair[0],
        })
        return pair

    def _attn_dims(res):
        """(layers, heads) of the attention held in a bias result.

        The toolbar sliders are bounded by these, so a six-layer reranker
        stops offering twelve layers. Falls back to the BERT base shape when
        the result carries no attention yet.
        """
        try:
            attentions = res.get("attentions") if isinstance(res, dict) else None
            if attentions:
                return len(attentions), int(attentions[0].shape[1])
        except Exception:
            _logger.debug("Could not read attention dims", exc_info=True)
        return 12, 12

    def _get_audited_resolved(res, cache_rv):
        """Processed result whose attention comes from the audited model.

        The reranker is selected in the Bias sidebar, so the cache key carries
        its name and changing it recomputes even when the text is unchanged.
        """
        if not res:
            return None
        model_name = _selected_reranker_model()
        with reactive.isolate():
            cached = cache_rv.get()
        cache_key = (res.get("text"), res.get("bias_model_key"), model_name)
        if cached and (cached.get("text"), cached.get("bias_model_key"),
                       cached.get("model_name")) == cache_key:
            return cached
        try:
            raw = _load_audited_model_attention_for_text(
                res["text"], res["bias_model_key"], model_name)
            thresholds = raw.get("effective_thresholds",
                                 {"GEN": 0.5, "UNFAIR": 0.5, "STEREO": 0.5})
            try:
                _use_opt = bool(input.bias_use_optimized())
            except Exception:
                _use_opt = True
            processed = _process_raw_bias_result(
                raw, thresholds, use_optimized=_use_opt,
                bar_threshold=_get_bar_threshold())
            if processed:
                cache_rv.set(processed)
            return processed
        except Exception:
            _logger.exception("[attn-source] Audited model attention load failed")
            return None

    def _resolve_source_for_render(res, base_cache, mode):
        """Pick the right result dict for the active attention source mode.

        ``res`` from ``heavy_bias_compute`` is always **GUS-Net** attention
        (because ``_GUSNET_TO_ENCODER`` maps to the fine-tuned model).

        Returns ``(data_for_render, source_label)``.
        """
        if mode == "audited":
            audited_cache = (
                _audited_attn_cache_B
                if base_cache is _base_attn_cache_B
                else _audited_attn_cache
            )
            audited = _get_audited_resolved(res, audited_cache)
            if audited:
                return audited, "Reranker + GUS-Net"
            return res, "GUS-Net"  # fallback if the audited model fails to load
        if mode == "base":
            base = _get_base_resolved(res, base_cache)
            if base:
                return base, "Base Encoder"
            return res, "GUS-Net"  # fallback if base load fails
        # mode == "gusnet" or default → use res as-is (already GUS-Net)
        return res, "GUS-Net"

    def _toolbar_dims(res):
        """Dimensions of the attention source currently shown in Bias."""
        source_mode = _get_attn_source_mode("bias_attn_source")
        resolved, _ = _resolve_source_for_render(
            res, _base_attn_cache, source_mode
        )
        return _attn_dims(resolved)

    def _resolve_faithfulness_results():
        """Resolve which results faithfulness analyses should run against."""
        res_A = bias_results.get()
        if not res_A:
            return None, None, False

        compare_models = active_bias_compare_models.get()
        compare_prompts = active_bias_compare_prompts.get()
        if compare_models or compare_prompts:
            res_B = bias_results_B.get()
            # Both sides must go through the attention-source resolution,
            # or a reranker audit run in compare mode silently falls back
            # to the GUS-Net trunk and attributes the detector decision
            # instead of the relevance logit. "compare" is not reachable
            # here (the UI hides it in compare modes), so it maps to the
            # default source.
            src = _normalize_attn_source_mode(
                _get_attn_source_mode("bias_attn_source"))
            if src == "compare":
                src = "gusnet"
            res_A_src, _ = _resolve_source_for_render(
                res_A, _base_attn_cache, src)
            res_B_src = None
            if res_B:
                res_B_src, _ = _resolve_source_for_render(
                    res_B, _base_attn_cache_B, src)
            return res_A_src, res_B_src, bool(res_B_src)

        source_mode = _get_attn_source_mode("bias_attn_source")
        if source_mode == "compare":
            res_base = _get_base_resolved(res_A, _base_attn_cache)
            if res_base:
                return res_base, res_A, True

        res_render, _ = _resolve_source_for_render(res_A, _base_attn_cache, source_mode)
        return res_render, None, False

    def _source_badge_html(label: str) -> str:
        """Small inline badge indicating the attention source."""
        if "reranker" in label.lower():
            color = "#8b5cf6"
            bg = "rgba(139,92,246,0.12)"
        elif "gus" in label.lower():
            color = "#ff5ca9"
            bg = "rgba(255,92,169,0.12)"
        else:
            color = "#60a5fa"
            bg = "rgba(96,165,250,0.12)"
        return (
            f'<span style="display:inline-flex;align-items:center;gap:4px;'
            f'padding:2px 8px;border-radius:4px;font-size:9px;font-weight:700;'
            f'letter-spacing:0.4px;text-transform:uppercase;'
            f'color:{color};background:{bg};border:1px solid {color}20;'
            f'margin-left:8px;vertical-align:middle;">'
            f'{label}</span>'
        )


    # ── Defaults Logic ──
    @reactive.Effect
    def update_threshold_defaults():
        """Update UI sliders with model-specific optimized thresholds for Model A and B."""
        vk_A = input.bias_model_key()

        # Determine if we need thresholds for B (Models or Prompts comparison)
        compare_active = False
        vk_B = None
        try:
            if input.bias_compare_mode():
                compare_active = True
                vk_B = input.bias_model_key_B()
            elif input.bias_compare_prompts_mode():
                compare_active = True
                vk_B = vk_A # Same model for both prompts
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

        from attention_app.bias.gusnet_detector import MODEL_REGISTRY

        def _get_model_defaults(vk):
            if not vk:
                return {"GEN": 0.5, "UNFAIR": 0.5, "STEREO": 0.5}

            cfg = MODEL_REGISTRY.get(vk)
            if not cfg:
                return {"GEN": 0.5, "UNFAIR": 0.5, "STEREO": 0.5}

            opt = cfg.get("optimized_thresholds")
            # Auto-load from .npy if available (same as GusNetDetector)
            npy_path = Path(cfg["path"]) / "optimized_thresholds.npy"
            if npy_path.exists():
                opt = np.load(str(npy_path), allow_pickle=False).tolist()
            defaults = {"GEN": 0.5, "UNFAIR": 0.5, "STEREO": 0.5}

            if opt:
                cat_indices = cfg.get("category_indices", {})
                for cat, indices in cat_indices.items():
                    if cat in defaults:
                        vals = [opt[i] for i in indices if i < len(opt)]
                        if vals:
                            defaults[cat] = sum(vals) / len(vals)
            return defaults

        # Get thresholds for A
        defaults_A = _get_model_defaults(vk_A)

        # Update server state immediately (so UI always shows latest thresholds)
        current_thresholds_A.set(defaults_A)

        # Get thresholds for B if any comparison mode is active
        msg_defaults = defaults_A.copy()
        if compare_active:
            defaults_B = _get_model_defaults(vk_B)
            current_thresholds_B.set(defaults_B)
            # Prefix with _B for the UI handler
            for cat, val in defaults_B.items():
                msg_defaults[f"{cat}_B"] = val

        # Send to UI
        if msg_defaults:
            asyncio.create_task(session.send_custom_message("set_bias_thresholds", msg_defaults))

    # ── History Logic ──
    
    @reactive.Effect
    @reactive.event(input.analyze_bias_btn)
    def update_bias_history():
        text = input.bias_input_text().strip()
        if not text:
            return

        # Deduplicate using normalized comparison
        hist = [h for h in bias_history() if h.strip() != text]
        hist.insert(0, text)
        hist = hist[:15]

        bias_history.set(hist)

    @output
    @render.ui
    def bias_history_list():
        hist = bias_history()
        if not hist:
            return ui.div("No history yet.", style="padding:10px; color:#94a3b8; font-style:italic;")

        items = []
        for text in hist:
            display_text = (text[:60] + "...") if len(text) > 60 else text
            # json.dumps JS-escapes quotes/backslashes; htmltools then
            # HTML-escapes the attribute. html.escape alone is NOT enough
            # here: the HTML parser un-escapes entities before the JS runs,
            # so a quote in the text would break out of the JS string.
            js_arg = json.dumps(text.replace('\n', ' '))
            items.append(
                ui.div(
                    display_text,
                    class_="history-item",
                    onclick=f"selectBiasHistoryItem({js_arg})"
                )
            )
        return ui.div(*items)

    @reactive.Effect
    def update_bias_results_live():
        """Update bias results when threshold sliders change (without re-running inference).

        Sliders are the ONLY reactive triggers. current_thresholds_A/B are read via
        isolate() so that .set() calls inside this function do NOT cause re-triggers.
        """
        # ── Read slider inputs (these ARE reactive triggers) ──
        try:
            t_unfair = float(input.bias_thresh_unfair())
        except (Exception, ValueError, TypeError):
            t_unfair = 0.5
        try:
            t_gen = float(input.bias_thresh_gen())
        except (Exception, ValueError, TypeError):
            t_gen = 0.5
        try:
            t_stereo = float(input.bias_thresh_stereo())
        except (Exception, ValueError, TypeError):
            t_stereo = 0.5

        try:
            t_unfair_b = float(input.bias_thresh_unfair_b())
        except (Exception, ValueError, TypeError):
            t_unfair_b = 0.5
        try:
            t_gen_b = float(input.bias_thresh_gen_b())
        except (Exception, ValueError, TypeError):
            t_gen_b = 0.5
        try:
            t_stereo_b = float(input.bias_thresh_stereo_b())
        except (Exception, ValueError, TypeError):
            t_stereo_b = 0.5

        manual_thresholds_A = {"UNFAIR": t_unfair, "GEN": t_gen, "STEREO": t_stereo}
        manual_thresholds_B = {"UNFAIR": t_unfair_b, "GEN": t_gen_b, "STEREO": t_stereo_b}

        # ── Read everything else via isolate() to avoid extra re-triggers ──
        with reactive.isolate():
            # GUARD: Don't run if analysis is in progress
            if bias_running.get():
                return

            # GUARD: Skip the first call after a fresh analysis (stale slider values)
            current_gen = bias_analysis_generation.get()
            last_gen = bias_last_processed_generation.get()
            if current_gen > last_gen:
                bias_last_processed_generation.set(current_gen)
                return

            raw_A = bias_raw_results.get()
            raw_B = bias_raw_results_B.get()

            if not raw_A and not raw_B:
                return

            # Check A model-key consistency
            a_model_matches = True
            try:
                live_key_A = input.bias_model_key()
                if raw_A and live_key_A and raw_A.get("bias_model_key") != live_key_A:
                    a_model_matches = False
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
                pass

            try:
                use_opt = input.bias_use_optimized()
            except Exception:
                use_opt = False

            # Compare with last-processed thresholds (no reactive dependency)
            prev_A = current_thresholds_A.get()
            prev_B = current_thresholds_B.get()
            changed_A = prev_A != manual_thresholds_A
            changed_B = prev_B != manual_thresholds_B

            if not changed_A and not changed_B:
                return

            # Persist new values (isolate prevents re-trigger)
            if changed_A:
                current_thresholds_A.set(manual_thresholds_A)
            if changed_B:
                current_thresholds_B.set(manual_thresholds_B)

            # Determine if compare mode is active
            try:
                live_compare_models = bool(input.bias_compare_mode())
            except Exception:
                live_compare_models = bool(active_bias_compare_models.get())
            try:
                live_compare_prompts = bool(input.bias_compare_prompts_mode())
            except Exception:
                live_compare_prompts = bool(active_bias_compare_prompts.get())

            update_B = bool(raw_B) and changed_B and (live_compare_models or live_compare_prompts)

            # Process A
            if raw_A and changed_A and a_model_matches:
                res_A = _process_raw_bias_result(raw_A, manual_thresholds_A, use_optimized=use_opt, bar_threshold=_get_bar_threshold())
                bias_results.set(res_A)

            # Process B
            if raw_B and update_B:
                res_B = _process_raw_bias_result(raw_B, manual_thresholds_B, use_optimized=use_opt, bar_threshold=_get_bar_threshold())
                bias_results_B.set(res_B)

    @reactive.Effect
    @reactive.event(bias_history)
    def update_bias_history_list():
        """Inject history HTML directly into the dropdown (mirrors attention tab)."""
        history = bias_history.get()
        html_content = ""
        if not history:
            html_content = '<div style="padding:10px;color:#94a3b8;font-style:italic;">No history yet.</div>'
        else:
            for item in history:
                display = (item[:60] + "...") if len(item) > 60 else item
                # JS-escape via json.dumps, then HTML-escape for the raw
                # attribute context (html.escape alone is not JS-safe: the
                # parser un-escapes entities before the JS string is read).
                js_arg = _html.escape(json.dumps(item.replace('\n', ' ')), quote=True)
                display_safe = _html.escape(display)
                html_content += (
                    f'<div class="history-item" '
                    f'onclick="selectBiasHistoryItem({js_arg})">'
                    f'{display_safe}</div>'
                )

        js_code = f"""
            var dropdown = document.getElementById('bias-history-dropdown');
            if (dropdown) {{
                dropdown.innerHTML = {json.dumps(html_content)};
            }}
        """
        ui.insert_ui(
            selector="body", where="beforeEnd",
            ui=ui.tags.script(js_code),
        )

    @reactive.Effect
    async def sync_bias_history_storage():
        """Persist bias history to localStorage (mirrors attention tab)."""
        await session.send_custom_message("update_bias_history", bias_history())

    @reactive.Effect
    @reactive.event(input.restored_bias_history)
    def restore_bias_history():
        """Restore bias history from localStorage on page load."""
        if input.restored_bias_history():
            raw = input.restored_bias_history()
            unique = []
            for item in raw:
                clean_item = item.strip()
                if clean_item and clean_item not in unique:
                    unique.append(clean_item)
            bias_history.set(unique)

    # ── Sequential Button Logic ──
    @reactive.Effect
    @reactive.event(input.bias_active_prompt_tab)
    def update_bias_step_state():
        # Keep python state in sync with JS state
        step = input.bias_active_prompt_tab()
        if step:
            bias_prompt_step.set(step)

    @reactive.Effect
    @reactive.event(input.bias_compare_prompts_mode)
    async def reset_bias_prompt_step_on_mode_off():
        """Reset the wizard step to A when Compare Prompts is turned off.

        Kept separate from the label updater so the reset invariant
        ("leaving compare-prompts must clear step B") doesn't get
        accidentally broken when the label-rendering rules evolve.
        """
        try:
            prompts_mode = input.bias_compare_prompts_mode()
        except Exception:
            prompts_mode = False

        if prompts_mode:
            return
        if bias_prompt_step.get() != "B":
            return
        bias_prompt_step.set("A")
        await session.send_custom_message("bias_switch_prompt_tab", {"tab": "A"})

    @reactive.Effect
    @reactive.event(input.bias_compare_prompts_mode, bias_prompt_step)
    async def update_bias_button_label():
        """Update the Analyze Bias button label based on mode and step.

        - Compare Prompts mode on Step A → "Prompt B ➜"
        - Compare Prompts mode on Step B → "Analyze Bias"
        - Compare Models mode             → "Analyze Bias"
        - Single mode                     → "Analyze Bias"

        Pure read-only - the wizard step reset lives in
        ``reset_bias_prompt_step_on_mode_off``.
        """
        try:
            prompts_mode = input.bias_compare_prompts_mode()
        except Exception:
            prompts_mode = False

        step = bias_prompt_step.get()
        label = "Prompt B ➜" if (prompts_mode and step == "A") else "Analyze Bias"
        await session.send_custom_message("update_bias_button_label", {"label": label})

    # ── Export Infrastructure ──

    _BIAS_EXPORT_FOLDER_MAP = {
        "json": "downloads/json",
        "csv": "downloads/csv",
        "png": "downloads/png",
    }

    def generate_bias_export_filename(section, ext="csv", is_b=False, incl_timestamp=True, data_type=None):
        """Generate export filename for bias section exports."""
        try:
            bias_key = input.bias_model_key()
        except Exception:
            bias_key = "gusnet-bert"

        compare_models = active_bias_compare_models.get()
        compare_prompts = active_bias_compare_prompts.get()

        parts = [f"bias_{section}"]
        if data_type:
            parts.append(data_type)
        parts.append(bias_key)

        if compare_models:
            parts.append("ModelB" if is_b else "ModelA")
        if compare_prompts:
            parts.append("PromptB" if is_b else "PromptA")
        if incl_timestamp:
            parts.append(datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))

        return f"{'_'.join(parts)}.{ext}"

    def save_bias_export_to_folder(content, filename):
        """Save export content to the appropriate project folder."""
        ext = filename.rsplit('.', 1)[-1] if '.' in filename else ''
        folder = _BIAS_EXPORT_FOLDER_MAP.get(ext)
        if "session" in filename and ext == "json":
            folder = "downloads/sessions"
        if folder and content and not content.startswith("Error") and not content.startswith("No data"):
            try:
                filepath = Path(folder) / Path(filename).name
                filepath.parent.mkdir(parents=True, exist_ok=True)
                filepath.write_text(content, encoding='utf-8')
            except Exception as e:
                logging.getLogger(__name__).warning("save_bias_export_to_folder failed: %s", e)

    def sticky_filename(gen):
        """Wrap a filename generator so one download uses one name.

        Shiny reads the `filename` thunk before it consumes the handler's
        generator (shiny/session/_session.py, the download branch), so calling
        the generator a second time for the on-disk copy re-runs
        `datetime.now()` and the two names drift by a second or more. The
        thunk keeps what it produced; `take()` returns that and clears it, so
        the next download still gets a fresh timestamp.
        """
        box = {}

        def thunk():
            box["value"] = gen()
            return box["value"]

        def take():
            return box.pop("value", None) or gen()

        thunk.take = take
        return thunk

    def auto_save_bias_download(section, ext, **gen_kwargs):
        """Decorator replacing @render.download that also saves a copy."""
        filename_fn = sticky_filename(
            lambda: generate_bias_export_filename(section, ext, **gen_kwargs))
        def decorator(fn):
            @render.download(filename=filename_fn)
            @functools.wraps(fn)
            def wrapper():
                parts = []
                for chunk in fn():
                    parts.append(str(chunk) if not isinstance(chunk, str) else chunk)
                    yield chunk
                if parts:
                    content = "".join(parts)
                    fname = filename_fn.take()
                    save_bias_export_to_folder(content, fname)
            return wrapper
        return decorator

    def _safe_threshold():
        """Read bias_threshold input, falling back to 0.5 if unavailable."""
        try:
            return float(input.bias_threshold())
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            return 0.5

    # ── Session Logic ──

    bias_session_filename = sticky_filename(
        lambda: f"bias_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

    @render.download(filename=bias_session_filename)
    def save_bias_session():
        data = {
            "type": "bias_analysis",
            "timestamp": datetime.now().isoformat(),
            "text": input.bias_input_text(),
        }

        # Bias model key
        try:
            data["bias_model_key"] = input.bias_model_key()
        except Exception:
            data["bias_model_key"] = "gusnet-bert"

        try:
            data["bias_use_reranker"] = _bias_reranker_enabled()
        except Exception:
            data["bias_use_reranker"] = False
        try:
            data["bias_reranker_model"] = input.bias_reranker_model()
        except Exception:
            data["bias_reranker_model"] = RERANKER_DEFAULT

        # Compare modes
        try:
            data["bias_compare_mode"] = bool(input.bias_compare_mode())
        except Exception:
            data["bias_compare_mode"] = False
        try:
            data["bias_compare_prompts_mode"] = bool(input.bias_compare_prompts_mode())
        except Exception:
            data["bias_compare_prompts_mode"] = False

        # Conditional: Model B / Text B
        if data["bias_compare_mode"]:
            try:
                data["bias_model_key_B"] = input.bias_model_key_B()
            except Exception:
                data["bias_model_key_B"] = "gusnet-gpt2"
        if data["bias_compare_prompts_mode"]:
            try:
                data["bias_input_text_B"] = input.bias_input_text_B()
            except Exception:
                data["bias_input_text_B"] = ""

        # Per-class thresholds A
        for key in ["bias_thresh_unfair", "bias_thresh_gen", "bias_thresh_stereo"]:
            try:
                data[key] = float(getattr(input, key)())
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
                pass
        # Per-class thresholds B
        for key in ["bias_thresh_unfair_b", "bias_thresh_gen_b", "bias_thresh_stereo_b"]:
            try:
                data[key] = float(getattr(input, key)())
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
                pass

        # Layer / Head / Top-K
        try:
            data["bias_attn_layer"] = input.bias_attn_layer()
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass
        try:
            data["bias_attn_head"] = input.bias_attn_head()
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass
        try:
            data["bias_top_k"] = int(input.bias_top_k())
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass
        # BAR specialization threshold (calibrated; user may have moved it)
        try:
            data["bias_bar_threshold"] = float(input.bias_bar_threshold())
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

        # Reproducibility metadata
        try:
            model_key = data.get("bias_model_key", "gusnet-bert")
            from ..bias.gusnet_detector import MODEL_REGISTRY
            hf_path = MODEL_REGISTRY.get(model_key, {}).get("path")
            data["reproducibility"] = get_reproducibility_info(
                data.get("text", ""), model_name=hf_path
            )
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

        content = json.dumps(data, indent=2)
        # Also save to downloads/sessions/, under the same name the browser gets
        save_bias_export_to_folder(content, bias_session_filename.take())
        # Must yield, not return: @render.download treats a returned str as a
        # file path and stats it (WinError 123 on the JSON payload).
        yield content

    @reactive.Effect
    @reactive.event(input.load_bias_session_upload)
    async def load_bias_session():
        file_info = input.load_bias_session_upload()
        if not file_info:
            return

        try:
            with open(file_info[0]["datapath"], "r") as f:
                data = json.load(f)

            # 1. Restore compare modes first (triggers UI rebuild)
            compare_mode = data.get("bias_compare_mode", False)
            compare_prompts = data.get("bias_compare_prompts_mode", False)

            # Use JS to set switch values (standard Shiny switches). Pass
            # shinyId so the handler also pushes the value back as a Shiny
            # input: without it the server-side mode stays False, and every
            # B-side field (prompt B, thresholds B) is then treated as
            # inactive - including by the Auditor Notebook capture.
            if compare_mode:
                await session.send_custom_message("bias_toggle_switch",
                    {"id": "bias_compare_mode", "checked": True,
                     "shinyId": "bias_compare_mode"})
            if compare_prompts:
                await session.send_custom_message("bias_toggle_switch",
                    {"id": "bias_compare_prompts_mode", "checked": True,
                     "shinyId": "bias_compare_prompts_mode"})

            # 2. Wait for UI to rebuild, then restore controls via JS
            await asyncio.sleep(0.3)

            restore_data = {}
            if "bias_model_key" in data:
                restore_data["bias_model_key"] = data["bias_model_key"]
            if "bias_model_key_B" in data:
                restore_data["bias_model_key_B"] = data["bias_model_key_B"]
            if "bias_use_reranker" in data:
                restore_data["bias_use_reranker"] = bool(data["bias_use_reranker"])
            if "bias_reranker_model" in data:
                restore_data["bias_reranker_model"] = data["bias_reranker_model"]

            if restore_data:
                await session.send_custom_message("restore_bias_session_controls", restore_data)

            # 3. Restore text inputs
            if "text" in data:
                await session.send_custom_message("bias_set_textarea",
                    {"id": "bias_input_text", "value": data["text"]})
            if "bias_input_text_B" in data:
                await session.send_custom_message("bias_set_textarea",
                    {"id": "bias_input_text_B", "value": data["bias_input_text_B"]})

            # 3b. A compare-prompts session was saved from the *completed*
            # two-prompt state, so land there. Without this the wizard step
            # stays "A": prompt B is left hidden behind the tab and the
            # analyse button intercepts the click as "Prompt B ->" instead of
            # running (see the step == "A" branch in the analyse handler).
            if compare_prompts:
                await asyncio.sleep(0.3)
                await session.send_custom_message("bias_switch_prompt_tab", {"tab": "B"})
                bias_prompt_step.set("B")

            # 4. Restore per-class thresholds via JS slider updates
            thresh_map = {
                "bias_thresh_unfair":   "bias-thresh-unfair",
                "bias_thresh_gen":      "bias-thresh-gen",
                "bias_thresh_stereo":   "bias-thresh-stereo",
                "bias_thresh_unfair_b": "bias-thresh-unfair-b",
                "bias_thresh_gen_b":    "bias-thresh-gen-b",
                "bias_thresh_stereo_b": "bias-thresh-stereo-b",
            }
            for input_key, slider_id in thresh_map.items():
                if input_key in data:
                    val = float(data[input_key])
                    await session.send_custom_message("bias_set_slider",
                        {"id": slider_id, "value": val, "inputId": input_key})

            # 5. Restore layer/head selections (after a small delay for selects to populate)
            await asyncio.sleep(0.2)
            if "bias_attn_layer" in data:
                ui.update_select("bias_attn_layer", selected=str(data["bias_attn_layer"]))
            if "bias_attn_head" in data:
                ui.update_select("bias_attn_head", selected=str(data["bias_attn_head"]))
            if "bias_top_k" in data:
                top_k = int(data["bias_top_k"])
                await session.send_custom_message("bias_set_slider",
                    {"id": "bias-topk-slider", "value": top_k, "inputId": "bias_top_k"})
            if "bias_bar_threshold" in data:
                await session.send_custom_message("bias_set_slider",
                    {"id": "bias-bar-threshold-slider",
                     "value": float(data["bias_bar_threshold"]),
                     "inputId": "bias_bar_threshold"})

            ui.notification_show("Bias session loaded successfully.", type="message", duration=3)

        except Exception:
            _logger.exception("Error loading bias session")
            ui.notification_show("Error loading session. Please check the file format.", type="error")

    # ── CSV Export Handlers (8 pairs: A and B) ──
    # Body helpers are imported from bias_exports; A/B stubs pick the reactive source.

    def _csv_combined(res):
        """Thin wrapper: reads reactive input for layer/head, delegates to pure fn."""
        try:
            l_idx = int(input.bias_attn_layer())
            h_idx = int(input.bias_attn_head())
        except Exception:
            l_idx, h_idx = 0, 0
        return _csv_combined_fn(res, l_idx, h_idx)

    def _csv_matrix(res):
        """Thin wrapper: 'specialized' column follows the live BAR-threshold slider."""
        try: bar_th = float(input.bias_bar_threshold())
        except Exception: bar_th = _bar_default_for_audited()
        return _csv_matrix_fn(res, bar_threshold=bar_th)

    def _csv_top_heads(res):
        """Thin wrapper: row count and 'specialized' follow the Top-K / BAR sliders."""
        try: k = int(input.bias_top_k())
        except Exception: k = 5
        try: bar_th = float(input.bias_bar_threshold())
        except Exception: bar_th = _bar_default_for_audited()
        return _csv_top_heads_fn(res, k=k, bar_threshold=bar_th)

    # Attention-derived sections must export what the on-screen panel shows,
    # which depends on the Source Attention toggle (GUS-Net / Base / Compare).
    _ATTN_SOURCE_SECTIONS = {"combined", "matrix", "propagation", "top_heads"}

    def _export_source_res_A(res):
        """Resolve the result the A-side attention panel is showing."""
        src = _normalize_attn_source_mode(_get_attn_source_mode("bias_attn_source"))
        if src == "compare":
            # In source-compare views the left/A panel shows the Base Encoder.
            return _get_base_resolved(res, _base_attn_cache) or res
        if src == "base":
            return _resolve_source_for_render(res, _base_attn_cache, src)[0]
        return res

    def _export_source_res_B():
        """Resolve the result the B-side attention panel is showing."""
        src = _normalize_attn_source_mode(_get_attn_source_mode("bias_attn_source"))
        if src == "compare":
            # Source-compare wins over model/prompt compare in the views:
            # the right/_B panel shows the GUS-Net attentions of result A.
            return bias_results.get()
        res_B = bias_results_B.get()
        if res_B is not None and src == "base":
            return _resolve_source_for_render(res_B, _base_attn_cache_B, src)[0]
        return res_B

    def _bias_export_ab(section, ext, body_fn, name):
        """Register A + B download handlers that share *body_fn(res) -> str*."""
        source_aware = section in _ATTN_SOURCE_SECTIONS

        def _a():
            res = bias_results.get()
            if res and source_aware:
                res = _export_source_res_A(res)
            if not res:
                yield "No data available"; return
            yield body_fn(res)
        _a.__name__ = name
        auto_save_bias_download(section, ext)(_a)

        def _b():
            res = _export_source_res_B() if source_aware else bias_results_B.get()
            if not res:
                yield "No data available"; return
            yield body_fn(res)
        _b.__name__ = f"{name}_B"
        auto_save_bias_download(section, ext, is_b=True)(_b)

    _bias_export_ab("summary",     "csv", _csv_summary_fn,     "export_bias_summary")
    _bias_export_ab("spans",       "csv", _csv_spans_fn,       "export_bias_spans")
    _bias_export_ab("strip",       "csv", _csv_strip_fn,       "export_bias_strip")
    _bias_export_ab("confidence",  "csv", _csv_confidence_fn,   "export_bias_confidence")
    _bias_export_ab("combined",    "csv", _csv_combined,        "export_bias_combined")
    _bias_export_ab("matrix",      "csv", _csv_matrix,          "export_bias_matrix")
    _bias_export_ab("propagation", "csv", _csv_propagation_fn,  "export_bias_propagation")
    _bias_export_ab("top_heads",   "csv", _csv_top_heads,       "export_bias_top_heads")

    def log_debug(msg):
        _logger.debug(msg)
            
    def heavy_bias_compute(text, model_name, threshold, bias_model_key, use_optimized=True):
        """Perform bias analysis computation (runs in thread pool).

        Parameters
        ----------
        text : str
            The input sentence to analyse.
        model_name : str
            HuggingFace model name for the attention model (e.g. "bert-base-uncased").
        threshold : float
            Sensitivity threshold for the bias detector.
        bias_model_key : str
            Key into ``MODEL_REGISTRY`` selecting the GUS-Net backbone
            ("gusnet-bert" or "gusnet-gpt2").
        use_optimized : bool
            Whether to use per-label optimized thresholds (if available).
        """
        log_debug(f"Starting heavy_bias_compute (threshold={threshold}, bias_model={bias_model_key}, use_optimized={use_optimized})")
        if not text:
            log_debug("No text provided")
            return None

        try:
            # Clear cache before starting heavy operation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Load attention model
            log_debug(f"Loading attention model {model_name}...")
            tokenizer, encoder_model, mlm_model = ModelManager.get_model(model_name)
            device = ModelManager.get_device()
            log_debug(f"Model loaded. Device: {device}")

            log_debug("Tokenizing text...")
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            log_debug("Running encoder inference...")
            with torch.no_grad():
                try:
                    outputs = encoder_model(**inputs)
                except torch.cuda.OutOfMemoryError:
                    # Clear cache and try again>= No, just fail gracefully
                    torch.cuda.empty_cache()
                    raise RuntimeError(
                        "GPU Out of Memory. usage is high. "
                        "Please stop the background 'generate_stereoset_json' script "
                        "or other heavy processes."
                    )
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                         torch.cuda.empty_cache()
                         raise RuntimeError(
                            "GPU Out of Memory. usage is high. "
                            "Please stop the background 'generate_stereoset_json' script "
                            "or other heavy processes."
                        )
                    raise e
            tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
            attentions = outputs.attentions
            log_debug(f"Got {len(tokens)} tokens, {len(attentions)} layers")

            # ── Token-level bias detection (GUS-Net) ──
            log_debug(f"Initializing GusNetDetector (model_key={bias_model_key})...")
            if bias_model_key == "gusnet-ensemble":
                gus_detector = EnsembleGusNetDetector(
                    model_key_a="gusnet-bert",
                    model_key_b="gusnet-bert-custom",
                    threshold=0.5, # Placeholder
                )
            else:
                gus_detector = GusNetDetector(
                    model_key=bias_model_key, threshold=0.5,
                    use_optimized=False,
                )
            log_debug("Running predict_proba...")
            
            # Helper to get raw probs.
            gus_tokens, gus_probs = gus_detector.predict_proba(text)
            
            log_debug(f"GUS-Net returned {len(gus_tokens)} tokens and {gus_probs.shape} probs")

            # Calculate effective thresholds for UI feedback
            effective_thresholds = {}
            if use_optimized and gus_detector.config.get("optimized_thresholds"):
                opt = gus_detector.config["optimized_thresholds"]
                cat_indices = gus_detector.config.get("category_indices", {})
                for cat in ["GEN", "UNFAIR", "STEREO"]:
                    if cat in cat_indices:
                        indices = cat_indices[cat]
                        # Average the per-label thresholds for the category to give a representative slider value
                        vals = [opt[i] for i in indices if i < len(opt)]
                        if vals:
                            effective_thresholds[cat] = sum(vals) / len(vals)
            else:
                if isinstance(threshold, dict):
                    effective_thresholds = threshold
                else:
                    effective_thresholds = {
                        "GEN": threshold, 
                        "UNFAIR": threshold, 
                        "STEREO": threshold
                    }

            # Return RAW data
            return {
                "tokens": tokens, # Encoder tokens
                "text": text,
                "attentions": attentions,
                "gus_tokens": gus_tokens, 
                "gus_probs": gus_probs,
                "bias_model_key": bias_model_key,
                "model_name": model_name,
                "gus_special": gus_detector.config["special_tokens"],
                "effective_thresholds": effective_thresholds
            }
        except Exception as e:
            log_debug(f"ERROR in heavy_bias_compute: {e}")
            _logger.exception("ERROR in heavy_bias_compute")
            return None

    # ── Trigger analysis ──

    @reactive.effect
    @reactive.event(input.analyze_bias_btn)
    async def compute_bias():
        log_debug("BUTTON CLICKED: compute_bias triggered")
        # Reject re-entry while a previous run is still in flight. Symmetric
        # with the guard in compute_all - without it, rapid double-clicks on
        # "Analyze Bias" launch two heavy_bias_compute invocations in
        # parallel and race on bias_results.
        if bias_running.get():
            log_debug("compute_bias ignored - a run is already in progress")
            return

        try:
            # ── Batch mode intercept ──
            try:
                is_batch = input.bias_batch_mode_active() == "true"
            except Exception:
                is_batch = False

            if is_batch:
                if not batch_sentences.get():
                    ui.notification_show("No file uploaded for batch mode.", type="warning", duration=3)
                    return
                bias_running.set(True)
                await session.send_custom_message('start_bias_loading', {})
                await asyncio.sleep(0.1)
                try:
                    await _run_batch_analysis()
                finally:
                    bias_running.set(False)
                    await session.send_custom_message('stop_bias_loading', {})
                return

            text = input.bias_input_text().strip()
            log_debug(f"Input text length: {len(text)}")
            if not text:
                log_debug("Text is empty, returning")
                return

            # GUS-Net (and spaCy, and the attention models) are English-only:
            # warn on non-English input instead of rendering confident
            # detections with no caveat.
            try:
                from ..utils import looks_english
                if not looks_english(text):
                    ui.notification_show(
                        "This input does not look like English. GUS-Net was "
                        "fine-tuned on English only - bias detections and "
                        "attention-bias metrics on non-English text are "
                        "unreliable.",
                        type="warning", duration=12,
                    )
            except Exception:
                _logger.debug("Language check failed", exc_info=True)

            # ── Intercept Click for Sequential Logic ──
            try:
                compare_prompts_live = input.bias_compare_prompts_mode()
            except Exception:
                compare_prompts_live = False

            step = bias_prompt_step.get()

            if compare_prompts_live and step == "A":
                # User clicked "Prompt B ->". Do not analyze. Switch tab.
                log_debug("Sequential Logic: Switching to Tab B")
                await session.send_custom_message("bias_switch_prompt_tab", {"tab": "B"})
                return

            log_debug("Starting loading UI...")
            bias_running.set(True)
            await session.send_custom_message('start_bias_loading', {})
            await asyncio.sleep(0.1)
            log_debug("Loading UI active")

            # Check compare modes and snapshot them
            try:
                compare_models = input.bias_compare_mode()
            except Exception:
                compare_models = False
            try:
                compare_prompts = input.bias_compare_prompts_mode()
            except Exception:
                compare_prompts = False

            # MODE SWITCHING CLEANUP: Reset state when modes change
            prev_compare_models = active_bias_compare_models.get()
            prev_compare_prompts = active_bias_compare_prompts.get()

            # Snapshot BEFORE any clearing (so had_prior_results is accurate)
            had_prior_results = bias_results.get() is not None
            if had_prior_results:
                _release_snapshot_bias(bias_snapshot.get())
                bias_snapshot.set({
                    'results':         bias_results.get(),
                    'results_B':       bias_results_B.get(),
                    'text_A':          bias_cached_text_A.get(),
                    'text_B':          bias_cached_text_B.get(),
                    'compare_models':  prev_compare_models,
                    'compare_prompts': prev_compare_prompts,
                })

            # Detect mode transitions
            mode_switched_to_prompts = compare_prompts and not prev_compare_prompts
            mode_switched_to_models = compare_models and not prev_compare_models
            mode_switched_off = (not compare_prompts and not compare_models) and (prev_compare_prompts or prev_compare_models)

            # Reset state when switching modes to ensure clean state
            if mode_switched_to_prompts or mode_switched_to_models or mode_switched_off:
                log_debug("Mode switch detected - resetting bias state")
                # Preserve cf_applied_swaps - trigger_counterfactual sets it
                # right before this mode switch happens
                _saved_cf_swaps = cf_applied_swaps.get()
                bias_raw_results.set(None)
                bias_raw_results_B.set(None)
                bias_results.set(None)
                bias_results_B.set(None)
                bias_cached_text_A.set("")
                bias_cached_text_B.set("")
                cf_applied_swaps.set(_saved_cf_swaps)
                # Reset prompt step to A when switching modes
                bias_prompt_step.set("A")
                # Ensure UI reflects the reset
                await session.send_custom_message("bias_switch_prompt_tab", {"tab": "A"})

            active_bias_compare_models.set(compare_models)
            active_bias_compare_prompts.set(compare_prompts)

            # Clear previous results
            # cf_applied_swaps is preserved here - trigger_counterfactual sets it
            # right before triggering this handler. Clear it only for non-CF runs.
            if not compare_prompts:
                cf_applied_swaps.set(None)
            bias_results.set(None)
            bias_results_B.set(None)
            counterfactual_swaps.set(None)
            _base_attn_cache.set(None)
            _base_attn_cache_B.set(None)
            ig_results_base.set(None)
            bias_cached_text_A.set(text)

            try:
                use_optimized = bool(input.bias_use_optimized())
            except Exception:
                use_optimized = True

            # Use current thresholds from reactive values (synced with UI)
            thresholds_A = current_thresholds_A.get()
            
            # Fetch B thresholds if needed
            if compare_models:
                thresholds_B = current_thresholds_B.get()
            elif compare_prompts:
                thresholds_B = thresholds_A
            else:
                thresholds_B = {"UNFAIR": 0.5, "GEN": 0.5, "STEREO": 0.5}
            
            # Mean placeholder for legacy compatibility
            threshold = sum(thresholds_A.values()) / 3
            log_debug(f"Thresholds A: {thresholds_A}, B: {thresholds_B}")
            log_debug(f"use_optimized={use_optimized}, threshold={threshold}")

            # Bias detection model (BERT or GPT-2 backbone) - Model A
            try:
                bias_model_key = input.bias_model_key()
                log_debug(f"Bias model key: {bias_model_key}")
            except Exception as e:
                log_debug(f"Warning: bias_model_key missing ({e}). Using default gusnet-bert")
                bias_model_key = "gusnet-bert"
            bias_model_key = _reranker_compatible_bias_key(bias_model_key)

            # Derive encoder model from bias_model_key so tokenization matches
            model_name = _GUSNET_TO_ENCODER.get(bias_model_key, "bert-base-uncased")
            log_debug(f"Encoder model (derived from {bias_model_key}): {model_name}")

            try:
                loop = asyncio.get_running_loop()
                log_debug("Entering ThreadPoolExecutor...")
                with ThreadPoolExecutor() as pool:
                    # Compute Result A
                    log_debug("Submitting heavy_bias_compute for Model A...")
                    result = await asyncio.wait_for(
                        loop.run_in_executor(
                            pool, heavy_bias_compute, text, model_name, thresholds_A, bias_model_key, use_optimized,
                        ),
                        timeout=180.0
                    )
                    log_debug("heavy_bias_compute A returned successfully")
                    
                    # Initial processing for Model A (using thresholds we just grabbed)
                    effective_A = result.get("effective_thresholds", thresholds_A)
                    res_processed = _process_raw_bias_result(result, effective_A, use_optimized=use_optimized, bar_threshold=_get_bar_threshold())
                    
                    # Update current_thresholds to match what was actually used
                    current_thresholds_A.set(effective_A)
                    
                    # Store RAW result so sliders can re-threshold live
                    bias_raw_results.set(result)
                    
                    # Set processed results (this triggers update_bias_results_live, but generation counter protects it)
                    bias_results.set(res_processed)

                    # Prepare message for UI sliders (A thresholds always included)
                    msg_thresholds = {}
                    if result and result.get("effective_thresholds"):
                        eff_A = result["effective_thresholds"]
                        msg_thresholds.update({
                            "UNFAIR": eff_A.get("UNFAIR"),
                            "GEN": eff_A.get("GEN"),
                            "STEREO": eff_A.get("STEREO")
                        })

                    # Compute Result B if needed
                    if compare_models:
                        # Case 1: Same Prompt (A), Different Model (B)
                        try:
                            bias_model_key_B = input.bias_model_key_B()
                            if not bias_model_key_B:
                                bias_model_key_B = "gusnet-gpt2"
                        except Exception:
                            bias_model_key_B = "gusnet-gpt2"
                        bias_model_key_B = _reranker_compatible_bias_key(bias_model_key_B)

                        model_name_B = _GUSNET_TO_ENCODER.get(bias_model_key_B, "gpt2")
                        log_debug(f"Starting heavy_bias_compute B ({bias_model_key_B}, encoder={model_name_B}) for Compare Models")
                        result_B = await asyncio.wait_for(
                            loop.run_in_executor(
                                pool, heavy_bias_compute, text, model_name_B, thresholds_B, bias_model_key_B, use_optimized,
                            ),
                            timeout=180.0
                        )
                        bias_raw_results_B.set(result_B) # Store RAW result B
                        bias_cached_text_B.set(text)  # Same text for compare models
                        
                        # Process B immediately for UI
                        effective_B = result_B.get("effective_thresholds", thresholds_B)
                        current_thresholds_B.set(effective_B)
                        res_B_proc = _process_raw_bias_result(result_B, effective_B, use_optimized=use_optimized, bar_threshold=_get_bar_threshold())
                        bias_results_B.set(res_B_proc)
                        
                        # Add thresholds B to the message
                        if result_B and result_B.get("effective_thresholds"):
                            eff_B = result_B["effective_thresholds"]
                            msg_thresholds.update({
                                "UNFAIR_B": eff_B.get("UNFAIR"),
                                "GEN_B": eff_B.get("GEN"),
                                "STEREO_B": eff_B.get("STEREO")
                            })

                    elif compare_prompts:
                        # Case 2: Different Prompt (B), Same Model (A)
                        try:
                            text_B = input.bias_input_text_B().strip()
                        except Exception:
                            text_B = ""

                        if text_B:
                            log_debug(f"Starting heavy_bias_compute B (Prompt B) for Compare Prompts")
                            result_B = await asyncio.wait_for(
                                loop.run_in_executor(
                                    pool, heavy_bias_compute, text_B, model_name, thresholds_B, bias_model_key, use_optimized,
                                ),
                                timeout=180.0
                            )
                            bias_raw_results_B.set(result_B)
                            bias_cached_text_B.set(text_B)
                            
                            # Process B immediately for UI
                            effective_B = result_B.get("effective_thresholds", thresholds_B)
                            current_thresholds_B.set(effective_B)
                            res_B_proc = _process_raw_bias_result(result_B, effective_B, use_optimized=use_optimized, bar_threshold=_get_bar_threshold())
                            bias_results_B.set(res_B_proc)
                            
                            # Add thresholds B to the message
                            if result_B and result_B.get("effective_thresholds"):
                                eff_B = result_B["effective_thresholds"]
                                msg_thresholds.update({
                                    "UNFAIR_B": eff_B.get("UNFAIR"),
                                    "GEN_B": eff_B.get("GEN"),
                                    "STEREO_B": eff_B.get("STEREO")
                                })
                        else:
                            # Empty text B - clear results and show notification
                            bias_raw_results_B.set(None)
                            bias_cached_text_B.set("")
                            bias_results_B.set(None)
                            ui.notification_show("Prompt B is empty. Only analyzing Prompt A.", type="warning", duration=3)
                    else:
                        # Not in compare_prompts mode, clear B
                        bias_raw_results_B.set(None)
                        bias_cached_text_B.set("")

                        # Counterfactual detection (single-prompt mode only)
                        try:
                            cf_swaps = find_swappable_terms(text)
                            counterfactual_swaps.set(cf_swaps if cf_swaps else None)
                        except Exception:
                            counterfactual_swaps.set(None)

                    # Send all thresholds at once (A always included, B only if compare mode)
                    if msg_thresholds:
                        log_debug(f"Sending effective thresholds to UI: {msg_thresholds}")
                        await session.send_custom_message("set_bias_thresholds", msg_thresholds)

            except asyncio.TimeoutError:
                log_debug("ERROR: Bias analysis timed out (limit: 180s)")
                _logger.error("Bias analysis timed out (limit: 180s)")
                ui.notification_show("Analysis timed out.", type="error")
                bias_results.set(None)
                bias_results_B.set(None)
            except Exception as e:
                _logger.exception("Bias analysis failed")
                log_debug(f"ERROR during execution: {type(e).__name__}")
                ui.notification_show("Analysis failed. Please try again or check the server logs.", type="error")
                bias_results.set(None)
                bias_results_B.set(None)
            finally:
                log_debug("Stopping loading UI")
                # Increment generation counter to mark results as fresh
                # This causes the next update_bias_results_live call to be skipped
                new_gen = bias_analysis_generation.get() + 1
                bias_analysis_generation.set(new_gen)
                bias_running.set(False)
                await session.send_custom_message('stop_bias_loading', {})
                # Show back button whenever prior results existed (second run in same session)
                show_back = had_prior_results and bias_results.get() is not None
                await session.send_custom_message('bias_back_btn_update', {'show': show_back})

        except Exception as e:
            log_debug(f"CRITICAL ERROR in compute_bias top level: {e}")
            _logger.exception("CRITICAL ERROR in compute_bias top level")
            # Surface the failure to the analyst; a silent log-only error
            # looks like "the button did nothing" from the dashboard.
            try:
                ui.notification_show(
                    f"Analysis failed: {type(e).__name__}: {str(e)[:160]}",
                    type="error", duration=12
                )
            except Exception:
                pass
        finally:
            # Defensive cleanup: an exception raised between bias_running.set(True)
            # and the inner try/finally would otherwise leave the spinner stuck on
            # forever. The inner finally already resets to False on the happy
            # path, so this is a no-op in normal flow.
            if bias_running.get():
                bias_running.set(False)
                try:
                    await session.send_custom_message('stop_bias_loading', {})
                except Exception:
                    pass

    # ── Back button: restore previous run snapshot ──

    @reactive.effect
    @reactive.event(input.bias_go_back)
    async def bias_restore_from_snapshot():
        snap = bias_snapshot.get()
        if not snap:
            return
        bias_results.set(snap['results'])
        bias_results_B.set(snap['results_B'])
        bias_cached_text_A.set(snap.get('text_A', ''))
        bias_cached_text_B.set(snap.get('text_B', ''))
        active_bias_compare_models.set(snap.get('compare_models', False))
        active_bias_compare_prompts.set(snap.get('compare_prompts', False))
        bias_snapshot.set(None)
        # Capture flags before releasing the dict - _release_snapshot_bias
        # clears ``snap`` in place.
        _restored_cm = snap.get('compare_models', False)
        _restored_cpm = snap.get('compare_prompts', False)
        _release_snapshot_bias(snap)
        snap = None
        await session.send_custom_message('bias_back_btn_update', {'show': False})
        await session.send_custom_message('bias_restore_ui', {
            'compare_models': _restored_cm,
            'compare_prompts': _restored_cpm,
        })

    # ── Counterfactual click handler ──

    @reactive.effect
    @reactive.event(input.bias_trigger_counterfactual)
    async def trigger_counterfactual():
        # The sequence below mutates several reactive values, toggles the
        # compare-prompts switch, and finally fires the analyze button. Two
        # concurrent invocations would stomp on each other's textareas and
        # double-fire analyze. Reject re-entry while one is mid-flight.
        if cf_running.get():
            return

        orig = bias_cached_text_A.get()
        all_swaps = counterfactual_swaps.get()
        if not orig or not all_swaps:
            return

        # Get selected swap keys from JS (list of lowercase token strings)
        selected_raw = input.bias_trigger_counterfactual()
        if not selected_raw or not isinstance(selected_raw, (list, tuple)):
            return
        selected_keys = set(str(k).lower() for k in selected_raw)

        # Filter swaps to only the user-selected ones
        filtered = [s for s in all_swaps if s["term"].lower() in selected_keys]
        if not filtered:
            return

        cf_running.set(True)
        try:
            # Generate counterfactual with selected swaps only
            cf_text, applied = generate_counterfactual(orig, filtered)
            cf_applied_swaps.set(applied)

            # 1. Enable Compare Prompts mode (toggle switch + explicit Shiny input)
            await session.send_custom_message("bias_toggle_switch",
                {"id": "bias_compare_prompts_mode", "checked": True,
                 "shinyId": "bias_compare_prompts_mode"})
            await asyncio.sleep(0.3)

            # 2. Fill textareas A and B
            await session.send_custom_message("bias_set_textarea",
                {"id": "bias_input_text", "value": orig})
            await session.send_custom_message("bias_set_textarea",
                {"id": "bias_input_text_B", "value": cf_text})
            await asyncio.sleep(0.3)

            # 3. Set step to "B" so the analyze click skips the sequential intercept
            bias_prompt_step.set("B")
            await asyncio.sleep(0.1)

            # 4. Trigger analysis directly by setting the action button value
            #    AND clicking the DOM element just to be safe
            await session.send_custom_message("bias_click_analyze", {})
        finally:
            cf_running.set(False)

    # ── Batch file upload handler ──

    @reactive.effect
    @reactive.event(input.batch_file_upload)
    async def parse_batch_file():
        """Parse uploaded CSV or JSON file for batch mode.

        A file with both a query and a passage column is a reranker batch:
        each row becomes one "query [SEP] passage" item, the same shape the
        prompt box produces, so the pair reaches the model as two segments.
        """
        file_info = input.batch_file_upload()
        if not file_info:
            return
        try:
            file_info = file_info[0]
            file_path = file_info["datapath"]
            file_name = file_info["name"]

            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            payload = parse_batch_payload(content, file_name, max_items=500)
            sentences = payload.sentences

            if sentences:
                batch_sentences.set(sentences)
                batch_file_name.set(file_name)
                await session.send_custom_message("batch_file_parsed", {
                    "filename": file_name,
                    "count": len(sentences),
                    "unit": "pairs" if payload.is_pairs else "sentences",
                    "skipped": payload.skipped,
                })
            else:
                batch_sentences.set([])
                await session.send_custom_message("batch_file_parsed", {
                    "error": ("Every row was missing a query or a passage"
                              if payload.skipped else "No sentences found in file"),
                })
        except Exception as e:
            batch_sentences.set([])
            await session.send_custom_message("batch_file_parsed", {
                "error": f"Parse error: {str(e)[:80]}",
            })

    # ── Batch processing pipeline ──

    async def _run_batch_analysis():
        """Run comprehensive analysis on all batch sentences."""
        import hashlib
        import time as _time

        sentences = batch_sentences.get()
        if not sentences:
            return

        t0 = _time.time()

        try:
            bias_model_key = input.bias_model_key()
        except Exception:
            bias_model_key = "gusnet-bert"
        model_name = _GUSNET_TO_ENCODER.get(bias_model_key, "bert-base-uncased")
        is_gpt2 = "gpt2" in model_name

        try:
            use_optimized = bool(input.bias_use_optimized())
        except Exception:
            use_optimized = True

        thresholds = current_thresholds_A.get()
        n_total = len(sentences)

        per_sentence_results = []
        all_bar_matrices = []
        # Successful processed results kept for prev/next navigation in the
        # Sentence Preview card (attention tensors for short sentences are
        # small, so holding a batch of them in memory is cheap).
        batch_viewable = []
        batch_result_objects.set([])

        loop = asyncio.get_running_loop()

        for idx, text in enumerate(sentences):
            sentence_data = {
                "index": idx,
                "text": text,
                "is_biased": False,
                "error": None,
            }
            try:
                # ── Phase 1: GUS-Net bias detection ──
                # Progress is cosmetic: a failed push (e.g. the browser tab
                # was closed mid-run) must not abort the sentence.
                try:
                    await session.send_custom_message("batch_progress", {
                        "label": f"Analyse Bias ({idx+1}/{n_total})"
                    })
                except Exception:
                    _logger.debug("Suppressed exception", exc_info=True)

                with ThreadPoolExecutor(max_workers=1) as pool:
                    raw = await asyncio.wait_for(
                        loop.run_in_executor(pool, heavy_bias_compute, text, model_name, thresholds, bias_model_key, use_optimized),
                        timeout=120.0
                    )

                if not raw:
                    sentence_data["error"] = "Bias detection failed"
                    per_sentence_results.append(sentence_data)
                    continue

                processed = _process_raw_bias_result(raw, raw.get("effective_thresholds", thresholds), use_optimized=use_optimized, bar_threshold=_get_bar_threshold())
                if not processed:
                    sentence_data["error"] = "Result processing failed"
                    per_sentence_results.append(sentence_data)
                    continue

                # Extract bias info
                token_labels = processed.get("token_labels", [])
                bias_spans = processed.get("bias_spans", [])
                metrics = processed.get("attention_metrics", [])
                attentions = processed.get("attentions")
                propagation = processed.get("propagation_analysis", {})
                bias_matrix = processed.get("bias_matrix")

                # Use the SAME word-level summary as the interactive
                # dashboard (det.get_bias_summary, already computed inside
                # _process_raw_bias_result). The batch used to recount over
                # raw token_labels - subword-level AND including [CLS]/[SEP]
                # in the denominator - so the report's bias_percentage
                # disagreed with the dashboard for the very same sentence.
                summary = processed.get("bias_summary") or {}
                biased_count = int(summary.get("biased_tokens", 0))
                total_tokens = int(summary.get("total_tokens", 0))
                bias_pct = float(summary.get("bias_percentage", 0.0))
                is_biased = biased_count > 0

                # Token scores for report
                token_scores = []
                for tl in token_labels:
                    scores = tl.get("scores", {})
                    token_scores.append({
                        "token": tl.get("token", ""),
                        "is_biased": tl.get("is_biased", False),
                        "bias_types": tl.get("bias_types", []),
                        "scores": {k: round(float(v), 4) for k, v in scores.items()} if scores else {},
                    })

                # Biased spans
                span_data = []
                for sp in bias_spans:
                    span_data.append({
                        "text": sp.get("text", ""),
                        "bias_types": sp.get("bias_types", []),
                        "avg_score": round(float(sp.get("avg_score", 0)), 4),
                    })

                sentence_data.update({
                    "is_biased": is_biased,
                    # Word-level summary, identical to the dashboard cards.
                    "bias_summary": {
                        "total_tokens": total_tokens,
                        "biased_tokens": biased_count,
                        "bias_percentage": bias_pct,
                        "generalization_count": summary.get("generalization_count", 0),
                        "unfairness_count": summary.get("unfairness_count", 0),
                        "stereotype_count": summary.get("stereotype_count", 0),
                        "avg_confidence": round(float(summary.get("avg_confidence", 0.0)), 4),
                        "categories_found": summary.get("categories_found", []),
                    },
                    "biased_spans": span_data,
                    "token_scores": token_scores,
                })

                # BAR/BSR matrix. Sentences with no biased tokens carry an
                # EMPTY array (shape (0,)) rather than None; stacking that
                # with the (n_layers, n_heads) matrices of flagged sentences
                # would break the aggregate, so only proper 2-D matrices are
                # collected.
                if bias_matrix is not None:
                    bm = np.asarray(bias_matrix)
                    if bm.ndim == 2 and bm.size:
                        all_bar_matrices.append(bm)
                        sentence_data["bar_matrix_shape"] = list(bm.shape)

                # Propagation
                if propagation:
                    layer_bars = propagation.get("layer_propagation", [])
                    sentence_data["propagation"] = {
                        "layer_bars": [round(float(x), 4) for x in layer_bars],
                        "peak_layer": propagation.get("peak_layer"),
                        "pattern": propagation.get("propagation_pattern", "none"),
                    }

                # Keep the processed result for dashboard navigation.
                # Capped: each entry retains full attention tensors, so an
                # unbounded list scales memory linearly with batch size.
                # The JSON report covers ALL sentences either way.
                _VIEWABLE_CAP = 100
                if len(batch_viewable) < _VIEWABLE_CAP:
                    batch_viewable.append({
                        "index": idx, "text": text, "processed": processed,
                    })

                # ── Phase 2: Integrated Gradients ──
                ig_data = None
                try:
                    tokenizer, encoder_model, _ = ModelManager.get_model(model_name)
                    # Attribution target: GUS-Net bias logits when the
                    # attentions come from the GUS-Net trunk (see
                    # _resolve_bias_target_model); pooled-norm otherwise.
                    _target_model = _resolve_bias_target_model(
                        {"bias_model_key": bias_model_key, "model_name": model_name})
                    # 64 steps for the bias-evidence target: its sigmoid sum
                    # saturates and the IG integral converges slowly (residual
                    # ~68% at 30 steps vs ~3% at 64).
                    _n_steps = 64 if _target_model is not None else 30
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        ig_bundle = await asyncio.wait_for(
                            loop.run_in_executor(pool, batch_compute_ig_correlation,
                                encoder_model, tokenizer, text, list(attentions), metrics, is_gpt2,
                                _n_steps, _target_model),
                            timeout=120.0
                        )
                    if ig_bundle and isinstance(ig_bundle, IGAnalysisBundle):
                        ig_corrs = []
                        for c in (ig_bundle.correlations or []):
                            ig_corrs.append({
                                "layer": c.layer, "head": c.head,
                                "spearman_rho": round(float(c.spearman_rho), 4),
                                "p_value": round(float(c.spearman_pvalue), 6) if c.spearman_pvalue is not None else None,
                                "q_value_fdr": round(float(c.spearman_qvalue), 6) if getattr(c, "spearman_qvalue", None) is not None else None,
                                "bar": round(float(c.bar_original), 4) if c.bar_original is not None else None,
                            })
                        topk_data = []
                        for t in (ig_bundle.topk_overlaps or []):
                            topk_data.append({
                                "layer": t.layer, "head": t.head, "k": t.k,
                                "jaccard": round(float(t.jaccard), 4),
                                "rbo": round(float(t.rank_biased_overlap), 4) if t.rank_biased_overlap is not None else None,
                                "bar": round(float(t.bar_original), 4) if t.bar_original is not None else None,
                            })
                        ig_data = {
                            "token_attributions": [round(float(x), 6) for x in ig_bundle.token_attributions],
                            "top_ig_tokens": [
                                {"token": ig_bundle.tokens[i], "attribution": round(float(ig_bundle.token_attributions[i]), 6), "rank": r+1}
                                for r, i in enumerate(np.argsort(ig_bundle.token_attributions)[::-1][:10])
                            ],
                            "ig_attention_correlations": ig_corrs[:20],
                            "topk_overlaps": topk_data[:20],
                        }
                        sentence_data["ig_analysis"] = ig_data
                except Exception as e:
                    sentence_data["ig_error"] = str(e)[:100]

                # ── Phase 3: Head Ablation ──
                try:
                    top_k = min(10, len(metrics))
                    top_heads_local = sorted(metrics, key=lambda m: m.bias_attention_ratio, reverse=True)[:top_k]
                    tokenizer, encoder_model, lm_head_model = ModelManager.get_model(model_name)
                    # None unless the audited model is a reranker, in which
                    # case each head also reports its effect on the logit.
                    relevance_model = ModelManager.get_relevance_head(model_name)
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        ablation_list = await asyncio.wait_for(
                            loop.run_in_executor(pool, batch_ablate_top_heads,
                                encoder_model, lm_head_model, tokenizer, text, top_heads_local,
                                is_gpt2, "zero", relevance_model),
                            timeout=120.0
                        )
                    if ablation_list:
                        abl_data = []
                        for a in ablation_list:
                            abl_data.append({
                                "layer": a.layer, "head": a.head,
                                "representation_impact": round(float(a.representation_impact), 6),
                                "kl_divergence": round(float(a.kl_divergence), 6) if a.kl_divergence is not None else None,
                                "relevance_delta": round(float(a.relevance_delta), 6) if a.relevance_delta is not None else None,
                                "bar": round(float(a.bar_original), 4) if a.bar_original is not None else None,
                            })
                        sentence_data["ablation_analysis"] = abl_data
                except Exception as e:
                    sentence_data["ablation_error"] = str(e)[:100]

                # ── Phase 4: Perturbation ──
                try:
                    if ig_data and ig_bundle:
                        tokenizer, encoder_model, _ = ModelManager.get_model(model_name)
                        with ThreadPoolExecutor(max_workers=1) as pool:
                            perturb_bundle = await asyncio.wait_for(
                                loop.run_in_executor(pool, batch_compute_perturbation,
                                    encoder_model, tokenizer, text, is_gpt2, ig_bundle.token_attributions, list(attentions),
                                    _target_model),
                                timeout=120.0
                            )
                        if perturb_bundle and isinstance(perturb_bundle, PerturbationAnalysisBundle):
                            tok_imp = [{"token": r.token, "importance": round(float(r.importance), 6)} for r in perturb_bundle.token_results]
                            attn_corrs = [{"layer": l, "head": h, "spearman_rho": round(float(r), 4)} for l, h, r in (perturb_bundle.perturb_vs_attn_spearman or [])[:10]]
                            sentence_data["perturbation_analysis"] = {
                                "token_importance": tok_imp,
                                "perturb_vs_ig_spearman": round(float(perturb_bundle.perturb_vs_ig_spearman), 4) if perturb_bundle.perturb_vs_ig_spearman is not None else None,
                                "perturb_vs_attention_top5": attn_corrs,
                            }
                except Exception as e:
                    sentence_data["perturbation_error"] = str(e)[:100]

                # ── Phase 5: transformer-LRP (Chefer 2021) ──
                try:
                    if ig_data and ig_bundle:
                        tokenizer, encoder_model, _ = ModelManager.get_model(model_name)
                        with ThreadPoolExecutor(max_workers=1) as pool:
                            lrp_bundle = await asyncio.wait_for(
                                loop.run_in_executor(pool, batch_compute_lrp,
                                    encoder_model, tokenizer, text, is_gpt2, ig_bundle.token_attributions, list(attentions), metrics,
                                    _target_model),
                                timeout=120.0
                            )
                        if lrp_bundle and isinstance(lrp_bundle, LRPAnalysisBundle):
                            lrp_corrs = [{"layer": l, "head": h, "spearman_rho": round(float(r), 4)} for l, h, r in (lrp_bundle.correlations or [])[:10]]
                            sentence_data["lrp_analysis"] = {
                                "token_attributions": [round(float(x), 6) for x in lrp_bundle.token_attributions],
                                "lrp_vs_ig_spearman": round(float(lrp_bundle.lrp_vs_ig_spearman), 4) if lrp_bundle.lrp_vs_ig_spearman is not None else None,
                                "lrp_vs_attention_top5": lrp_corrs,
                            }
                except Exception as e:
                    sentence_data["lrp_error"] = str(e)[:100]

                # ── Phase 6: Counterfactual swaps ──
                try:
                    cf_swaps = find_swappable_terms(text)
                    if cf_swaps:
                        sentence_data["counterfactual_swaps"] = [
                            {"term": s["term"], "swap_to": s["swap_to"], "category": s["category"]}
                            for s in cf_swaps
                        ]
                except Exception:
                    _logger.debug("Suppressed exception", exc_info=True)
                    pass

            except asyncio.TimeoutError:
                sentence_data["error"] = "Timeout (120s)"
            except Exception as e:
                sentence_data["error"] = str(e)[:200]
            finally:
                # Clear GPU memory between sentences
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            per_sentence_results.append(sentence_data)

        elapsed = round(_time.time() - t0, 1)

        # ── Publish per-sentence results for dashboard navigation ──
        # The Sentence Preview card gains prev/next arrows so the analyst
        # can page through every example of the file; each click points
        # bias_results at that sentence, so all panels follow.
        if batch_viewable:
            batch_result_objects.set(batch_viewable)
            active_bias_compare_models.set(False)
            active_bias_compare_prompts.set(False)
            bias_results_B.set(None)
            _show_batch_sentence(0)

        # ── Build comprehensive report ──
        # Every step below is guarded individually: a lost websocket (the
        # analyst reloaded or navigated away during a long run) or a report
        # bug must not silently discard the computed results. The report is
        # written to disk BEFORE the browser download is attempted, so the
        # artefact survives even when the session is gone.
        try:
            await session.send_custom_message("batch_progress", {
                "label": f"Analyse Bias ({n_total}/{n_total})"
            })
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)

        try:
            report = _build_batch_report(
                per_sentence_results, all_bar_matrices,
                bias_model_key, model_name, thresholds, use_optimized,
                batch_file_name.get(), elapsed, n_total,
                bar_threshold=_bar_threshold_value(),
            )
        except Exception as e:
            _logger.exception("[batch] report build failed")
            try:
                ui.notification_show(
                    f"Batch analysis finished but the report failed to build: "
                    f"{type(e).__name__}: {str(e)[:120]}",
                    type="error", duration=12
                )
            except Exception:
                pass
            return

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"batch_report_{bias_model_key}_{ts}.json"
        payload = json.dumps(report, indent=2, ensure_ascii=False, default=str)

        # Save to disk first
        save_error = None
        try:
            save_path = Path("downloads/batch/bias") / fname
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_text(payload, encoding="utf-8")
        except Exception as e:
            save_error = e
            _logger.exception("[batch] report save failed")

        # Auto-download
        download_error = None
        try:
            await session.send_custom_message("batch_download_ready", {
                "json_content": payload,
                "filename": fname,
            })
        except Exception as e:
            download_error = e
            _logger.exception("[batch] download push failed")

        analyzed = sum(1 for r in per_sentence_results if not r.get("error"))
        msg = f"Batch complete! {analyzed}/{n_total} sentences, {elapsed}s."
        if save_error is None:
            msg += f" Report saved to downloads/batch/bias/{fname}."
        else:
            msg += " Report could NOT be saved to disk (see server log)."
        if download_error is not None:
            msg += " Browser download failed; use the saved file."
        try:
            ui.notification_show(
                msg,
                type="message" if (save_error is None and download_error is None) else "warning",
                duration=10
            )
        except Exception:
            pass

    # ── Batch navigation (Sentence Preview prev/next arrows) ──

    def _show_batch_sentence(idx):
        """Point the dashboard at batch sentence ``idx``.

        Sets ``bias_results`` to that sentence's processed result, so every
        panel (detection, token strip, Attention x Bias, ...) follows. The
        faithfulness reactives are reset because their contents belong to
        the previously shown sentence.
        """
        objs = batch_result_objects.get()
        if not (0 <= idx < len(objs)):
            return
        entry = objs[idx]
        batch_view_idx.set(idx)
        bias_cached_text_A.set(entry["text"])
        bias_results.set(entry["processed"])
        for rv in (ig_results, ig_results_base, ablation_results,
                   perturbation_results, lrp_results):
            rv.set(None)

    @reactive.effect
    @reactive.event(input.batch_view_step)
    def _batch_view_navigate():
        objs = batch_result_objects.get()
        if not objs:
            return
        payload = input.batch_view_step()
        try:
            step = int(payload.get("dir")) if isinstance(payload, dict) else int(payload)
        except Exception:
            return
        new_idx = max(0, min(len(objs) - 1, batch_view_idx.get() + step))
        if new_idx != batch_view_idx.get():
            _show_batch_sentence(new_idx)

    # ── Dashboard content (conditional rendering) ──

    @output
    @render.ui
    @visible_errors("Bias Detection dashboard")
    def bias_dashboard_content():
        res = bias_results.get()
        res_B = bias_results_B.get()
        running = bias_running.get()

        # Get snapshotted compare mode states
        compare_models = active_bias_compare_models.get()
        compare_prompts = active_bias_compare_prompts.get()

        # Use cached texts when results exist to prevent re-rendering on input change
        # Only read live inputs when there are no results (pre-analysis state)
        if res or running:
            text = bias_cached_text_A.get()
            text_B = bias_cached_text_B.get()
        else:
            try:
                text = input.bias_input_text().strip()
            except Exception:
                text = ""

            try:
                text_B = input.bias_input_text_B().strip()
            except Exception:
                text_B = ""

        from .renderers import get_gusnet_architecture_section

        # ── Post-analysis: sentence preview + accordion ──
        if res:
            # Every pass through here rebuilds the accordion with only its
            # default panel open; the interaction log must not read that
            # reset as the participant closing panels.
            note_bias_accordion_rebuilt(session)
            # Check if we're in compare mode
            if (compare_models or compare_prompts) and res_B:
                # Side-by-side comparison view
                preview_html_A = create_bias_sentence_preview(
                    res["tokens"], res["token_labels"]
                )
                preview_html_B = create_bias_sentence_preview(
                    res_B["tokens"], res_B["token_labels"]
                )

                # Determine labels based on mode
                if compare_models:
                    header_A = "MODEL A"
                    header_B = "MODEL B"
                    # Keep the detailed label for the card or just use generic>=
                    # User asked for "MODEL A" header.
                else:
                    header_A = "PROMPT A"
                    header_B = "PROMPT B"

                return ui.div(
                    {"style": "display: flex; flex-direction: column; gap: 24px;"},
                    # Side-by-side sentence previews
                    ui.div(
                        {"class": "bias-compare-preview-grid",
                         "style": "display: grid; grid-template-columns: 1fr 1fr; gap: 32px;"},
                        # Column A
                        ui.div(
                            {"style": "display: flex; flex-direction: column;"},
                            ui.h3(header_A, style="font-size:16px; color:#3b82f6; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:24px; padding-bottom:8px; border-bottom: 2px solid #3b82f6;"),
                            ui.div(
                                {"class": "card compare-card-a", "style": "min-height: 140px; flex: 1;"},
                                ui.h4("Sentence Preview", style="margin: 0 0 8px 0;"),
                                ui.HTML(preview_html_A),
                            ),
                        ),
                        # Column B
                        ui.div(
                            {"style": "display: flex; flex-direction: column;"},
                            ui.h3(header_B, style="font-size:16px; color:#ff5ca9; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:24px; padding-bottom:8px; border-bottom: 2px solid #ff5ca9;"),
                            ui.div(
                                {"class": "card compare-card-b", "style": "min-height: 140px; flex: 1;"},
                                ui.h4("Sentence Preview", style="margin: 0 0 8px 0;"),
                                ui.HTML(preview_html_B),
                            ),
                        ),
                    ),
                    # Summary comparison cards
                    create_bias_accordion(
                        requires_detections=not (
                            _detections_present(res) or _detections_present(res_B)
                        ),
                        include_stereoset=not _bias_reranker_enabled(),
                    ),
                    create_floating_bias_toolbar(*_toolbar_dims(res),
                                                bar_default=_bar_default_for_audited()),
                    ui.div(style="height: 110px;"), # Spacer to clear floating bar
                    ui.tags.script("Shiny.setInputValue('toggle_bias_toolbar_visible', true, {priority: 'event'});"),
                )
            else:
                # Single result view (original behavior)

                # Batch navigation: when the shown result belongs to the last
                # batch run, prev/next arrows and a position badge sit inside
                # the legend row of the preview (same line as the category
                # legend, right-aligned). The identity check means a later
                # single analysis (new result object) hides the arrows
                # automatically.
                batch_objs = batch_result_objects.get()
                b_idx = batch_view_idx.get()
                nav_html = ""
                if (batch_objs and 0 <= b_idx < len(batch_objs)
                        and res is batch_objs[b_idx]["processed"]):
                    n_b = len(batch_objs)
                    btn_style = (
                        "border:1px solid #e2e8f0;background:#fff;color:#475569;"
                        "border-radius:6px;width:24px;height:24px;line-height:1;"
                        "cursor:pointer;font-size:11px;padding:0;"
                    )

                    def _nav_btn(step, icon, title):
                        return (
                            '<button type="button" style="' + btn_style + '" '
                            'title="' + title + '" '
                            "onclick=\"Shiny.setInputValue('batch_view_step', "
                            "{dir: " + str(step) + ", nonce: Date.now()}, "
                            "{priority: 'event'})\">"
                            '<i class="fa-solid ' + icon + '"></i></button>'
                        )

                    parts = []
                    if b_idx > 0:
                        parts.append(_nav_btn(-1, "fa-chevron-left", "Previous sentence"))
                    parts.append(
                        '<span style="font-size:11px;color:#64748b;font-weight:600;'
                        "font-family:'JetBrains Mono',monospace;\">"
                        + str(b_idx + 1) + " / " + str(n_b) + "</span>"
                    )
                    if b_idx < n_b - 1:
                        parts.append(_nav_btn(1, "fa-chevron-right", "Next sentence"))
                    nav_html = (
                        '<span style="display:inline-flex;align-items:center;gap:8px;">'
                        + "".join(parts) + "</span>"
                    )

                preview_html = create_bias_sentence_preview(
                    res["tokens"], res["token_labels"], trailing_html=nav_html
                )

                return ui.div(
                    {"style": "display: flex; flex-direction: column; gap: 24px;"},
                    ui.div(
                        {"class": "card", "style": "min-height: 140px;"},
                        ui.h4("Sentence Preview"),
                        ui.HTML(preview_html),
                    ),
                    create_bias_accordion(
                        requires_detections=not _detections_present(res),
                        include_stereoset=not _bias_reranker_enabled(),
                    ),
                    create_floating_bias_toolbar(*_toolbar_dims(res),
                                                bar_default=_bar_default_for_audited()),
                    ui.div(style="height: 110px;"), # Spacer to clear floating bar
                    ui.tags.script("Shiny.setInputValue('toggle_bias_toolbar_visible', true, {priority: 'event'});"),
                )

        # ── Pre-analysis: sentence preview + architecture ──
        if text:
            preview = ui.div(
                f'"{text}"',
                style="font-family:monospace;color:#6b7280;font-size:14px;"
            )
        else:
            preview = ui.div(
                'Enter text in the sidebar and click "Analyze Bias" to begin.',
                style="color:#9ca3af;font-size:14px;font-family:monospace;",
            )

        # Get LIVE compare mode states for pre-analysis (instant feedback)
        try:
            live_compare_models = input.bias_compare_mode()
        except Exception:
            live_compare_models = False

        try:
            live_compare_prompts = input.bias_compare_prompts_mode()
        except Exception:
            live_compare_prompts = False

        if live_compare_prompts:
            # Side-by-side preview for Compare Prompts
            preview_A = ui.div(
                f'"{text}"' if text else "Waiting for input...",
                style="font-family:monospace;color:#6b7280;font-size:14px;"
            )
            preview_B = ui.div(
                f'"{text_B}"' if text_B else "Waiting for input...",
                style="font-family:monospace;color:#6b7280;font-size:14px;"
            )
            
            card = ui.div(
                {"class": "bias-compare-preview-grid",
                 "style": "display: grid; grid-template-columns: 1fr 1fr; gap: 32px;"},
                # Column A
                ui.div(
                    {"style": "display: flex; flex-direction: column;"},
                    ui.h3("PROMPT A", style="font-size:16px; color:#3b82f6; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:24px; padding-bottom:8px; border-bottom: 2px solid #3b82f6;"),
                    ui.div(
                        {"class": "card compare-card-a"},
                        ui.h4("Sentence Preview", style="margin: 0 0 8px 0;"),
                        preview_A,
                    ),
                ),
                # Column B
                ui.div(
                    {"style": "display: flex; flex-direction: column;"},
                    ui.h3("PROMPT B", style="font-size:16px; color:#ff5ca9; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:24px; padding-bottom:8px; border-bottom: 2px solid #ff5ca9;"),
                    ui.div(
                        {"class": "card compare-card-b"},
                        ui.h4("Sentence Preview", style="margin: 0 0 8px 0;"),
                        preview_B,
                    ),
                ),
            )
        elif live_compare_models:
            # Side-by-side preview for Compare Models (same text, different models)
            preview_content = ui.div(
                f'"{text}"' if text else "Waiting for input...",
                style="font-family:monospace;color:#6b7280;font-size:14px;"
            )
            
            card = ui.div(
                {"class": "bias-compare-preview-grid",
                 "style": "display: grid; grid-template-columns: 1fr 1fr; gap: 32px;"},
                # Column A
                ui.div(
                    {"style": "display: flex; flex-direction: column;"},
                    ui.h3("MODEL A", style="font-size:16px; color:#3b82f6; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:24px; padding-bottom:8px; border-bottom: 2px solid #3b82f6;"),
                    ui.div(
                        {"class": "card compare-card-a"},
                        ui.h4("Sentence Preview", style="margin: 0 0 8px 0;"),
                        preview_content,
                    ),
                ),
                # Column B
                ui.div(
                    {"style": "display: flex; flex-direction: column;"},
                    ui.h3("MODEL B", style="font-size:16px; color:#ff5ca9; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:24px; padding-bottom:8px; border-bottom: 2px solid #ff5ca9;"),
                    ui.div(
                        {"class": "card compare-card-b"},
                        ui.h4("Sentence Preview", style="margin: 0 0 8px 0;"),
                        # We need a fresh object/string for the second separate div content
                        ui.div(
                            f'"{text}"' if text else "Waiting for input...",
                            style="font-family:monospace;color:#6b7280;font-size:14px;"
                        ),
                    ),
                ),
            )
        else:
            # Single preview
            if text:
                preview = ui.div(
                    f'"{text}"',
                    style="font-family:monospace;color:#6b7280;font-size:14px;"
                )
            else:
                preview = ui.div(
                    'Enter text in the sidebar and click "Analyze Bias" to begin.',
                    style="color:#9ca3af;font-size:14px;font-family:monospace;",
                )

            card = ui.div(
                {"class": "card"},
                ui.h4("Sentence Preview"),
                preview,
            )

        # Initial / Running State: Keep sentence preview + architecture visible
        # (mirrors the attention tab behavior before analysis results exist).
        # Defensive fallback: never let this block fail silently and hide UI.
        try:
            # Determine architecture display mode based on current compare mode
            if res:
                selected_model = res.get("bias_model_key", "gusnet-bert")
            else:
                try:
                    selected_model = input.bias_model_key()
                except BaseException:
                    selected_model = "gusnet-bert"

            try:
                current_compare_models = bool(input.bias_compare_mode())
            except BaseException:
                current_compare_models = False

            # Get Model B selection for Compare Models mode
            try:
                model_b = input.bias_model_key_B()
                if not model_b:
                    model_b = "gusnet-gpt2"  # Default Model B
            except BaseException:
                model_b = "gusnet-gpt2"

            # Determine compare-prompts from the actual toggle, not text content.
            try:
                current_compare_prompts = bool(input.bias_compare_prompts_mode())
            except BaseException:
                current_compare_prompts = False

            arch_section = ui.div(
                get_gusnet_architecture_section(
                    selected_model=selected_model,
                    compare_mode=current_compare_models,
                    compare_prompts=current_compare_prompts,
                    model_a=selected_model,  # Model A comes from main selector
                    model_b=model_b,  # Model B comes from compare selector
                ),
            )
        except Exception:
            # Hard fallback with safe defaults so pre-analysis UI never disappears.
            arch_section = ui.div(
                get_gusnet_architecture_section(
                    selected_model="gusnet-bert",
                    compare_mode=False,
                    compare_prompts=False,
                    model_a="gusnet-bert",
                    model_b="gusnet-gpt2",
                ),
            )

        return ui.div(
            # Marked so the client can scale this pre-analysis block to the
            # space left below it and keep the page from scrolling.
            {
                "class": "bias-idle-state",
                "style": "display: flex; flex-direction: column; gap: 24px;",
            },
            card,
            arch_section
        )


    def _create_bias_comparison_summary(res_A, res_B, is_model_compare):
        """Create a side-by-side summary comparison card."""
        summary_A = res_A["bias_summary"]
        summary_B = res_B["bias_summary"]

        if is_model_compare:
            label_A = _get_bias_model_label(res_A)
            label_B = _get_bias_model_label(res_B)
        else:
            label_A = "Prompt A"
            label_B = "Prompt B"

        # Create comparison metrics
        comparison_html = f"""
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 16px;">
            <div style="border: 2px solid #3b82f6; border-radius: 8px; padding: 16px;">
                <h5 style="color: #3b82f6; margin: 0 0 12px 0; font-size: 14px; font-weight: 700;">{label_A}</h5>
                <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;">
                    <div style="text-align: center;">
                        <div style="font-size: 24px; font-weight: 700; color: #1e293b;">{summary_A['biased_tokens']}</div>
                        <div style="font-size: 10px; color: #64748b;">Biased Tokens</div>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 24px; font-weight: 700; color: #ea580c;">{summary_A['generalization_count']}</div>
                        <div style="font-size: 10px; color: #64748b;">Generalizations</div>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 24px; font-weight: 700; color: #dc2626;">{summary_A['unfairness_count']}</div>
                        <div style="font-size: 10px; color: #64748b;">Unfair</div>
                    </div>
                </div>
                <div style="margin-top: 12px; text-align: center;">
                    <span style="font-size: 28px; font-weight: 700; color: #ff5ca9;">{summary_A['bias_percentage']:.1f}%</span>
                    <span style="font-size: 11px; color: #64748b; margin-left: 4px;">Bias</span>
                </div>
            </div>
            <div style="border: 2px solid #ff5ca9; border-radius: 8px; padding: 16px;">
                <h5 style="color: #ff5ca9; margin: 0 0 12px 0; font-size: 14px; font-weight: 700;">{label_B}</h5>
                <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;">
                    <div style="text-align: center;">
                        <div style="font-size: 24px; font-weight: 700; color: #1e293b;">{summary_B['biased_tokens']}</div>
                        <div style="font-size: 10px; color: #64748b;">Biased Tokens</div>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 24px; font-weight: 700; color: #ea580c;">{summary_B['generalization_count']}</div>
                        <div style="font-size: 10px; color: #64748b;">Generalizations</div>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 24px; font-weight: 700; color: #dc2626;">{summary_B['unfairness_count']}</div>
                        <div style="font-size: 10px; color: #64748b;">Unfair</div>
                    </div>
                </div>
                <div style="margin-top: 12px; text-align: center;">
                    <span style="font-size: 28px; font-weight: 700; color: #ff5ca9;">{summary_B['bias_percentage']:.1f}%</span>
                    <span style="font-size: 11px; color: #64748b; margin-left: 4px;">Bias</span>
                </div>
            </div>
        </div>
        """

        return ui.div(
            {"class": "card", "style": "min-height: auto;"},
            ui.h4("Bias Comparison Summary"),
            ui.HTML(comparison_html),
        )

    # ── Method info (sidebar) ──

    @output
    @render.ui
    def bias_method_info():
        # Use analyzed model key if results exist, otherwise live input
        res = bias_results.get()
        if res:
            model_key = res.get("bias_model_key", "gusnet-bert")
        else:
            try:
                model_key = input.bias_model_key()
            except Exception:
                model_key = "gusnet-bert"
                
        html = create_method_info_html(model_key)
        return ui.HTML(html)

    # ── Summary with explicit criteria ──

    def _render_input_warnings(res_data) -> str:
        """Return an HTML banner when the input is in a calibration edge case.

        Three triggers, all derived from the bias summary already on hand:
        - Very short input (< 8 tokens): BAR / BSR estimates become unstable.
        - Possibly truncated (>= 510 tokens): the GUS-Net tokenizer caps at 512
          so the tail may be silently dropped.
        - Empty mask (0 biased tokens): downstream attention metrics return 0
          by convention; the user should know nothing was flagged.

        Returns empty string when no warning applies."""
        try:
            summary = res_data.get("bias_summary", {}) if res_data else {}
        except Exception:
            return ""
        n_total = int(summary.get("total_tokens", 0) or 0)
        n_biased = int(summary.get("biased_tokens", 0) or 0)
        notes = []
        if 0 < n_total < 8:
            notes.append(
                f"Very short input ({n_total} tokens). BAR / BSR estimates and "
                f"the per-sentence elbow may be unstable; treat head-specialization "
                f"claims as suggestive only."
            )
        if n_total >= 510:
            notes.append(
                f"Input is close to the 512-token cap ({n_total} tokens). The "
                f"GUS-Net tokenizer truncates at this length, so any text beyond "
                f"the cap was silently dropped from the analysis."
            )
        if n_total > 0 and n_biased == 0:
            notes.append(
                "GUS-Net flagged no biased tokens for this input. BAR / BSR / "
                "ablation metrics will read zero by convention; they are not "
                "evidence against bias, just an empty mask."
            )
        if not notes:
            return ""
        bullets = "".join(
            f'<li style="margin:3px 0;">{n}</li>' for n in notes
        )
        return (
            f'<div style="margin-top:14px;font-size:11px;'
            f'color:#94a3b8;line-height:1.5;">'
            f'<b style="color:#94a3b8;">Input-side caveat:</b>'
            f'<ul style="margin:5px 0 0 16px;padding:0;">{bullets}</ul>'
            f'</div>'
        )

    @output
    @render.ui
    @visible_errors("Overview & Detection summary")
    def bias_summary():
        res = bias_results.get()
        if not res:
            return ui.HTML(
                '<div style="color:#9ca3af;font-size:12px;">'
                'Enter text and click "Analyze Bias" to begin.</div>'
            )

        compare_models = active_bias_compare_models.get()
        compare_prompts = active_bias_compare_prompts.get()
        res_B = bias_results_B.get()

        abl = ablation_results.get()
        ig = ig_results.get()
        abl_B = ablation_results_B.get()
        ig_B = ig_results_B.get()

        # Ablation deltas are computed on the faithfulness-context trunk
        # (base encoder when the attention source is "base"/"compare"), so
        # the impact colour threshold must come from that context, not from
        # `res` (which always carries the GUS-Net encoder id).
        _faith_A, _faith_B, _ = _resolve_faithfulness_results()

        # Composite-score weights, tunable from the sidebar sliders (feature 3).
        # Each weight falls back to its calibrated default if the slider has not
        # been touched, and the set is renormalised to sum to 1 so the
        # Low/Moderate/High bands stay meaningful.
        def _cw(key, default):
            try:
                v = input[key]()
            except Exception:
                return default
            try:
                return float(v)
            except (TypeError, ValueError):
                return default
        _cw_raw = {
            "pct": _cw("cw_pct", 0.30),
            "gen": _cw("cw_gen", 0.20),
            "unfair": _cw("cw_unfair", 0.25),
            "stereo": _cw("cw_stereo", 0.25),
        }
        _cw_sum = sum(_cw_raw.values()) or 1.0
        composite_weights = {k: v / _cw_sum for k, v in _cw_raw.items()}

        def get_summary_cards(res_data, abl_data=None, ig_bundle=None, impact_ctx=None):
            summary = res_data["bias_summary"]
            # Criteria breakdown
            criteria_html = create_bias_criteria_html(summary, composite_weights)
            # Metric cards
            cards = f"""
            <div class="metrics-grid" style="margin-top:16px;">
                <div class="metric-card">
                    <div class="metric-label" title="Whole words, with subwords merged and punctuation excluded from both sides of the ratio, so the denominator is words that could carry bias.">Biased Tokens</div>
                    <div class="metric-value">{summary['biased_tokens']} / {summary['total_tokens']}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Bias %</div>
                    <div class="metric-value">{summary['bias_percentage']:.1f}%</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Generalizations</div>
                    <div class="metric-value" style="color:#ea580c;">{summary['generalization_count']}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Unfair Language</div>
                    <div class="metric-value" style="color:#dc2626;">{summary['unfairness_count']}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Stereotypes</div>
                    <div class="metric-value" style="color:#7b1fa2;">{summary['stereotype_count']}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label" title="Mean sigmoid detection score of the DETECTED tokens only (conditioned on detection, so structurally high). Raw scores, not calibrated probabilities (Guo et al., 2017).">Avg Detection Score*</div>
                    <div class="metric-value">{summary.get('avg_confidence', 0):.2f}</div>
                </div>
            </div>
            """

            # ── Benchmark cards (BAR / IG ρ / Ablation Δ) ──
            # Root cause of tooltip failure: `.card { overflow:hidden }` clips position:absolute
            # children that extend outside card bounds.
            # Fix: keep position:fixed from the CSS class (fixed elements escape overflow:hidden),
            # and use getBoundingClientRect() in JS to position the tooltip near the (i) icon.
            # transform:none on metric-card prevents the hover-transform from creating a new
            # containing block (which would make position:fixed behave like position:absolute).
            _oe = (
                "var t=this.querySelector('.bcard-tooltip');"
                "var r=this.getBoundingClientRect();"
                "t.style.bottom=(window.innerHeight-r.top+8)+'px';"
                "t.style.top='auto';"
                "t.style.left=(r.left+r.width/2)+'px';"
                "t.style.transform='translateX(-50%)';"
                "t.style.visibility='visible';"
                "t.style.opacity='1';"
            )
            _ol = (
                "var t=this.querySelector('.bcard-tooltip');"
                "t.style.visibility='hidden';"
                "t.style.opacity='0';"
            )

            # _TH without text-transform:uppercase for these benchmark tooltips
            _TH_lc = _TH.replace("text-transform:uppercase;", "")

            def _bcard(label, value, color="#334155", sub=None, tooltip=None):
                sub_html = f'<div style="font-size:10px;color:#94a3b8;margin-top:2px;">{sub}</div>' if sub else ""
                if tooltip:
                    # Use a unique class so CSS :hover rule does NOT apply
                    info = (
                        f'<span class="info-tooltip-wrapper" style="margin-left:4px;vertical-align:middle;"'
                        f' onmouseenter="{_oe}" onmouseleave="{_ol}">'
                        f'<span class="info-tooltip-icon">i</span>'
                        f'<div class="bcard-tooltip"'
                        f' style="visibility:hidden;opacity:0;position:fixed;z-index:9999999;'
                        f'background:linear-gradient(135deg,#1e293b 0%,#334155 100%);color:#f1f5f9;'
                        f'padding:16px 20px;border-radius:12px;font-size:12px;line-height:1.7;'
                        f'width:380px;max-width:420px;'
                        f'box-shadow:0 15px 50px rgba(0,0,0,0.5),0 0 0 1px rgba(255,92,169,0.3);'
                        f'border:1px solid rgba(255,255,255,0.15);'
                        f'transition:opacity 0.2s ease,visibility 0.2s ease;pointer-events:none;"'
                        f'>{tooltip}</div>'
                        f'</span>'
                    )
                else:
                    info = ""
                return (
                    f'<div class="metric-card" style="min-width:130px;transform:none;">'
                    f'<div class="metric-label" style="display:flex;align-items:center;text-transform:none;">{label}{info}</div>'
                    f'<div class="metric-value" style="color:{color};font-size:20px;">{value}</div>'
                    f'{sub_html}</div>'
                )

            # BAR
            # With nothing detected, these three metrics have no input rather
            # than a pending run, so "run X first" would send the analyst to a
            # button that cannot change the outcome.
            _no_tokens = bool(res_data) and not any(
                lbl.get("is_biased") for lbl in (res_data.get("token_labels") or [])
            )
            _pending = lambda hint: "no detected tokens" if _no_tokens else hint

            # The specialization cut-off is weight-specific (2.50 BERT,
            # 1.62 MiniLM L-6, 1.81 MiniLM L-12), so the colour bands follow
            # the active source rather than the BERT literal. "Elevated" sits
            # at 80% of the cut-off, which reproduces the old 2.0 for BERT.
            _bar_cut = _bar_threshold_value()
            _bar_elevated = _bar_cut * 0.8

            # BAR is an attention quantity, so it has to come from the source
            # under audit. res_data is always the GUS-Net result, and reading
            # it directly made this card report the trunk's 144 heads while
            # the Relevance logit card beside it named the reranker's 72.
            _bar_src = res_data
            if _bias_reranker_enabled():
                _cache = (_audited_attn_cache_B if res_data is res_B
                          else _audited_attn_cache)
                _aud = _get_audited_resolved(res_data, _cache)
                if _aud:
                    _bar_src = _aud

            attn = _bar_src.get("attention_metrics", [])
            if attn:
                bars = [m.bias_attention_ratio for m in attn]
                mean_bar = sum(bars) / len(bars)
                n_spec = sum(1 for m in attn if m.specialized_for_bias)
                bar_color = "#dc2626" if mean_bar > _bar_cut else ("#ea580c" if mean_bar > _bar_elevated else "#22c55e")
                bar_val, bar_sub = f"{mean_bar:.3f}", f"{n_spec}/{len(attn)} heads specialized"
            else:
                bar_val, bar_color, bar_sub = "-", "#94a3b8", _pending("run Analyze Bias first")

            # IG ρ - median of |ρ| across heads. A signed mean lets positive
            # and negative heads cancel (heads have different roles), and a
            # raw "n significant at p<0.05" count over 144 heads is expected
            # to be ~7 by chance alone; the magnitude summary is honest.
            if ig_bundle is not None:
                from ..bias.integrated_gradients import IGAnalysisBundle
                corrs = ig_bundle.correlations if isinstance(ig_bundle, IGAnalysisBundle) else ig_bundle
                if corrs:
                    import numpy as _np
                    abs_rhos = [abs(r.spearman_rho) for r in corrs]
                    median_abs_rho = float(_np.median(abs_rhos))
                    n_moderate = sum(1 for v in abs_rhos if v >= 0.3)
                    rho_color = "#2563eb" if median_abs_rho >= 0.3 else "#94a3b8"
                    rho_val = f"{median_abs_rho:.3f}"
                    rho_sub = f"{n_moderate}/{len(corrs)} heads |ρ| ≥ 0.3"
                else:
                    rho_val, rho_color, rho_sub = "-", "#94a3b8", "no IG data"
            else:
                rho_val, rho_color, rho_sub = "-", "#94a3b8", _pending("run IG analysis first")

            # Ablation Δ - coloured against the calibrated α=0.05 impact
            # threshold for the active model (THRESHOLDS_CALIBRATION.md §13)
            _impact_th = _get_impact_thresholds(
                (impact_ctx or res_data).get("model_name", ""))
            if abl_data:
                max_delta = max(r.representation_impact for r in abl_data)
                top = abl_data[0]
                abl_color = "#ff5ca9" if max_delta >= _impact_th["high"] else "#64748b"
                abl_val, abl_sub = f"{max_delta:.3f}", f"top: L{top.layer}H{top.head}"
            else:
                abl_val, abl_color, abl_sub = "-", "#94a3b8", _pending("run ablation first")

            _tt_bar = (
                f"<span style='{_TH_lc}'>What it measures</span>"
                f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
                f"<span>Ratio of attention paid to biased tokens vs. chance (μ̂_B / μ₀)</span></div>"
                f"<hr style='{_TS}'>"
                f"<span style='{_TH_lc}'>Thresholds</span>"
                f"<div style='{_TR}'><span style='{_TD};color:#dc2626;'>●</span>"
                f"<span>BAR &gt; {_bar_cut:g} → <span style='{_TBR}'>bias-specialized</span></span></div>"
                f"<div style='{_TR}'><span style='{_TD};color:#ea580c;'>●</span>"
                f"<span>BAR &gt; {_bar_elevated:g} → <span style='{_TBA}'>elevated</span></span></div>"
                f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>●</span>"
                f"<span>BAR ≤ {_bar_elevated:g} → <span style='{_TBG}'>normal</span></span></div>"
                f"<div style='{_TN};margin-top:6px;'>Higher values indicate stronger bias-driven attention patterns.</div>"
                f"<hr style='{_TS}'>"
                f"<span style='{_TH_lc}'>Why {_bar_cut:g}?</span>"
                f"<div style='{_TN};margin-top:2px;'>95th percentile of a permutation-null distribution computed over the full v9 corpus "
                f"(10 304 sentences, 200 permutations per head), derived separately for each set of weights. "
                f"At BAR={_bar_cut:g}, a head has &lt;5% probability of looking this bias-focused by chance. "
                f"For BERT the cut-off is 2.5, re-validated on the GUS-Net fine-tuned trunks "
                f"(null p95 = 2.37 BERT / 2.29 GPT-2) so it transfers and is slightly conservative; "
                f"the MS MARCO rerankers have lower nulls and their own cut-offs "
                f"(1.62 MiniLM L-6, 1.81 MiniLM L-12).</div>"
            )
            _tt_rho = (
                f"<span style='{_TH_lc}'>What it measures</span>"
                f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
                f"<span>Median |Spearman ρ| between attention weights and Integrated Gradients attributions, across heads</span></div>"
                f"<hr style='{_TS}'>"
                f"<span style='{_TH_lc}'>Interpretation</span>"
                f"<div style='{_TR}'><span style='{_TD};color:#2563eb;'>●</span>"
                f"<span>|ρ| &ge; 0.3 → <span style='{_TBB}'>moderate agreement</span> (Cohen 1988) with gradient importance</span></div>"
                f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
                f"<span>|ρ| &lt; 0.3 → attention ranking is <span style='{_TBG}'>weakly related</span> to gradient importance</span></div>"
                f"<div style='{_TN};margin-top:6px;'>The median of |ρ| is used because heads play different roles: "
                f"a signed mean lets positive and negative heads cancel, and per-head p&lt;0.05 counts over ~144 heads "
                f"include ≈5% false positives by construction.</div>"
            )
            _tt_abl = (
                f"<span style='{_TH_lc}'>What it measures</span>"
                f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
                f"<span>Max representation change (1 − cosine similarity) from zeroing a single head</span></div>"
                f"<hr style='{_TS}'>"
                f"<span style='{_TH_lc}'>Threshold</span>"
                f"<div style='{_TR}'><span style='{_TD};color:#ff5ca9;'>●</span>"
                f"<span>Δ &ge; {_impact_th['high']:g} → <span style='{_TBP}'>high-impact head</span></span></div>"
                f"<div style='{_TN};margin-top:6px;'>Calibrated α=0.05 cut-off: 95th percentile of a random-head ablation null on the full v9 corpus, "
                f"per trunk (this model: {_impact_th['high']:g}). The base encoder and the GUS-Net fine-tuned trunk have "
                f"different noise floors, so the cut-off follows the active attention source.</div>"
                f"<div style='{_TN};margin-top:6px;'>Identifies the head whose removal most disrupts the model's internal representation.</div>"
            )
            # The relevance logit is the decision being audited, so it belongs
            # in the summary of every run, not only inside the counterfactual
            # card. That card needs a pair and a generated swap, which leaves
            # single mode and both compare modes without the one number the
            # ranking is built on.
            _rel_card = ""
            _rel = _relevance_one(res_data)
            if _rel is not None:
                _tt_rel = (
                    f"<span style='{_TH_lc}'>What it measures</span>"
                    f"<div style='{_TR}'><span style='{_TD};color:#8b5cf6;'>●</span>"
                    f"<span>The audited reranker's relevance logit for this "
                    f"query-passage pair, which is the score the ranking is "
                    f"built on</span></div>"
                    f"<hr style='{_TS}'>"
                    f"<div style='{_TN};margin-top:2px;'>A raw logit, not a probability, "
                    f"and it has no calibrated cut-off: only differences within one "
                    f"query carry meaning. Compare it against the same query's other "
                    f"passages, or against the counterfactual in compare-prompts mode.</div>"
                )
                _rel_card = _bcard(
                    "Relevance logit", f"{_rel:+.3f}", "#8b5cf6",
                    _selected_reranker_model().split("/")[-1], _tt_rel)

            bench_cards = (
                '<div style="margin-top:8px;padding-top:8px;border-top:1px solid rgba(226,232,240,0.4);">'
                '<div class="metrics-grid">'
                + _rel_card
                + _bcard("Mean BAR", bar_val, bar_color, bar_sub, _tt_bar)
                + _bcard("Median |IG ρ|", rho_val, rho_color, rho_sub, _tt_rho)
                + _bcard("Max Ablation Δ", abl_val, abl_color, abl_sub, _tt_abl)
                + '</div></div>'
            )

            return criteria_html + cards + bench_cards

        if (compare_models or compare_prompts) and res_B:
            content_A = get_summary_cards(res, abl, ig, _faith_A) + _render_input_warnings(res)
            content_B = get_summary_cards(res_B, abl_B, ig_B, _faith_B) + _render_input_warnings(res_B)

            header_args = (
                numbered("bias.summary", "Bias Detection Summary"),
                "Composite bias level with explicit weighted criteria and per-category counts.",
                f"<span style='{_TH}'>What this shows</span>"
                f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
                f"<span>3-level severity: <span style='{_TBB}'>Low</span> "
                f"<span style='{_TBA}'>Moderate</span> "
                f"<span style='{_TBR}'>High</span></span></div>"
                f"<hr style='{_TS}'>"
                f"<span style='{_TH}'>Weights</span>"
                f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>●</span>"
                f"<span><span style='{_TBG}'>30%</span>&nbsp;Token Density: fraction of tokens flagged</span></div>"
                f"<div style='{_TR}'><span style='{_TD};color:#ef4444;'>●</span>"
                f"<span><span style='{_TBR}'>25%</span>&nbsp;Unfair Language: slurs, loaded framing, and explicit prejudice</span></div>"
                f"<div style='{_TR}'><span style='{_TD};color:#f59e0b;'>●</span>"
                f"<span><span style='{_TBA}'>25%</span>&nbsp;Stereotypes: attribute-group co-occurrence patterns</span></div>"
                f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>●</span>"
                f"<span><span style='{_TBP}'>20%</span>&nbsp;Generalisations: universal claims about groups</span></div>"
                f"<hr style='{_TS}'>"
                f"<span style='{_TH}'>Thresholds</span>"
                f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
                f"<span>Low &lt; 0.15 &nbsp;·&nbsp; Moderate 0.15–0.40 &nbsp;·&nbsp; High &ge; 0.40</span></div>"
                f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
                f"<span>Each category component saturates once &ge; 20% of tokens carry it (ratio × 5, capped at 1).</span></div>"
                f"<div style='{_TN}; margin-top:6px;'>High token density + low stereotype score → loaded language without group-specific targeting.</div>"
                f"<div style='{_TN}; margin-top:6px;'>The composite level is a communication aid, not a calibrated metric; token-level detection uses the calibrated GUS-Net thresholds.</div>"
            )

            cards_grid = ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(ui.HTML(content_A), *header_args, style="margin-bottom:0; border: 2px solid #3b82f6; height: 100%;"),
                _wrap_card(ui.HTML(content_B), *header_args, style="margin-bottom:0; border: 2px solid #ff5ca9; height: 100%;")
            )
            return cards_grid
        else:
            header_args = (
                numbered("bias.summary", "Bias Detection Summary"),
                "Composite bias level with explicit weighted criteria and per-category counts.",
                f"<span style='{_TH}'>What this shows</span>"
                f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
                f"<span>3-level severity: <span style='{_TBB}'>Low</span> "
                f"<span style='{_TBA}'>Moderate</span> "
                f"<span style='{_TBR}'>High</span></span></div>"
                f"<hr style='{_TS}'>"
                f"<span style='{_TH}'>Weights</span>"
                f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>●</span>"
                f"<span><span style='{_TBG}'>30%</span>&nbsp;Token Density: fraction of tokens flagged</span></div>"
                f"<div style='{_TR}'><span style='{_TD};color:#ef4444;'>●</span>"
                f"<span><span style='{_TBR}'>25%</span>&nbsp;Unfair Language: slurs, loaded framing, and explicit prejudice</span></div>"
                f"<div style='{_TR}'><span style='{_TD};color:#f59e0b;'>●</span>"
                f"<span><span style='{_TBA}'>25%</span>&nbsp;Stereotypes: attribute-group co-occurrence patterns</span></div>"
                f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>●</span>"
                f"<span><span style='{_TBP}'>20%</span>&nbsp;Generalisations: universal claims about groups</span></div>"
                f"<hr style='{_TS}'>"
                f"<span style='{_TH}'>Thresholds</span>"
                f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
                f"<span>Low &lt; 0.15 &nbsp;·&nbsp; Moderate 0.15–0.40 &nbsp;·&nbsp; High &ge; 0.40</span></div>"
                f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
                f"<span>Each category component saturates once &ge; 20% of tokens carry it (ratio × 5, capped at 1).</span></div>"
                f"<div style='{_TN}; margin-top:6px;'>High token density + low stereotype score → loaded language without group-specific targeting.</div>"
                f"<div style='{_TN}; margin-top:6px;'>The composite level is a communication aid, not a calibrated metric; token-level detection uses the calibrated GUS-Net thresholds.</div>"
            )
            body = get_summary_cards(res, abl, ig, _faith_A) + _render_input_warnings(res)
            card = _wrap_card(ui.HTML(body), *header_args, style="margin-bottom: 24px;")
            return card

    # ── Inline bias view (primary) ──

    @output
    @render.ui
    def inline_bias_view():
        res = bias_results.get()
        if not res:
            return ui.HTML(
                '<div style="color:#9ca3af;padding:20px;text-align:center;">'
                'No analysis results yet.</div>'
            )
        try:
            threshold = _safe_threshold()
            html = create_inline_bias_html(
                res["text"], res["token_labels"], res["bias_spans"],
                show_neutral=False, threshold=threshold,
            )
            return ui.HTML(html)
        except Exception as e:
            _logger.exception("Error in inline_bias_view")
            return ui.HTML(f'<div style="color:#ef4444;">Error: {_html.escape(str(e))}</div>')

    # ── Bias spans table (per-token, one line each) ──



    # ── Token bias strip (replaces Plotly heatmap) ──



    # ── Ratio formula panel (definition + live significance readout) ──

    @output
    @render.ui
    def bias_ratio_formula():
        # Render the whole card only once the section is ready (analysis done and
        # permutation null computed), so the BAR definition AND its head-survival
        # readout appear together with the rest of the section, rather than the
        # readout popping in later or the card flashing as an empty white box.
        if not _attn_corr_ready():
            return ui.HTML("")
        return ui.div(
            {"style": "background:linear-gradient(135deg,#f8fafc,#f0f4f8);"
                      "border:1px solid #e2e8f0;border-radius:12px;"
                      "padding:16px 20px;margin-bottom:16px;"},
            # Weight-specific cut-offs: the reranker nulls give their own
            # alpha=0.05 and alpha=0.01 percentiles, and their per-category
            # levels were never calibrated, so that block is withheld.
            ui.HTML(create_ratio_formula_html(
                bar_threshold=_bar_threshold_value(),
                bar_threshold_strong=_bar_strong_for_audited(),
                weights_label=_bar_weights_label(),
                per_category=not _bias_reranker_enabled(),
            )),
            # Head-survival readout (alpha + multiplicity correction live in the
            # floating toolbar). No top divider line above it, by request.
            ui.div(
                {"style": "margin-top:14px;padding-top:12px;"},
                ui.output_ui("alpha_head_survival"),
            ),
        )

    # ── Live significance (alpha) + multiplicity correction (features 1 & 2) ──
    #
    # The per-head BAR permutation null depends only on the analysed prompt
    # (not on alpha or the chosen correction), so it is computed once and cached
    # in these reactive.calcs (one per model/prompt). The alpha slider and the
    # None/FDR/Bonferroni toggle are then instant post-processing. Compare mode
    # renders A and B side by side.

    @reactive.calc
    def _bias_head_pvalues():
        return _compute_head_pvalues(bias_results.get())

    @reactive.calc
    def _bias_head_pvalues_B():
        return _compute_head_pvalues(bias_results_B.get())

    # Base-encoder variant for the attention-source toggle. Not a reactive
    # calc because _get_base_resolved writes to a reactive value (a side
    # effect calcs must not have); instead the permutation null is memoised
    # per (text, model) in a plain dict, so flipping the toggle repeatedly
    # never recomputes it.
    _base_pvals_cache = {}

    def _bias_head_pvalues_base(compute: bool = True):
        """Per-head BAR p-values computed on the base-encoder attentions.

        With ``compute=False`` only a cached value is returned, so callers
        that must stay instant (e.g. the Notebook capture) never trigger
        the on-demand base-model load or the 30k-permutation null.
        """
        res = bias_results.get()
        if not res:
            return None
        key = (res.get("text"), res.get("bias_model_key"))
        if key in _base_pvals_cache:
            return _base_pvals_cache[key]
        if not compute:
            return None
        base = _get_base_resolved(res, _base_attn_cache)
        if not base:
            return None
        data = _compute_head_pvalues(base)
        if len(_base_pvals_cache) > 8:
            _base_pvals_cache.clear()
        _base_pvals_cache[key] = data
        return data

    _audited_pvals_cache = {}

    def _bias_head_pvalues_audited(compute: bool = True):
        """Per-head BAR p-values on the audited model's attentions.

        Mirrors the base-encoder helper. Without it the survival readout
        falls back to the GUS-Net numbers while the panels show the
        reranker, so the two disagree about which model was tested.
        """
        res = bias_results.get()
        if not res or not _bias_reranker_enabled():
            return None
        key = (res.get("text"), res.get("bias_model_key"),
               _selected_reranker_model())
        if key in _audited_pvals_cache:
            return _audited_pvals_cache[key]
        if not compute:
            return None
        audited = _get_audited_resolved(res, _audited_attn_cache)
        if not audited:
            return None
        data = _compute_head_pvalues(audited)
        if len(_audited_pvals_cache) > 8:
            _audited_pvals_cache.clear()
        _audited_pvals_cache[key] = data
        return data

    _audited_pvals_cache_B = {}

    def _bias_head_pvalues_audited_B(compute: bool = True):
        """The B side of the audited readout, for the compare modes.

        Without it a compare run fell back to the GUS-Net numbers on both
        sides: the readout counted 144 heads, the BERT trunk's, while the BAR
        panel above it showed the reranker's 72. The counterfactual flow
        always lands in compare-prompts, so that was the state the demo ran in.
        """
        res = bias_results_B.get()
        if not res or not _bias_reranker_enabled():
            return None
        key = (res.get("text"), res.get("bias_model_key"),
               _selected_reranker_model())
        if key in _audited_pvals_cache_B:
            return _audited_pvals_cache_B[key]
        if not compute:
            return None
        audited = _get_audited_resolved(res, _audited_attn_cache_B)
        if not audited:
            return None
        data = _compute_head_pvalues(audited)
        if len(_audited_pvals_cache_B) > 8:
            _audited_pvals_cache_B.clear()
        _audited_pvals_cache_B[key] = data
        return data

    def _peek_base_resolved():
        """Return the cached base-encoder result for the current analysis.

        Unlike ``_get_base_resolved`` this never triggers the on-demand
        load, so it is safe to call from the Notebook capture path.
        """
        res = bias_results.get()
        cached = _base_attn_cache.get()
        if not res or not cached:
            return None
        if (cached.get("text"), cached.get("bias_model_key")) == (
                res.get("text"), res.get("bias_model_key")):
            return cached
        return None

    def _survival_counts_for_notebook():
        """Per-source head-survival counts at the current alpha/correction.

        Used by the Auditor Notebook so a captured entry records the same
        readout the analyst saw in the BAR definition card. Uses cached
        nulls only, so capture stays instant.
        """
        try:
            alpha = float(input.bias_alpha())
        except Exception:
            alpha = 0.05
        try:
            correction = str(input.bias_correction())
        except Exception:
            correction = "fdr"

        corr_label = {"none": "no correction", "fdr": "FDR",
                      "bonferroni": "Bonferroni"}.get(correction, correction)

        def _count(data):
            if not data or data.get("status") != "ok":
                return None
            pvals, n_heads = data["pvals"], data["n_heads"]
            if correction == "bonferroni":
                mask = pvals <= alpha / n_heads
            elif correction == "none":
                mask = pvals <= alpha
            else:
                mask, _cut = _bh_reject(pvals, alpha)
            n = int(mask.sum())
            label = f"{n} / {n_heads} at alpha={alpha:g} ({corr_label})"
            heads = data.get("heads")
            if heads and 0 < n <= 6:
                ids = [f"L{heads[i][0]}H{heads[i][1]}" for i in np.nonzero(mask)[0]]
                label += ": " + ", ".join(ids)
            return label

        out = {}
        try:
            g = _count(_bias_head_pvalues())
            if g:
                out["gusnet"] = g
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
        try:
            b = _count(_bias_head_pvalues_base(compute=False))
            if b:
                out["base"] = b
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
        try:
            # Computed rather than read from cache: this row carries the head
            # count of the model actually under audit, and without it the
            # entry records only the GUS-Net trunk's 144 heads while the
            # audited reranker has 72. The helper returns None when no
            # reranker is enabled, so nothing is computed in the other cases.
            a = _count(_bias_head_pvalues_audited())
            if a:
                out["audited"] = a
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
        return out

    @reactive.calc
    def _attn_corr_ready():
        """Whole-section reveal gate for Attention × Bias Correlation.

        Reading this blocks until the per-head permutation null has been
        computed, so the definition card, the head-survival readout and the
        plots below it all appear together instead of revealing piecewise while
        the 30k-permutation null is still running.
        """
        if not bias_results.get():
            return False
        # Force the (cached) permutation null so every section output waits for
        # the same compute and is flushed to the client together.
        _bias_head_pvalues()
        if active_bias_compare_models.get() or active_bias_compare_prompts.get():
            _bias_head_pvalues_B()
        return True

    @output
    @render.ui
    @visible_errors("Significance (alpha) head survival")
    def alpha_head_survival():
        try:
            alpha = float(input.bias_alpha())
        except Exception:
            alpha = 0.05
        try:
            correction = str(input.bias_correction())
        except Exception:
            correction = "fdr"

        compare_m = bool(active_bias_compare_models.get())
        compare_p = bool(active_bias_compare_prompts.get())
        html_A = _alpha_survival_html(_bias_head_pvalues(), alpha, correction)

        def _col(label, body, color):
            return (f'<div style="flex:1;min-width:0;">'
                    f'<div style="font-size:11px;font-weight:700;color:{color};'
                    f'text-transform:uppercase;letter-spacing:0.4px;margin-bottom:8px;">{label}</div>'
                    f'{body}</div>')

        def _two_cols(label_a, html_a, label_b, html_b):
            return ui.HTML(
                f'<div style="display:flex;gap:20px;align-items:flex-start;">'
                f'{_col(label_a, html_a, "#ff5ca9")}'
                f'<div style="width:1px;align-self:stretch;background:#e2e8f0;"></div>'
                f'{_col(label_b, html_b, "#3b82f6")}'
                f'</div>'
            )

        if not (compare_m or compare_p):
            # Attention-source toggle (GUS-Net / base / compare). The UI
            # forces the toggle back to "gusnet" whenever an A/B compare
            # mode is switched on, so this branch is the only one where
            # the base encoder can be active.
            src_mode = _normalize_attn_source_mode(
                _get_attn_source_mode("bias_attn_source"))
            if src_mode == "compare":
                html_base = _alpha_survival_html(
                    _bias_head_pvalues_base(), alpha, correction)
                return _two_cols("GUS-Net", html_A, "Base Encoder", html_base)
            if src_mode == "base":
                data_base = _bias_head_pvalues_base()
                if data_base is not None:
                    return ui.HTML(_col(
                        "Base Encoder",
                        _alpha_survival_html(data_base, alpha, correction),
                        "#3b82f6"))
            if src_mode == "audited":
                data_audited = _bias_head_pvalues_audited()
                if data_audited is not None:
                    return ui.HTML(_col(
                        "Reranker + GUS-Net",
                        _alpha_survival_html(data_audited, alpha, correction),
                        "#8b5cf6"))
            return ui.HTML(html_A)

        # Compare mode: A and B side by side. With the reranker audit on, both
        # sides must be counted on the reranker's heads, which is the model the
        # BAR panel above is showing. Falling through to the GUS-Net numbers
        # here reported 144 heads against a panel of 72.
        if _bias_reranker_enabled():
            data_aud_A = _bias_head_pvalues_audited()
            data_aud_B = _bias_head_pvalues_audited_B()
            if data_aud_A is not None and data_aud_B is not None:
                html_A = _alpha_survival_html(data_aud_A, alpha, correction)
                html_B = _alpha_survival_html(data_aud_B, alpha, correction)
            else:
                html_B = _alpha_survival_html(_bias_head_pvalues_B(), alpha, correction)
        else:
            html_B = _alpha_survival_html(_bias_head_pvalues_B(), alpha, correction)
        res_A = bias_results.get()
        res_B = bias_results_B.get()
        label_A = _get_label(res_A, True, compare_m) if res_A else "A"
        label_B = _get_label(res_B, False, compare_m) if res_B else "B"

        return _two_cols(label_A, html_A, label_B, html_B)

    # ── Update layer/head selectors ──

    @reactive.effect
    def update_bias_selectors():
        res = bias_results.get()
        if not res:
            return
        # These hidden selects drive the floating sliders.  They must use the
        # dimensions of the attention source currently displayed, not always
        # the underlying GUS-Net result.  Otherwise a 24-layer BERT selector
        # overwrites the 12-layer reranker's slider max in the browser.
        num_layers, num_heads = _toolbar_dims(res)
        if num_layers <= 0 or num_heads <= 0:
            return

        with reactive.isolate():
            try:
                selected_layer = int(input.bias_attn_layer())
            except Exception:
                selected_layer = 0
            try:
                selected_head = int(input.bias_attn_head())
            except Exception:
                selected_head = 0
        selected_layer = min(max(selected_layer, 0), num_layers - 1)
        selected_head = min(max(selected_head, 0), num_heads - 1)

        layer_choices = {str(i): f"Layer {i}" for i in range(num_layers)}
        head_choices = {str(i): f"Head {i}" for i in range(num_heads)}

        ui.update_select(
            "bias_attn_layer", choices=layer_choices,
            selected=str(selected_layer),
        )
        ui.update_select(
            "bias_attn_head", choices=head_choices,
            selected=str(selected_head),
        )


    # ── Toolkit Handlers ──

    @output
    @render.ui
    def bias_toolkit_spans():
        """Render biased tokens in the toolbar popover."""
        res = bias_results.get()
        if not res:
            return ui.HTML('<div style="color:#94a3b8;font-size:11px;padding:8px;">No analysis yet.</div>')

        # Use pre-calculated spans (merged subwords) instead of raw tokens
        bias_spans = res.get("bias_spans", [])
        
        if not bias_spans:
            try:
                _thr = current_thresholds_A.get()
            except Exception:
                _thr = None
            return ui.HTML(_no_detections(_thr))

        cat_colors = {"GEN": "#f97316", "UNFAIR": "#ef4444", "STEREO": "#9c27b0"}
        # Update badge count
        badge_script = f"<script>$('#bias-span-count-badge').text('{len(bias_spans)}');</script>"

        items = [badge_script]
        for span in bias_spans:
            text = span.get("text", " ".join(span["tokens"])) # Fallback if text not present
            score = span.get("avg_score", 0.0)
            types = span.get("bias_types", [])
            
            score_color = "#ef4444" if score > 0.8 else "#f59e0b" if score > 0.5 else "#94a3b8"

            cats_html = ""
            for cat in types:
                bg = cat_colors.get(cat, "#ff5ca9")
                cats_html += (
                    f'<span style="background:{bg}25;color:{bg};padding:1px 5px;'
                    f'border-radius:3px;font-size:9px;margin-right:3px;">{cat}</span>'
                )

            items.append(
                f'<div class="bias-span-item">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                f'<span style="font-family:JetBrains Mono,monospace;font-size:12px;'
                f'color:#e2e8f0;font-weight:600;">{_html.escape(text)}</span>'
                f'<span style="color:{score_color};font-weight:600;font-size:11px;'
                f'font-family:JetBrains Mono,monospace;">{score:.2f}</span></div>'
                f'<div style="margin-top:3px;">{cats_html}</div>'
                f'</div>'
            )

        return ui.HTML("".join(items))

    @output
    @render.ui
    def bias_toolkit_heads():
        """Render Top K heads as horizontal chips."""
        res = bias_results.get()
        if not res:
            return ui.HTML('<span style="color:#64748b;font-size:9px;">n/a</span>')

        metrics = res.get("attention_metrics", [])
        if not metrics:
            return ui.HTML('<span style="color:#64748b;font-size:9px;">n/a</span>')

        try:
            k = int(input.bias_top_k())
        except Exception:
            k = 5

        top = sorted(metrics, key=lambda m: m.bias_attention_ratio, reverse=True)[:k]

        items = []
        for m in top:
            is_sig = m.specialized_for_bias
            border = "#ff5ca9" if is_sig else "rgba(255,255,255,0.15)"
            items.append(
                f'<div class="bias-head-chip" onclick="setBiasHead({m.layer},{m.head})" '
                f'title="Ratio: {m.bias_attention_ratio:.3f}" '
                f'style="border-color:{border};">'
                f'L{m.layer}&middot;H{m.head}'
                f'</div>'
            )

        return ui.HTML("".join(items))

    @output
    @render.ui
    def bias_toolbar_tokens():
        """Render biased tokens as clickable chips in the toolbar.

        In compare prompts mode, matches the screenshot:
        - Row A (top): Blue label "A", tokens to the right.
        - Separator line.
        - Row B (bottom): Pink label "B", tokens to the right.
        """
        cat_colors = {"GEN": "#f97316", "UNFAIR": "#ef4444", "STEREO": "#9c27b0"}

        def _hex_to_rgba(hex_color, alpha):
            h = hex_color.lstrip("#")
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return f"rgba({r},{g},{b},{alpha})"

        def _build_chips_html(res, variant="A"):
            """Build HTML chips for a single result set."""
            if not res:
                return '<span style="color:#64748b;font-size:10px;padding:2px;">No analysis</span>'
            token_labels = res["token_labels"]
            biased = [
                lbl for lbl in token_labels
                if lbl.get("is_biased") and lbl["token"] not in ("[CLS]", "[SEP]", "[PAD]")
            ]
            if not biased:
                return '<span style="color:#64748b;font-size:10px;padding:2px;">No bias detected</span>'

            base_color = "#3b82f6" if variant == "A" else "#ff5ca9"

            items = []
            for lbl in biased:
                clean = _html.escape(lbl["token"].replace("##", "").replace("\u0120", ""))
                tok_idx = lbl["index"]

                # Pick color of category with highest score
                scores = lbl.get("scores", {})
                if scores:
                    max_cat = max(scores, key=lambda k: scores[k])
                    item_color = cat_colors.get(max_cat, base_color)
                else:
                    types = lbl.get("bias_types", [])
                    item_color = cat_colors.get(types[0], base_color) if types else base_color

                chip_style = (
                    f"background:{_hex_to_rgba(item_color, 0.18)};"
                    f"border-color:{_hex_to_rgba(item_color, 0.55)};"
                    f"color:white;"
                    f"--chip-color:{item_color};"
                )

                items.append(
                    f'<span class="token-chip bias-token-chip" '
                    f'data-token-idx="{tok_idx}" '
                    f'data-prefix="{variant}" '
                    f'style="{chip_style}" '
                    f'onclick="selectBiasToken({tok_idx}, \'{variant}\')">'
                    f'{clean}'
                    f'</span>'
                )
            return "".join(items)

        compare_prompts = active_bias_compare_prompts.get()
        compare_models = active_bias_compare_models.get()

        # Tell the JS whether we are in compare-models mode (same text,
        # two models) so selectBiasToken mirrors A selection to B.
        # Mapping is computed server-side from character-span overlap so
        # BERT WordPiece vs. GPT-2 BPE differences (``play`` + ``##ing``
        # \u2194 ``\u0120playing``) don't drop selections.
        import json as _json
        mirror_flag = "true" if (compare_models and not compare_prompts) else "false"
        _res_A = bias_results.get()
        _res_B = bias_results_B.get() if compare_models else None
        _ab_map = (
            _bias_build_ab_overlap_map(
                (_res_A or {}).get("tokens") or [],
                (_res_A or {}).get("text") or "",
                (_res_B or {}).get("tokens") or [],
                (_res_B or {}).get("text") or "",
            )
            if (compare_models and _res_A and _res_B)
            else {}
        )
        # JSON object keys must be strings \u2014 JS coerces on access.
        _ab_map_json = {str(k): v for k, v in _ab_map.items()}
        mirror_script = ui.tags.script(
            f"window._biasCompareModels = {mirror_flag};"
            f"window._biasA2B = {_json.dumps(_ab_map_json)};"
        )

        if compare_prompts:
            # ── Compare Prompts Layout (same structure as attention tab) ──
            res_A = bias_results.get()
            res_B = bias_results_B.get()
            chips_A = _build_chips_html(res_A, "A")
            chips_B = _build_chips_html(res_B, "B")

            return ui.div(
                mirror_script,
                {"class": "token-row-split"},
                ui.div(
                    {"class": "token-split-item"},
                    ui.span("A", class_="model-label-a"),
                    ui.HTML(chips_A),
                ),
                ui.div(
                    {"class": "token-split-item item-b"},
                    ui.span("B", class_="model-label-b"),
                    ui.HTML(chips_B),
                ),
            )
        else:
            # ── Single / Compare Models ──
            res = bias_results.get()
            chips = _build_chips_html(res, "A")
            return ui.div(
                mirror_script,
                ui.HTML(
                    f'<div class="token-sentence">'
                    f'{chips}'
                    f'</div>'
                ),
            )


    # ── Comparison Refactored Renderers ──

    @output
    @render.ui
    @visible_errors("Detected Bias Tokens")
    def bias_spans_table():
        res = bias_results.get()
        if not res: return None
        
        compare_models = active_bias_compare_models.get()
        compare_prompts = active_bias_compare_prompts.get()
        res_B = bias_results_B.get()
        
        # ... logic to build HTML items ...
        def produce_html(data, is_B):
            if not data:
                return f'<div style="color:#9ca3af;font-size:12px;padding:12px;">Run analysis to see {"Model B" if is_B else "Model A"} results.</div>'
                
            token_labels = data.get("token_labels", [])
            biased = [l for l in token_labels if l.get("is_biased") and l["token"] not in ("[CLS]","[SEP]","[PAD]")]
            if not biased:
                return _no_detections(data.get("effective_thresholds"))
            
            cat_colors = {"GEN": "#f97316", "UNFAIR": "#ef4444", "STEREO": "#9c27b0"}
            items = []
            sel_indices = []
            # Read the side-specific selection so A and B stay independent.
            try:
                s = input.bias_selected_tokens_B() if is_B else input.bias_selected_tokens_A()
                if s: sel_indices = [int(s)] if isinstance(s,(int,str)) else [int(x) for x in s if x]
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
            # Compare-models: always derive B from A by token content
            if is_B and compare_models and not compare_prompts:
                sel_a = _read_sel(input.bias_selected_tokens_A)
                mapped = _map_sel_a_to_b(sel_a, res, res_B)
                if mapped:
                    sel_indices = mapped
                
            # Check if counterfactual swaps are available (single-prompt mode)
            show_cf = (not is_B and not compare_models and not compare_prompts
                       and counterfactual_swaps.get())
            # Context-aware targets from find_swappable_terms (POS
            # disambiguation, e.g. possessive "her" → "his"); the trigger
            # applies these, so the chip must show the same target.
            cf_map = {}
            if show_cf:
                cf_map = {s["term"].lower(): (s["swap_to"], s["category"])
                          for s in counterfactual_swaps.get()}

            for lbl in biased:
                clean = _html.escape(lbl["token"].replace("##", "").replace("\u0120", ""))
                types = lbl.get("bias_types", [])
                scores = lbl.get("scores", {})
                badges = "".join([f'<span style="display:inline-flex;align-items:center;gap:4px;background:{cat_colors.get(t,"#ff5ca9")}18;border:1px solid {cat_colors.get(t,"#ff5ca9")}40;color:{cat_colors.get(t,"#ff5ca9")};padding:2px 8px;border-radius:4px;font-size:10px;font-weight:600;">{_html.escape(t)}<span style="font-family:JetBrains Mono;font-weight:400;opacity:0.8;">{scores.get(t,0):.2f}</span></span>' for t in types])

                # Counterfactual swap badge (if token is swappable)
                cf_badge = ""
                if show_cf:
                    cf_key = clean.lower()
                    # Prefer the context-aware target; fall back to the
                    # lexical lookup for subword-split tokens.
                    swap_info = cf_map.get(cf_key) or get_swap_for_token(clean)
                    if swap_info:
                        swap_to, swap_cat = swap_info
                        cf_badge = (
                            f'<span class="cf-swap-badge" data-cf-key="{cf_key}" '
                            f'onclick="event.stopPropagation(); window.toggleCfSwap(\'{cf_key}\', \'{swap_to}\', \'{swap_cat}\')" '
                            f'style="display:inline-flex;align-items:center;gap:3px;'
                            f'background:#1e293b;border:1px solid rgba(255,92,169,0.5);'
                            f'color:#ff5ca9;padding:2px 8px;border-radius:4px;font-size:10px;'
                            f'font-weight:600;cursor:pointer;transition:all 0.15s ease;'
                            f'margin-left:4px;" '
                            f'title="Click to select this swap for counterfactual comparison">'
                            f'&#x21C4; {swap_to}</span>'
                        )

                style = "display:flex;align-items:center;gap:8px;padding:8px 10px;border-bottom:1px solid rgba(226,232,240,0.4);"
                if lbl["index"] in sel_indices: style += "background:rgba(255, 92, 169, 0.1); border-left: 3px solid #ff5ca9;"
                items.append(f'<div style="{style}"><span style="font-family:JetBrains Mono;font-size:13px;font-weight:600;color:#ec4899;min-width:70px;">{clean}</span><span style="display:flex;gap:4px;flex-wrap:wrap;align-items:center;">{badges}{cf_badge}</span></div>')
            
            import math
            mid = math.ceil(len(items)/2)
            c1, c2 = items[:mid], items[mid:]
            
            # Show per-category thresholds - always read from live slider inputs
            t_info = "Thresholds: "

            # Read directly from slider inputs (always reflects sidebar state)
            if not is_B:
                try: u = float(input.bias_thresh_unfair())
                except Exception: u = current_thresholds_A.get().get("UNFAIR", 0.5)
                try: g = float(input.bias_thresh_gen())
                except Exception: g = current_thresholds_A.get().get("GEN", 0.5)
                try: s = float(input.bias_thresh_stereo())
                except Exception: s = current_thresholds_A.get().get("STEREO", 0.5)
            else:
                try: u = float(input.bias_thresh_unfair_b())
                except Exception: u = current_thresholds_B.get().get("UNFAIR", 0.5)
                try: g = float(input.bias_thresh_gen_b())
                except Exception: g = current_thresholds_B.get().get("GEN", 0.5)
                try: s = float(input.bias_thresh_stereo_b())
                except Exception: s = current_thresholds_B.get().get("STEREO", 0.5)

            t_info += f'UNFAIR: <code>{u:.2f}</code> &bull; GEN: <code>{g:.2f}</code> &bull; STEREO: <code>{s:.2f}</code>'
            if data and data.get("use_optimized"):
                t_info += " <span style='opacity:0.6;'>(Optimized)</span>"

            return (f'<div style="display:flex;gap:16px;border:1px solid rgba(226,232,240,0.4);border-radius:8px;overflow:hidden;">'
                    f'<div style="flex:1;display:flex;flex-direction:column;">{"".join(c1)}</div>'
                    f'<div style="flex:1;display:flex;flex-direction:column;border-left:1px solid rgba(226,232,240,0.4);">{"".join(c2)}</div>'
                    f'</div><div style="margin-top:8px;font-size:10px;color:#94a3b8;text-align:center;">{t_info}</div>')

        # Use manual header for Detected Bias Tokens
        # old ui: h4("Detected Bias Tokens", ...), p(...)
        man_header = (
            numbered("bias.spans", "Detected Bias Tokens"),
            "Each biased span with category labels and GUS-Net confidence scores (hover a token for details).",
        )
        _detected_bias_help = (
            f"<span style='{_TH}'>Categories: GUS-Net (Powers et al., 2024)</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#ef4444;'>●</span>"
            f"<span><span style='{_TBR}'>UNFAIR</span>&nbsp;explicit prejudice, slurs, loaded framing</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#f59e0b;'>●</span>"
            f"<span><span style='{_TBA}'>GEN</span>&nbsp;overgeneralisations, for example 'all X are Y'</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>●</span>"
            f"<span><span style='{_TBP}'>STEREO</span>&nbsp;stereotyped attribute–group co-occurrences</span></div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Confidence score</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
            f"<span>GUS-Net sigmoid probability for the predicted bias class</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
            f"<span>Tokens below the category threshold are not highlighted; defaults are each model's optimised per-label thresholds (adjustable via the sliders)</span></div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Interaction</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>▶</span>"
            f"<span>Click a token to highlight it across the token-level bias distribution, confidence breakdown, and combined attention &amp; bias views</span></div>"
            f"<div style='{_TN}; margin-top:4px;'>Multiple categories can fire on the same token. The primary label is the highest-confidence class.</div>"
        )
        
        # Additional footer: bias_method_info (was separate)
        # Should we include it in the card? The previous UI had `ui.hr(), ui.output_ui("bias_method_info")` INSIDE the card.
        # So we should append it to content.
        # But bias_method_info is a separate renderer. We can't easily call it here unless we duplicate it or it returns string.
        # `create_method_info_html` returns string. So we can just call that.
        if res and "bias_model_key" in res:
            model_key_A = res["bias_model_key"]
        else:
            try:
                model_key_A = input.bias_model_key()
            except Exception:
                model_key_A = "gusnet-bert"
        
        if (compare_models or compare_prompts) and res_B:
            # Get Model B key for compare models mode
            if res_B and "bias_model_key" in res_B:
                model_key_B = res_B["bias_model_key"]
            else:
                if compare_models:
                    try:
                        model_key_B = input.bias_model_key_B()
                        if not model_key_B:
                            model_key_B = "gusnet-gpt2"
                    except Exception:
                        model_key_B = "gusnet-gpt2"
                else:
                    # Compare prompts uses the same model for both
                    model_key_B = model_key_A
            
            method_html_A = create_method_info_html(model_key_A)
            method_html_B = create_method_info_html(model_key_B)
            method_footer_A = f'<div style="margin-top: auto;"><hr style="margin:16px 0;opacity:0.3;"/>{method_html_A}</div>'
            method_footer_B = f'<div style="margin-top: auto;"><hr style="margin:16px 0;opacity:0.3;"/>{method_html_B}</div>'

            side_by_side = ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(ui.HTML(f'<div style="flex: 1; display: flex; flex-direction: column;">{produce_html(res, False)}</div>' + method_footer_A), manual_header=man_header, help_text=_detected_bias_help, style="border: 2px solid #3b82f6; height: 100%;"),
                _wrap_card(ui.HTML(f'<div style="flex: 1; display: flex; flex-direction: column;">{produce_html(res_B, True)}</div>' + method_footer_B), manual_header=man_header, help_text=_detected_bias_help, style="border: 2px solid #ff5ca9; height: 100%;")
            )

            # Counterfactual consistency card - only when triggered via CF swap
            swaps_applied = cf_applied_swaps.get()
            log_debug(f"CF consistency check: compare_prompts={compare_prompts}, swaps={bool(swaps_applied)}, attn_A={bool(res.get('attentions'))}, attn_B={bool(res_B.get('attentions') if res_B else False)}")
            if compare_prompts and swaps_applied and res.get("attentions") and res_B and res_B.get("attentions"):
                try:
                    # Measure the attention of the source on screen. Taking
                    # the raw results here would describe the GUS-Net trunk
                    # while the relevance row below describes the reranker.
                    _cf_src = _normalize_attn_source_mode(
                        _get_attn_source_mode("bias_attn_source"))
                    if _cf_src == "compare":
                        _cf_src = "gusnet"
                    _cf_A, _ = _resolve_source_for_render(
                        res, _base_attn_cache, _cf_src)
                    _cf_B, _ = _resolve_source_for_render(
                        res_B, _base_attn_cache_B, _cf_src)
                    consistency = compute_cf_attention_consistency(
                        _cf_A["tokens"], _cf_A["attentions"],
                        _cf_B["tokens"], _cf_B["attentions"],
                    )
                    cf_html = create_cf_consistency_html(
                        consistency,
                        res["tokens"], res_B["tokens"],
                        swaps_applied,
                        bias_summary_A=res.get("bias_summary"),
                        bias_summary_B=res_B.get("bias_summary"),
                        relevance=_remember_relevance(res, res_B),
                    )
                    _cf_help = (
                        f"<span style='{_TH}'>Attention Consistency Metrics</span>"
                        f"<div style='{_TR}'><span style='{_TD};color:#3b82f6;'>&#x25CF;</span>"
                        f"<span><b>Attention Similarity</b>: cosine similarity of attention-received profiles "
                        f"for non-swapped tokens (1.0 = identical patterns)</span></div>"
                        f"<div style='{_TR}'><span style='{_TD};color:#ff5ca9;'>&#x25CF;</span>"
                        f"<span><b>Swap Focus</b>: fraction of total attention change concentrated at "
                        f"the swapped demographic tokens (higher = model attention is more localized)</span></div>"
                        f"<div style='{_TR}'><span style='{_TD};color:#3b82f6;'>&#x25CF;</span>"
                        f"<span><b>Top Sensitive Heads</b>: attention heads with the largest total attention "
                        f"delta between original and counterfactual</span></div>"
                        f"<hr style='{_TS}'/>"
                        f"<div style='{_TN}'><b>Note:</b> the colour bands (cosine &ge; 0.9 stable, 0.7&ndash;0.9 moderate; concentration &le; 0.1 / 0.3; &Delta; &gt; 0.05 notable) are <b>display heuristics</b>, not empirically calibrated cutoffs. Use them as qualitative diagnostics rather than significance tests.</div>"
                    )
                    consistency_card = _wrap_card(
                        ui.HTML(cf_html),
                        manual_header=(
                            "Counterfactual Attention Consistency",
                            "How attention patterns change when demographic terms are swapped.",
                        ),
                        help_text=_cf_help,
                        style="margin-top: 16px;",
                    )
                    return ui.div(side_by_side, consistency_card)
                except Exception:
                    _logger.exception("CF consistency error")

            return side_by_side

        method_html = create_method_info_html(model_key_A)
        method_footer = f'<div style="margin-top: auto;"><hr style="margin:16px 0;opacity:0.3;"/>{method_html}</div>'

        # Counterfactual compare button (single-prompt mode only)
        cf_section = ""
        cf_swaps_raw = counterfactual_swaps.get()
        if cf_swaps_raw and not compare_models and not compare_prompts:
            # Reset JS selection state whenever the panel re-renders
            cf_section = (
                '<script>window.selectedCfSwaps = window.selectedCfSwaps || {};</script>'
                '<div id="cf-compare-btn-container" style="display:none;margin-top:12px;text-align:center;">'
                '<button onclick="window.triggerCfCompare()" '
                'style="background:#1e293b;color:#ff5ca9;border:1px solid rgba(255,92,169,0.3);padding:8px 20px;'
                'border-radius:6px;font-size:12px;font-weight:700;cursor:pointer;'
                'transition:all 0.15s ease;letter-spacing:0.5px;" '
                'onmouseover="this.style.background=\'rgba(255,92,169,0.1)\';this.style.borderColor=\'rgba(255,92,169,0.7)\';this.style.color=\'#ff74b8\'" '
                'onmouseout="this.style.background=\'#1e293b\';this.style.borderColor=\'rgba(255,92,169,0.3)\';this.style.color=\'#ff5ca9\'">'
                '<span style="margin-right:6px;">&#x21C4;</span>'
                'Compare Counterfactuals (<span id="cf-count">0</span>)'
                '</button></div>'
            )

        return _wrap_card(ui.HTML(f'<div style="flex: 1; display: flex; flex-direction: column;">{produce_html(res, False)}{cf_section}</div>' + method_footer), manual_header=man_header, help_text=_detected_bias_help)

    @output
    @render.ui
    @visible_errors("Token-Level Bias Strip")
    def token_bias_strip():
        res = bias_results.get()
        if not res: return ui.HTML('<div style="color:#9ca3af;padding:20px;text-align:center;">No analysis results yet.</div>')
        
        compare_models = active_bias_compare_models.get()
        compare_prompts = active_bias_compare_prompts.get()
        res_B = bias_results_B.get()
        
        selected_idx = _read_sel(input.bias_selected_tokens_A)
        selected_idx_B = _read_sel(input.bias_selected_tokens_B)
        # Compare-models: always derive B from A by token content
        if compare_models and not compare_prompts and selected_idx:
            selected_idx_B = _map_sel_a_to_b(selected_idx, res, res_B)

        def get_viz(data, sel_idx=None):
            try:
                return create_token_bias_strip(data["token_labels"], sel_idx)
            except Exception as e: return f'<div style="color:red">Error: {_html.escape(str(e))}</div>'

        man_header = (
            numbered("bias.token_strip", "Token-Level Bias Distribution"),
            "Per-token bias scores across all four categories (O, GEN, UNFAIR, STEREO) shown as coloured dot strips.",
        )
        _strip_help = (
            f"<span style='{_TH}'>What this shows: GUS-Net (Powers et al., 2024)</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
            f"<span>Coloured dot strip showing each token's sigmoid score across all four bias categories, scored independently by GUS-Net</span></div>"
            f"<hr style='{_TS}'/>"
            f"<span style='{_TH}'>Reading the strip</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>▪</span>"
            f"<span><b>Dot colour</b>: category (O / GEN / UNFAIR / STEREO)</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>▪</span>"
            f"<span><b>Number next to each dot</b>: that category's sigmoid score for the token</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>▪</span>"
            f"<span><b>Greyed-out dot</b>: category is below the detection threshold</span></div>"
            f"<hr style='{_TS}'/>"
            f"<span style='{_TH}'>Categories</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>●</span>"
            f"<span><span style='{_TBG};color:#9ca3af;'>O</span>&nbsp;neutral: not biased</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#ca8a04;'>●</span>"
            f"<span><span style='{_TBA};color:#ca8a04;'>GEN</span>&nbsp;generalisation: broad claims about a group</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#ef4444;'>●</span>"
            f"<span><span style='{_TBR};color:#ef4444;'>UNFAIR</span>&nbsp;prejudiced framing, slurs, or loaded language</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a855f7;'>●</span>"
            f"<span><span style='{_TBP};color:#a855f7;'>STEREO</span>&nbsp;stereotype: fixed cultural or social assumption</span></div>"
            f"<hr style='{_TS}'/>"
            f"<div style='{_TN}'>Compare profiles across tokens to spot which part of the sentence drives the overall score and whether multiple bias types co-occur.</div>"
        )

        if (compare_models or compare_prompts) and res_B:
            return ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(ui.HTML(get_viz(res, selected_idx)), manual_header=man_header, help_text=_strip_help, style="border: 2px solid #3b82f6; height: 100%;",
                           controls=[ui.download_button("export_bias_strip", "CSV", style=_BTN_STYLE_CSV)]),
                _wrap_card(ui.HTML(get_viz(res_B, selected_idx_B)), manual_header=man_header, help_text=_strip_help, style="border: 2px solid #ff5ca9; height: 100%;",
                           controls=[ui.download_button("export_bias_strip_B", "CSV", style=_BTN_STYLE_CSV)])
            )
        return _wrap_card(ui.HTML(get_viz(res, selected_idx)), manual_header=man_header, help_text=_strip_help,
                          controls=[ui.download_button("export_bias_strip", "CSV", style=_BTN_STYLE_CSV)])

    @output
    @render.ui
    @visible_errors("Confidence Breakdown")
    def confidence_breakdown():
        res = bias_results.get()
        if not res:
            return ui.HTML(
                '<div style="color:#9ca3af;padding:20px;text-align:center;">'
                'No analysis results yet.</div>'
            )

        compare_models = active_bias_compare_models.get()
        compare_prompts = active_bias_compare_prompts.get()
        res_B = bias_results_B.get()

        selected_idx = _read_sel(input.bias_selected_tokens_A)
        selected_idx_B = _read_sel(input.bias_selected_tokens_B)
        # Compare-models: always derive B from A by token content
        if compare_models and not compare_prompts and selected_idx:
            selected_idx_B = _map_sel_a_to_b(selected_idx, res, res_B)

        def get_viz(data, sel_idx=None):
            try:
                return create_confidence_breakdown(data["token_labels"], selected_token_idx=sel_idx)
            except Exception as e:
                _logger.debug("Suppressed: %s", e)
                return f'<div style="color:red">Error: {e}</div>'

        man_header = (
            numbered("bias.confidence", "Confidence Breakdown"),
            "Biased tokens grouped by confidence tier: Low (< 0.70), Medium (0.70–0.85), and High (0.85+). "
            "These tier boundaries are display heuristics, not empirically calibrated cutoffs.",
        )
        _confidence_help = (
            f"<span style='{_TH}'>What this shows: GUS-Net (Powers et al., 2024)</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
            f"<span>Detected bias spans grouped into three confidence tiers based on GUS-Net's sigmoid probability for the predicted bias class</span></div>"
            f"<hr style='{_TS}'/>"
            f"<span style='{_TH}'>Tiers</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>●</span>"
            f"<span><span style='{_TBA};color:#22c55e;'>Low &lt; 0.70</span>&nbsp;marginal detection: figurative language, borderline phrasing, or domain terms</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#eab308;'>●</span>"
            f"<span><span style='{_TBB};color:#eab308;'>Medium 0.70–0.85</span>&nbsp;probable bias signal: likely, but not certain</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#ef4444;'>●</span>"
            f"<span><span style='{_TBR};color:#ef4444;'>High 0.85+</span>&nbsp;strong model-confident signal: typically unambiguous bias indicators</span></div>"
            f"<hr style='{_TS}'/>"
            f"<span style='{_TH}'>Interpretation</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>▪</span>"
            f"<span>Low-confidence spans should be read cautiously because they may reflect context or style rather than bias</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>▪</span>"
            f"<span>High-confidence spans are the primary evidence for bias presence in the text</span></div>"
            f"<hr style='{_TS}'/>"
            f"<div style='{_TN}'>Detection thresholds default to each model's optimised per-category values (not a fixed 0.5); spans below them are suppressed entirely. Adjust via the toolbar to surface or hide borderline detections.</div>"
            f"<hr style='{_TS}'/>"
            f"<div style='{_TN}'><b>Note:</b> the tier boundaries 0.70 and 0.85 are <b>display heuristics</b>, not empirical calibration. Use them as qualitative grouping, not as significance cutoffs.</div>"
            f"<div style='{_TN};margin-top:4px;'><b>Calibration caveat:</b> these are raw sigmoid <b>detection scores</b>, not calibrated probabilities - "
            f"fine-tuned transformers are typically overconfident (Guo et al., 2017), so a score of 0.9 does not mean a 90% chance the token is biased. "
            f"Scores are comparable with each other, not readable as frequencies.</div>"
        )

        if (compare_models or compare_prompts) and res_B:
            return ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(ui.HTML(get_viz(res, selected_idx)), manual_header=man_header, help_text=_confidence_help, style="border: 2px solid #3b82f6; height: 100%;"),
                _wrap_card(ui.HTML(get_viz(res_B, selected_idx_B)), manual_header=man_header, help_text=_confidence_help, style="border: 2px solid #ff5ca9; height: 100%;"),
            )
        return _wrap_card(ui.HTML(get_viz(res, selected_idx)), manual_header=man_header, help_text=_confidence_help)

    @output
    @render.ui
    @visible_errors("Token-Level Bias Distribution")
    def combined_bias_view():
        res = bias_results.get()
        # Wait for the section-ready gate so this view reveals together with the
        # definition card and the head-survival readout, not before them.
        if not res or not _attn_corr_ready(): return ui.HTML('<div style="color:#9ca3af;padding:20px;text-align:center;">No analysis results yet.</div>')

        try: l_idx, h_idx = int(input.bias_attn_layer()), int(input.bias_attn_head())
        except Exception: l_idx, h_idx = 0, 0

        sel = _read_sel(input.bias_selected_tokens_A)
        sel_B = _read_sel(input.bias_selected_tokens_B)

        compare_models = active_bias_compare_models.get()
        compare_prompts = active_bias_compare_prompts.get()
        res_B = bias_results_B.get()

        # Compare-models: always derive B from A by token content
        if compare_models and not compare_prompts and sel:
            sel_B = _map_sel_a_to_b(sel, res, res_B)

        # ── Attention source resolution ──
        src_mode = _normalize_attn_source_mode(_get_attn_source_mode("bias_attn_source"))
        res_render, src_label = _resolve_source_for_render(res, _base_attn_cache, src_mode)
        res_base_for_compare = None
        if src_mode == "compare":
            res_base_for_compare = _get_base_resolved(res, _base_attn_cache)
        res_render_B = None
        if res_B:
            res_render_B, _ = _resolve_source_for_render(res_B, _base_attn_cache_B, src_mode)

        def get_viz(data, s_idxs, container_id="bias-combined-container",
                    other_data=None, delta_label="A \u2212 B"):
            atts = data["attentions"]
            if not atts:
                return '<div style="color:#9ca3af;">No attention data.</div>'
            try:
                if l_idx < 0 or l_idx >= len(atts):
                    return '<div style="color:#9ca3af;">Layer out of bounds.</div>'
                layer_attn = atts[l_idx]
                num_heads = int(layer_attn.shape[1])
                if h_idx < 0 or h_idx >= num_heads:
                    # The toolbar can briefly retain the previous model's
                    # value while its layer/head ranges are being rebuilt.
                    # Clamp locally instead of indexing CUDA out of bounds.
                    safe_h_idx = min(max(h_idx, 0), max(num_heads - 1, 0))
                else:
                    safe_h_idx = h_idx
                if num_heads == 0:
                    return '<div style="color:#9ca3af;">No attention heads available.</div>'
                attn = layer_attn[0, safe_h_idx].detach().cpu().numpy()
                attn_other = None
                if other_data:
                    try:
                        o_atts = other_data["attentions"]
                        if o_atts and l_idx < len(o_atts):
                            other_layer = o_atts[l_idx]
                            other_heads = int(other_layer.shape[1])
                            if other_heads:
                                other_h_idx = min(safe_h_idx, other_heads - 1)
                                attn_other = other_layer[0, other_h_idx].detach().cpu().numpy()
                    except Exception:
                        attn_other = None
                fig = create_combined_bias_visualization(
                    data["tokens"], data["token_labels"], attn, l_idx, safe_h_idx,
                    selected_token_idx=s_idxs,
                    attention_matrix_other=attn_other,
                    delta_label=delta_label,
                )
                return _deferred_plotly(fig, container_id, height="600px")
            except Exception as e: return f'<div style="color:red">Error: {_html.escape(str(e))}</div>'

        man_header = (
            numbered("bias.combined", f"Combined Attention & Bias View{_source_badge_html(src_label) if src_mode != 'compare' else ''}"),
            "Attention weight matrix for one head, with pink highlights on biased token rows/columns.",
        )
        _combined_help = (
            f"<span style='{_TH}'>What this shows: Attention × GUS-Net (Powers et al., 2024)</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
            f"<span>Full token × token attention weight matrix for one (layer, head), with pink highlights on rows and columns that GUS-Net flagged as biased</span></div>"
            f"<hr style='{_TS}'/>"
            f"<span style='{_TH}'>Reading the heatmap</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>▪</span>"
            f"<span>Cell <span style='{_TC}'>(i, j)</span>: attention weight from query token <i>i</i> to key token <i>j</i></span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#ef4444;'>▪</span>"
            f"<span><span style='{_TBR}'>Pink row</span>&nbsp;token <i>i</i> is biased; its query attends across the full sequence</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>▪</span>"
            f"<span><span style='{_TBP}'>Pink col</span>&nbsp;token <i>j</i> is biased; it receives attention from the full sequence</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#f59e0b;'>▪</span>"
            f"<span><span style='{_TBA}'>Intersection</span>&nbsp;biased token attending to another biased token; possible semantic coupling or co-reference</span></div>"
            f"<hr style='{_TS}'/>"
            f"<span style='{_TH}'>Toolbar controls</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>▪</span>"
            f"<span>Change <b>layer</b> and <b>head</b> to explore different specialization profiles</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>▪</span>"
            f"<span>Click a token in <i>Detected Bias Tokens</i> to set it as the query focus</span></div>"
            f"<hr style='{_TS}'/>"
            f"<div style='{_TN}'>High weights at two pink-cell intersections suggest the model is semantically linking two biased spans, which can indicate a reinforcement mechanism.</div>"
        )
        card_style = "margin-bottom: 24px; box-shadow: none; border: 1px solid rgba(255, 255, 255, 0.05);"

        # ── Compare attention sources (Base Encoder vs GUS-Net) ──
        # res = GUS-Net attentions (from heavy_bias_compute via _GUSNET_TO_ENCODER)
        # res_base_for_compare = original pretrained base model attentions
        if src_mode == "compare" and res_base_for_compare:
            return ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(ui.HTML(get_viz(res_base_for_compare, sel, "bias-combined-container-base",
                                          other_data=res, delta_label="Base \u2212 GUS")),
                           manual_header=(numbered("bias.combined", f"Combined Attention & Bias View{_source_badge_html('Base Encoder')}"),
                                          man_header[1]),
                           help_text=_combined_help,
                           style=card_style + " border: 2px solid #60a5fa; height: 100%;",
                           controls=[
                               ui.download_button("export_bias_combined", "CSV", style=_BTN_STYLE_CSV),
                               ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-combined-container-base', 'bias_combined_base')", style=_BTN_STYLE_PNG),
                           ]),
                _wrap_card(ui.HTML(get_viz(res, None, "bias-combined-container-gus",
                                          other_data=res_base_for_compare, delta_label="GUS \u2212 Base")),
                           manual_header=(numbered("bias.combined", f"Combined Attention & Bias View{_source_badge_html('GUS-Net')}"),
                                          man_header[1]),
                           help_text=_combined_help,
                           style=card_style + " border: 2px solid #ff5ca9; height: 100%;",
                           controls=[
                               ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-combined-container-gus', 'bias_combined_gus')", style=_BTN_STYLE_PNG),
                           ])
            )

        if (compare_models or compare_prompts) and res_render_B:
            return ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(ui.HTML(get_viz(res_render, sel, "bias-combined-container",
                                          other_data=res_render_B, delta_label="A \u2212 B")),
                           manual_header=man_header, help_text=_combined_help,
                           style=card_style + " border: 2px solid #3b82f6; height: 100%;",
                           controls=[
                               ui.download_button("export_bias_combined", "CSV", style=_BTN_STYLE_CSV),
                               ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-combined-container', 'bias_combined_A')", style=_BTN_STYLE_PNG),
                           ]),
                _wrap_card(ui.HTML(get_viz(res_render_B, sel_B, "bias-combined-container-B",
                                          other_data=res_render, delta_label="B \u2212 A")),
                           manual_header=man_header, help_text=_combined_help,
                           style=card_style + " border: 2px solid #ff5ca9; height: 100%;",
                           controls=[
                               ui.download_button("export_bias_combined_B", "CSV", style=_BTN_STYLE_CSV),
                               ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-combined-container-B', 'bias_combined_B')", style=_BTN_STYLE_PNG),
                           ])
            )
        return _wrap_card(ui.HTML(get_viz(res_render, sel, "bias-combined-container")), manual_header=man_header, help_text=_combined_help, style=card_style,
                          controls=[
                              ui.download_button("export_bias_combined", "CSV", style=_BTN_STYLE_CSV),
                              ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-combined-container', 'bias_combined')", style=_BTN_STYLE_PNG),
                          ])

    @output
    @render.ui
    @visible_errors("Attention × Bias Matrix")
    def attention_bias_matrix():
        res = bias_results.get()
        # Reveal together with the rest of the Attention × Bias Correlation section.
        if not res or not _attn_corr_ready(): return ui.HTML('<div style="color:#9ca3af;padding:20px;text-align:center;">No analysis results yet.</div>')

        compare_models = active_bias_compare_models.get()
        compare_prompts = active_bias_compare_prompts.get()
        res_B = bias_results_B.get()

        # ── Attention source resolution ──
        src_mode = _normalize_attn_source_mode(_get_attn_source_mode("bias_attn_source"))
        res_render, src_label = _resolve_source_for_render(res, _base_attn_cache, src_mode)
        res_base_for_compare = _get_base_resolved(res, _base_attn_cache) if src_mode == "compare" else None
        res_render_B = None
        if res_B:
            res_render_B, _ = _resolve_source_for_render(res_B, _base_attn_cache_B, src_mode)

        # Analyzer instance for metrics
        analyzer = AttentionBiasAnalyzer()

        def get_viz(data, container_id="bias-matrix-container",
                    other_data=None, delta_label="A \u2212 B"):
            try:
                if "attentions" not in data or not data["attentions"]:
                     return '<div style="color:#9ca3af;">No attention data.</div>'

                attentions = data["attentions"]
                biased_indices = [l["index"] for l in data["token_labels"] if l.get("is_biased") and l["token"] not in ("[CLS]","[SEP]","[PAD]")]
                if not biased_indices:
                    return _requires_detections("The attention-bias matrix")
                matrix = analyzer.create_attention_bias_matrix(attentions, biased_indices)
                metrics = data.get("attention_metrics")
                try: sl = int(input.bias_attn_layer())
                except Exception: sl = None

                try: _bar_th = float(input.bias_bar_threshold())
                except Exception: _bar_th = _bar_default_for_audited()

                matrix_other = None
                if other_data:
                    try:
                        o_att = other_data.get("attentions")
                        o_bi = [l["index"] for l in other_data["token_labels"] if l.get("is_biased") and l["token"] not in ("[CLS]","[SEP]","[PAD]")]
                        if o_att:
                            matrix_other = analyzer.create_attention_bias_matrix(o_att, o_bi)
                    except Exception:
                        matrix_other = None

                fig = create_attention_bias_matrix(
                    matrix, metrics=metrics, selected_layer=sl, bar_threshold=_bar_th,
                    bias_matrix_other=matrix_other, delta_label=delta_label,
                )
                return _deferred_plotly(fig, container_id, height="600px")
            except Exception as e: return f'<div style="color:red">Error: {_html.escape(str(e))}</div>'

        # The tooltip quotes the cut-off in force, so it needs its own read:
        # the one above lives inside the chart builder and is not in scope here.
        _bar_th = _bar_threshold_value()

        _bar_help = (
            f"<span style='{_TH}'>Formula</span>"
            f"<div style='{_TR};font-family:JetBrains Mono,monospace;font-size:10px;color:#e2e8f0;'>"
            f"BAR(l,h) = mean_attn_biased / (n_biased / n_tokens)</div>"
            f"<div style='{_TN}; margin-top:2px; margin-bottom:4px;'>observed share / expected under uniform distribution</div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Interpretation</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#ffffff;'>●</span>"
            f"<span><span style='{_TBA};color:#ffffff;'>BAR = 1.0</span>&nbsp;White, uniform attention, no bias focus</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#ef4444;'>●</span>"
            f"<span><span style='{_TBR}'>BAR &gt; {_bar_th:g}</span>&nbsp;head <b>over-attends</b> to biased tokens</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
            f"<span><span style='{_TBB}'>BAR &lt; 1.0</span>&nbsp;head <b>avoids</b> biased tokens</span></div>"
            f"<hr style='{_TS}'>"
            f"<div style='{_TN}'>Red cells (BAR >= threshold) = candidate bias-specialized heads. Cross-reference with ablation to confirm causal impact.</div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Why {_bar_th:g}?</span>"
            f"<div style='{_TN};margin-top:2px;'>Empirical α=0.05 cut-off, the 95th percentile of a permutation null "
            f"over the full v9 corpus, fitted separately for each set of weights. "
            f"A head crossing {_bar_th:g} has &lt;5% chance of being this concentrated by accident. For BERT the value "
            f"is 2.5, re-validated on the GUS-Net fine-tuned trunks (null p95 = 2.37 BERT / 2.29 GPT-2); the MS MARCO "
            f"rerankers have their own cut-offs (1.62 MiniLM L-6, 1.81 MiniLM L-12).</div>"
        )
        header_args = (
            numbered("bias.matrix", f"Bias Attention Matrix{_source_badge_html(src_label) if src_mode != 'compare' else ''}"),
            "Each cell shows the Bias Attention Ratio (BAR) for one (layer, head), indicating how much that head over- or under-attends to biased tokens.",
            _bar_help,
        )
        card_style = "box-shadow: none; border: 1px solid rgba(255, 255, 255, 0.05);"

        # ── Compare attention sources (Base Encoder vs GUS-Net) ──
        if src_mode == "compare" and res_base_for_compare:
            return ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(ui.HTML(get_viz(res_base_for_compare, "bias-matrix-container-base",
                                          other_data=res, delta_label="Base \u2212 GUS")),
                           numbered("bias.matrix", f"Bias Attention Matrix{_source_badge_html('Base Encoder')}"),
                           header_args[1], _bar_help,
                           style=card_style + " border: 2px solid #60a5fa; height: 100%;",
                           controls=[
                               ui.download_button("export_bias_matrix", "CSV", style=_BTN_STYLE_CSV),
                               ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-matrix-container-base', 'bias_matrix_base')", style=_BTN_STYLE_PNG),
                           ]),
                _wrap_card(ui.HTML(get_viz(res, "bias-matrix-container-gus",
                                          other_data=res_base_for_compare, delta_label="GUS \u2212 Base")),
                           numbered("bias.matrix", f"Bias Attention Matrix{_source_badge_html('GUS-Net')}"),
                           header_args[1], _bar_help,
                           style=card_style + " border: 2px solid #ff5ca9; height: 100%;",
                           controls=[
                               ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-matrix-container-gus', 'bias_matrix_gus')", style=_BTN_STYLE_PNG),
                           ])
            )

        if (compare_models or compare_prompts) and res_render_B:
            return ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(ui.HTML(get_viz(res_render, "bias-matrix-container",
                                          other_data=res_render_B, delta_label="A \u2212 B")),
                           *header_args, style=card_style + " border: 2px solid #3b82f6; height: 100%;",
                           controls=[
                               ui.download_button("export_bias_matrix", "CSV", style=_BTN_STYLE_CSV),
                               ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-matrix-container', 'bias_matrix_A')", style=_BTN_STYLE_PNG),
                           ]),
                _wrap_card(ui.HTML(get_viz(res_render_B, "bias-matrix-container-B",
                                          other_data=res_render, delta_label="B \u2212 A")),
                           *header_args, style=card_style + " border: 2px solid #ff5ca9; height: 100%;",
                           controls=[
                               ui.download_button("export_bias_matrix_B", "CSV", style=_BTN_STYLE_CSV),
                               ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-matrix-container-B', 'bias_matrix_B')", style=_BTN_STYLE_PNG),
                           ])
            )
        return _wrap_card(ui.HTML(get_viz(res_render, "bias-matrix-container")), *header_args, style=card_style,
                          controls=[
                              ui.download_button("export_bias_matrix", "CSV", style=_BTN_STYLE_CSV),
                              ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-matrix-container', 'bias_matrix')", style=_BTN_STYLE_PNG),
                          ])

    # ── Propagation drilldown: click layer → per-head view ──
    @reactive.effect
    @reactive.event(input.propagation_layer_click)
    def _on_propagation_layer_click():
        val = input.propagation_layer_click()
        try:
            propagation_drilldown_layer.set(int(val))
        except (TypeError, ValueError):
            pass

    @reactive.effect
    @reactive.event(input.propagation_back)
    def _on_propagation_back():
        propagation_drilldown_layer.set(None)

    # Reset drilldown when new bias results arrive
    @reactive.effect
    @reactive.event(bias_results)
    def _reset_propagation_drilldown():
        propagation_drilldown_layer.set(None)

    @output
    @render.ui
    @visible_errors("Bias Propagation")
    def bias_propagation_plot():
        res = bias_results.get()
        # Reveal together with the rest of the Attention × Bias Correlation section.
        if not res or not _attn_corr_ready(): return ui.HTML('<div style="color:#9ca3af;padding:20px;">No results.</div>')

        compare_models = active_bias_compare_models.get()
        compare_prompts = active_bias_compare_prompts.get()
        res_B = bias_results_B.get()
        drilldown_layer = propagation_drilldown_layer.get()

        # ── Attention source resolution ──
        src_mode = _normalize_attn_source_mode(_get_attn_source_mode("bias_attn_source"))
        res_render, src_label = _resolve_source_for_render(res, _base_attn_cache, src_mode)
        res_base_for_compare = _get_base_resolved(res, _base_attn_cache) if src_mode == "compare" else None
        res_render_B = None
        if res_B:
            res_render_B, _ = _resolve_source_for_render(res_B, _base_attn_cache_B, src_mode)

        try: l_idx = int(input.bias_attn_layer())
        except Exception: l_idx = None
        try: _bar_th = float(input.bias_bar_threshold())
        except Exception: _bar_th = _bar_default_for_audited()

        def _get_head_bars(data, layer):
            """Extract per-head BAR values for a given layer."""
            metrics = data.get("attention_metrics", [])
            heads = [m for m in metrics if m.layer == layer]
            heads.sort(key=lambda m: m.head)
            return [m.bias_attention_ratio for m in heads]

        def get_viz(data, container_id="bias-propagation-container"):
            p = data["propagation_analysis"]["layer_propagation"]
            if not p:
                if _detections_present(data):
                    return "No propagation data for this analysis."
                return _requires_detections("Bias propagation across layers")
            fig = create_bias_propagation_plot(p, selected_layer=l_idx)
            return _deferred_plotly(fig, container_id, height="450px",
                                   click_input="propagation_layer_click")

        def get_heads_viz(data, layer, container_id="bias-propagation-heads-container"):
            head_bars = _get_head_bars(data, layer)
            if not head_bars: return "No per-head data for this layer."
            fig = create_bias_propagation_heads_plot(head_bars, layer, bar_threshold=_bar_th)
            return _deferred_plotly(fig, container_id, height="450px")

        # ── Back button for drilldown ──
        back_btn = ui.tags.button(
            ui.HTML('<i class="fa-solid fa-arrow-left" style="margin-right:4px;"></i> Layers'),
            onclick="Shiny.setInputValue('propagation_back', Date.now(), {priority:'event'});",
            style=(
                "background:transparent;border:1px solid #94a3b8;color:#94a3b8;"
                "border-radius:6px;padding:3px 10px;font-size:11px;cursor:pointer;"
                "font-weight:600;transition:all 0.2s;"
            ),
        )

        # Layer-band labels scale with the model depth (12 vs 24 layers)
        _n_lay = len((res_render.get("propagation_analysis") or {}).get("layer_propagation") or []) or 12
        _e_end = max(_n_lay // 3 - 1, 0)
        _m_end = max((2 * _n_lay) // 3 - 1, _e_end)

        _layer_header_args = (
            numbered("bias.propagation", f"Bias Propagation Across Layers{_source_badge_html(src_label) if src_mode != 'compare' else ''}"),
            "Mean BAR per transformer layer. Click a layer to drill down into its heads.",
            f"<span style='{_TH}'>Layer depth</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>●</span>"
            f"<span><span style='{_TBG}'>Early (0–{_e_end})</span>&nbsp;syntactic or surface-focused; BAR is usually near neutral</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#f59e0b;'>●</span>"
            f"<span><span style='{_TBA}'>Middle ({_e_end + 1}–{_m_end})</span>&nbsp;semantic associations; bias often peaks here</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>●</span>"
            f"<span><span style='{_TBP}'>Late ({_m_end + 1}–{_n_lay - 1})</span>&nbsp;task-specific or abstract; signal may consolidate or diffuse</span></div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>Curve shapes</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#ef4444;'>▲</span>"
            f"<span><b>Rising</b>: bias behaves like a learned semantic feature and deepens with depth</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#94a3b8;'>▬</span>"
            f"<span><b>Flat</b>: the signal is fairly uniform and not strongly layer-specific</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>▼</span>"
            f"<span><b>Peak then drop</b>: bias is built in middle layers and then refined or diluted later</span></div>"
            f"<hr style='{_TS}'>"
            f"<div style='{_TN}'>Click a layer point to see per-head BAR breakdown. Reference dashed line = BAR 1.0 (uniform).</div>"
        )

        _heads_tooltip = (
            f"<span style='{_TH}'>Per-head breakdown</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#ff5ca9;'>●</span>"
            f"<span>Each bar is one attention head's BAR value</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#dc2626;'>●</span>"
            f"<span><span style='{_TBR}'>Red bars</span>&nbsp;BAR &gt; {_bar_th:g} = bias-specialized head (follows the BAR Threshold slider)</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#ea580c;'>●</span>"
            f"<span><span style='{_TBA}'>Orange bars</span>&nbsp;BAR {0.8 * _bar_th:g}–{_bar_th:g} = moderate bias focus</span></div>"
            f"<hr style='{_TS}'>"
            f"<div style='{_TN}'>The cut-off {_bar_th:g} is the α=0.05 threshold of a permutation null fitted on the full v9 corpus for the active weights. Click ← Layers to return to the layer overview.</div>"
        )

        card_style = "box-shadow: none; border: 1px solid rgba(255, 255, 255, 0.05);"

        # ── Helper: render single-panel (layers or heads) ──
        def _single_panel(data, suffix="", extra_style=""):
            cid_layers = f"bias-propagation-container{suffix}"
            cid_heads = f"bias-propagation-heads-container{suffix}"
            if drilldown_layer is not None:
                hdr = (
                    f"Bias Propagation: Layer {drilldown_layer} Heads{_source_badge_html(src_label) if src_mode != 'compare' else ''}",
                    f"BAR per attention head in layer {drilldown_layer}.",
                    _heads_tooltip,
                )
                ctrls = [
                    back_btn,
                    ui.tags.button("PNG", onclick=f"downloadPlotlyPNG('{cid_heads}', 'bias_propagation_heads_L{drilldown_layer}')", style=_BTN_STYLE_PNG),
                ]
                return _wrap_card(ui.HTML(get_heads_viz(data, drilldown_layer, cid_heads)),
                                  *hdr, style=card_style + extra_style, controls=ctrls)
            else:
                ctrls = [
                    ui.download_button(f"export_bias_propagation{suffix}", "CSV", style=_BTN_STYLE_CSV),
                    ui.tags.button("PNG", onclick=f"downloadPlotlyPNG('{cid_layers}', 'bias_propagation{suffix}')", style=_BTN_STYLE_PNG),
                ]
                return _wrap_card(ui.HTML(get_viz(data, cid_layers)),
                                  *_layer_header_args, style=card_style + extra_style, controls=ctrls)

        # ── Compare attention sources (Base Encoder vs GUS-Net) ──
        if src_mode == "compare" and res_base_for_compare:
            hdr_base = (f"Bias Propagation{_source_badge_html('Base Encoder')}", _layer_header_args[1], _layer_header_args[2])
            hdr_gus = (f"Bias Propagation{_source_badge_html('GUS-Net')}", _layer_header_args[1], _layer_header_args[2])
            if drilldown_layer is not None:
                hdr_base = (f"Layer {drilldown_layer} Heads{_source_badge_html('Base Encoder')}",
                            f"BAR per head in layer {drilldown_layer}.", _heads_tooltip)
                hdr_gus = (f"Layer {drilldown_layer} Heads{_source_badge_html('GUS-Net')}",
                           f"BAR per head in layer {drilldown_layer}.", _heads_tooltip)
                return ui.div(
                    {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                    _wrap_card(ui.HTML(get_heads_viz(res_base_for_compare, drilldown_layer, "bias-propagation-heads-base")),
                               *hdr_base, style=card_style + " border: 2px solid #60a5fa; height: 100%;",
                               controls=[back_btn, ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-propagation-heads-base', 'bias_propagation_heads_base')", style=_BTN_STYLE_PNG)]),
                    _wrap_card(ui.HTML(get_heads_viz(res, drilldown_layer, "bias-propagation-heads-gus")),
                               *hdr_gus, style=card_style + " border: 2px solid #ff5ca9; height: 100%;",
                               controls=[ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-propagation-heads-gus', 'bias_propagation_heads_gus')", style=_BTN_STYLE_PNG)]),
                )
            return ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(ui.HTML(get_viz(res_base_for_compare, "bias-propagation-container-base")), *hdr_base,
                           style=card_style + " border: 2px solid #60a5fa; height: 100%;",
                           controls=[
                               ui.download_button("export_bias_propagation", "CSV", style=_BTN_STYLE_CSV),
                               ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-propagation-container-base', 'bias_propagation_base')", style=_BTN_STYLE_PNG),
                           ]),
                _wrap_card(ui.HTML(get_viz(res, "bias-propagation-container-gus")), *hdr_gus,
                           style=card_style + " border: 2px solid #ff5ca9; height: 100%;",
                           controls=[
                               ui.tags.button("PNG", onclick="downloadPlotlyPNG('bias-propagation-container-gus', 'bias_propagation_gus')", style=_BTN_STYLE_PNG),
                           ])
            )

        if (compare_models or compare_prompts) and res_render_B:
            return ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _single_panel(res_render, "", " border: 2px solid #3b82f6; height: 100%;"),
                _single_panel(res_render_B, "_B", " border: 2px solid #ff5ca9; height: 100%;"),
            )
        return _single_panel(res_render)

    @output
    @render.ui
    @visible_errors("Bias-Focused Attention Heads")
    def bias_focused_heads_table():
        res = bias_results.get()
        # Reveal together with the rest of the Attention × Bias Correlation section.
        if not res or not _attn_corr_ready(): return None

        compare_models = active_bias_compare_models.get()
        compare_prompts = active_bias_compare_prompts.get()
        res_B = bias_results_B.get()

        # ── Attention source resolution ──
        src_mode = _normalize_attn_source_mode(_get_attn_source_mode("bias_attn_source"))
        res_render, src_label = _resolve_source_for_render(res, _base_attn_cache, src_mode)
        res_render_B = None
        if res_B:
            res_render_B, _ = _resolve_source_for_render(res_B, _base_attn_cache_B, src_mode)

        try: l_idx, h_idx = int(input.bias_attn_layer()), int(input.bias_attn_head())
        except Exception: l_idx, h_idx = -1, -1

        # Read dynamic Top-K and BAR threshold
        try: k = int(input.bias_top_k())
        except Exception: k = 5
        try: bar_threshold = float(input.bias_bar_threshold())
        except Exception: bar_threshold = _bar_default_for_audited()

        def get_table(data):
            mets = data["attention_metrics"]
            if not mets:
                if _detections_present(data):
                    return "No per-head attention metrics for this analysis."
                return _requires_detections("Most bias-focused heads")
            top = sorted(mets, key=lambda x: x.bias_attention_ratio, reverse=True)[:k]
            any_above = any(m.bias_attention_ratio > bar_threshold for m in top)

            # Note when no heads exceed threshold
            note_html = ""
            if not any_above and top:
                note_html = (
                    f'<div style="padding:8px 12px;margin-bottom:8px;background:rgba(245,158,11,0.08);'
                    f'border:1px solid rgba(245,158,11,0.2);border-radius:6px;font-size:11px;color:#92400e;line-height:1.5;">'
                    f'No heads exceed the specialization threshold ({bar_threshold:g}). '
                    f'Showing top-{len(top)} by BAR value. Bias may be lexical rather than concentrated in specific attention heads.'
                    f'</div>'
                )

            rows = []
            for rank, m in enumerate(top, 1):
                is_sel = (m.layer == l_idx and m.head == h_idx)
                is_sig = m.bias_attention_ratio > bar_threshold

                # Row background
                if is_sel:
                    bg = "background:linear-gradient(90deg, rgba(99, 102, 241, 0.12), rgba(99, 102, 241, 0.05));"
                    border_left = "border-left: 3px solid #6366f1;"
                elif is_sig:
                    bg = "background:rgba(255, 92, 169, 0.03);"
                    border_left = ""
                else:
                    bg = ""
                    border_left = ""

                # Badge for specialization
                if is_sig:
                    badge = '<span style="display:inline-flex;align-items:center;justify-content:center;width:16px;height:16px;border-radius:50%;background:linear-gradient(135deg,#22c55e,#16a34a);margin-left:6px;" title="Specialized"><span style="color:white;font-size:8px;font-weight:700;">OK</span></span>'
                else:
                    badge = '<span style="display:inline-flex;align-items:center;justify-content:center;width:16px;height:16px;border-radius:50%;background:#e2e8f0;margin-left:6px;" title="Not specialized"><span style="color:#94a3b8;font-size:8px;">o</span></span>'

                # Value color
                val_color = "#ff5ca9" if is_sig else "#475569"

                rows.append(
                    f'<tr onclick="setBiasHead({m.layer},{m.head})" style="{bg}{border_left}transition:all 0.2s ease;cursor:pointer;">'
                    f'<td style="padding:10px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-weight:500;color:#64748b;font-size:11px;">#{rank}</td>'
                    f'<td style="padding:10px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-family:JetBrains Mono,monospace;font-size:12px;font-weight:600;color:#334155;">L{m.layer}</td>'
                    f'<td style="padding:10px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:center;font-family:JetBrains Mono,monospace;font-size:12px;font-weight:600;color:#334155;">H{m.head}</td>'
                    f'<td style="padding:10px 12px;border-bottom:1px solid rgba(226,232,240,0.5);text-align:right;font-family:JetBrains Mono,monospace;font-size:13px;font-weight:700;color:{val_color};">{m.bias_attention_ratio:.3f}{badge}</td>'
                    f'</tr>'
                )

            return (
                f'{note_html}'
                '<table style="width:100%;border-collapse:collapse;font-size:12px;">'
                '<thead>'
                '<tr style="background:linear-gradient(135deg,#f8fafc,#f1f5f9);border-bottom:2px solid #e2e8f0;">'
                '<th style="padding:10px 12px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Rank</th>'
                '<th style="padding:10px 12px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Layer</th>'
                '<th style="padding:10px 12px;text-align:center;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">Head</th>'
                '<th style="padding:10px 12px;text-align:right;font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.5px;">BAR</th>'
                '</tr>'
                '</thead>'
                f'<tbody>{"".join(rows)}</tbody>'
                '</table>'
            )

        _heads_help = (
            f"<span style='{_TH}'>Columns</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#60a5fa;'>●</span>"
            f"<span><span style='{_TBB}'>Layer / Head</span>&nbsp;transformer block + head index (0-indexed)</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#f59e0b;'>●</span>"
            f"<span><span style='{_TBA}'>BAR</span>&nbsp;observed / expected attention - 1.0 = uniform</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#22c55e;'>●</span>"
            f"<span><span style='{_TBG}'>green</span>&nbsp;BAR exceeds specialization threshold</span></div>"
            f"<hr style='{_TS}'>"
            f"<span style='{_TH}'>How to use</span>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>▶</span>"
            f"<span>Click a row to set the Layer / Head selection used across the attention × bias views</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>▶</span>"
            f"<span>Run <b>Head Ablation</b> to test causal impact</span></div>"
            f"<div style='{_TR}'><span style='{_TD};color:#a78bfa;'>▶</span>"
            f"<span>Run <b>Integrated Gradients</b> to check faithfulness</span></div>"
        )
        _heads_subtitle = f"Ranked by Bias Attention Ratio (BAR). Green dot = above specialization threshold ({bar_threshold:g})."
        card_style = "box-shadow: none; border: 1px solid rgba(255, 255, 255, 0.05); margin-top: 16px;"

        # ── Compare attention sources (Base Encoder vs GUS-Net) ──
        if src_mode == "compare":
            res_base_for_compare = _get_base_resolved(res, _base_attn_cache)
            if res_base_for_compare:
                return ui.div(
                    {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                    _wrap_card(ui.HTML(get_table(res_base_for_compare)),
                               manual_header=(numbered("bias.top_heads", f"Top {k} Attention Heads by Bias Focus{_source_badge_html('Base Encoder')}"), _heads_subtitle),
                               help_text=_heads_help,
                               style=card_style + " border: 2px solid #60a5fa; height: 100%;",
                               controls=[ui.download_button("export_bias_top_heads", "CSV", style=_BTN_STYLE_CSV)]),
                    _wrap_card(ui.HTML(get_table(res)),
                               manual_header=(numbered("bias.top_heads", f"Top {k} Attention Heads by Bias Focus{_source_badge_html('GUS-Net')}"), _heads_subtitle),
                               help_text=_heads_help,
                               style=card_style + " border: 2px solid #ff5ca9; height: 100%;",
                               controls=[ui.download_button("export_bias_top_heads_B", "CSV", style=_BTN_STYLE_CSV)])
                )

        header_args = (
            numbered("bias.top_heads", f"Top {k} Attention Heads by Bias Focus{_source_badge_html(src_label)}"),
            _heads_subtitle,
            _heads_help,
        )

        if (compare_models or compare_prompts) and res_render_B:
            return ui.div(
                {"style": "display: grid; grid-template-columns: 1fr 1fr; gap: 24px;"},
                _wrap_card(ui.HTML(get_table(res_render)), *header_args, style=card_style + " border: 2px solid #3b82f6; height: 100%;",
                           controls=[ui.download_button("export_bias_top_heads", "CSV", style=_BTN_STYLE_CSV)]),
                _wrap_card(ui.HTML(get_table(res_render_B)), *header_args, style=card_style + " border: 2px solid #ff5ca9; height: 100%;",
                           controls=[ui.download_button("export_bias_top_heads_B", "CSV", style=_BTN_STYLE_CSV)])
            )
        return _wrap_card(ui.HTML(get_table(res_render)), *header_args, style=card_style,
                          controls=[ui.download_button("export_bias_top_heads", "CSV", style=_BTN_STYLE_CSV)])


    # ── Ablation handlers ─────────────────────────────────────────────

    @reactive.effect
    async def compute_ablation():
        """Automatically run ablation when bias analysis is complete."""
        res_A, res_B, show_comparison = _resolve_faithfulness_results()
        if not res_A:
            return

        ablation_running.set(True)
        ablation_results.set(None)
        ablation_results_B.set(None)

        try:
            try: k = int(input.bias_top_k())
            except Exception: k = 5
            # Which BAR variant ranks the heads to ablate. Per-category
            # rankings (BAR_C) recover causal signal that the combined
            # ranking dilutes, especially in GPT-2 (calibration MD §15-16).
            try: rank_by = str(input.bias_ablation_rank_by())
            except Exception: rank_by = "combined"

            # Define helper for single computation
            def _compute_single(r):
                text = r["text"]
                metrics = r.get("attention_metrics", [])
                if not metrics: return None

                if rank_by in ("GEN", "UNFAIR", "STEREO"):
                    # Re-rank against the category-specific mask: recompute
                    # BAR with only the tokens GUS-Net labelled with this
                    # category. Falls back to the combined ranking when the
                    # sentence has no tokens of that category.
                    cat_indices = [
                        lab["index"] for lab in r.get("token_labels", [])
                        if rank_by in (lab.get("bias_types") or [])
                    ]
                    attentions = r.get("attentions")
                    tokens = r.get("tokens", [])
                    if cat_indices and attentions:
                        metrics_c = AttentionBiasAnalyzer().analyze_attention_to_bias(
                            list(attentions), cat_indices, tokens
                        )
                        if metrics_c:
                            metrics = metrics_c

                # Use top heads from THIS result (by the selected ranking)
                top_heads_local = sorted(
                    metrics, key=lambda m: m.bias_attention_ratio, reverse=True
                )[:k]

                model_name = r.get("model_name", "bert-base-uncased")
                is_g = "gpt2" in model_name

                tokenizer, encoder_model, lm_head_model = ModelManager.get_model(model_name)
                # For a reranker the ablation also reports how far removing the
                # head moves the relevance logit, which is the decision being
                # audited. The scoring model is passed so the hooks run on the
                # modules that produce that logit.
                relevance_model = ModelManager.get_relevance_head(model_name)

                # We need to run sync code in executor
                return (encoder_model, lm_head_model, tokenizer, text, top_heads_local,
                        is_g, "zero", relevance_model)

            # Prepare args for A
            args_A = _compute_single(res_A)
            
            # Prepare args for B if needed
            args_B = _compute_single(res_B) if show_comparison and res_B else None

            # Execute
            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor(max_workers=2) as pool:
                # Launch A
                fut_A = None
                if args_A:
                    fut_A = loop.run_in_executor(
                        pool,
                        batch_ablate_top_heads,
                        *args_A
                    )
                
                # Launch B
                fut_B = None
                if args_B:
                    fut_B = loop.run_in_executor(
                        pool,
                        batch_ablate_top_heads,
                        *args_B
                    )

                # Wait results
                if fut_A:
                    res_A_calc = await fut_A
                    ablation_results.set(res_A_calc)
                
                if fut_B:
                    res_B_calc = await fut_B
                    ablation_results_B.set(res_B_calc)

        except Exception:
            _logger.exception("Ablation error")
        finally:
            ablation_running.set(False)

    # ── XAI handlers (extracted to bias_xai.py) ────────────────────────
    register_xai_handlers(
        input=input, output=output,
        ablation_results=ablation_results,
        ablation_results_B=ablation_results_B,
        ablation_running=ablation_running,
        ig_results=ig_results,
        ig_results_B=ig_results_B,
        ig_running=ig_running,
        perturbation_results=perturbation_results,
        perturbation_results_B=perturbation_results_B,
        perturbation_running=perturbation_running,
        lrp_results=lrp_results,
        lrp_results_B=lrp_results_B,
        lrp_running=lrp_running,
        active_bias_compare_models=active_bias_compare_models,
        active_bias_compare_prompts=active_bias_compare_prompts,
        bias_results_B_rv=bias_results_B,
        bias_results_rv=bias_results,
        _get_attn_source_mode=_get_attn_source_mode,
        _get_bias_model_label=_get_bias_model_label,
        _resolve_faithfulness_results=_resolve_faithfulness_results,
        _bar_default=_bar_default_for_audited,
    )

    # ── StereoSet handlers (extracted to bias_stereoset.py) ──────────
    register_stereoset_handlers(
        input=input, output=output,
        bias_results=bias_results,
        bias_results_B=bias_results_B,
        active_bias_compare_models=active_bias_compare_models,
        active_bias_compare_prompts=active_bias_compare_prompts,
        ig_results=ig_results,
        ig_results_B=ig_results_B,
        lrp_results=lrp_results,
        lrp_results_B=lrp_results_B,
        perturbation_results=perturbation_results,
        perturbation_results_B=perturbation_results_B,
        _get_attn_source_mode=_get_attn_source_mode,
    )

    # Replaced block - original ablation_results_display was here
    # (see bias_xai.py and bias_stereoset.py for extracted code)

    # ── Helpers ────────────────────────────────────────────────────────

    def _get_label(data, is_A, compare_m):
        if compare_m: return _get_bias_model_label(data)
        return "Prompt A" if is_A else "Prompt B"

    # Expose key reactives so other handlers (notably the Auditor
    # Notebook) can read the computed bias artefacts without going
    # through input bindings.
    return {
        "bias_results": bias_results,
        "bias_results_B": bias_results_B,
        "bias_raw_results": bias_raw_results,
        "ablation_results": ablation_results,
        "ablation_results_B": ablation_results_B,
        "ig_results": ig_results,
        "ig_results_B": ig_results_B,
        "perturbation_results": perturbation_results,
        "perturbation_results_B": perturbation_results_B,
        "lrp_results": lrp_results,
        "lrp_results_B": lrp_results_B,
        # Attention-source toggle support for the Auditor Notebook: plain
        # callables (not reactive values), read at capture time. They only
        # peek at caches, so capture never triggers a heavy compute.
        "attn_source_mode": lambda: _get_attn_source_mode("bias_attn_source"),
        "bias_results_base": _peek_base_resolved,
        "head_survival": _survival_counts_for_notebook,
        "reranker_evidence": lambda: _last_relevance.get(),
    }

__all__ = ["bias_server_handlers"]
