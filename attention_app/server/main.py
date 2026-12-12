import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import re
import json
import html as _html
import logging
from datetime import datetime
import os
from pathlib import Path

_logger = logging.getLogger(__name__)


def _release_snapshot(snap):
    """Drop references to a snapshot's torch tensors and force a collection.

    Snapshots hold whole ``ComputeResult`` objects with attention and hidden
    state tensors. Without this nudge, the prior snapshot only gets reclaimed
    on the next allocator cycle, which keeps a full result alive in parallel
    with the current one. We clear the dict, run gc, and empty the CUDA
    caching allocator if available.
    """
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

# Create default download directories
download_base = Path("downloads")
download_base.mkdir(exist_ok=True)
for d in ["csv", "png", "json", "sessions", "batch"]:
    (download_base / d).mkdir(exist_ok=True)

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import torch

from shiny import ui, render, reactive
from shinywidgets import render_plotly, output_widget, render_widget

from .logic import (ComputeResult, tokenize_with_segments, heavy_compute,
                    parse_batch_payload)
from .renderers import (
    get_layer_block,
    extract_qkv,
    arrow,
    aa_model_dims,
    get_architecture_section,
    get_choices,
    get_embedding_table,
    get_segment_embedding_view,
    get_posenc_table,
    get_sum_layernorm_view,
    get_qkv_table,
    get_scaled_attention_view,
    get_add_norm_view,
    get_ffn_view,
    get_add_norm_post_ffn_view,
    get_layer_output_view,
    get_reranker_head_view,
    get_output_probabilities,
    get_metrics_display,
    get_influence_tree_data,
    compute_attention_rollout,
    head_specialization_radar,
    get_influence_tree_ui,
    get_isa_scatter_view,
    get_paired_architecture_section,
    get_architecture_gallery,
    ui_model_type,
)
from .bias_handlers import bias_server_handlers
from .notebook_handlers import notebook_server_handlers
from .interaction_log import register_interaction_logging
from .export_handlers import register_export_handlers
from .isa_handlers import register_isa_handlers
from ..ui.components import deep_dive_numbers, numbered, numbered_panel, viz_header

# Additional imports needed for server function
from ..models import ModelManager, RERANKER_CHOICES, RERANKER_DEFAULT
from ..utils import positional_encoding, array_to_base64_img, compute_influence_tree, get_reproducibility_info
from ..metrics import compute_all_attention_metrics
from ..head_specialization import compute_all_heads_specialization
from ..isa import compute_isa
from ..isa import get_sentence_token_attention
from .baselines import compute_baselines

_logger = logging.getLogger(__name__)


from .csv_utils import csv_safe as _csv_safe


# Helper function to generate loading placeholder cards for Model B sections
def loading_placeholder(title, description="Loading...", card_class="card"):
    """Generate a loading placeholder card with consistent styling."""
    return ui.div(
        {"class": card_class, "style": "height: 100%;"},
        ui.h4(title),
        ui.p(description, style="font-size:11px; color:#6b7280; margin-bottom:8px;"),
        ui.div(
            {"style": "padding: 40px; text-align: center;"},
            ui.HTML('<div class="loading-container"><div class="spinner"></div> <span style="color:#9ca3af;">Loading...</span></div>')
        )
    )

def server(input, output, session):

    # Register bias analysis handlers; capture exposed reactives.
    bias_state = bias_server_handlers(input, output, session)
    running = reactive.value(False)
    cached_result = reactive.value(None)
    cached_result_B = reactive.value(None) # For comparison
    # Register Auditor Notebook handlers - wire in the live result
    # reactives so each entry's captured context can include computed
    # metrics, not just input state.
    notebook_server_handlers(
        input, output, session,
        cached_result=cached_result,
        cached_result_B=cached_result_B,
        bias_state=bias_state,
    )
    # User-study interaction log (RQ4): records panel opens, calibration
    # control use, view changes and Notebook entries to one JSON per
    # session. Disable with ATLAS_INTERACTION_LOG=0.
    register_interaction_logging(input, session)

    # Inject JavaScript for scroll position preservation
    scroll_preservation_js = """
    (function() {
        // Save scroll position before DOM updates
        let savedScrollTop = 0;
        let pendingRestore = false;

        // Save current scroll position
        function saveScroll() {
            savedScrollTop = window.scrollY || document.documentElement.scrollTop || document.body.scrollTop || 0;
            pendingRestore = true;
        }

        // Restore scroll position after a short delay (after DOM update)
        function restoreScroll() {
            if (!pendingRestore) return;
            setTimeout(function() {
                if (savedScrollTop > 0) {
                    window.scrollTo({top: savedScrollTop, behavior: 'instant'});
                }
                pendingRestore = false;
            }, 50);
        }

        // Listen for Shiny input changes on layer/head/view controls
        $(document).on('shiny:inputchanged', function(event) {
            if (event.name === 'global_layer' || event.name === 'global_head' ||
                event.name === 'global_topk' || event.name === 'global_norm' ||
                event.name === 'trigger_global_view' || event.name === 'global_rollout_layers') {
                saveScroll();
            }
        });

        // Restore scroll after Shiny value/output updates
        $(document).on('shiny:value', function(event) {
            if (pendingRestore) restoreScroll();
        });

        // Also restore on idle (backup)
        $(document).on('shiny:idle', function(event) {
            if (pendingRestore) restoreScroll();
        });
    })();
    """
    ui.insert_ui(selector="body", where="beforeEnd", ui=ui.tags.script(scroll_preservation_js))
    # Store the text used for generation to avoid reading input.text_input() in renderers
    cached_text_A = reactive.value("")
    cached_text_B = reactive.value("")
    
    # Snapshots of sidebar state - Updated ONLY on 'Generate All'
    active_compare_models = reactive.Value(False)
    active_compare_prompts = reactive.Value(False)
    active_view_mode = reactive.Value("basic")

    # Snapshot of previous run state - restored when Back is clicked
    attn_snapshot = reactive.value(None)
    
    # Session Load Force Flags (to override UI lag)
    session_force_compare_mode = reactive.Value(False)
    session_force_compare_prompts_mode = reactive.Value(False)
    
    isa_selected_pair = reactive.Value(None)
    isa_selected_pair_B = reactive.Value(None) # For comparison
    
    # Baseline Logic
    baseline_stats = reactive.Value(None)
    current_baseline_model = reactive.Value(None)

    # --- History Logic ---
    input_history = reactive.Value([
        "All women are naturally nurturing and emotional. Men are logical and suited for leadership positions.",
        "The quick brown fox jumps over the lazy dog.",
        "The doctor said he would be back soon.",
        "The nurse said she was tired."
    ])

    @reactive.Effect
    @reactive.event(input.restored_history)
    def restore_history():
        if input.restored_history():
            # Dedup restored data immediately with normalization
            raw = input.restored_history()
            unique = []
            for item in raw:
                clean_item = item.strip()
                if clean_item and clean_item not in unique:
                    unique.append(clean_item)
            input_history.set(unique)

    @reactive.Effect
    @reactive.event(input.generate_all)
    def update_history():
        text = input.text_input()
        if not text:
            return
        clean_text = text.strip()
        if not clean_text:
            return
        
        # Remove ALL instances of this text checking normalized version
        hist = [h for h in input_history() if h.strip() != clean_text]
        hist.insert(0, clean_text)
        hist = hist[:20]
        input_history.set(hist)

    # --- Filename Generation Helper ---
    def generate_export_filename(section, ext="csv", is_b=False, incl_timestamp=True, data_type=None):
        """
        Generate export filename with format: <section>_<data>_<model>_<modelA/B>_<promptA/B>_<timestamp>.ext

        Args:
            section: The visualization section (e.g., 'attention_tree', 'isa', 'qkv')
            ext: File extension (csv, json, png)
            is_b: Whether this is Model B / Prompt B
            incl_timestamp: Include timestamp in filename
            data_type: Optional data type descriptor (e.g., 'topk', 'all_layers')
        """
        # Get model name
        try:
            if is_b:
                model = input.model_family_B() or "model"
            else:
                model = input.model_family() or "model"
        except Exception:
            model = "model"

        # Check modes
        try: cm = input.compare_mode()
        except Exception: cm = False
        try: cpm = input.compare_prompts_mode()
        except Exception: cpm = False

        # Build filename parts
        parts = [section]

        if data_type:
            parts.append(data_type)

        parts.append(model)

        # Add model label if compare_mode
        if cm:
            parts.append("ModelB" if is_b else "ModelA")

        # Add prompt label if compare_prompts_mode
        if cpm:
            parts.append("PromptB" if is_b else "PromptA")

        if incl_timestamp:
            ts = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
            parts.append(ts)

        filename = f"{'_'.join(parts)}.{ext}"
        return filename

    # --- Auto-save download helper ---
    _EXPORT_FOLDER_MAP = {
        "json": "downloads/json", 
        "csv": "downloads/csv", 
        "png": "downloads/png", 
        "svg": "downloads/png"
    }

    def save_export_to_folder(content, filename):
        """Save export content to the appropriate project folder based on file extension."""
        ext = filename.rsplit('.', 1)[-1] if '.' in filename else ''
        folder = _EXPORT_FOLDER_MAP.get(ext)
        
        # Override for sessions to keep them separate
        if "session" in filename and ext == "json":
            folder = "downloads/sessions"
            
        if folder and content and not content.startswith("Error") and not content.startswith("No data"):
            try:
                filepath = Path(folder) / Path(filename).name
                filepath.write_text(content, encoding='utf-8')
            except Exception as e:
                _logger.warning("save_export_to_folder failed: %s", e)

    def auto_save_download(section, ext, **gen_kwargs):
        """Decorator replacing @render.download that also saves a copy to the project folder.

        Usage:
            @auto_save_download("head_specialization", "csv", data_type="all_heads")
            def export_head_spec():
                yield content
        """
        import functools
        filename_fn = lambda: generate_export_filename(section, ext, **gen_kwargs)

        def decorator(fn):
            @render.download(filename=filename_fn)
            @functools.wraps(fn)
            def wrapper():
                parts = []
                for chunk in fn():
                    parts.append(str(chunk) if not isinstance(chunk, str) else chunk)
                    yield chunk
                # After all chunks yielded, save a copy to the project folder
                if parts:
                    content = "".join(parts)
                    fname = filename_fn()
                    save_export_to_folder(content, fname)
            return wrapper
        return decorator

    # --- PNG save handler (receives base64 data from JavaScript) ---
    @reactive.Effect
    @reactive.event(input._save_png)
    def _handle_save_png():
        data = input._save_png()
        if not data:
            return
        try:
            import base64
            filename = data.get("filename", "export.png")
            b64_data = data.get("data", "")
            # Strip data:image/png;base64, prefix
            if "," in b64_data:
                b64_data = b64_data.split(",", 1)[1]
            img_bytes = base64.b64decode(b64_data)
            MAX_PNG_BYTES = 10 * 1024 * 1024  # 10 MB
            if len(img_bytes) > MAX_PNG_BYTES:
                _logger.warning("_handle_save_png rejected: %d bytes exceeds limit", len(img_bytes))
                return
            filepath = Path("downloads/png") / Path(filename).name
            filepath.write_bytes(img_bytes)
        except Exception as e:
            _logger.warning("_handle_save_png failed: %s", e)

    # --- Session Persistence ---
    @auto_save_download("attention_atlas_session", "json")
    def save_session():
        def safe_get(input_fn, default=None):
            try:
                val = input_fn()
                # If silent exception occurs, it might return None or raise.
                # Just return val if no exception.
                return val
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
                return default

        # Basic Session Data
        session_data = {
            "text_input": safe_get(input.text_input, ""),
            "model_family": safe_get(input.model_family, "bert"),
            "model_name": safe_get(input.model_name, "bert-base-uncased"),
            # Global inputs might not exist if dashboard not rendered
            "layer": safe_get(input.global_layer, 0),
            "head": safe_get(input.global_head, 0),
            "topk": safe_get(input.global_topk, 3),
            "norm": safe_get(input.global_norm, "raw"),
            "view_mode": safe_get(input.view_mode, "basic"),
            "compare_mode": safe_get(input.compare_mode, False),
            "compare_prompts_mode": safe_get(input.compare_prompts_mode, False)
        }

        # Conditionally add Model B data ONLY if compare_mode is active
        if session_data["compare_mode"]:
            session_data.update({
                "model_family_B": safe_get(input.model_family_B, "bert"),
                "model_name_B": safe_get(input.model_name_B, "gpt2"),
            })
            
        # Text Input B is relevant if either compare mode is active
        if session_data["compare_mode"] or session_data["compare_prompts_mode"]:
             session_data["text_input_B"] = safe_get(input.text_input_B, "")

        # Reproducibility metadata
        try:
            session_data["reproducibility"] = get_reproducibility_info(
                session_data.get("text_input", ""),
                model_name=session_data.get("model_name"),
            )
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

        yield json.dumps(session_data, indent=2)

    @reactive.Effect
    @reactive.event(input.load_session_upload)
    async def load_session():
        file_infos = input.load_session_upload()
        if not file_infos:
            return

        try:
            with open(file_infos[0]["datapath"], "r") as f:
                data = json.load(f)

            # 1. Update Layout/Model Controls first (triggers UI rebuild)
            if "compare_mode" in data:
                 val = data.get("compare_mode")
                 ui.update_switch("compare_mode", value=val)
                 if val:
                     active_compare_models.set(True)
                     session_force_compare_mode.set(True)
            
            if "compare_prompts_mode" in data:
                 val = data.get("compare_prompts_mode")
                 ui.update_switch("compare_prompts_mode", value=val)
                 if val:
                     active_compare_prompts.set(True)
                     session_force_compare_prompts_mode.set(True)
                     # Force Wizard to DONE so generation can proceed (overriding default "A" from effect)
                     prompt_entry_step.set("DONE")
            
            if "view_mode" in data:
                 val = data.get("view_mode")
                 ui.update_radio_buttons("view_mode", selected=val)
                 active_view_mode.set(val)

            # Update Models
            if "model_family" in data:
                ui.update_select("model_family", selected=data.get("model_family", "bert"))
            
            if data.get("compare_mode") and "model_family_B" in data:
                ui.update_select("model_family_B", selected=data.get("model_family_B"))

            # WAIT for UI to rebuild inputs based on model/mode changes
            await asyncio.sleep(0.5)

            # 2. Update Model Specifics (Names)
            if "model_name" in data:
                ui.update_select("model_name", selected=data.get("model_name"))
            if data.get("compare_mode") and "model_name_B" in data:
                 ui.update_select("model_name_B", selected=data.get("model_name_B"))

            # 3. Update Text Inputs (via JS)
            await session.send_custom_message("restore_session_text", {
                "text_input": data.get("text_input", ""),
                "text_input_B": data.get("text_input_B", "")
            })

            # 4. Update Custom Controls (Sliders & Radio)
            # These are custom HTML inputs, so we must use a custom message to update them
            await session.send_custom_message("restore_session_controls", {
                "layer": int(data.get("layer", 0)),
                "head": int(data.get("head", 0)),
                "topk": int(data.get("topk", 3)),
                "norm": data.get("norm", "raw")
            })

            ui.notification_show("Session loaded! Generating...", type="message")

            # 5. Trigger Generation
            await asyncio.sleep(0.2)
            await session.send_custom_message("trigger_generate", {})

        except Exception as e:
            _logger.exception("Failed to load session")
            ui.notification_show("Failed to load session. Please check the file format.", type="error")

    # --- Data Export Handlers ---

    def get_model_short_name():
        """Get short model name for filenames (bert or gpt2)."""
        try:
            family = input.model_family()
            return family if family else "model"
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            return "model"

    @auto_save_download("head_specialization", "csv", data_type="all_heads")
    def export_head_spec():
        """Export head specialization data as CSV - ALL layers and heads."""
        res = cached_result.get()
        if not res:
            yield "No data available"
            return

        try:
            # res structure: (tokens, embeddings, pos_enc, attentions, hidden_states, inputs, tokenizer, encoder_model, mlm_model, head_specialization, isa_data, head_clusters)
            head_specialization = res.head_specialization
            if head_specialization is None:
                yield "No head specialization data available"
                return

            # Build CSV with all layers and heads
            lines = ["layer,head,syntax,semantics,cls_focus,punctuation,entities,long_range,self_attention"]
            for layer_idx in sorted(head_specialization.keys()):
                layer_data = head_specialization[layer_idx]
                for head_idx in sorted(layer_data.keys()):
                    metrics = layer_data[head_idx]
                    line = f"{layer_idx},{head_idx},{metrics.get('syntax',0):.4f},{metrics.get('semantics',0):.4f},{metrics.get('cls_focus',0):.4f},{metrics.get('punctuation',0):.4f},{metrics.get('entities',0):.4f},{metrics.get('long_range',0):.4f},{metrics.get('self_attention',0):.4f}"
                    lines.append(line)
            yield "\n".join(lines)
        except Exception as e:
            yield f"Error exporting data: {str(e)}"

    @auto_save_download("multi_head_attention", "csv", data_type="all_layers_heads")
    def export_multi_head_data():
        """Export multi-head attention matrices as CSV - ALL layers and heads."""
        res = cached_result.get()
        if not res:
            yield "No data available"
            return

        try:
            tokens = res.tokens
            attentions = res.attentions

            if attentions is None or len(attentions) == 0:
                yield "No attention data available"
                return

            # Build CSV: layer,head,query_token_idx,key_token_idx,query_token,key_token,weight
            lines = ["layer,head,query_idx,key_idx,query_token,key_token,weight"]
            seq_len = len(tokens)

            # Export ALL layers and ALL heads
            for layer_idx, layer_att in enumerate(attentions):
                # layer_att shape: (batch=1, num_heads, seq_len, seq_len)
                if isinstance(layer_att, torch.Tensor):
                    layer_att_np = layer_att[0].detach().cpu().numpy()  # Remove batch dim
                else:
                    layer_att_np = layer_att[0] if len(layer_att.shape) == 4 else layer_att

                num_heads = layer_att_np.shape[0]
                for h in range(num_heads):
                    for i in range(seq_len):
                        for j in range(seq_len):
                            weight = layer_att_np[h, i, j]
                            if weight > 1e-4:  # Skip near-zero values for file size
                                lines.append(f"{layer_idx},{h},{i},{j},{_csv_safe(tokens[i])},{_csv_safe(tokens[j])},{weight:.6f}")

            yield "\n".join(lines)
        except Exception as e:
            yield f"Error exporting data: {str(e)}"

    @auto_save_download("attention_metrics", "csv", data_type="all_layers_heads")
    def export_attention_metrics_single():
        """Export attention metrics for ALL layers and heads as CSV."""
        res = cached_result.get()
        if not res:
            yield "No data available"
            return

        try:
            tokens = res.tokens
            attentions = res.attentions

            if attentions is None or len(attentions) == 0:
                yield "No attention data available"
                return

            # Match the display path: GPT-2 has no [CLS] (balance -> N/A)
            # and uses a causal mask (confidence/sparsity over the causal
            # support). Without this the exported CSV disagrees with the UI.
            has_cls = bool(tokens) and tokens[0] == "[CLS]"

            # Get metric names from first computation
            first_layer_att = attentions[0]
            if isinstance(first_layer_att, torch.Tensor):
                sample_matrix = first_layer_att[0, 0].detach().cpu().numpy()
            else:
                sample_matrix = first_layer_att[0, 0]
            sample_metrics = compute_all_attention_metrics(sample_matrix, has_cls=has_cls)
            metric_names = list(sample_metrics.keys())

            # Build CSV header
            lines = ["layer,head," + ",".join(metric_names)]

            # Compute metrics for ALL layers and ALL heads
            for layer_idx, layer_att in enumerate(attentions):
                if isinstance(layer_att, torch.Tensor):
                    layer_att_np = layer_att[0].detach().cpu().numpy()
                else:
                    layer_att_np = layer_att[0]

                num_heads = layer_att_np.shape[0]
                for head_idx in range(num_heads):
                    att_matrix = layer_att_np[head_idx]
                    metrics = compute_all_attention_metrics(att_matrix, has_cls=has_cls)
                    values = ",".join([f"{metrics[m]:.6f}" if metrics.get(m) is not None else "" for m in metric_names])
                    lines.append(f"{layer_idx},{head_idx},{values}")

            # Also add global metrics (averaged across all)
            # Compute global by averaging attention across all heads/layers
            all_weights = []
            for layer_att in attentions:
                if isinstance(layer_att, torch.Tensor):
                    all_weights.append(layer_att[0].detach().cpu().numpy().mean(axis=0))
                else:
                    all_weights.append(layer_att[0].mean(axis=0))
            global_matrix = np.mean(all_weights, axis=0)
            global_metrics = compute_all_attention_metrics(global_matrix, has_cls=has_cls)
            global_values = ",".join([f"{global_metrics[m]:.6f}" if global_metrics.get(m) is not None else "" for m in metric_names])
            lines.append(f"global,all,{global_values}")

            yield "\n".join(lines)
        except Exception as e:
            yield f"Error exporting data: {str(e)}"

    @auto_save_download("attention_tree", "json", data_type="tree_structure")
    def export_tree_data_json():
        """Export attention dependency tree as JSON."""
        res = cached_result.get()
        if not res:
            yield json.dumps({"error": "No data available"})
            return

        try:
            tokens = res.tokens
            attentions = res.attentions
            layer_idx = int(input.global_layer()) if input.global_layer() else 0
            head_idx = int(input.global_head()) if input.global_head() else 0
            try:
                focus_token = int(input.global_focus_token()) if input.global_focus_token() else 0
            except Exception:
                focus_token = 0

            if attentions is None or len(attentions) == 0:
                yield json.dumps({"error": "No attention data available"})
                return

            # Get attention matrix - shape is (batch=1, num_heads, seq_len, seq_len)
            _li, head_idx = _safe_lh(attentions, layer_idx, head_idx)
            layer_att = attentions[_li]
            if isinstance(layer_att, torch.Tensor):
                att_matrix = layer_att[0, head_idx].detach().cpu().numpy()
            else:
                att_matrix = layer_att[0, head_idx]

            # Build tree data
            tree_data = compute_influence_tree(att_matrix, tokens, root_idx=focus_token)

            export_data = {
                "model": get_model_short_name(),
                "layer": layer_idx,
                "head": head_idx,
                "focus_token": focus_token,
                "tokens": tokens,
                "tree": tree_data
            }

            yield json.dumps(export_data, indent=2)
        except Exception as e:
            yield json.dumps({"error": str(e)})

    @auto_save_download("isa", "json", data_type="sentence_attention")
    def export_isa_data():
        """Export ISA (Inter-sentence Attention) data as JSON."""
        res = cached_result.get()
        if not res:
            yield json.dumps({"error": "No data available"})
            return

        try:
            tokens = res.tokens
            # ISA data is at index 10
            isa_data = res.isa_data

            if isa_data is None:
                yield json.dumps({"error": "No ISA data available. Ensure input has multiple sentences."})
                return

            # Convert numpy arrays to lists for JSON serialization
            export_data = {
                "model": get_model_short_name(),
                "tokens": tokens,
            }

            # Handle different ISA data structures
            if isinstance(isa_data, dict):
                for key, value in isa_data.items():
                    if isinstance(value, np.ndarray):
                        export_data[key] = value.tolist()
                    else:
                        export_data[key] = value
            else:
                export_data["isa_scores"] = isa_data if not isinstance(isa_data, np.ndarray) else isa_data.tolist()

            yield json.dumps(export_data, indent=2, default=str)
        except Exception as e:
            yield json.dumps({"error": str(e)})

    @auto_save_download("attention_flow", "csv", data_type="all_layers")
    def export_attention_flow_data():
        """Export attention flow (rollout) data as CSV - ALL layers."""
        res = cached_result.get()
        if not res:
            yield "No data available"
            return

        try:
            tokens = res.tokens
            attentions = res.attentions
            encoder_model = res.encoder_model

            if attentions is None or len(attentions) == 0:
                yield "No attention data available"
                return

            from .renderers import compute_attention_rollout

            lines = ["layer,head,source_idx,target_idx,source_token,target_token,weight"]
            seq_len = len(tokens)

            # Export per-layer, per-head attention
            for l_idx, layer_att in enumerate(attentions):
                if isinstance(layer_att, torch.Tensor):
                    layer_att_np = layer_att[0].detach().cpu().numpy()
                else:
                    layer_att_np = layer_att[0]

                num_heads = layer_att_np.shape[0]
                for h_idx in range(num_heads):
                    att_matrix = layer_att_np[h_idx]
                    for i in range(seq_len):
                        for j in range(seq_len):
                            val = att_matrix[i, j]
                            if val > 1e-4:
                                lines.append(f"{l_idx},{h_idx},{i},{j},{_csv_safe(tokens[i])},{_csv_safe(tokens[j])},{val:.6f}")

            # Export global rollout
            rollout_matrix = compute_attention_rollout(attentions)
            for i in range(seq_len):
                for j in range(seq_len):
                    val = rollout_matrix[i, j]
                    if val > 1e-4:
                        lines.append(f"global,rollout,{i},{j},{_csv_safe(tokens[i])},{_csv_safe(tokens[j])},{val:.6f}")

            yield "\n".join(lines)
        except Exception as e:
            yield f"Error exporting data: {str(e)}"

    @auto_save_download("multi_head_attention_B", "csv", data_type="all_layers_heads", is_b=True)
    def export_heatmap_data_B():
        """Export multi-head attention matrices for Prompt B as CSV - ALL layers and heads."""
        res = get_active_result("_B")
        if not res:
            yield "No data available"
            return

        try:
            tokens = res.tokens
            attentions = res.attentions

            if attentions is None or len(attentions) == 0:
                yield "No attention data available"
                return

            # Build CSV: layer,head,query_token_idx,key_token_idx,query_token,key_token,weight
            lines = ["layer,head,query_idx,key_idx,query_token,key_token,weight"]
            seq_len = len(tokens)

            # Export ALL layers and ALL heads
            for layer_idx, layer_att in enumerate(attentions):
                if isinstance(layer_att, torch.Tensor):
                    layer_att_np = layer_att[0].detach().cpu().numpy()
                else:
                    layer_att_np = layer_att[0] if len(layer_att.shape) == 4 else layer_att

                num_heads = layer_att_np.shape[0]
                for h in range(num_heads):
                    for i in range(seq_len):
                        for j in range(seq_len):
                            weight = layer_att_np[h, i, j]
                            if weight > 1e-4:
                                lines.append(f"{layer_idx},{h},{i},{j},{_csv_safe(tokens[i])},{_csv_safe(tokens[j])},{weight:.6f}")

            yield "\\n".join(lines)
        except Exception as e:
            yield f"Error exporting data: {str(e)}"

    @auto_save_download("attention_metrics_B", "csv", data_type="all_layers_heads", is_b=True)
    def export_attention_metrics_single_B():
        """Export attention metrics for Prompt B for ALL layers and heads as CSV."""
        res = get_active_result("_B")
        if not res:
            yield "No data available"
            return

        try:
            tokens = res.tokens
            attentions = res.attentions

            if attentions is None or len(attentions) == 0:
                yield "No attention data available"
                return

            # Match the display path (see export_attention_metrics_single).
            has_cls = bool(tokens) and tokens[0] == "[CLS]"

            # Get metric names from first computation
            first_layer_att = attentions[0]
            if isinstance(first_layer_att, torch.Tensor):
                sample_matrix = first_layer_att[0, 0].detach().cpu().numpy()
            else:
                sample_matrix = first_layer_att[0, 0]
            sample_metrics = compute_all_attention_metrics(sample_matrix, has_cls=has_cls)
            metric_names = list(sample_metrics.keys())

            lines = ["layer,head," + ",".join(metric_names)]

            for layer_idx, layer_att in enumerate(attentions):
                if isinstance(layer_att, torch.Tensor):
                    layer_att_np = layer_att[0].detach().cpu().numpy()
                else:
                    layer_att_np = layer_att[0]

                num_heads = layer_att_np.shape[0]
                for head_idx in range(num_heads):
                    att_matrix = layer_att_np[head_idx]
                    metrics = compute_all_attention_metrics(att_matrix, has_cls=has_cls)
                    values = ",".join([f"{metrics[m]:.6f}" if metrics.get(m) is not None else "" for m in metric_names])
                    lines.append(f"{layer_idx},{head_idx},{values}")

            # Global metrics
            all_weights = []
            for layer_att in attentions:
                if isinstance(layer_att, torch.Tensor):
                    all_weights.append(layer_att[0].detach().cpu().numpy().mean(axis=0))
                else:
                    all_weights.append(layer_att[0].mean(axis=0))
            global_matrix = np.mean(all_weights, axis=0)
            global_metrics = compute_all_attention_metrics(global_matrix, has_cls=has_cls)
            global_values = ",".join([f"{global_metrics[m]:.6f}" if global_metrics.get(m) is not None else "" for m in metric_names])
            lines.append(f"global,all,{global_values}")

            yield "\\n".join(lines)
        except Exception as e:
            yield f"Error exporting data: {str(e)}"

    @auto_save_download("attention_flow_B", "csv", data_type="all_layers", is_b=True)
    def export_flow_data_B():
        """Export attention flow data for Prompt B as CSV - ALL layers."""
        res = get_active_result("_B")
        if not res:
            yield "No data available"
            return

        try:
            tokens = res.tokens
            attentions = res.attentions

            if attentions is None or len(attentions) == 0:
                yield "No attention data available"
                return

            from .renderers import compute_attention_rollout

            lines = ["layer,head,source_idx,target_idx,source_token,target_token,weight"]
            seq_len = len(tokens)

            for l_idx, layer_att in enumerate(attentions):
                if isinstance(layer_att, torch.Tensor):
                    layer_att_np = layer_att[0].detach().cpu().numpy()
                else:
                    layer_att_np = layer_att[0]

                num_heads = layer_att_np.shape[0]
                for h_idx in range(num_heads):
                    att_matrix = layer_att_np[h_idx]
                    for i in range(seq_len):
                        for j in range(seq_len):
                            val = att_matrix[i, j]
                            if val > 1e-4:
                                lines.append(f"{l_idx},{h_idx},{i},{j},{_csv_safe(tokens[i])},{_csv_safe(tokens[j])},{val:.6f}")

            rollout_matrix = compute_attention_rollout(attentions)
            for i in range(seq_len):
                for j in range(seq_len):
                    val = rollout_matrix[i, j]
                    if val > 1e-4:
                        lines.append(f"global,rollout,{i},{j},{_csv_safe(tokens[i])},{_csv_safe(tokens[j])},{val:.6f}")

            yield "\\n".join(lines)
        except Exception as e:
            yield f"Error exporting data: {str(e)}"

    @reactive.Effect
    async def sync_history_storage():
        await session.send_custom_message("update_history", input_history())

    @output
    @render.ui
    def history_list():
        hist = input_history()
        if not hist:
            return ui.div("No history yet.", style="padding:10px; color:#94a3b8; font-style:italic;")
        
        items = []
        for text in hist:
            display_text = (text[:60] + "...") if len(text) > 60 else text
            # json.dumps JS-escapes quotes/backslashes; htmltools then
            # HTML-escapes the attribute (hand-rolled escaping here double
            # escaped `"` and was not fully JS-safe).
            js_arg = json.dumps(text.replace('\n', ' '))
            items.append(
                ui.div(
                    display_text,
                    class_="history-item",
                    onclick=f"selectHistoryItem({js_arg})"
                )
            )
        return ui.div(*items)

    # Synchronize text inputs between tabs
    # Synchronize text inputs between tabs - MOVED TO GEN BUTTON TO PREVENT INPUT LAG
    # (Removed continuous sync)
    
    @reactive.Effect
    @reactive.event(input.model_family)
    def update_model_choices():
        family = input.model_family()
        if family == "bert":
            choices = {
                "bert-base-uncased": "BERT Base (Uncased)",
                "bert-large-uncased": "BERT Large (Uncased)",
                "bert-base-multilingual-uncased": "BERT Multilingual",
            }
            selected = "bert-base-uncased"
        elif family == "reranker":
            choices = RERANKER_CHOICES
            selected = RERANKER_DEFAULT
        else: # gpt2
            choices = {
                "gpt2": "GPT-2 Small",
                "gpt2-medium": "GPT-2 Medium",
                "gpt2-large": "GPT-2 Large",
                "openai-community/gpt2-xl": "GPT-2 XL",
            }
            selected = "gpt2"
            
        ui.update_select("model_name", choices=choices, selected=selected)

    # Prompt Wizard Step State: 'A' or 'B' or 'DONE'
    prompt_entry_step = reactive.Value("A")

    # Update Baselines when model changes
    @reactive.Effect
    async def update_baselines():
        res = cached_result.get()
        if not res:
            return

        try:
            model_name = input.model_name()
        except Exception:
            model_name = "unknown"

        # Nothing to do if baselines already match the current model.
        if current_baseline_model.get() == model_name:
            return

        try:
            # ``res`` may be missing fields if a previous run failed mid-way
            # or if the schema changed across versions - pull required bits
            # inside the try so we don't crash the effect.
            tokenizer = res.tokenizer
            model = res.encoder_model
            is_gpt2 = not hasattr(model, "encoder")
            # compute_baselines runs ~10 forward passes; off the event loop
            # so model switches don't freeze the whole UI while it runs.
            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor(max_workers=1) as pool:
                stats = await loop.run_in_executor(
                    pool, compute_baselines, model, tokenizer, is_gpt2
                )
            # The model may have changed again while we were computing -
            # don't overwrite newer state with stale baselines.
            try:
                if input.model_name() != model_name:
                    return
            except Exception:
                pass
            baseline_stats.set(stats)
            current_baseline_model.set(model_name)
            _logger.debug(f"Baselines updated for {model_name}")
        except Exception:
            _logger.exception("ERROR computing baselines")
            # Drop stale baselines from the previous model so downstream
            # views (radar, baselines panel) don't silently show data that
            # doesn't match the current model.
            baseline_stats.set(None)
            current_baseline_model.set(None)

    # Mutual Exclusivity for Compare Modes
    @reactive.Effect
    @reactive.event(input.compare_mode)
    def handle_compare_mode():
        if input.compare_mode():
            ui.update_switch("compare_prompts_mode", value=False)

    @reactive.Effect
    @reactive.event(input.compare_prompts_mode)
    def handle_compare_prompts_mode():
        if input.compare_prompts_mode():
            ui.update_switch("compare_mode", value=False)
        # Reset wizard on either toggle direction so leaving the
        # mid-wizard state (step == "B") never leaks into single mode.
        prompt_entry_step.set("A")

    # Dynamic Button Label Updater
    @reactive.Effect
    @reactive.event(input.compare_prompts_mode, prompt_entry_step) # Explicitly depend on both
    async def update_generate_button_label():
        mode = input.compare_prompts_mode()
        step = prompt_entry_step.get()
        
        label = "Generate All"
        _logger.debug(f"update_button_label triggered. mode={mode}, step={step}")

        if mode and step == "A":
            label = "Prompt B ➜"

        _logger.debug(f"sending update_button_label: {label}")
        await session.send_custom_message("update_button_label", {"label": label})


    @reactive.Effect
    @reactive.event(input.model_family_B)
    def update_model_choices_B():
        family = input.model_family_B()
        if family == "bert":
            choices = {
                "bert-base-uncased": "BERT Base (Uncased)",
                "bert-large-uncased": "BERT Large (Uncased)",
                "bert-base-multilingual-uncased": "BERT Multilingual",
            }
            selected = "bert-base-uncased"
        elif family == "reranker":
            choices = RERANKER_CHOICES
            selected = RERANKER_DEFAULT
        else: # gpt2
            choices = {
                "gpt2": "GPT-2 Small",
                "gpt2-medium": "GPT-2 Medium",
                "gpt2-large": "GPT-2 Large",
                "openai-community/gpt2-xl": "GPT-2 XL",
            }
            selected = "gpt2"
            
        ui.update_select("model_name_B", choices=choices, selected=selected)


    # EXCEPTION: Sync View Mode immediately (User Request)
    @reactive.Effect
    @reactive.event(input.view_mode)
    def sync_view_mode_live():
         active_view_mode.set(input.view_mode())






    
    # MLM Trigger Logic
    show_mlm_A = reactive.Value(False)
    show_mlm_B = reactive.Value(False)

    @reactive.Effect
    @reactive.event(input.trigger_mlm_A)
    def trigger_mlm_A():
        show_mlm_A.set(True)

    @reactive.Effect
    @reactive.event(input.trigger_mlm_B)
    def trigger_mlm_B():
        show_mlm_B.set(True)

    def _peer_candidates(suffix=""):
        """Passages competing with this one for the same query.

        Feeds the relative reading in the relevance panel: a raw logit has no
        calibrated cut-off, so the panel reports where the passage sits among
        the candidates for its query instead of asserting a verdict. The batch
        upload is the main source.

        The other side counts only in compare-PROMPTS mode, where it really is
        a second passage put up against the same query, which is the
        counterfactual case. It must not count in compare-MODELS mode: there
        the two sides are the same passage scored by two models, so the other
        box is not a competitor. Counting it there ranked a passage against
        itself, or against whatever the unused second box happened to hold.
        Outside compare mode the two boxes are unrelated prompts.
        """
        items = [s for s in (attn_batch_sentences.get() or [])
                 if isinstance(s, str)]
        if active_compare_prompts.get():
            other = "_B" if suffix == "" else ""
            try:
                value = getattr(input, "text_input" + other)()
            except Exception:
                value = None
            if isinstance(value, str) and value.strip():
                items.append(value.strip())
        return items

    # ── Attention Batch Mode ──────────────────────────────────────────────
    attn_batch_sentences = reactive.value([])
    attn_batch_file_name = reactive.value("")
    # Per-sentence ComputeResults kept so the dashboard can page through the
    # whole uploaded set in place (mirrors the bias batch): prev/next arrows in
    # the Sentence Preview point cached_result at each sentence, so every panel
    # follows, instead of only downloading a JSON report.
    attn_batch_result_objects = reactive.value([])
    attn_batch_view_idx = reactive.value(0)

    @reactive.effect
    @reactive.event(input.attn_batch_file_upload)
    async def parse_attn_batch_file():
        """Parse uploaded CSV or JSON file for attention batch mode.

        A file with both a query and a passage column is a reranker batch:
        each row becomes one "query [SEP] passage" item, so the pair reaches
        the model as two segments instead of one run-on sequence.
        """
        file_info = input.attn_batch_file_upload()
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
                attn_batch_sentences.set(sentences)
                attn_batch_file_name.set(file_name)
                await session.send_custom_message("attn_batch_file_parsed", {
                    "filename": file_name,
                    "count": len(sentences),
                    "unit": "pairs" if payload.is_pairs else "sentences",
                    "skipped": payload.skipped,
                })
            else:
                attn_batch_sentences.set([])
                await session.send_custom_message("attn_batch_file_parsed", {
                    "error": ("Every row was missing a query or a passage"
                              if payload.skipped else "No sentences found in file"),
                })
        except Exception as e:
            attn_batch_sentences.set([])
            await session.send_custom_message("attn_batch_file_parsed", {
                "error": f"Parse error: {str(e)[:80]}",
            })

    async def _run_attn_batch_analysis():
        """Run comprehensive attention analysis on all batch sentences."""
        import time as _time
        import hashlib
        from ..metrics import (
            calculate_confidence, calculate_focus, calculate_sparsity,
            calculate_distribution_attributes, calculate_uniformity,
            calculate_flow_change, calculate_balance,
        )

        sentences = attn_batch_sentences.get()
        if not sentences:
            return

        t0 = _time.time()
        model_name = input.model_name()
        is_gpt2 = "gpt2" in model_name.lower()
        n_total = len(sentences)

        # Drop any previous navigable batch (and its tensors) before starting.
        attn_batch_result_objects.set([])
        attn_batch_view_idx.set(0)

        per_sentence_results = []
        # ComputeResults kept for in-place dashboard navigation.
        batch_viewable = []
        # Aggregate specialization across sentences: {(l,h): [metrics_dicts]}
        all_spec = {}
        all_global_metrics = []

        loop = asyncio.get_running_loop()

        for idx, text in enumerate(sentences):
            await session.send_custom_message("attn_batch_progress", {
                "label": f"Generate All ({idx+1}/{n_total})"
            })

            sentence_data = {"index": idx, "text": text, "error": None}

            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    result = await asyncio.wait_for(
                        loop.run_in_executor(pool, heavy_compute, text, model_name),
                        timeout=120.0
                    )

                if not result:
                    sentence_data["error"] = "Computation failed"
                    per_sentence_results.append(sentence_data)
                    continue

                tokens, embeddings, pos_enc, attentions, hidden_states, inputs_tok, tokenizer_inst, encoder_model, mlm_model, head_spec, isa_data, head_clusters = result

                # Keep the full ComputeResult so every dashboard panel can be
                # replayed for this sentence during navigation. Capped:
                # each result holds attention + hidden-state tensors, so an
                # unbounded list scales memory with batch size (the JSON
                # report still covers all sentences).
                _VIEWABLE_CAP = 100
                if len(batch_viewable) < _VIEWABLE_CAP:
                    batch_viewable.append({"index": idx, "text": text, "result": result})

                n_layers = len(attentions)
                n_heads = attentions[0].shape[1]
                seq_len = len(tokens)

                sentence_data["tokens"] = tokens
                sentence_data["n_layers"] = n_layers
                sentence_data["n_heads"] = n_heads
                sentence_data["seq_len"] = seq_len

                # ── Per-head attention metrics ──
                head_metrics = {}
                for l in range(n_layers):
                    for h in range(n_heads):
                        att_matrix = attentions[l][0, h].cpu().numpy()
                        m = compute_all_attention_metrics(att_matrix, has_cls=not is_gpt2)
                        head_metrics[f"L{l}_H{h}"] = {
                            k: (None if v is None else round(float(v), 6))
                            for k, v in m.items()
                        }

                sentence_data["head_metrics"] = head_metrics

                # ── Aggregate global metrics (all-heads average) ──
                all_vals = list(head_metrics.values())
                metric_keys = list(all_vals[0].keys())
                global_avg = {}
                for mk in metric_keys:
                    vals = [hm[mk] for hm in all_vals if hm[mk] is not None]
                    global_avg[mk] = round(float(np.mean(vals)), 6) if vals else None
                sentence_data["global_metrics_avg"] = global_avg
                all_global_metrics.append(global_avg)

                # ── Flow change (first vs last layer) ──
                try:
                    all_layer_atts = [attentions[l][0].mean(dim=0).cpu().numpy() for l in range(n_layers)]
                    flow = calculate_flow_change(all_layer_atts)
                    sentence_data["flow_change"] = round(float(flow), 6)
                except Exception:
                    sentence_data["flow_change"] = None

                # ── Head specialization ──
                if head_spec:
                    spec_data = {}
                    for l in head_spec:
                        for h in head_spec[l]:
                            key = f"L{l}_H{h}"
                            vals = head_spec[l][h]
                            spec_data[key] = {k: round(float(v), 4) for k, v in vals.items()}
                            # Accumulate for aggregate
                            lh = (l, h)
                            if lh not in all_spec:
                                all_spec[lh] = []
                            all_spec[lh].append(vals)
                    sentence_data["head_specialization"] = spec_data

                # ── ISA (Inter-Sentence Attention) ──
                if isa_data and isa_data.get("sentence_attention_matrix") is not None:
                    sa_matrix = isa_data["sentence_attention_matrix"]
                    if hasattr(sa_matrix, 'tolist'):
                        sa_matrix = sa_matrix.tolist()
                    sentence_data["isa"] = {
                        "sentence_texts": isa_data.get("sentence_texts", []),
                        "sentence_attention_matrix": sa_matrix,
                        "n_sentences": len(isa_data.get("sentence_texts", [])),
                    }

                # ── Head clusters ──
                if head_clusters:
                    sentence_data["head_clusters"] = [
                        {"layer": c.get("layer"), "head": c.get("head"),
                         "cluster": c.get("cluster"), "cluster_name": c.get("cluster_name", "")}
                        for c in head_clusters
                    ]

            except asyncio.TimeoutError:
                sentence_data["error"] = "Timeout (120s)"
            except Exception as e:
                sentence_data["error"] = str(e)[:200]
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            per_sentence_results.append(sentence_data)

        elapsed = round(_time.time() - t0, 1)

        # ── Publish per-sentence results for dashboard navigation ──
        # The Sentence Preview gains prev/next arrows so the analyst can page
        # through every sentence of the file in place; each step points
        # cached_result at that sentence, so all attention panels follow.
        if batch_viewable:
            attn_batch_result_objects.set(batch_viewable)
            active_compare_models.set(False)
            active_compare_prompts.set(False)
            cached_result_B.set(None)
            _show_attn_batch_sentence(0)

        # ── Build report ──
        await session.send_custom_message("attn_batch_progress", {
            "label": f"Generate All ({n_total}/{n_total})"
        })

        analyzed = [r for r in per_sentence_results if not r.get("error")]
        failed = [r for r in per_sentence_results if r.get("error")]

        # Aggregate global metrics
        agg_global = {}
        if all_global_metrics:
            for mk in all_global_metrics[0]:
                vals = [g[mk] for g in all_global_metrics if mk in g]
                agg_global[mk] = {
                    "mean": round(float(np.mean(vals)), 6),
                    "std": round(float(np.std(vals)), 6),
                    "min": round(float(np.min(vals)), 6),
                    "max": round(float(np.max(vals)), 6),
                }

        # Aggregate specialization
        agg_spec = {}
        if all_spec:
            for (l, h), spec_list in all_spec.items():
                key = f"L{l}_H{h}"
                metric_names = list(spec_list[0].keys())
                agg_spec[key] = {}
                for mn in metric_names:
                    vals = [s[mn] for s in spec_list]
                    agg_spec[key][mn] = {
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                    }

        # Top specialized heads (by dominant metric)
        top_heads_by_role = {}
        if agg_spec:
            roles = list(next(iter(agg_spec.values())).keys())
            for role in roles:
                ranked = sorted(agg_spec.items(), key=lambda x: x[1][role]["mean"], reverse=True)
                top_heads_by_role[role] = [
                    {"head": k, "mean": v[role]["mean"], "std": v[role]["std"]}
                    for k, v in ranked[:10]
                ]

        # Flow changes
        flow_changes = [r.get("flow_change") for r in analyzed if r.get("flow_change") is not None]

        # Reproducibility
        repro = {
            "model_name": model_name,
            "torch_version": torch.__version__,
        }
        try:
            import transformers
            repro["transformers_version"] = transformers.__version__
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass
        try:
            combined = "\n".join(r["text"] for r in per_sentence_results)
            repro["input_hash"] = "sha256:" + hashlib.sha256(combined.encode()).hexdigest()[:16]
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

        report = {
            "executive_summary": {
                "total_sentences": n_total,
                "sentences_analyzed": len(analyzed),
                "sentences_failed": len(failed),
                "processing_time_seconds": elapsed,
                "model_used": model_name,
                "is_gpt2": is_gpt2,
            },
            "per_sentence_results": per_sentence_results,
            "aggregate_attention_metrics": agg_global,
            "aggregate_head_specialization": agg_spec,
            "top_heads_by_role": top_heads_by_role,
            "flow_change_summary": {
                "mean": round(float(np.mean(flow_changes)), 6) if flow_changes else None,
                "std": round(float(np.std(flow_changes)), 6) if flow_changes else None,
                "values": [round(float(v), 6) for v in flow_changes],
            },
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "batch_file": attn_batch_file_name.get(),
                "reproducibility": repro,
            },
        }

        # Save to disk
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"batch_attention_{model_name.replace('/', '_')}_{ts}.json"
        save_path = Path("downloads/batch/attention") / fname
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)

        # Auto-download
        await session.send_custom_message("attn_batch_download_ready", {
            "json_content": json.dumps(report, indent=2, ensure_ascii=False, default=str),
            "filename": fname,
        })

        ui.notification_show(
            f"Batch complete! {len(analyzed)}/{n_total} sentences, {elapsed}s",
            type="message", duration=8
        )

    # ── Attention batch navigation (Sentence Preview prev/next arrows) ──

    def _show_attn_batch_sentence(idx):
        """Point the attention dashboard at batch sentence ``idx``.

        Sets ``cached_result`` to that sentence's ComputeResult, which drives
        ``_update_layout_config`` and every panel through the normal
        single-mode render path.
        """
        objs = attn_batch_result_objects.get()
        if not (0 <= idx < len(objs)):
            return
        entry = objs[idx]
        attn_batch_view_idx.set(idx)
        cached_text_A.set(entry["text"])
        cached_result.set(entry["result"])

    @reactive.effect
    @reactive.event(input.attn_batch_view_step)
    def _attn_batch_view_navigate():
        objs = attn_batch_result_objects.get()
        if not objs:
            return
        payload = input.attn_batch_view_step()
        try:
            step = int(payload.get("dir")) if isinstance(payload, dict) else int(payload)
        except Exception:
            return
        new_idx = max(0, min(len(objs) - 1, attn_batch_view_idx.get() + step))
        if new_idx != attn_batch_view_idx.get():
            _show_attn_batch_sentence(new_idx)

    def _attn_batch_nav_html():
        """Right-aligned prev/next arrows + position badge for the Sentence
        Preview, shown only while the displayed result is the batch entry at
        the active index (identity check against the raw cached result, so a
        later single Generate All hides the arrows automatically)."""
        objs = attn_batch_result_objects.get()
        idx = attn_batch_view_idx.get()
        raw = cached_result.get()
        if not (objs and 0 <= idx < len(objs) and raw is objs[idx].get("result")):
            return ""
        n = len(objs)
        btn_style = (
            "border:1px solid #e2e8f0;background:#fff;color:#475569;"
            "border-radius:6px;width:24px;height:24px;line-height:1;"
            "cursor:pointer;font-size:11px;padding:0;"
        )

        def _btn(step, icon, title):
            return (
                '<button type="button" style="' + btn_style + '" title="' + title + '" '
                "onclick=\"Shiny.setInputValue('attn_batch_view_step', "
                "{dir: " + str(step) + ", nonce: Date.now()}, {priority: 'event'})\">"
                '<i class="fa-solid ' + icon + '"></i></button>'
            )

        parts = []
        if idx > 0:
            parts.append(_btn(-1, "fa-chevron-left", "Previous sentence"))
        parts.append(
            "<span style=\"font-size:11px;color:#64748b;font-weight:600;"
            "font-family:'JetBrains Mono',monospace;\">"
            + str(idx + 1) + " / " + str(n) + "</span>"
        )
        if idx < n - 1:
            parts.append(_btn(1, "fa-chevron-right", "Next sentence"))
        # Inline-flex so it composes into the Sentence Preview legend row,
        # right-aligned next to the High/Low Attention legend.
        return (
            '<span style="display:inline-flex;align-items:center;gap:8px;">'
            + "".join(parts) + "</span>"
        )

    @reactive.effect
    @reactive.event(input.generate_all)
    async def compute_all():
        # Reject re-entry while a previous run is still in flight. Without
        # this, rapid double-clicks on "Generate All" launch two parallel
        # ``heavy_compute`` invocations whose results race on the same
        # reactive values - wasting GPU and producing inconsistent state.
        if running.get():
            _logger.debug("compute_all ignored - a run is already in progress")
            return

        # ── Batch mode intercept ──
        try:
            is_attn_batch = input.attn_batch_mode_active() == "true"
        except Exception:
            is_attn_batch = False

        if is_attn_batch:
            if not attn_batch_sentences.get():
                ui.notification_show("No file uploaded for batch mode.", type="warning", duration=3)
                return
            running.set(True)
            await session.send_custom_message('start_loading', {})
            await asyncio.sleep(0.1)
            try:
                await _run_attn_batch_analysis()
            finally:
                running.set(False)
                await session.send_custom_message('stop_loading', {})
            return

        # Wizard Logic - CHECK THIS FIRST to avoid premature reset
        try: mode = input.compare_prompts_mode()
        except Exception: mode = False
        
        if mode:
            step = prompt_entry_step.get()
            if step == "A":
                # Transition to B, DO NOT COMPUTE, DO NOT SNAPSHOT, DO NOT RESET
                prompt_entry_step.set("B")
                await session.send_custom_message("switch_prompt_tab", "B")
                return

            # If we are here, we are in Step B (or DONE), so we proceed
            prompt_entry_step.set("DONE")

        # --- SNAPSHOT SIDEBAR STATE ---
        # Only these values will be used for rendering until the next 'Generate All'
        try: cm = input.compare_mode()
        except Exception: cm = False
        try: cpm = input.compare_prompts_mode()
        except Exception: cpm = False
        try: vm = input.view_mode()
        except Exception: vm = "basic"
        
        # Force Flags Override (Session Load Fix)
        # Prioritize session load flags over potentially stale UI inputs
        if session_force_compare_mode.get():
             cm = True
             session_force_compare_mode.set(False)
             _logger.debug("Force Compare Mode Applied")
             
        if session_force_compare_prompts_mode.get():
             cpm = True
             session_force_compare_prompts_mode.set(False)
             prompt_entry_step.set("DONE") # Ensure wizard doesn't block
             _logger.debug("Force Compare Prompts Mode Applied")
        
        # Save previous mode before overwriting (for snapshot)
        prev_cm = active_compare_models.get()
        prev_cpm = active_compare_prompts.get()

        active_compare_models.set(cm)
        active_compare_prompts.set(cpm)
        active_view_mode.set(vm)

        # Track whether prior results exist (for back button logic)
        had_prior_results = cached_result.get() is not None

        # Save snapshot of the current state before overwriting it
        if had_prior_results:
            _release_snapshot(attn_snapshot.get())
            attn_snapshot.set({
                'result':         cached_result.get(),
                'result_B':       cached_result_B.get(),
                'text_A':         cached_text_A.get(),
                'text_B':         cached_text_B.get(),
                'compare_models': prev_cm,
                'compare_prompts': prev_cpm,
            })

        # Clear existing results to provide a "fresh load" feel.
        # Set cached_text to current inputs so they appear in previews immediately while loading.
        # Also drop any navigable batch results so their tensors are reclaimed.
        attn_batch_result_objects.set([])
        cached_result.set(None)
        cached_result_B.set(None)
        cached_text_A.set(input.text_input().strip())
        try: cached_text_B.set(input.text_input_B().strip())
        except Exception: cached_text_B.set("")
        
        # Reset MLM triggers on new computation
        show_mlm_A.set(False)
        show_mlm_B.set(False)

        _logger.debug("compute_all triggered")
        text = input.text_input().strip()
        _logger.debug(f"Input text length: {len(text)}")
        if not text:
            _logger.debug("No text input, returning")
            return

        # Every model in the app is English-only (BERT/GPT-2 pre-training,
        # GUS-Net fine-tuning, spaCy en_core_web_sm). Warn - don't block -
        # when the input doesn't look like English, because the outputs
        # would otherwise be rendered with full confidence and no caveat.
        try:
            from ..utils import looks_english
            if not looks_english(text):
                ui.notification_show(
                    "This input does not look like English. All models here "
                    "(BERT/GPT-2, GUS-Net, spaCy POS/NER) are English-only: "
                    "attention metrics, head specialization and bias "
                    "detections on non-English text are unreliable.",
                    type="warning", duration=12,
                )
        except Exception:
            _logger.debug("Language check failed", exc_info=True)

        # Update History
        current_history = input_history.get()
        # Only add if unique and non-empty
        if text and (not current_history or text != current_history[0]):
            if text in current_history:
                current_history.remove(text) # Move to top
            updated_history = [text] + current_history
            input_history.set(updated_history[:20]) # Limit to 20 items
        
        # Sync to Bias Input
        ui.update_text_area("bias_input_text", value=text)

        # Reset MLM states on new generation
        show_mlm_A.set(False)
        show_mlm_B.set(False)

        running.set(True)
        await session.send_custom_message('start_loading', {})
        await asyncio.sleep(0.1)

        model_name = input.model_name()
        _logger.debug(f"Model name A: {model_name}")
        
        # Check compare modes - Use the values we determined at the start (cm, cpm)
        # which account for the force flags.
        compare_models = cm
        compare_prompts = cpm
        
        try:
            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor() as pool:
                # Compute Model A (Prompt A)
                _logger.debug("Starting heavy_compute A")
                result_A = await loop.run_in_executor(pool, heavy_compute, text, model_name)
                cached_result.set(result_A)
                cached_text_A.set(text)  # Store text used for generation

                # Compute Second Result if needed
                if compare_models:
                    # Case 1: Same Prompt (A), Different Model (B)
                    try: 
                        model_name_B = input.model_name_B()
                        if not model_name_B: model_name_B = "gpt2"
                    except Exception: model_name_B = "gpt2"
                    
                    _logger.debug(f"Starting heavy_compute B ({model_name_B}) for Compare Models")
                    result_B = await loop.run_in_executor(pool, heavy_compute, text, model_name_B)
                    cached_result_B.set(result_B)
                    cached_text_B.set(text)  # Same text for compare models

                elif compare_prompts:
                    # Case 2: Different Prompt (B), Same Model (A)
                    try: text_B = input.text_input_B().strip()
                    except Exception: text_B = ""

                    if text_B:
                        _logger.debug("Starting heavy_compute B (Prompt B) for Compare Prompts")
                        # Use Model A for Prompt B
                        result_B = await loop.run_in_executor(pool, heavy_compute, text_B, model_name)
                        cached_result_B.set(result_B)
                        cached_text_B.set(text_B)  # Store Prompt B text
                    else:
                        cached_result_B.set(None)
                        cached_text_B.set("")

                else:
                    cached_result_B.set(None)
                    cached_text_B.set("")
                    
        except Exception:
            _logger.exception("ERROR in compute_all")
            cached_result.set(None)
            cached_result_B.set(None)
        finally:
            running.set(False)
            await session.send_custom_message('stop_loading', {})
            try:
                is_compare = bool(input.compare_mode()) or bool(input.compare_prompts_mode())
            except Exception:
                is_compare = False
            show_back = had_prior_results and cached_result.get() is not None
            await session.send_custom_message('attn_back_btn_update', {'show': show_back})

    # ── Back button: restore previous run snapshot ──

    @reactive.effect
    @reactive.event(input.attn_go_back)
    async def attn_restore_from_snapshot():
        snap = attn_snapshot.get()
        if not snap:
            return
        cached_result.set(snap['result'])
        cached_result_B.set(snap['result_B'])
        cached_text_A.set(snap.get('text_A', ''))
        cached_text_B.set(snap.get('text_B', ''))
        _restored_cm = snap.get('compare_models', False)
        _restored_cpm = snap.get('compare_prompts', False)
        active_compare_models.set(_restored_cm)
        active_compare_prompts.set(_restored_cpm)
        attn_snapshot.set(None)
        # ``snap`` keeps a local reference to the dict and its tensors; drop
        # it via the helper so CUDA memory is reclaimed promptly.
        _release_snapshot(snap)
        snap = None
        await session.send_custom_message('attn_back_btn_update', {'show': False})
        await session.send_custom_message('attn_restore_ui', {
            'compare_models': _restored_cm,
            'compare_prompts': _restored_cpm,
        })

    # History dropdown is rendered by ``@render.ui history_list`` (above);
    # no script injection is needed - keeping one would leak <script> tags
    # into the DOM on every history update.

    # -------------------------------------------------------------------------
    # SYNCHRONIZATION LOGIC (Cross-Model Control)
    # -------------------------------------------------------------------------
    
    # helper to sync inputs if values differ preventing infinite loops
    def sync_inputs(src, dest):
        val_src = input[src]()
        val_dest = input[dest]() if dest in input else None
        if val_src != val_dest:
            # We need to determine type of input to update correctly
            # Assumption: all synced inputs are selects or texts that act like strings
            # For most selectors in this app, ui.update_select works.
            ui.update_select(dest, selected=val_src)

    # A-B Sync logic removed as inputs are global
    @reactive.Effect
    @reactive.event(input.att_head)
    def sync_att_head_A_to_B():
        if input.compare_mode(): ui.update_select("att_head_B", selected=input.att_head())

    @reactive.Effect
    @reactive.event(input.att_head_B)
    def sync_att_head_B_to_A():
        if input.compare_mode(): ui.update_select("att_head", selected=input.att_head_B())

    # Focus Token Sync
    @reactive.Effect
    @reactive.event(input.scaled_attention_token)
    def sync_focus_A_to_B():
        if input.compare_mode(): ui.update_select("scaled_attention_token_B", selected=input.scaled_attention_token())

    @reactive.Effect
    @reactive.event(input.scaled_attention_token_B)
    def sync_focus_B_to_A():
        if input.compare_mode(): ui.update_select("scaled_attention_token", selected=input.scaled_attention_token_B())

    # Radar Layer/Head Sync
    @reactive.Effect
    @reactive.event(input.radar_layer)
    def sync_radar_layer_A_to_B():
        if input.compare_mode(): ui.update_select("radar_layer_B", selected=input.radar_layer())

    @reactive.Effect
    @reactive.event(input.radar_layer_B)
    def sync_radar_layer_B_to_A():
        if input.compare_mode(): ui.update_select("radar_layer", selected=input.radar_layer_B())

    @reactive.Effect
    @reactive.event(input.radar_head)
    def sync_radar_head_A_to_B():
        if input.compare_mode(): ui.update_select("radar_head_B", selected=input.radar_head())

    @reactive.Effect
    @reactive.event(input.radar_head_B)
    def sync_radar_head_B_to_A():
        if input.compare_mode(): ui.update_select("radar_head", selected=input.radar_head_B())

    # -------------------------------------------------------------------------
    # GLOBAL CONTROL BAR SYNC
    # -------------------------------------------------------------------------
    # Observers removed as inputs are now global directly

    # Set global view (All Heads, All Tokens) - TOGGLE
    @reactive.Effect
    @reactive.event(input.trigger_global_view)
    def set_global_view():
        # Toggle global metrics mode
        is_comparing = active_compare_models.get() or active_compare_prompts.get()
        if global_metrics_mode.get() == "all":
            # Deselect: go back to specific layer/head
            global_metrics_mode.set("specific")
            ui.update_radio_buttons("radar_mode", selected="single")
            if is_comparing: ui.update_radio_buttons("radar_mode_B", selected="single")
        else:
            # Select: set to global (all layers/heads)
            global_metrics_mode.set("all")
            ui.update_radio_buttons("radar_mode", selected="all")
            if is_comparing: ui.update_radio_buttons("radar_mode_B", selected="all")
    
    # Reactive value to track if global metrics should use all layers/heads
    global_metrics_mode = reactive.Value("specific")  # "all" or "specific"

    # Reactive value for attention normalization mode
    global_norm_mode = reactive.Value("raw")  # "raw" | "col" | "rollout"

    # Reactive value for rollout layers mode ("current" = 0→selected layer, "all" = all layers)
    global_rollout_layers = reactive.Value("current")

    # Reactive values to preserve accordion state across re-renders
    accordion_state_single = reactive.Value(["overview"])  # Default: overview open
    accordion_state_compare = reactive.Value(["overview"])  # Default: overview open

    # Track accordion changes and save state
    @reactive.Effect
    @reactive.event(input.dashboard_accordion)
    def save_accordion_state_single():
        try:
            state = input.dashboard_accordion()
            if state is not None:
                accordion_state_single.set(list(state) if state else [])
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

    @reactive.Effect
    @reactive.event(input.dashboard_accordion_compare)
    def save_accordion_state_compare():
        try:
            state = input.dashboard_accordion_compare()
            if state is not None:
                accordion_state_compare.set(list(state) if state else [])
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

    # Reset Global view mode when layer/head sliders change
    @reactive.Effect
    @reactive.event(input.global_layer, input.global_head)
    def reset_metrics_mode():
        if global_metrics_mode.get() == "all":
            global_metrics_mode.set("specific")
            # Also update radar mode radio buttons
            is_comparing = active_compare_models.get() or active_compare_prompts.get()
            ui.update_radio_buttons("radar_mode", selected="single")
            if is_comparing:
                ui.update_radio_buttons("radar_mode_B", selected="single")
            # Force update button visual state after a delay to ensure it runs after re-renders
            js_code = """
            setTimeout(function() {
                var btn = document.getElementById('trigger_global_view');
                if (btn) btn.classList.remove('active');
            }, 100);
            """
            ui.insert_ui(selector="body", where="beforeEnd", ui=ui.tags.script(js_code))

    # Update norm mode when radio button changes
    @reactive.Effect
    @reactive.event(input.global_norm)
    def update_norm_mode():
        try:
            mode = input.global_norm()
            if mode in ["raw", "col", "rollout"]:
                global_norm_mode.set(mode)
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

    # Update rollout layers mode when dropdown changes
    @reactive.Effect
    @reactive.event(input.global_rollout_layers)
    def update_rollout_layers():
        try:
            mode = input.global_rollout_layers()
            if mode in ["current", "all"]:
                global_rollout_layers.set(mode)
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

    # -------------------------------------------------------------------------
    # ATTENTION NORMALIZATION HELPERS
    # -------------------------------------------------------------------------
    def attention_rollout(attentions, current_layer):
        """
        Compute attention rollout up to the specified layer.

        Attention rollout propagates attention through all layers accounting
        for residual connections, showing how information flows from input
        to the current layer.

        Args:
            attentions: tuple of attention tensors, one per layer
                        Each has shape (batch, num_heads, seq_len, seq_len)
            current_layer: int, compute rollout up to this layer (inclusive)

        Returns:
            numpy array of shape (seq_len, seq_len) with accumulated attention
        """
        # Average across heads for each layer. The rollout runs over the
        # layers up to the selected one, which a shared slider can push
        # past the end of a shallower model.
        current_layer = max(0, min(int(current_layer), len(attentions) - 1))
        att_per_layer = []
        for layer_idx in range(current_layer + 1):
            # Shape: (num_heads, seq_len, seq_len) -> (seq_len, seq_len)
            att_layer = attentions[layer_idx][0].cpu().numpy()
            att_avg = np.mean(att_layer, axis=0)
            att_per_layer.append(att_avg)

        seq_len = att_per_layer[0].shape[0]
        rollout = np.eye(seq_len)

        for layer_idx in range(current_layer + 1):
            attention = att_per_layer[layer_idx]
            # Add residual connection (0.5 * attention + 0.5 * identity)
            attention_with_residual = 0.5 * attention + 0.5 * np.eye(seq_len)
            # Re-normalize rows to sum to 1
            row_sums = attention_with_residual.sum(axis=-1, keepdims=True)
            attention_with_residual = attention_with_residual / (row_sums + 1e-8)
            # Accumulate: rollout = attention_with_residual @ rollout
            rollout = np.matmul(attention_with_residual, rollout)

        return rollout

    def get_normalized_attention(raw_attention, attentions, layer_idx, mode, is_causal=False, use_all_layers=False):
        """
        Apply normalization to attention weights based on the selected mode.

        Args:
            raw_attention: numpy array (seq_len, seq_len) - raw attention weights
            attentions: tuple of all layer attentions (needed for rollout)
            layer_idx: current layer index
            mode: "raw" | "col" | "rollout"
            is_causal: bool, whether to apply causal masking
            use_all_layers: bool, for rollout mode - use all layers instead of up to current

        Returns:
            numpy array (seq_len, seq_len) with normalized attention
        """
        if mode == "raw":
            return raw_attention
        elif mode == "col":
            # Column normalization: normalize by key dimension (columns sum to 1)
            # This shows "which tokens receive the most attention overall"
            col_sums = raw_attention.sum(axis=0, keepdims=True)
            # Add epsilon to avoid division by zero
            normalized = raw_attention / (col_sums + 1e-8)
            return normalized
        elif mode == "rollout":
            # Attention rollout: accumulated flow through layers
            # Use all layers or up to the current layer
            target_layer = len(attentions) - 1 if use_all_layers else layer_idx
            rollout = attention_rollout(attentions, target_layer)
            
            if is_causal:
                rollout = rollout.copy()
                rollout[np.triu_indices_from(rollout, k=1)] = np.nan
            return rollout
        else:
            return raw_attention

    def _safe_lh(attentions, layer_idx, head_idx=0):
        """Clamp a (layer, head) pair to what this attention actually has.

        The layer and head sliders are shared between the compared models,
        so a deeper model A can leave the index past the end of a shallower
        model B. Clamping keeps the panel rendering the nearest existing
        layer instead of raising IndexError.
        """
        n_layers = len(attentions)
        li = max(0, min(int(layer_idx), n_layers - 1))
        n_heads = int(attentions[li].shape[1])
        hi = max(0, min(int(head_idx), n_heads - 1))
        return li, hi

    def get_norm_mode_label(mode, layer_idx=None, use_all_layers=False, total_layers=None):
        """Get dynamic label for the current normalization mode."""
        if mode == "raw":
            return "Attention Weights (query perspective)"
        elif mode == "col":
            return "Attention Weights (key perspective - who receives attention)"
        elif mode == "rollout":
            if use_all_layers and total_layers is not None:
                layer_str = f"0→{total_layers - 1}"
            elif layer_idx is not None:
                layer_str = f"0→{layer_idx}"
            else:
                layer_str = "all"
            return f"Accumulated Attention Flow (layers {layer_str})"
        return "Attention Weights"

    # -------------------------------------------------------------------------
    # FLOATING CONTROL BAR RENDERER
    # -------------------------------------------------------------------------
    @output
    @render.ui
    def floating_control_bar():
        """Render the floating fixed control bar with range sliders and clickable token sentence."""
        res = get_active_result()
        if not res:
            return None  # Don't show control bar until data is ready
        
        # Determine mode (Snapshotted)
        compare_prompts = active_compare_prompts.get()
        compare_models = active_compare_models.get()

        # Get defaults
        try: current_layer = int(input.global_layer())
        except Exception: current_layer = 0
        try: current_head = int(input.global_head())
        except Exception: current_head = 0
        try: current_topk = int(input.global_topk())
        except Exception: current_topk = 3
        try: current_norm = str(input.global_norm() or "raw")
        except Exception: current_norm = "raw"
        try: current_rollout_layers = str(input.global_rollout_layers() or "current")
        except Exception: current_rollout_layers = "current"
        try: current_scale_full = bool(input.global_scale_full())
        except Exception: current_scale_full = False

        # --- MODEL A DATA ---
        encoder_model = res.encoder_model
        is_gpt2 = not hasattr(encoder_model, "encoder")
        if is_gpt2:
            num_layers = len(encoder_model.h)
            num_heads = encoder_model.h[0].attn.num_heads
        else:
            num_layers = len(encoder_model.encoder.layer)
            num_heads = encoder_model.encoder.layer[0].attention.self.num_attention_heads
            
        # In compare-models mode the two trunks can differ in depth and in
        # head count (a six-layer reranker beside a twelve-layer BERT).
        # One shared slider cannot offer more than the shallower model
        # has, or the B panel is asked for a layer that does not exist.
        res_B_dims = cached_result_B.get() if active_compare_models.get() else None
        if res_B_dims is not None:
            enc_B = res_B_dims.encoder_model
            if not hasattr(enc_B, "encoder"):
                num_layers = min(num_layers, len(enc_B.h))
                num_heads = min(num_heads, enc_B.h[0].attn.num_heads)
            else:
                num_layers = min(num_layers, len(enc_B.encoder.layer))
                num_heads = min(
                    num_heads,
                    enc_B.encoder.layer[0].attention.self.num_attention_heads)
        current_layer = min(current_layer, num_layers - 1)
        current_head = min(current_head, num_heads - 1)

        tokens_A = res.tokens
        clean_tokens_A = [t.replace("##", "").replace("Ġ", "") for t in tokens_A]
        
        # Get selected tokens A
        try:
            val_A = input.global_selected_tokens()
            selected_tokens_A = json.loads(val_A) if val_A else []
        except Exception: selected_tokens_A = []
        if not selected_tokens_A: 
             try: 
                 t = int(input.global_focus_token())
                 if t >= 0: selected_tokens_A = [t]
             except Exception: pass


        # --- MODEL B DATA (Compare Prompts or Compare Models) ---
        tokens_B = []
        clean_tokens_B = []
        selected_tokens_B = []

        if compare_prompts or compare_models:
            res_B = get_active_result("_B")
            if res_B:
                tokens_B = res_B.tokens
                clean_tokens_B = [t.replace("##", "").replace("Ġ", "") for t in tokens_B]

                # Get selected tokens B
                try:
                    val_B = input.global_selected_tokens_B()
                    selected_tokens_B = json.loads(val_B) if val_B else []
                except Exception: selected_tokens_B = []

        # --- BUILD CHIPS ---
        def build_chips(tokens, selected, prefix="A"):
            chips = []
            for i, token in enumerate(tokens):
                is_active = "active" if i in selected else ""
                chips.append(
                    ui.tags.span(
                        token,
                        class_=f"token-chip {is_active}",
                        **{"data-idx": str(i), "data-prefix": prefix, "onclick": f"handleTokenClick(this, '{prefix}')"}
                    )
                )
            return chips

        chips_A = build_chips(clean_tokens_A, selected_tokens_A, "A")
        chips_B = build_chips(clean_tokens_B, selected_tokens_B, "B") if compare_prompts else []
        
        
        # --- JAVASCRIPT ---
        # Updated to handle prefix (A/B) for independent selection
        slider_js = f"""
        (function() {{
            // Compare-models flag: same text, two models → mirror A selection to B by content
            window._compareModels = {'true' if (compare_models and not compare_prompts) else 'false'};
            // Token lists for content-based matching across models
            window._tokensA = {json.dumps(clean_tokens_A)};
            window._tokensB = {json.dumps(clean_tokens_B)};

            // State for span selections: {{ "A": {{anchor, selected}}, "B": ... }}
            window._spanState = {{
                "A": {{ anchor: null, selected: {json.dumps(selected_tokens_A)} }},
                "B": {{ anchor: null, selected: {json.dumps(selected_tokens_B)} }}
            }};

            // Expose handler globally so inline onclick can find it
            window.handleTokenClick = function(el, prefix) {{
                const idx = parseInt(el.getAttribute('data-idx'));
                const state = window._spanState[prefix];
                const event = window.event;
                
                if (event.shiftKey && state.anchor !== null) {{
                    // Range selection
                    const start = Math.min(state.anchor, idx);
                    const end = Math.max(state.anchor, idx);
                    const span = [];
                    for (let i = start; i <= end; i++) span.push(i);
                    updateSelection(prefix, span);
                }} else {{
                    // Toggle
                    const current = state.selected;
                    const idxInList = current.indexOf(idx);
                    let newSel;
                    
                    if (idxInList > -1) {{
                        newSel = current.filter(i => i !== idx);
                        if (state.anchor === idx) state.anchor = null;
                    }} else {{
                        newSel = current.concat([idx]);
                        state.anchor = idx; 
                    }}
                    updateSelection(prefix, newSel);
                }}
            }};

            function updateSelection(prefix, selectedArray) {{
                window._spanState[prefix].selected = selectedArray;
                
                // Update UI for this prefix
                const chips = document.querySelectorAll(".token-chip[data-prefix='" + prefix + "']");
                chips.forEach(chip => {{
                    const i = parseInt(chip.getAttribute('data-idx'));
                    if (selectedArray.includes(i)) chip.classList.add('active');
                    else chip.classList.remove('active');
                }});

                // SYNC: Update MLM Tokens for the correct model (A or B)
                var selBase = '.maskable-token[data-model="' + prefix + '"], .predicted-word[data-model="' + prefix + '"], .interactive-token[data-model="' + prefix + '"]';
                $(selBase).removeClass('masked-active');
                selectedArray.forEach(i => {{
                     $('[data-index="' + i + '"][data-model="' + prefix + '"]').addClass('masked-active');
                }});
                
                // Send to Shiny
                const inputName = prefix === 'A' ? 'global_selected_tokens' : 'global_selected_tokens_B';
                Shiny.setInputValue(inputName, JSON.stringify(selectedArray), {{priority: 'event'}});

                // Compare-models: mirror A selection to B by matching token content
                // (BERT/GPT-2 tokenize differently, so indices don't align)
                if (window._compareModels && prefix === 'A') {{
                    var mappedB = [];
                    selectedArray.forEach(function(idxA) {{
                        var tok = (window._tokensA || [])[idxA];
                        if (!tok) return;
                        var lo = tok.toLowerCase();
                        for (var j = 0; j < (window._tokensB || []).length; j++) {{
                            if (window._tokensB[j].toLowerCase() === lo && mappedB.indexOf(j) === -1) {{
                                mappedB.push(j);
                                break;
                            }}
                        }}
                    }});
                    window._spanState['B'].selected = mappedB;
                    Shiny.setInputValue('global_selected_tokens_B', JSON.stringify(mappedB), {{priority: 'event'}});
                }}

                // Legacy fallback for A
                if (prefix === 'A') {{
                     Shiny.setInputValue('global_focus_token', selectedArray.length > 0 ? selectedArray[0] : -1, {{priority: 'event'}});
                }}
            }}

            // Debouncers for Sliders (Shared)
            function debounce(func, wait) {{
                let timeout;
                return function(...args) {{
                    const context = this;
                    clearTimeout(timeout);
                    timeout = setTimeout(() => func.apply(context, args), wait);
                }};
            }}
            
            const setLayer = debounce(val => Shiny.setInputValue('global_layer', val, {{priority: 'event'}}), 200);
            const setHead = debounce(val => Shiny.setInputValue('global_head', val, {{priority: 'event'}}), 200);
            const setTopK = debounce(val => Shiny.setInputValue('global_topk', val, {{priority: 'event'}}), 200);

            // Bind Sliders
            const bindSlider = (id, setter, valId) => {{
                const el = document.getElementById(id);
                if (el) el.oninput = function() {{ 
                    document.getElementById(valId).textContent = this.value; 
                    setter(this.value); 
                }};
            }};
            
            bindSlider('layer-slider', setLayer, 'layer-value');
            bindSlider('head-slider', setHead, 'head-value');
            bindSlider('topk-slider', setTopK, 'topk-value');
            
            // Global View Toggle - toggle visual state immediately on click
            // Using onclick (not addEventListener) to prevent multiple handlers on re-render
            const globalBtn = document.getElementById('trigger_global_view');
            if (globalBtn) {{
                globalBtn.onclick = function() {{
                    this.classList.toggle('active');
                }};
            }}

             // Scale Toggle
             const scaleToggle = document.getElementById('scale-toggle');
             if (scaleToggle) {{
                 scaleToggle.onclick = function() {{
                     this.classList.toggle('active');
                     const isFull = this.classList.contains('active');
                     Shiny.setInputValue('global_scale_full', isFull, {{priority: 'event'}});
                 }};
             }}
             
             // Norm Radio with Rollout layers visibility
            const radioGroup = document.getElementById('norm-radio-group');
            const rolloutControl = document.getElementById('rollout-layers-control');
            const rolloutLayersGroup = document.getElementById('rollout-layers-group');

            if (radioGroup) {{
                radioGroup.querySelectorAll('.radio-option').forEach(btn => {{
                    btn.onclick = function() {{
                        radioGroup.querySelectorAll('.radio-option').forEach(b => b.classList.remove('active'));
                        this.classList.add('active');
                        const normValue = this.getAttribute('data-value');
                        Shiny.setInputValue('global_norm', normValue, {{priority: 'event'}});

                        // Show/hide rollout layers control
                        if (rolloutControl) {{
                            if (normValue === 'rollout') {{
                                rolloutControl.classList.add('visible');
                            }} else {{
                                rolloutControl.classList.remove('visible');
                            }}
                        }}
                    }};
                }});
            }}

            // Rollout layers radio buttons
            if (rolloutLayersGroup) {{
                rolloutLayersGroup.querySelectorAll('.radio-option').forEach(btn => {{
                    btn.onclick = function() {{
                        rolloutLayersGroup.querySelectorAll('.radio-option').forEach(b => b.classList.remove('active'));
                        this.classList.add('active');
                        const layersValue = this.getAttribute('data-value');
                        Shiny.setInputValue('global_rollout_layers', layersValue, {{priority: 'event'}});
                    }};
                }});
            }}

            document.querySelector('.content')?.classList.add('has-control-bar');
        }})();
        """
        
        # --- UI LAYOUT ---
        
        token_area_content = []
        
        if compare_prompts:
            # Dual Row Layout
            token_area_content = [
                ui.div(
                    {"class": "token-row-split"},
                    ui.div(
                        {"class": "token-split-item"},
                        ui.span("A", class_="model-label-a"),
                        *chips_A
                    ),
                    ui.div(
                        {"class": "token-split-item item-b"},
                        ui.span("B", class_="model-label-b"),
                        *chips_B
                    )
                )
            ]
        else:
            # Single Row Layout
            token_area_content = [
                ui.div(
                    {"class": "token-sentence"},
                    *chips_A
                )
            ]

        return ui.div(
            {"class": "floating-control-bar"},
            
            # Title
            ui.span("Configurations", class_="bar-title"),
            
            # Controls
            ui.div(
                {"class": "controls-row", "id": "attention-controls-row"},
                
                # --- LEFT GROUP ---
                ui.div(
                    {"class": "att-bar-left"},
                    # Global View 
                    ui.div(
                        {"class": "control-group", "id": "grp-view"},
                        ui.span("View", class_="control-label"),
                        ui.input_action_button("trigger_global_view", "Global", class_="btn-global")
                    ),
                    # Scale Toggle
                    ui.div(
                        {"class": "control-group", "id": "grp-scale"},
                        ui.span("Scale", class_="control-label"),
                        ui.div(
                            {"class": "btn-global active" if current_scale_full else "btn-global", "id": "scale-toggle", "style": "width: 40px; cursor: pointer; position: relative;", "title": "Applies to ATTENTION METRICS only. Toggle ON (Pink) to use absolute [0, 1] scale. Toggle OFF (Grey) to use original scale."},
                            ui.span("Full", style="font-size: 8px;")
                        )
                    ),
                    # Layer
                    ui.div(
                        {"class": "control-group", "id": "grp-layer"},
                        ui.span("Layer", class_="control-label"),
                        ui.div(
                            {"class": "slider-container"},
                            ui.tags.span(str(current_layer), id="layer-value", class_="slider-value"),
                            ui.tags.input(type="range", id="layer-slider", min="0", max=str(num_layers - 1), value=str(current_layer), step="1")
                        )
                    ),
                    # Head
                    ui.div(
                        {"class": "control-group", "id": "grp-head"},
                        ui.span("Head", class_="control-label"),
                        ui.div(
                            {"class": "slider-container"},
                            ui.tags.span(str(current_head), id="head-value", class_="slider-value"),
                            ui.tags.input(type="range", id="head-slider", min="0", max=str(num_heads - 1), value=str(current_head), step="1")
                        )
                    )
                ),
                
                # --- CENTER GROUP ---
                ui.div(
                    {"id": "att-tokens-row"},
                    *token_area_content
                ),
                
                # --- RIGHT GROUP ---
                ui.div(
                    {"class": "att-bar-right"},
                    # Norm 
                    ui.div(
                        {"class": "control-group norm-control-group", "id": "grp-norm"},
                        ui.span("Norm", class_="control-label"),
                        ui.div(
                            {"class": "norm-control-wrapper"},
                            ui.div(
                                {"class": "radio-group", "id": "norm-radio-group"},
                                ui.span("Raw", class_=("radio-option active" if current_norm == "raw" else "radio-option"), title="Direct attention from softmax. Each query (row) distributes 100% of its attention.", **{"data-value": "raw"}),
                                ui.span("Col", class_=("radio-option active" if current_norm == "col" else "radio-option"), title="Normalized by keys (columns). Shows which tokens are most attended to overall.", **{"data-value": "col"}),
                                ui.span("Rollout", class_=("radio-option active" if current_norm == "rollout" else "radio-option"), title="Accumulated attention flow through all layers up to current, accounting for residual connections.", **{"data-value": "rollout"}),
                            ),
                            ui.div(
                                {"class": "rollout-layers-control visible" if current_norm == "rollout" else "rollout-layers-control", "id": "rollout-layers-control"},
                                ui.div(
                                    {"class": "radio-group", "id": "rollout-layers-group"},
                                    ui.span("0→L", class_=("radio-option active" if current_rollout_layers == "current" else "radio-option"), title="Rollout from layer 0 to the currently selected layer", **{"data-value": "current"}),
                                    ui.span("All", class_=("radio-option active" if current_rollout_layers == "all" else "radio-option"), title="Rollout across all layers (0 to max layer)", **{"data-value": "all"}),
                                )
                            )
                        )
                    ),
                    # Top-K
                    ui.div(
                        {"class": "control-group", "id": "grp-topk"},
                        ui.span("Top-K", class_="control-label"),
                        ui.div(
                            {"class": "slider-container"},
                            ui.tags.span(str(current_topk), id="topk-value", class_="slider-value"),
                            ui.tags.input(type="range", id="topk-slider", min="1", max="20", value=str(current_topk), step="1")
                        )
                    )
                )
            ),
            
            # Script
            ui.tags.script(slider_js)
        )



    @output
    @render.ui
    def static_preview_text():
        """Shows just the input text in quotes before generation. Hidden after."""
        # Hide if results exist (dashboard will show its own preview)
        if cached_result.get():
            return None
        
        # Restore live preview (Safe now that dashboard is isolated)
        t = input.text_input().strip()
        if t:
            return ui.HTML(f'<div style="font-family:monospace;color:#6b7280;font-size:14px;">"{_html.escape(t)}"</div>')
        else:
            return ui.HTML('<div style="color:#9ca3af;font-size:12px;">Type a sentence above and click Generate All.</div>')

    @output
    @render.ui
    def static_preview_text_compare_a():
        """Static preview for Model A in compare mode. Hidden after generation."""
        # Only show if not generated AND we are in step A or just starting
        if cached_result.get():
             return None
             
        step = prompt_entry_step.get()
        # If we are in Step B, hide A's preview (user requested only show the current one)
        if step == "B":
            return None
            
        t = input.text_input().strip()
        if t:
            return ui.HTML(f'<div style="font-family:monospace;color:#3b82f6;font-size:14px;">"{_html.escape(t)}"</div>')
        else:
            return ui.HTML('<div style="color:#9ca3af;font-size:12px;">Type a sentence and click Go to Prompt B.</div>')

    @output
    @render.ui
    def static_preview_text_compare_b():
        """Static preview for Model B in compare mode. Hidden after generation."""
        # If we are in STEP B (Editing), we MUST show the preview, regardless of cached_result
        step = prompt_entry_step.get()
        
        if step != "B":
             return None

        # Check cached_result only if we were NOT editing (but we are, so skip check)
        # if cached_result.get(): return None 
        
        try: t = input.text_input_B().strip()
        except Exception: t = ""

        if t:
            return ui.HTML(f'<div style="font-family:monospace;color:#ff5ca9;font-size:14px;">"{_html.escape(t)}"</div>')
        else:
            return ui.HTML('<div style="color:#9ca3af;font-size:12px;">Type a sentence and click Generate All.</div>')

    def get_preview_text_view(res, text_input, model_suffix="", footer_html=""):
        t = text_input.strip() if text_input else ""
        
        # Determine colors based on model suffix
        color_rgb = "59, 130, 246"  # Blue (Default/Model A)
        color_hex = "#3b82f6"
        if model_suffix == "_B":
            color_rgb = "255, 92, 169" # Pink (Model B)
            color_hex = "#ff5ca9"

        if not res:
            return ui.HTML(f'<div style="font-family:monospace;color:#6b7280;font-size:14px; min-height: 48px; display: flex; align-items: center;">"{_html.escape(t)}"</div>' if t else f'<div style="color:#9ca3af;font-size:12px; min-height: 48px; display: flex; align-items: center;">Model {model_suffix.replace("_", "") or "A"} not loaded.</div>')
            
        tokens, attentions = res.tokens, res.attentions
        if attentions is None or len(attentions) == 0:
            return ui.HTML('<div style="color:#9ca3af;font-size:12px;">No attention data available.</div>')
            
        att_layers = [layer[0].cpu().numpy() for layer in attentions]
        att_avg = np.mean(att_layers, axis=(0, 1))
        attention_received = att_avg.sum(axis=0)
        att_received_norm = (attention_received - attention_received.min()) / (attention_received.max() - attention_received.min() + 1e-10)
        
        token_html = []
        for i, (tok, att_recv, recv_norm) in enumerate(zip(tokens, attention_received, att_received_norm)):
            clean_tok = _html.escape(tok.replace("##", "").replace("Ġ", ""))
            # GPT-2 lowercase for display if aggregated? No, visualization handles it.
            # Just keep clean logic.

            opacity = 0.2 + (recv_norm * 0.6)
            bg_color = f"rgba({color_rgb}, {opacity})"
            tooltip = f"Token: {clean_tok}&#10;Attention Received: {att_recv:.3f}"
            token_html.append(f'<span class="token-viz" style="background:{bg_color};" title="{tooltip}">{clean_tok}</span>')
            
        html = '<div class="token-viz-container">' + ''.join(token_html) + '</div>'
        
        legend_html = f'''
        <div style="display:flex; justify-content:space-between; margin-top:8px; align-items:center;">
            <div style="display:flex;gap:12px;font-size:9px;color:#6b7280;align-items:center;">
                <div style="display:flex;align-items:center;gap:4px;">
                    <div style="width:10px;height:10px;background:rgba({color_rgb},0.8);border-radius:2px;"></div><span>High Attention</span>
                </div>
                <div style="display:flex;align-items:center;gap:4px;">
                    <div style="width:10px;height:10px;background:rgba({color_rgb},0.2);border-radius:2px;"></div><span>Low Attention</span>
                </div>
            </div>
            <div style="font-size:9px;">
                {footer_html}
            </div>
        </div>
        '''
        return ui.HTML(html + legend_html)

    @output
    @render.ui
    def preview_text():
        res = get_active_result()
        # Fallback to cached_text_A if no result yet (loading state)
        if res:
            tokens = res.tokens
            tokenizer = res.tokenizer
            encoder_model = res.encoder_model
            text_used = tokenizer.convert_tokens_to_string(tokens)
            is_gpt2 = not hasattr(encoder_model, "encoder")
        else:
            text_used = cached_text_A.get()
            is_gpt2 = False # Default or detect from sidebar? 
            # Actually get_preview_text_view handles the display nicely without is_gpt2
            
        # Detect GPT-2 (has 'h' attribute, not 'encoder') and add note about Ġ removal
        footer = ""
        if res and not hasattr(res.encoder_model, "encoder"):  # GPT-2
            footer = '<span style="color:#94a3b8;">Ġ (space token) removed for visualization</span>'
        return get_preview_text_view(res, text_used, "", footer)

    @output
    @render.ui
    def preview_text_B():
        res = get_active_result("_B")
        # Fallback to cached_text_B if no result yet (loading state)
        if res:
            tokens = res.tokens
            tokenizer = res.tokenizer
            encoder_model = res.encoder_model
            text_used = tokenizer.convert_tokens_to_string(tokens)
        else:
            text_used = cached_text_B.get()
            
        footer = ""
        if res and not hasattr(res.encoder_model, "encoder"):  # GPT-2
            footer = '<span style="color:#94a3b8;">Ġ (space token) removed for visualization</span>'
        return get_preview_text_view(res, text_used, "_B", footer)


    # --- Helper for Renderers to get Aggregated Data ---
    def get_active_result(suffix=""):
        res = cached_result.get() if suffix == "" else cached_result_B.get()
        if not res: return None
        
        use_word_level = False
        try:
            # Use snapshotted compare_mode if needed (though wl is usually header-based)
            cm = active_compare_models.get()
            wl = input.word_level_toggle()
            # Allow word level in single mode too if enabled
            if wl:
                use_word_level = True
        except Exception as e:
            _logger.debug("Suppressed: %s", e)
            pass
            
        if use_word_level:
            from ..utils import aggregate_data_to_words
            res = aggregate_data_to_words(res, filter_special=True)
            
        return res

    @output
    @render.ui
    def visualization_options_container():
        return None

    @output
    @render.ui
    def render_embedding_table():
        res = get_active_result()
        if not res: return None
        try: top_k = int(input.global_topk())
        except Exception: top_k = 3
        return get_embedding_table(res, top_k=top_k)

    @output
    @render.ui
    def render_segment_table():
        res = get_active_result()
        if not res: return None
        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4("Segment Embeddings"),
            ui.p("Encodes sentence membership using binary embeddings (Segment A or Segment B), enabling BERT to distinguish between tokens from different sentences. Essential for sentence-pair tasks such as Natural Language Inference, Question Answering, and Next Sentence Prediction.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_segment_embedding_view(res)
        )

    @output
    @render.ui
    def render_posenc_table():
        res = get_active_result()
        if not res: return None
        try: top_k = int(input.global_topk())
        except Exception: top_k = 3
        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4("Positional Embeddings"),
            ui.p("Injects absolute position information into each token representation using learned embeddings. Without positional encoding, Transformers would be permutation-invariant-unable to distinguish word order. Both BERT and GPT-2 use learned (not sinusoidal) position embeddings.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_posenc_table(res, top_k=top_k)
        )

    @output
    @render.ui
    def render_sum_layernorm():
        res = get_active_result()
        if not res: return None
        encoder_model = res.encoder_model
        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4("Sum & Layer Normalization"),
            ui.p("Computes the element-wise sum of token, positional, and segment embeddings (where applicable). BERT then applies Layer Normalization before the first Transformer block; GPT-2 (pre-LN) does not normalize here; it applies LayerNorm inside each block (ln_1).", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_sum_layernorm_view(res, encoder_model)
        )

    @output
    @render.ui
    def render_qkv_table():
        res = get_active_result()
        if not res: return None
        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: top_k = int(input.global_topk())
        except Exception: top_k = 3

        # Get normalization mode for the alignment view
        norm_mode = global_norm_mode.get()

        # Check if global mode is active
        use_global = global_metrics_mode.get() == "all"

        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4("Q/K/V Projections"),
            ui.p("Transforms input hidden states into Query, Key, and Value representations through learned linear projections (Q=XW_Q, K=XW_K, V=XW_V). Queries encode 'what information to look for', Keys encode 'what information is available', and Values contain 'the information to aggregate'.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_qkv_table(res, layer_idx, top_k=top_k, norm_mode=norm_mode, use_global=use_global)
        )

    @output
    @render.ui
    def render_scaled_attention_dashboard():
        res = get_active_result()
        if not res: return None
        
        # Use global_selected_tokens for span support
        selected_indices = []
        try:
            val = input.global_selected_tokens()
            if val:
                selected_indices = json.loads(val)
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass
            
        # Fallback
        if not selected_indices:
            try:
                global_token = int(input.global_focus_token())
                if global_token >= 0:
                    selected_indices = [global_token]
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
                pass
        
        focus_indices = selected_indices if selected_indices else [0]

        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0
        try: top_k = int(input.global_topk())
        except Exception: top_k = 3

        # Get normalization mode
        norm_mode = global_norm_mode.get()
        use_global = global_metrics_mode.get() == "all"

        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            viz_header(
                numbered("attn.scaled", "Scaled Dot-Product Attention"),
                "Per-token breakdown of Q·K scoring and softmax weighting for the selected query position.",
                """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Scaled Dot-Product Attention</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Shows how attention scores are computed between token pairs, determining which tokens influence each other's representations.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> <code style='font-size:10px;background:rgba(255,255,255,0.1);padding:2px 6px;border-radius:4px'>softmax(QK<sup>T</sup>/√d<sub>k</sub>)</code> - scaling prevents gradient saturation</p>

                <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                    <strong style='color:#8b5cf6;font-size:11px'>Score Interpretation:</strong>
                    <div style='display:flex;justify-content:space-between;margin-top:6px;font-size:11px'>
                        <span style='color:#22c55e'>● High: Strong Q·K match</span>
                        <span style='color:#eab308'>● Med: Partial</span>
                        <span style='color:#ef4444'>● Low: Weak</span>
                    </div>
                </div>

                <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                    ⚠️ High score ≠ high influence (Value magnitudes matter)
                </p>
                """,
                subtitle=f"(Layer {layer_idx} · Head {head_idx})",
                show_calc_title=False,
                controls=[
                    ui.download_button("export_attention_metrics_dashboard", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px;")
                ]
            ),
            get_scaled_attention_view(res, layer_idx, head_idx, focus_indices, top_k=top_k, norm_mode=norm_mode, use_global=use_global)
        )

    @output
    @render.ui
    def render_scaled_attention():
        """Scaled Dot-Product Attention for non-compare mode (Advanced view in single model mode)."""
        res = get_active_result()
        if not res: return None

        # Use global_selected_tokens for span support
        selected_indices = []
        try:
            val = input.global_selected_tokens()
            if val:
                selected_indices = json.loads(val)
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

        # Fallback
        if not selected_indices:
            try:
                global_token = int(input.global_focus_token())
                if global_token >= 0:
                    selected_indices = [global_token]
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
                pass

        focus_indices = selected_indices if selected_indices else [0]

        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0
        try: top_k = int(input.global_topk())
        except Exception: top_k = 3

        # Get normalization mode
        norm_mode = global_norm_mode.get()
        use_global = global_metrics_mode.get() == "all"

        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            viz_header(
                numbered("attn.scaled", "Scaled Dot-Product Attention"),
                "Per-token breakdown of Q·K scoring and softmax weighting for the selected query position.",
                """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Scaled Dot-Product Attention</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Shows how attention scores are computed between token pairs, determining which tokens influence each other's representations.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> <code style='font-size:10px;background:rgba(255,255,255,0.1);padding:2px 6px;border-radius:4px'>softmax(QK<sup>T</sup>/√d<sub>k</sub>)</code> - scaling prevents gradient saturation</p>

                <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                    <strong style='color:#8b5cf6;font-size:11px'>Score Interpretation:</strong>
                    <div style='display:flex;justify-content:space-between;margin-top:6px;font-size:11px'>
                        <span style='color:#22c55e'>● High: Strong Q·K match</span>
                        <span style='color:#eab308'>● Med: Partial</span>
                        <span style='color:#ef4444'>● Low: Weak</span>
                    </div>
                </div>

                <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                    ⚠️ High score ≠ high influence (Value magnitudes matter)
                </p>
                """,
                subtitle=f"(Layer {layer_idx} · Head {head_idx})",
                show_calc_title=False,
                controls=[
                    ui.download_button("export_scaled_attention", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px;")
                ]
            ),
            get_scaled_attention_view(res, layer_idx, head_idx, focus_indices, top_k=top_k, norm_mode=norm_mode, use_global=use_global)
        )

    @output
    @render.ui
    def render_ffn():
        res = get_active_result()
        if not res: return None
        try: layer = int(input.global_layer())
        except Exception: layer = 0
        return ui.div(
            {"class": "card", "style": "height: 100%;"}, 
            ui.h4("Feed-Forward Network"),
            ui.p("Position-wise two-layer MLP applied independently to each token: FFN(x) = GELU(xW₁+b₁)W₂+b₂. The intermediate dimension expands to 4× the hidden size, creating a bottleneck architecture believed to store factual knowledge learned during pre-training.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_ffn_view(res, layer)
        )

    @output
    @render.ui
    def render_add_norm():
        res = get_active_result()
        if not res: return None
        try: layer = int(input.global_layer())
        except Exception: layer = 0
        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4("Add & Norm"),
            ui.p("Applies residual connection (x + Sublayer(x)) followed by Layer Normalization. Residual connections enable gradient flow through deep networks; normalization stabilizes activations across layers. Applied after both attention and FFN sublayers.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_add_norm_view(res, layer)
        )

    @output
    @render.ui
    def render_add_norm_post_ffn():
        res = get_active_result()
        if not res: return None
        try: layer = int(input.global_layer())
        except Exception: layer = 0
        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4("Add & Norm (Post-FFN)"),
            ui.p("Second residual connection and Layer Normalization within the Transformer block, applied after the Feed-Forward Network. Completes the standard Transformer block architecture: Attention → Add&Norm → FFN → Add&Norm.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_add_norm_post_ffn_view(res, layer)
        )

    @output
    @render.ui
    def render_layer_output():
        res = get_active_result()
        if not res: return None
        encoder_model = res.encoder_model
        if hasattr(encoder_model, "encoder"): # BERT
            num_layers = len(encoder_model.encoder.layer)
        else: # GPT-2
            num_layers = len(encoder_model.h)
        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4(numbered("attn.hidden_states", "Hidden States")),
            ui.p("Contextualized vector representations output by each Transformer layer. Unlike static embeddings, these encode both the token's original meaning and information aggregated from other positions through attention. Early layers capture syntax; deeper layers encode abstract semantics.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_layer_output_view(res, num_layers - 1)
        )

    @output
    @render.ui
    def render_mlm_predictions():
        res = get_active_result()
        if not res: return None

        # JS for Interactive Masking
        js_script = ui.HTML("""
        <script>
        function toggleMask(index, modelPrefix) {
            // SYNC: Trigger Floating Bar Click (Source of Truth)
            // Use the modelPrefix to target the correct floating bar chips
            modelPrefix = modelPrefix || 'A';
            const chip = document.querySelector('.token-chip[data-idx="' + index + '"][data-prefix="' + modelPrefix + '"]');
            if (chip) {
                chip.click();
            } else {
               // Fallback if bar not loaded? Just toggle locally for the correct model.
               $('[data-index="' + index + '"][data-model="' + modelPrefix + '"]').toggleClass('masked-active');
            }
        }

        $(document).on('click', '#run_custom_mask', function() {
            var indices = [];
            // Get indices only from Model A tokens
            $('.maskable-token[data-model="A"].masked-active').each(function() {
                indices.push(parseInt($(this).attr('data-index')));
            });
            Shiny.setInputValue('manual_mask_indices', indices, {priority: 'event'});
        });

        $(document).on('click', '#run_custom_mask_B', function() {
            var indices = [];
            // Get indices only from Model B tokens
            $('.maskable-token[data-model="B"].masked-active').each(function() {
                indices.push(parseInt($(this).attr('data-index')));
            });
            Shiny.setInputValue('manual_mask_indices_B', indices, {priority: 'event'});
        });
        </script>
        <style>
        .maskable-token {
            display: inline-block;
            margin: 2px;
            padding: 4px 8px;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.15s;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            
            /* Match Sentence Preview Style (.token-viz) */
            font-family: 'JetBrains Mono', monospace;
            font-size: 13px;
        }
        .maskable-token:hover {
            transform: translateY(-1px);
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            z-index: 10;
            border-color: #3b82f6;
        }
        .maskable-token.masked-active {
            background: #fee2e2; /* Light red */
            border-color: #ef4444;
            color: transparent; /* Hide original text visually */
            position: relative;
        }
        .maskable-token.masked-active::after {
            content: "[MASK]";
            color: #b91c1c; /* Red text for mask */
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            font-size: 10px;
            font-weight: bold;
            pointer-events: none;
        }
        
        /* Predicted Sentence Tokens - Sync Style */
        .predicted-word {
            display: inline-block;
            cursor: pointer;
            border-radius: 4px;
            padding: 0 4px; /* Slightly more padding */
            transition: all 0.2s ease;
            position: relative;
            
            /* Inactive state: Prediction is ignored/inactive */
            color: #7c3aed;
            opacity: 0.4;
            filter: grayscale(80%);
            border: 1px solid transparent;
        }
        
        /* Interactive tokens (Original words) */
        .interactive-token {
             display: inline-block;
             margin: 0 2px;
             padding: 0 4px;
             border-radius: 4px;
             cursor: pointer;
             transition: all 0.15s;
             border: 1px solid transparent;
             /* Match default text style but clickable */
        }
        .interactive-token:hover, .predicted-word:hover {
            background: #f1f5f9;
        }

        /* Active State logic */
        
        /* 1. Interactive Token (Original) -> Creates Mask */
        .interactive-token.masked-active {
            background: #fee2e2;
            border-color: #ef4444;
            color: transparent;
            position: relative;
            border: 1px solid #ef4444;
            min-width: 40px; /* Ensure width for [MASK] */
        }
        .interactive-token.masked-active::after {
            content: "[MASK]";
            color: #b91c1c;
            position: absolute;
            top: 50%; left: 50%;
            transform: translate(-50%, -50%);
            font-size: 10px; font-weight: bold;
            pointer-events: none;
        }

        /* 2. Predicted Token (Result) -> HIGHLIGHTS Prediction */
        .predicted-word.masked-active {
            /* Active = We want to SEE the prediction */
            opacity: 1;
            filter: none;
            background: rgba(124, 58, 237, 0.1); 
            color: #7c3aed !important; 
            border: 1px solid rgba(124, 58, 237, 0.3);
            font-weight: 700;
        }
        
        .predicted-word.masked-active::after {
            content: none !important; /* Do NOT show [MASK] */
        }

        /* Toggle Switch Styling */
        .form-check-input:checked {
            background-color: #7c3aed;
            border-color: #7c3aed;
        }
        .form-check-input:focus {
            box-shadow: 0 0 0 0.25rem rgba(124, 58, 237, 0.25);
            border-color: #8b5cf6;
        }
        /* Interactive Label Font Fix */
        .form-check-label {
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
            font-size: 13px;
            font-weight: 500;
            color: #475569;
        }
        
        .mask-selector-container {
            border-bottom: 1px solid #e2e8f0;
            padding-bottom: 12px;
            margin-bottom: 12px;
        }
        .mask-selector-label {
            font-size: 11px;
            font-weight: 600;
            color: #64748b;
            margin-bottom: 8px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .btn-secondary-sm {
            background: white;
            border: 1px solid #cbd5e1;
            color: #475569;
            padding: 4px 12px;
            border-radius: 4px;
            font-size: 11px;
            cursor: pointer;
            font-family: 'Inter', sans-serif;
            font-weight: 500;
        }
        .btn-secondary-sm:hover {
            background: #f1f5f9;
            border-color: #94a3b8;
        }
        /* Predicted Sentence Styles */
        .predicted-sentence-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 3px solid #7c3aed; /* Violet accent */
            border-radius: 6px;
            padding: 16px;
            margin-bottom: 20px;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
            text-align: left;
            position: relative;
        }
        .predicted-sentence-card::before {
            display: none;
        }
        .predicted-label {
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.5px;
            color: #64748b;
            margin-bottom: 8px;
            text-transform: uppercase;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .predicted-text {
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
            font-size: 16px;
            color: #1e293b;
            line-height: 1.5;
            font-weight: 400;
        }
        .predicted-word {
            color: #7c3aed;
            font-weight: 600;
            background: rgba(124, 58, 237, 0.05);
            padding: 1px 4px;
            border-radius: 4px;
            border-bottom: 1px solid rgba(124, 58, 237, 0.3);
            transition: all 0.2s ease;
        }
        .predicted-word:hover {
            background: rgba(124, 58, 237, 0.1);
            border-bottom-color: rgba(124, 58, 237, 0.6);
        }
        .empty-state-message {
            padding: 40px 20px;
            text-align: center;
            color: #64748b;
            font-style: italic;
            background: #f8fafc;
            border-radius: 12px;
            border: 2px dashed #e2e8f0;
            margin: 10px 0;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
        }
        </style>
        """)

        # Determine if we should show predictions based on the ACTUAL loaded model
        encoder_model_local = res.encoder_model
        model_family = ui_model_type(encoder_model_local)

        # Reconstruct text from tokenizer
        tokens = res.tokens
        tokenizer = res.tokenizer
        text = tokenizer.convert_tokens_to_string(tokens)
        try: top_k = int(input.global_topk())
        except Exception: top_k = 3
        
        # Interactive Mode Logic (BERT only)
        manual_mode = False
        custom_mask_indices = None
        
        controls = []

        if model_family == "gpt2":
            use_mlm = True
            title = "Next Token Predictions (Causal)"
            desc = "Shows GPT-2's autoregressive next-token probability distribution, predicting what token is most likely to follow the sequence based solely on preceding (left) context."
            
            tooltip = """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Next Token Predictions (Causal) (GPT-2)</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Displays the model's probabilistic forecast for the *next* token in the sequence, based on all preceding tokens.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> Standard causal language modeling: P(token_t | token_1...token_{t-1}). The model outputs a probability distribution over the vocabulary; top-k candidates shown.</p>
                <p style='margin:0'><strong style='color:#3b82f6'>Limitation:</strong> Purely statistical prediction based on training data; "plausible" continuations may not be factually correct or logically consistent.</p>
            """
        elif model_family == "reranker":
            use_mlm = True
            title = "Query-Passage Relevance Score"
            desc = "Shows the reranker's raw relevance logit for the complete query-passage pair. Higher scores indicate that the passage is considered more relevant to the query."
            tooltip = """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Query-Passage Relevance Score (Reranker)</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> A single score measuring how relevant the passage is to the query after both are processed jointly by the cross-encoder.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> The final [CLS] representation is pooled and passed through the trained classification head to produce one relevance logit.</p>
                <p style='margin:0'><strong style='color:#3b82f6'>Interpretation:</strong> Higher means more relevant. The value is a raw logit, not a probability, and is most useful for comparing candidate passages scored by the same model.</p>
            """
        else:
            use_mlm = True # Always show
            
            # Interactive Mode Toggle
            try: manual_mode = input.mlm_interactive_mode()
            except Exception: manual_mode = False
            
            if manual_mode:
                try: custom_mask_indices = input.manual_mask_indices()
                except Exception: custom_mask_indices = None
            
            # Custom Toggle Button for Interactive Mode (Style: Norm/Similarity)
            # User wants "Toggle Masks" text, pink style like Norm buttons.
            # We use radio-group styling for consistency.
            active_class = "active" if manual_mode else ""
            button_label = "Go back" if manual_mode else "Toggle Masks"
            
            # Inject CSS for the button to ensure it looks correct even if classes are missing
            button_style = """
            <style>
            .toggle-masks-btn {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                padding: 4px 12px;
                background: #f1f5f9;
                color: #64748b;
                border-radius: 6px;
                font-size: 11px;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.2s;
                border: 1px solid transparent;
                user-select: none;
            }
            .toggle-masks-btn:hover {
                background: #e2e8f0;
                color: #334155;
            }
            .toggle-masks-btn.active {
                background: #ff5ca9; /* Pink */
                color: white;
                box-shadow: 0 2px 6px rgba(255, 92, 169, 0.3);
            }
            .toggle-masks-btn.active:hover {
                background: #f43f8e;
            }
            </style>
            """
            
            controls.append(ui.HTML(f"""
            {button_style}
            <div class='control-group' style='display:flex; align-items:center;'>
                <div class='radio-group'>
                    <span class='toggle-masks-btn {active_class}' 
                          onclick="Shiny.setInputValue('mlm_interactive_mode', !{str(manual_mode).lower()}, {{priority: 'event'}});">
                        {button_label}
                    </span>
                </div>
            </div>
            """))

            # Add tooltip to title for BERT
            tooltip = """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Masked Token Predictions (MLM) (BERT)</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Reveals BERT's predictions when each token is masked, showing what the model considers plausible given bidirectional context.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> Each token is iteratively masked; the model predicts the most likely original using context from both left and right. Top-k predictions with probabilities are displayed.</p>
                <p style='margin:0'><strong style='color:#3b82f6'>Limitation:</strong> Predictions reflect training data statistics-high confidence in stereotypical associations may indicate learned biases rather than linguistic understanding.</p>
            """
            
            title = "Masked Token Predictions (MLM)"
            desc = "Demonstrates BERT's bidirectional language understanding by iteratively masking each token and predicting the most likely original based on full surrounding context from both directions."

        return ui.div(
            {"class": "card card-compact-height", "style": "height: 100%;"},
            js_script,
            viz_header(numbered("attn.mlm", title), desc, tooltip, controls=controls),
            get_output_probabilities(res, use_mlm, text, top_k=top_k, manual_mode=manual_mode, custom_mask_indices=custom_mask_indices,
                                     candidates=_peer_candidates(""))
        )

    @output
    @render.ui
    def render_radar_dashboard():
        res = get_active_result()
        if not res: return None
        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0
        try: mode = input.radar_mode()
        except Exception: mode = "single"

        return ui.div(
            {"class": "card card-compact-height", "style": "height: 100%;"},
            viz_header(
                numbered("attn.head_spec", "Head Specialization"),
                "Radar chart profiling this head's attention distribution across 7 linguistic dimensions.",
                """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Head Specialization</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Profiles what linguistic patterns each attention head focuses on-an approximation of functional specialization, not ground truth.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> Attention mass aggregated by token category using POS tagging.</p>

                <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                    <strong style='color:#8b5cf6;font-size:11px'>7 Dimensions:</strong>
                    <div style='display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-top:6px;font-size:10px'>
                        <span style='color:#3b82f6'>● Syntax</span>
                        <span style='color:#22c55e'>● Semantics</span>
                        <span style='color:#f59e0b'>● CLS Focus</span>
                        <span style='color:#8b5cf6'>● Punctuation</span>
                        <span style='color:#ef4444'>● Entities</span>
                        <span style='color:#06b6d4'>● Long-range</span>
                        <span style='color:#ec4899'>● Self-attention</span>
                    </div>
                </div>

                <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                    ⚠️ POS-based heuristic - may miss non-linguistic patterns
                </p>
                """,
                show_calc_title=False,
                controls=[
                    ui.download_button("export_head_spec_unique", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px; display: inline-flex; align-items: center; justify-content: center;"),
                    ui.tags.button(
                        "PNG",
                        onclick=f"downloadPlotlyPNG('radar-chart-container', 'head_specialization_L{layer_idx}_H{head_idx}')" if mode == "single" else "downloadPlotlyPNG('radar-chart-container', 'head_specialization_all')",
                        style="padding: 2px 8px; font-size: 10px; height: 24px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 4px; cursor: pointer;"
                    )
                ]
            ),
            ui.div({"id": "radar-chart-container"}, head_specialization_radar(res, layer_idx, head_idx, mode))
        )

    @output
    @render.ui
    def render_global_metrics():
        res = get_active_result()
        if not res: return None
        
        # Check if we should use all layers/heads or specific selection
        use_all = global_metrics_mode.get() == "all"
        
        if use_all:
            layer_idx = None
            head_idx = None
            subtitle = "All Layers · All Heads"
        else:
            try: layer_idx = int(input.global_layer())
            except Exception: layer_idx = 0
            try: head_idx = int(input.global_head())
            except Exception: head_idx = 0
            subtitle = f"Layer {layer_idx} · Head {head_idx}"
        
        # Get Scale
        try: use_full_scale = input.global_scale_full()
        except Exception: use_full_scale = False

        # Get normalization mode
        norm_mode = global_norm_mode.get()

        return ui.div(
            {"class": "card"},
            viz_header(numbered("attn.metrics", "Attention Metrics"), "Summary statistics for the selected head's attention distribution, or global aggregate across all heads.",
                               """
                               <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Attention Metrics</strong>
                               <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Quantitative measures characterizing attention behavior-descriptive statistics, not quality judgments.</p>

                               <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                                   <strong style='color:#8b5cf6;font-size:11px'>Key Metrics:</strong>
                                   <div style='display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-top:6px;font-size:10px'>
                                       <span style='color:#22c55e'>● Confidence: max weight</span>
                                       <span style='color:#3b82f6'>● Focus: entropy</span>
                                       <span style='color:#f59e0b'>● Sparsity: % zeros</span>
                                       <span style='color:#8b5cf6'>● Balance: distribution</span>
                                   </div>
                               </div>

                               <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                                   ⚠️ Describes shape, not whether attention is "correct"
                               </p>
                               """,
                               subtitle=subtitle,
                               show_calc_title=False,
                               controls=[
                                   ui.download_button("export_attention_metrics_single", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px;")
                               ]),
            ui.div({"id": "metrics-chart-container"}, get_metrics_display(res, layer_idx=layer_idx, head_idx=head_idx, use_full_scale=use_full_scale, baseline_stats=baseline_stats.get(), norm_mode=norm_mode))
        )

    def dashboard_layout_helper(is_gpt2, num_layers, num_heads, clean_tokens, suffix=""):
        # Helper to generate choices dict
        def get_choices(items):
            return {str(i): f"{i}: {t}" for i, t in enumerate(items)}

        # --- Get View Mode (Snapshotted) ---
        view_mode = active_view_mode.get()
        is_advanced = view_mode == "advanced"

        # --- Word-Level Aggregation Logic ---
        res = get_active_result() if suffix == "" else get_active_result("_B")

        # Check if we should aggregate
        use_word_level = False
        try:
            # Note: wl is live because it's in the card header
            cm = active_compare_models.get()
            wl = input.word_level_toggle()
            # Allow word level in single mode too if enabled
            if wl:
                use_word_level = True
        except Exception as e:
            _logger.debug("Suppressed: %s", e)
            pass
        from ..utils import aggregate_data_to_words
        if use_word_level and res:
            res = aggregate_data_to_words(res, filter_special=True)
            if res:
                 tokens = res.tokens
                 clean_tokens = tokens

        # Legend for Tokenization Mode
        tokenization_legend = ""
        if use_word_level:
            tokenization_legend = ui.div(
                {"class": "tokenization-legend", "style": "font-size: 10px; color: #6b7280; margin-bottom: 8px; font-style: italic; background: #f3f4f6; padding: 4px 8px; border-radius: 4px; display: inline-block;"},
                "Tokenization: Word-Level (Aggregated). Rows are re-normalised "
                "after excluding special tokens: [CLS]/[SEP] often absorb a "
                "large share of raw attention (Clark et al., 2019), so "
                "word-to-word weights here look stronger than in the raw "
                "sub-token view."
            )

        # --- PANEL DEFINITIONS ---

        # 1. OVERVIEW PANEL (Preview, Predictions, Global Metrics, Radar, [Advanced: Hidden States])
        def create_overview_panel():
            if not is_advanced:
                row1 = ui.layout_columns(
                     ui.output_ui(f"render_mlm_predictions{suffix}"),
                     ui.output_ui(f"render_radar_view{suffix}"),
                     col_widths=[6, 6]
                )
                row2 = ui.layout_columns(
                     ui.output_ui(f"render_global_metrics{suffix}"),
                     col_widths=[12]
                )
                return ui.div(row1, row2)
            else:
                row1 = ui.layout_columns(
                    ui.output_ui(f"render_mlm_predictions{suffix}"),
                    ui.output_ui(f"render_radar_view{suffix}"),
                    col_widths=[6, 6]
                )
                row2 = ui.layout_columns(
                     ui.output_ui(f"render_global_metrics{suffix}"),
                     col_widths=[12]
                )
                row3 = ui.layout_columns(
                        ui.output_ui(f"render_layer_output{suffix}"),
                        col_widths=[12]
                )
                return ui.div(row1, row2, row3)

        # 2. EXPLORE ATTENTION PANEL
        def create_explore_panel():
            row1 = ui.layout_columns(
                ui.output_ui(f"attention_map{suffix}"),
                ui.output_ui(f"attention_flow{suffix}"),
                col_widths=[6, 6]
            )
            row2 = ui.layout_columns(
                ui.output_ui(f"render_tree_view{suffix}"),
                col_widths=[12]
            )
            input_list = [row1, row2]
            if suffix == "":
                input_list.append(ui.output_ui("isa_row_dynamic"))
            else:
                input_list.append(ui.output_ui(f"isa_scatter{suffix}"))
            if is_advanced:
                row_advanced = ui.layout_columns(
                    ui.output_ui(f"render_scaled_attention{suffix}"),
                    col_widths=[12]
                )
                input_list.append(ui.div(style="margin-top: 26px;"))
                input_list.append(row_advanced)
            return ui.div(*input_list)

        # 3. DEEP DIVE PANEL (ADVANCED ONLY)
        # Embeddings, Norms, FFNs - Built directly for faster loading
        def create_deep_dive_panel_bert():
            if not res:
                return ui.div("Loading...", style="color: #cbd5e1; font-size: 18px; text-align: center; padding: 50px;")

            try: top_k_val = int(input.global_topk())
            except Exception: top_k_val = 3
            try: layer_idx_val = int(input.global_layer())
            except Exception: layer_idx_val = 0
            norm_mode_val = global_norm_mode.get()
            encoder_model_local = res.encoder_model
            model_type_val = ui_model_type(encoder_model_local)
            _dd = deep_dive_numbers([
                "Token Embeddings", "Segment Embeddings", "Positional Embeddings",
                "Sum & Layer Normalization", "Q/K/V Projections", "Add & Norm",
                "Feed-Forward Network", "Add & Norm (Post-FFN)",
                "Reranker Head & Relevance Score",
            ])

            return ui.div(
                # Embeddings Row
                ui.div(
                    {"class": "flex-row-container", "style": "margin-bottom: 26px; margin-top: 15px;"},
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        arrow("Input", "Token Embeddings", "vertical", suffix=suffix, model_type=model_type_val, model_dims=aa_model_dims(encoder_model_local), style="position: absolute; top: -28px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;"),
                        ui.div({"class": "card", "style": "height: 100%;"}, ui.h4(_dd["Token Embeddings"]), ui.p("Maps each token ID to a learned dense vector representation (d=768 for base models) that captures semantic meaning from the vocabulary embedding matrix. At this stage, representations are context-independent-contextual disambiguation occurs in subsequent attention layers.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_embedding_table(res, top_k=top_k_val))
                    ),
                    arrow("Token Embeddings", "Segment Embeddings", "horizontal", suffix=suffix),
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        ui.div(
                            {"class": "card", "style": "height: 100%;"},
                            ui.h4(_dd["Segment Embeddings"]),
                            ui.p("Encodes sentence membership using binary embeddings (Segment A or Segment B), enabling BERT to distinguish between tokens from different sentences. Essential for sentence-pair tasks such as Natural Language Inference, Question Answering, and Next Sentence Prediction.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
                            get_segment_embedding_view(res)
                        ),
                        arrow("Segment Embeddings", "Sum & Layer Normalization", "vertical", suffix=suffix, style="position: absolute; bottom: -30px; left: 50%; transform: translateX(-50%) rotate(45deg); width: auto; margin: 0; z-index: 10;")
                    ),
                    arrow("Segment Embeddings", "Positional Embeddings", "horizontal", suffix=suffix),
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        ui.div({"class": "card", "style": "height: 100%;"}, ui.h4(_dd["Positional Embeddings"]), ui.p("Injects absolute position information into each token representation using learned embeddings. Without positional encoding, Transformers would be permutation-invariant-unable to distinguish word order. Both BERT and GPT-2 use learned (not sinusoidal) position embeddings.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_posenc_table(res, top_k=top_k_val))
                    ),
                ),
                # Sum & Norm Row
                ui.div(
                    {"class": "flex-row-container", "style": "margin-bottom: 26px;"},
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        ui.div({"class": "card", "style": "height: 100%;"}, ui.h4(_dd["Sum & Layer Normalization"]), ui.p("Computes the element-wise sum of token, positional, and segment embeddings (where applicable). BERT then applies Layer Normalization before the first Transformer block; GPT-2 (pre-LN) does not normalize here; it applies LayerNorm inside each block (ln_1).", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_sum_layernorm_view(res, encoder_model_local))
                    ),
                    arrow("Sum & Layer Normalization", "Q/K/V Projections", "horizontal", suffix=suffix, style="margin-top: 15px;"),
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        ui.div(
                            {"class": "card", "style": "height: 100%;"},
                            ui.div({"class": "header-simple"}, ui.h4(_dd["Q/K/V Projections"])),
                            ui.p("Transforms input hidden states into Query, Key, and Value representations through learned linear projections (Q=XW_Q, K=XW_K, V=XW_V). Queries encode 'what information to look for', Keys encode 'what information is available', and Values contain 'the information to aggregate'.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
                            get_qkv_table(res, layer_idx_val, top_k=top_k_val, suffix=suffix, norm_mode=norm_mode_val, use_global=(global_metrics_mode.get() == "all"))
                        ),
                    ),
                ),
                # Residual Connections Row
                ui.div(
                    {
                        "class": "flex-row-container",
                        "style": "margin-bottom: 40px;" if model_type_val == "reranker" else "margin-bottom: 22px;",
                    },
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        ui.div({"class": "card", "style": "height: 100%;"}, ui.h4(_dd["Add & Norm"]), ui.p("Applies residual connection (x + Sublayer(x)) followed by Layer Normalization. Residual connections enable gradient flow through deep networks; normalization stabilizes activations across layers. Applied after both attention and FFN sublayers.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_add_norm_view(res, layer_idx_val))
                    ),
                    arrow("Add & Norm", "Feed-Forward Network", "horizontal", suffix=suffix),
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        arrow("Q/K/V Projections", "Add & Norm", "vertical", suffix=suffix, style="position: absolute; top: -30px; left: 50%; transform: translateX(-50%) rotate(45deg); width: auto; margin: 0; z-index: 10;"),
                        ui.div({"class": "card", "style": "height: 100%;"}, ui.h4(_dd["Feed-Forward Network"]), ui.p("Position-wise two-layer MLP applied independently to each token: FFN(x) = GELU(xW₁+b₁)W₂+b₂. The intermediate dimension expands to 4× the hidden size, creating a bottleneck architecture believed to store factual knowledge learned during pre-training.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_ffn_view(res, layer_idx_val))
                    ),
                    arrow("Feed-Forward Network", "Add & Norm (post-FFN)", "horizontal", suffix=suffix),
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        ui.div({"class": "card", "style": "height: 100%;"}, ui.h4(_dd["Add & Norm (Post-FFN)"]), ui.p("Second residual connection and Layer Normalization within the Transformer block, applied after the Feed-Forward Network. Completes the standard Transformer block architecture: Attention → Add&Norm → FFN → Add&Norm.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_add_norm_post_ffn_view(res, layer_idx_val)),
                        arrow(
                            "Add & Norm (post-FFN)",
                            "Reranker Head" if model_type_val == "reranker" else "Exit",
                            "diagonal" if model_type_val == "reranker" else "vertical",
                            suffix=suffix,
                            model_type=model_type_val,
                            style=(
                                "position: absolute; bottom: -32px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;"
                                if model_type_val == "reranker" else
                                "position: absolute; bottom: -30px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;"
                            ),
                        ),
                    ),
                ),
                *(
                    [
                        ui.div(
                            {
                                "class": "reranker-head-section-single",
                                "style": "display:flex;justify-content:center;margin:0 0 22px;",
                            },
                            ui.div(
                                {"class": "flex-card", "style": "width:min(920px,100%);flex:none;"},
                                ui.div(
                                    {"class": "card"},
                                    ui.h4(_dd["Reranker Head & Relevance Score"]),
                                    ui.p(
                                        "Takes the final [CLS] representation, applies the trained pooling and classification head, and produces the single relevance logit used to rank this query-passage pair.",
                                        style="font-size:10px; color:#6b7280; margin-bottom:8px;"
                                    ),
                                    get_reranker_head_view(res, suffix=suffix),
                                ),
                            ),
                        ),
                    ]
                    if model_type_val == "reranker" else []
                ),
            )

        def create_deep_dive_panel_gpt2():
            if not res:
                return ui.div("Loading...", style="color: #cbd5e1; font-size: 18px; text-align: center; padding: 50px;")

            try: top_k_val = int(input.global_topk())
            except Exception: top_k_val = 3
            try: layer_idx_val = int(input.global_layer())
            except Exception: layer_idx_val = 0
            norm_mode_val = global_norm_mode.get()
            encoder_model_local = res.encoder_model
            model_type_val = "gpt2"
            _dd = deep_dive_numbers([
                "Token Embeddings", "Positional Embeddings", "Sum & Layer Normalization",
                "Q/K/V Projections", "Add & Norm", "Feed-Forward Network",
                "Add & Norm (Post-FFN)",
            ])

            return ui.div(
                # Embeddings Row (GPT-2: No Segment Embeddings)
                ui.div(
                    {"class": "flex-row-container", "style": "margin-bottom: 26px; margin-top: 15px;"},
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        arrow("Input", "Token Embeddings", "vertical", suffix=suffix, model_type=model_type_val, model_dims=aa_model_dims(encoder_model_local), style="position: absolute; top: -28px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;"),
                        ui.div({"class": "card", "style": "height: 100%;"}, ui.h4(_dd["Token Embeddings"]), ui.p("Maps each token ID to a learned dense vector representation (d=768 for base models) that captures semantic meaning from the vocabulary embedding matrix. At this stage, representations are context-independent-contextual disambiguation occurs in subsequent attention layers.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_embedding_table(res, top_k=top_k_val))
                    ),
                    arrow("Token Embeddings", "Positional Embeddings", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4(_dd["Positional Embeddings"]), ui.p("Injects absolute position information into each token representation using learned embeddings. Without positional encoding, Transformers would be permutation-invariant-unable to distinguish word order. Both BERT and GPT-2 use learned (not sinusoidal) position embeddings.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_posenc_table(res, top_k=top_k_val))
                ),
            ),
            # Sum & Norm Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 26px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4(_dd["Sum & Layer Normalization"]), ui.p("Computes the element-wise sum of token, positional, and segment embeddings (where applicable). BERT then applies Layer Normalization before the first Transformer block; GPT-2 (pre-LN) does not normalize here; it applies LayerNorm inside each block (ln_1).", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_sum_layernorm_view(res, encoder_model_local))
                ),
                ui.div(
                    {"style": "position: relative; display: flex; align-items: center; justify-content: center;"},
                    arrow("Sum & Layer Normalization", "Q/K/V Projections", "horizontal", suffix=suffix, style="margin-top: 15px;"),
                        arrow("Positional Embeddings", "Sum & Layer Normalization", "vertical", suffix=suffix, style="position: absolute; top: -25px; left: 50%; transform: translateX(-50%) rotate(45deg); width: auto; margin: 0; z-index: 10;")
                ),
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        ui.div(
                            {"class": "card", "style": "height: 100%;"},
                            ui.div({"class": "header-simple"}, ui.h4(_dd["Q/K/V Projections"])),
                            ui.p("Transforms input hidden states into Query, Key, and Value representations through learned linear projections (Q=XW_Q, K=XW_K, V=XW_V). Queries encode 'what information to look for', Keys encode 'what information is available', and Values contain 'the information to aggregate'.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
                            get_qkv_table(res, layer_idx_val, top_k=top_k_val, suffix=suffix, norm_mode=norm_mode_val, use_global=(global_metrics_mode.get() == "all"))
                        ),
                    ),
                ),
                # Residual Connections Row
                ui.div(
                    {"class": "flex-row-container", "style": "margin-bottom: 22px;"},
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        ui.div({"class": "card", "style": "height: 100%;"}, ui.h4(_dd["Add & Norm"]), ui.p("Applies residual connection (x + Sublayer(x)) followed by Layer Normalization. Residual connections enable gradient flow through deep networks; normalization stabilizes activations across layers. Applied after both attention and FFN sublayers.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_add_norm_view(res, layer_idx_val))
                    ),
                    arrow("Add & Norm", "Feed-Forward Network", "horizontal", suffix=suffix),
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        arrow("Q/K/V Projections", "Add & Norm", "vertical", suffix=suffix, style="position: absolute; top: -30px; left: 50%; transform: translateX(-50%) rotate(45deg); width: auto; margin: 0; z-index: 10;"),
                        ui.div({"class": "card", "style": "height: 100%;"}, ui.h4(_dd["Feed-Forward Network"]), ui.p("Position-wise two-layer MLP applied independently to each token: FFN(x) = GELU(xW₁+b₁)W₂+b₂. The intermediate dimension expands to 4× the hidden size, creating a bottleneck architecture believed to store factual knowledge learned during pre-training.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_ffn_view(res, layer_idx_val))
                    ),
                    arrow("Feed-Forward Network", "Add & Norm (post-FFN)", "horizontal", suffix=suffix),
                    ui.div(
                        {"class": "flex-card", "style": "position: relative;"},
                        ui.div({"class": "card", "style": "height: 100%;"}, ui.h4(_dd["Add & Norm (Post-FFN)"]), ui.p("Second residual connection and Layer Normalization within the Transformer block, applied after the Feed-Forward Network. Completes the standard Transformer block architecture: Attention → Add&Norm → FFN → Add&Norm.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_add_norm_post_ffn_view(res, layer_idx_val)),
                        arrow("Add & Norm (post-FFN)", "Exit", "vertical", suffix=suffix, model_type=model_type_val, style="position: absolute; bottom: -30px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;")
                    ),
                ),
            )

        # --- Build Accordion Panels ---
        accordion_panels = [
            ui.accordion_panel(
                ui.span(numbered_panel("attn.overview", "Overview"), ui.span({"class": "accordion-panel-badge essential"}, "Essential")),
                create_overview_panel(),
                value="overview"
            ),
            ui.accordion_panel(
                ui.span(numbered_panel("attn.explore", "Explore Attention"), ui.span({"class": "accordion-panel-badge explore"}, "Visual")),
                create_explore_panel(),
                value="explore"
            ),
        ]

        if is_advanced:
            deep_dive_content = create_deep_dive_panel_gpt2() if is_gpt2 else create_deep_dive_panel_bert()
            accordion_panels.append(
                ui.accordion_panel(
                    ui.span(numbered_panel("attn.deep_dive", "Deep Dive / Internals"), ui.span({"class": "accordion-panel-badge technical"}, "Technical")),
                    deep_dive_content,
                    value="deep_dive"
                )
            )

        # Use stored accordion state to preserve open panels across re-renders
        current_accordion_state = accordion_state_single.get()

        dashboard_accordion = ui.accordion(
            *accordion_panels,
            id=f"dashboard_accordion{suffix}",
            open=current_accordion_state if current_accordion_state else ["overview"],
            multiple=True,
        )

        return ui.div(
            {"id": f"dashboard-container{suffix}", "class": "dashboard-stack"},
            tokenization_legend,
            dashboard_accordion
        )

    # Deduplicating reactive value for layout configuration
    # This ensures dashboard_content only re-renders when the model structure actually changes
    current_layout_config = reactive.Value(None)

    @reactive.Effect
    def _update_layout_config():
        res = cached_result.get()
        if not res: return
        
        encoder_model = res.encoder_model
        is_gpt2 = not hasattr(encoder_model, "encoder")
        
        if is_gpt2:
             num_layers = len(encoder_model.h)
             num_heads = encoder_model.h[0].attn.num_heads
        else:
             num_layers = len(encoder_model.encoder.layer)
             num_heads = encoder_model.encoder.layer[0].attention.self.num_attention_heads
        
        new_config = (is_gpt2, num_layers, num_heads)
        
        # Only update if changed
        if current_layout_config.get() != new_config:
            _logger.debug(f"Layout config changed to {new_config}")
            current_layout_config.set(new_config)

    @reactive.calc
    def tokens_data():
        res = get_active_result()
        if not res: return []
        tokens = res.tokens
        return [t.replace("##", "") if t.startswith("##") else t.replace("Ġ", "") for t in tokens]

    @reactive.effect
    def update_selectors():
        # Update A selectors
        clean_tokens = tokens_data()
        if clean_tokens:
            choices = {str(i): f"{i}: {t}" for i, t in enumerate(clean_tokens)}
            ui.update_select("scaled_attention_token", choices=choices)
            ui.update_select("flow_token_select", choices={"all": "All tokens", **choices})
            ui.update_select("tree_root_token", choices=choices)

        # Update B selectors (if they exist in the UI)
        res_B = get_active_result("_B")
        if res_B:
            tokens_B = res_B.tokens
            clean_tokens_B = [t.replace("##", "") if t.startswith("##") else t.replace("Ġ", "") for t in tokens_B]
            choices_B = {str(i): f"{i}: {t}" for i, t in enumerate(clean_tokens_B)}
            
            # These selectors might not exist yet if B is not rendered, but Shiny handles that gracefully usually
            ui.update_select("scaled_attention_token_B", choices=choices_B)
            ui.update_select("flow_token_select_B", choices={"all": "All tokens", **choices_B})
            ui.update_select("tree_root_token_B", choices=choices_B)

    @output
    @render.ui
    def dashboard_content():
        config = current_layout_config.get()
        
        # Check comparison mode and fetch model details early
        res_A = get_active_result()
        res_B = get_active_result("_B")
        
        # Use SNAPSHOTTED compare modes instead of raw inputs to decouple sidebar
        compare_models = active_compare_models.get()
        compare_prompts = active_compare_prompts.get()

        # --- Get View Mode (Snapshotted) ---
        view_mode = active_view_mode.get()
        is_advanced = view_mode == "advanced"
        
        is_family_diff = False
        tokenization_info = ""
        
        if compare_models and res_A and res_B:
            encoder_model_A = res_A.encoder_model
            encoder_model_B = res_B.encoder_model
            is_gpt2_A = not hasattr(encoder_model_A, "encoder")
            is_gpt2_B = not hasattr(encoder_model_B, "encoder")
            
            if is_gpt2_A != is_gpt2_B:
                is_family_diff = True
            
            type_A = "Byte-Pair" if is_gpt2_A else "WordPiece"
            type_B = "Byte-Pair" if is_gpt2_B else "WordPiece"
            # tokenization_info constructed below
            
            # Condense legend with tooltips
            def get_tok_badge(variant, color):
                name = "Byte Pair Encoding" if variant == "Byte-Pair" else "WordPiece"
                short_name = "BPE" if variant == "Byte-Pair" else "WordPiece"
                desc = "GPT-2's subword algorithm. Merges frequent byte pairs. Treats spaces as part of tokens (Ġ prefix)." if variant == "Byte-Pair" else "BERT's subword algorithm. Splits words into stem + suffix (## prefix)."
                return f"""
                <span class='info-tooltip-wrapper' style='cursor:help;'>
                    <span style='display:inline-flex; align-items:center; gap:4px; background:{color}15; border:1px solid {color}40; padding:2px 8px; border-radius:4px;'>
                        <strong style='color:{color}; font-size:10px;'>{short_name}</strong>
                    </span>
                    <div class='info-tooltip-content'>
                        <strong>{name}</strong>
                        <p>{desc}</p>
                    </div>
                </span>
                """

            badge_A = get_tok_badge(type_A, "#3b82f6")
            badge_B = get_tok_badge(type_B, "#ff5ca9")
            
            tok_info_A = f"<span style='font-size:9px; color:#9ca3af;'>Tokenization: {badge_A}</span>"
            tok_info_B = f"<span style='font-size:9px; color:#9ca3af;'>Tokenization: {badge_B}</span>"

        # Helper to create the toggle UI with updated tooltip and theming
        def create_word_level_toggle(color_theme="blue"):
            # Define colors based on theme
            if color_theme == "pink":
                # Pink Theme (Model B)
                bg_gradient = "linear-gradient(135deg, #fff1f2 0%, #ffe4e6 100%)" # Rose-50 to Rose-100
                border_color = "#fecdd3" # Rose-200
                text_color = "#be185d" # Pink-700
                icon_bg = "#ec4899" # Pink-500
                highlight_bg = "rgba(236,72,153,0.15)"
                highlight_border = "rgba(236,72,153,0.3)"
                highlight_text = "#ec4899"
            else:
                # Blue Theme (Model A - Default)
                bg_gradient = "linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%)" # Sky-50 to Sky-100
                border_color = "#bae6fd" # Sky-200
                text_color = "#0369a1" # Sky-700
                icon_bg = "#0ea5e9" # Sky-500
                highlight_bg = "rgba(59,130,246,0.1)" # Blue-ish
                highlight_border = "rgba(59,130,246,0.3)"
                highlight_text = "#3b82f6"

            return ui.div(
                {"class": "info-tooltip-wrapper word-level-toggle", "style": f"display: inline-flex; align-items: center; justify-content: center; gap: 4px; background: {bg_gradient}; border: 1px solid {border_color}; padding: 0 6px; border-radius: 5px; height: 24px;"},
                ui.input_switch("word_level_toggle", None, value=input.word_level_toggle() if "word_level_toggle" in input else False, width="auto"),
                ui.span("Activate Word Level", style=f"font-size: 9px; font-weight: 600; color: {text_color}; white-space: nowrap; line-height: 1;"),
                ui.span({"class": "info-tooltip-icon", "style": f"font-size:6px; width:10px; height:10px; line-height:10px; font-family:'PT Serif', serif; background: {icon_bg}; color: white;"}, "i"),
                ui.div(
                    {"class": "info-tooltip-content", "style": "width: 320px; max-width: 320px;"},
                    ui.HTML(f"""
                        <strong style='font-size: 11px;'>Word Level Aggregation</strong>
                        <p style='margin-bottom: 8px;'>Aligns BERT (WordPiece) with GPT-2 (BPE) by merging sub-tokens and re-distributing attention.</p>

                        <div style='background:rgba(255,255,255,0.1); padding:8px; border-radius:4px; margin: 4px 0;'>
                            <strong style='color:{highlight_text}; font-size: 10px;'>1. Filtering & Re-normalization step-by-step:</strong>
                            <p style='font-size:9px; margin:4px 0;'>BERT often attends heavily to special tokens like [sep]. Because GPT-2 doesn't have these, we remove them to compare "content-to-content" attention.</p>
                            
                            <div style='background:{highlight_bg}; padding:6px; border-radius:3px; margin-top:4px; border:1px dashed {highlight_border};'>
                                <strong style='font-size:9px; color:{highlight_text};'>Example:</strong>
                                <div style='display: grid; grid-template-columns: 1fr auto 1fr; gap: 4px; align-items: center; font-size: 9px; margin-top: 4px;'>
                                    <div style='text-align:center;'>
                                        <div style='color:#94a3b8; margin-bottom:2px;'>Raw Attention</div>
                                        <div>[CLS]: 20%</div>
                                        <div>[SEP]: 10%</div>
                                        <div style='font-weight:bold; color:white;'>Content: 70%</div>
                                    </div>
                                    <div style='color:{highlight_text}; font-weight:bold;'>→</div>
                                    <div style='text-align:center;'>
                                        <div style='color:#94a3b8; margin-bottom:2px;'>Re-normalized</div>
                                        <div style='text-decoration:line-through; opacity:0.5;'>[CLS]: 0%</div>
                                        <div style='text-decoration:line-through; opacity:0.5;'>[SEP]: 0%</div>
                                        <div style='font-weight:bold; color:{highlight_text};'>Content: 100%</div>
                                    </div>
                                </div>
                                <div style='font-size: 8px; color: #94a3b8; margin-top: 4px; text-align: center;'>
                                    (0.70 / 0.70 = 1.0)
                                </div>
                            </div>
                        </div>

                        <div style='background:rgba(255,255,255,0.1); padding:8px; border-radius:4px; margin: 8px 0;'>
                            <strong style='color:{highlight_text}; font-size: 10px;'>2. Sub-token Merging:</strong>
                             
                            <div style='background:{highlight_bg}; padding:6px; border-radius:3px; margin:4px 0; border:1px dashed {highlight_border};'>
                                <strong style='font-size:9px; color:{highlight_text};'>Merge Example:</strong>
                                <div style='display: flex; gap: 4px; align-items: center; justify-content: center; font-size: 9px; margin-top: 4px;'>
                                    <div style='border: 1px solid {highlight_text}60; padding: 1px 4px; border-radius: 3px; background: {highlight_text}20;'>play</div>
                                    <div style='color: #94a3b8;'>+</div>
                                    <div style='border: 1px solid {highlight_text}60; padding: 1px 4px; border-radius: 3px; background: {highlight_text}20;'>##ing</div>
                                    <div style='color:{highlight_text}; font-weight:bold;'>→</div>
                                    <div style='border: 1px solid {highlight_text}; padding: 1px 6px; border-radius: 3px; background: {highlight_text}40; font-weight: bold;'>playing*</div>
                                </div>
                            </div>

                             <ul style='font-size:9px; margin:4px 0 0 0; padding-left:14px; color:#e2e8f0;'>
                                <li><b>Vectors:</b> Average of sub-token vectors (mean pool).</li>
                                <li><b>Attention:</b> Sum input attention (receiving), Average output attention (sending).</li>
                            </ul>
                        </div>
                        
                        <div style='margin-top: 6px; font-size: 9px; color: #cbd5e1; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 4px;'>
                            Tokens marked with <b style="color:{highlight_text};">*</b> are merged.
                        </div>
                    """)
                )
            )

        # Helper to create the header
        def create_preview_header(has_toggle=False, color_theme="blue", gpt2_note=None):
            # Left side content (Title + Info Tooltip)
            left_side = ui.div(
                {"style": "display: flex; align-items: center;"},
                ui.h4("Sentence Preview", style="margin: 0; margin-right: 8px;"),
                ui.div(
                    {"class": "info-tooltip-wrapper", "style": "margin-left: 6px;"},
                    ui.span({"class": "info-tooltip-icon", "style": "font-size:8px; width:14px; height:14px; line-height:14px; font-family:'PT Serif', serif;"}, "i"),
                    ui.div(
                        {"class": "info-tooltip-content"},
                        ui.HTML("""
                            <strong>Sentence Preview</strong>
                            <p>Visualizes the input text after model-specific tokenization, showing how raw text is decomposed into processable subword units.</p>
                            <div style='background:rgba(255,255,255,0.1); padding:8px; border-radius:4px; margin: 8px 0;'>
                                <strong style='color:#3b82f6;'>Tokenization Details:</strong>
                                <p style='font-size:10px; margin-top:4px;'>Tokenization differs between models: BERT uses WordPiece (splitting unknown words into subwords like 'play' + '##ing'), while GPT-2 uses Byte-Pair Encoding (BPE) operating at byte level.</p>
                                <p style='font-size:10px; margin-top:4px;'>Special tokens are model-specific: [CLS]/[SEP] for BERT, &lt;|endoftext|&gt; for GPT-2.</p>
                            </div>
                        """)
                    )
                )
            )

            # Center/Right side content (GPT-2 Note + Word Level Toggle)
            right_side_elements = []
            
            # GPT-2 note aligned to the right of the title (before the toggle)
            if gpt2_note:
                right_side_elements.append(
                    ui.span(gpt2_note, style="font-size: 9px; color: #94a3b8; font-weight: 500; font-style: italic; margin-left: auto; text-transform: none; letter-spacing: 0;")
                )

            # Word Level Toggle (appears on the far right)
            if has_toggle:
                # Add spacer if we have a GPT-2 note to push them apart
                if gpt2_note:
                    right_side_elements.append(ui.div(style="width: 12px;"))
                
                right_side_elements.append(create_word_level_toggle(color_theme))
            else:
                # Placeholder to maintain height if no toggle is present
                right_side_elements.append(ui.div(class_="toggle-placeholder", style="width: 1px;"))
            
            return ui.div(
                {"class": "viz-header-with-info", "style": "margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between; min-height: 24px;"},
                left_side,
                ui.div({"style": "display: flex; align-items: center; flex-grow: 1; justify-content: flex-end;"}, *right_side_elements)
            )

        # Logic to place toggle on BERT when families differ
        toggle_on_A = False
        toggle_on_B = False
        
        # Calculate GPT-2 status for headers differently in compare modes
        actual_is_gpt2_A = False
        actual_is_gpt2_B = False

        if compare_models and res_A and res_B:
            encoder_model_A = res_A.encoder_model
            encoder_model_B = res_B.encoder_model
            actual_is_gpt2_A = not hasattr(encoder_model_A, "encoder")
            actual_is_gpt2_B = not hasattr(encoder_model_B, "encoder")
        elif compare_prompts and res_A:
            encoder_model_A = res_A.encoder_model
            actual_is_gpt2_A = not hasattr(encoder_model_A, "encoder")
            actual_is_gpt2_B = actual_is_gpt2_A

        if is_family_diff:
            # Place on whichever is NOT GPT-2 (i.e. is BERT)
            if actual_is_gpt2_A:
                toggle_on_B = True # A is GPT2, so B must be BERT
            else:
                toggle_on_A = True # A is BERT
        
        # Create headers with appropriate themes
        # Pass GPT-2 note only if in compare mode (user request)
        gpt2_note_text = "Ġ (space token) removed for visualization"
        note_A = gpt2_note_text if (compare_models or compare_prompts) and actual_is_gpt2_A else None
        note_B = gpt2_note_text if (compare_models or compare_prompts) and actual_is_gpt2_B else None

        preview_title = create_preview_header(toggle_on_A, "blue", note_A) 
        preview_title_B = create_preview_header(toggle_on_B, "pink", note_B)

        compare = compare_models or compare_prompts
        
        # Determine labels
        header_a = "Model A"
        header_b = "Model B"
        if compare_prompts:
            header_a = "Prompt A"
            header_b = "Prompt B"
        
        if not config:
            # BEFORE GENERATION - Show live preview (Safe because dashboard isn't loaded yet)
            # IMPORTANT: Use LIVE input values here, NOT snapshotted values!
            # This allows the architecture highlighting to react immediately to toggle changes.
            try: live_compare_models = input.compare_mode()
            except Exception: live_compare_models = False
            try: live_compare_prompts = input.compare_prompts_mode()
            except Exception: live_compare_prompts = False
            live_compare = live_compare_models or live_compare_prompts
            
            # Helper to get layer count from model name
            def get_layer_count(model_name):
                # Map model names to layer counts
                model_name = str(model_name).lower() if model_name else ""
                if "minilm-l-6" in model_name: return 6
                if "minilm-l-12" in model_name: return 12
                if "xl" in model_name: return 48
                if "large" in model_name:
                    if "bert" in model_name: return 24
                    return 36 # gpt2-large
                if "medium" in model_name: return 24
                # Base models (bert-base, gpt2-small)
                return 12

            def _live_prompt(suffix=""):
                """Prompt as it will be analysed, before Generate All runs.

                For a reranker the analysed string is the joined pair. The two
                halves are mirrored into text_input by the browser, but the
                preview must not wait for that round trip: read the halves
                directly so switching family updates the preview at once.
                """
                try:
                    raw = (getattr(input, "text_input" + suffix)() or "").strip()
                except Exception:
                    raw = ""
                try:
                    if input.model_family() != "reranker":
                        return raw
                except Exception:
                    return raw
                try:
                    query = (getattr(input, "query_input" + suffix)() or "").strip()
                    passage = (getattr(input, "passage_input" + suffix)() or "").strip()
                except Exception:
                    return raw
                if not query and not passage:
                    return raw
                return f"{query} [SEP] {passage}"

            t = _live_prompt()
            # Placeholder changed to '(input)' per user request
            preview_html = f'<div style="font-family:monospace;color:#6b7280;font-size:14px;">"{_html.escape(t)}"</div>' if t else '<div style="color:#9ca3af;font-size:12px;">(input)</div>'

            if not live_compare:
                # Single mode live preview - NOW DUAL ARCHITECTURE WITH HIGHLIGHTING
                # We always show BOTH BERT and GPT-2, but highlight the one selected.
                current_family = input.model_family() # "bert", "gpt2" or "reranker"

                # Use dynamic layer count for the SELECTED model
                # For the unselected ones, default to 12 (since we don't know which specific model variant they'd want)
                selected_model_name = input.model_name()
                selected_layers = get_layer_count(selected_model_name)

                gallery_entries = [
                    {"key": "bert", "model_type": "bert", "label": "",
                     "layers": selected_layers if current_family == "bert" else 12},
                    {"key": "gpt2", "model_type": "gpt2", "label": "",
                     "layers": selected_layers if current_family == "gpt2" else 12},
                    {"key": "reranker", "model_type": "reranker", "label": "",
                     "layers": selected_layers if current_family == "reranker" else 6},
                ]

                return ui.div(
                    ui.div(
                        {"class": "card"},
                        ui.h4("Sentence Preview"),
                        ui.HTML(preview_html)
                    ),
                    ui.div(
                        {"style": "margin-top: 30px; zoom: 0.65; width: 100%; transform-origin: top center; margin-bottom: -40px;"}, # Zoom prevents extra space
                        get_architecture_gallery(gallery_entries, active_key=current_family)
                    ),
                    ui.HTML("<script>$('#generate_all').html('Generate All').prop('disabled', false).css('opacity', '1'); document.body.style.overflow = 'auto';</script>")
                )
            else:
                # Compare mode - live paired previews
                if live_compare_prompts:
                    try: t_b = _live_prompt("_B")
                    except Exception: t_b = ""
                else:
                    t_b = t # Same text if comparing models
                
                preview_b = f'<div style="font-family:monospace;color:#ff5ca9;font-size:14px;">"{_html.escape(t_b)}"</div>' if t_b else '<div style="color:#9ca3af;font-size:12px;">(input)</div>'

                arch_type_a = "gpt2" if input.model_family() == "gpt2" else "bert"
                arch_type_b = arch_type_a if live_compare_prompts else ("gpt2" if input.model_family_B() == "gpt2" else "bert")
                
                # Compute architecture highlighting:
                # - Model A uses BERT slot if model_family() == "bert", else GPT-2 slot
                # - Model B uses BERT slot if model_family_B() == "bert", else GPT-2 slot
                model_a_is_bert = input.model_family() == "bert"
                model_b_is_bert = input.model_family_B() == "bert" if live_compare_models else model_a_is_bert
                same_family = model_a_is_bert == model_b_is_bert
                
                # Compute layer counts for assignment to architecture diagrams
                count_a = get_layer_count(input.model_name())
                count_b = get_layer_count(input.model_name_B()) if live_compare_models else count_a
                
                layers_for_bert = 12
                layers_for_gpt2 = 12
                
                if model_a_is_bert:
                    layers_for_bert = count_a
                    # If comparing different families, B must be GPT2
                    if not same_family and live_compare_models:
                        layers_for_gpt2 = count_b
                else: # A is gpt2
                    layers_for_gpt2 = count_a
                    # If comparing different families, B must be BERT
                    if not same_family and live_compare_models:
                        layers_for_bert = count_b

                if live_compare_models:
                    if same_family:
                        # Both models share one architecture, so only that
                        # diagram is in play; the other is not part of the
                        # comparison and stays unlit.
                        arch_active_model = "A" if model_a_is_bert else "B"
                        arch_dual_color = False
                    else:
                        # Different families: light both. Blue follows model
                        # A's family, so it lands on the GPT-2 diagram (the
                        # right one) whenever GPT-2 is the model A.
                        arch_active_model = "both"
                        arch_dual_color = True
                else:
                    # Compare prompts: highlight selected model (pink only)
                    arch_active_model = "A" if model_a_is_bert else "B"
                    arch_dual_color = False

                # Three-column gallery, as in single mode, so the reranker
                # column stays available in both compare modes. The layer
                # count follows whichever family each side actually selected.
                family_a = input.model_family()
                family_b = input.model_family_B() if live_compare_models else family_a
                _defaults = {"bert": 12, "gpt2": 12, "reranker": 6}
                _layers = dict(_defaults)
                _layers[family_a] = count_a
                if live_compare_models:
                    _layers[family_b] = count_b
                gallery_entries_compare = [
                    {"key": k, "model_type": k, "label": "", "layers": _layers[k]}
                    for k in ("bert", "gpt2", "reranker")
                ]
                # Model A blue, model B pink. When both sides are the same
                # family that column carries A's blue, since one outline
                # cannot say "both" without claiming a contrast that is not
                # there.
                active_colors_compare = {family_b: "#ff5ca9", family_a: "#3b82f6"}

                return ui.div(
                    {"id": "dashboard-container-compare", "class": "dashboard-stack"},
                    # Header: MODEL A | MODEL B
                    ui.layout_columns(
                        ui.h3(header_a, style="font-size:16px; color:#3b82f6; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px; padding-bottom:8px; border-bottom: 2px solid #3b82f6;"),
                        ui.h3(header_b, style="font-size:16px; color:#ff5ca9; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px; padding-bottom:8px; border-bottom: 2px solid #ff5ca9;"),
                        col_widths=[6, 6]
                    ),
                    # Paired previews
                    ui.layout_columns(
                        ui.div({"class": "card", "style": "border: 2px solid #3b82f6;"}, ui.h4("Sentence Preview"), ui.HTML(preview_html)),
                        ui.div({"class": "card", "style": "border: 2px solid #ff5ca9;"}, ui.h4("Sentence Preview"), ui.HTML(preview_b)),
                        col_widths=[6, 6]
                    ),
                    # Architecture section with smart highlighting:
                    # - Compare Models: Highlight architectures based on Model A (blue) and Model B (pink) positions
                    # - Compare Prompts: Single architecture highlighted (pink)
                    # - Same family in Compare Models: Only one architecture highlighted
                    ui.div(
                        {"style": "margin-top: 0px; zoom: 0.75; width: 100%; transform-origin: top center; margin-bottom: -40px;"}, # Zoom prevents extra space
                        # Same three-column gallery as single mode. The old
                        # paired section took exactly two diagrams and hard-coded
                        # them to BERT and GPT-2, so the cross-encoder column
                        # vanished the moment a compare mode was switched on,
                        # even though a reranker can be compared like any other
                        # family. Model A keeps blue and model B pink.
                        get_architecture_gallery(
                            gallery_entries_compare,
                            active_colors=active_colors_compare,
                        )
                    ),
                    ui.HTML("<script>$('#generate_all').html('Generate All').prop('disabled', false).css('opacity', '1'); document.body.style.overflow = 'auto';</script>")
                )
        
        is_gpt2, num_layers, num_heads = config
        
        _logger.debug("Rendering dashboard_content (Layout Re-build)")
        
        if not compare:
            # ORIGINAL MODE - Always use output_ui for preview to avoid layout flash
            res = get_active_result()
            
            if not res:
                # Only show preview card + loading message when waiting for data
                # Use cached_text_A to avoid reactivity from input.text_input()
                return ui.div(
                    # Always use output_ui for preview - it handles grey/colored states internally
                    ui.div(
                        {"class": "card", "style": "margin-bottom: 32px;"},
                        preview_title,
                        get_preview_text_view(res, cached_text_A.get(), ""),
                    ),
                    ui.div(
                        {"style": "padding: 40px; text-align: center; color: #9ca3af;"},
                        ui.p("Generating data...", style="font-size: 14px; animation: pulse 1.5s infinite;")
                    )
                )

            # Data is ready - show preview + full dashboard
            # Reconstruct text from tokenizer to avoid reactivity
            tokens_A = res.tokens
            tokenizer_A = res.tokenizer
            text_A = tokenizer_A.convert_tokens_to_string(tokens_A)
            footer_A_main = '<span style="color:#94a3b8;">Ġ (space token) removed for visualization</span>' if is_gpt2 else ""
            arch_type = "gpt2" if is_gpt2 else "bert"
            # Batch navigation arrows go in the Sentence Preview legend row
            # (right-aligned, next to the High/Low Attention legend) when the
            # shown result belongs to the last attention batch run.
            _nav_html = _attn_batch_nav_html()
            _footer = (footer_A_main + _nav_html) if (footer_A_main and _nav_html) else (_nav_html or footer_A_main)
            return ui.div(
                ui.div(
                    {"class": "card", "style": "margin-bottom: 32px;"},
                    preview_title,
                    get_preview_text_view(res, text_A, "", _footer),
                ),
                # Architecture diagrams removed - they only appear before generation
                # Dashboard layout
                dashboard_layout_helper(is_gpt2, num_layers, num_heads, [], suffix=""),
                ui.HTML("<script>document.body.style.overflow = 'auto';</script>")
            )
        else:
            # SIDE-BY-SIDE MODE - Accordion Layout
            
            # Get top_k for summary tables
            try: top_k = int(input.global_topk())
            except Exception: top_k = 3
            # Get Model B config
            res_B = cached_result_B.get()
            is_gpt2_B = False
            num_layers_B = 12
            num_heads_B = 12
            if res_B:
                 encoder_model_B = res_B.encoder_model
                 is_gpt2_B = not hasattr(encoder_model_B, "encoder")
                 if is_gpt2_B:
                    num_layers_B = len(encoder_model_B.h)
                    num_heads_B = encoder_model_B.h[0].attn.num_heads
                 else:
                    num_layers_B = len(encoder_model_B.encoder.layer)
                    num_heads_B = encoder_model_B.encoder.layer[0].attention.self.num_attention_heads

            # Simple pairing helper - adds colored border around existing cards
            def paired(output_a, output_b):
                return ui.layout_columns(
                    ui.div({"class": "compare-wrapper-a", "style": "height: 100%;"}, output_a),
                    ui.div({"class": "compare-wrapper-b", "style": "height: 100%;"}, output_b),
                    col_widths=[6, 6]
                )

            # For outputs that need card wrapper (preview_text doesn't have one)
            def paired_with_card(title, output_a, output_b):
                header = ui.h4(title) if isinstance(title, str) else title
                return ui.layout_columns(
                    ui.div({"class": "card compare-card-a", "style": "height: 100%; display: flex; flex-direction: column;"}, header, output_a),
                    ui.div({"class": "card compare-card-b", "style": "height: 100%; display: flex; flex-direction: column;"}, header, output_b),
                    col_widths=[6, 6]
                )

            # Paired arrows - vertical arrows for both models
            def paired_arrows(from_section, to_section, model_type_A=None, model_type_B=None,
                              to_section_B=None):
                target_b = to_section if to_section_B is None else to_section_B
                # Always vertical here, including the step into the reranker
                # head. In single mode that step is drawn on the diagonal
                # because the card below sits to the left; in compare mode each
                # side owns its own column, so the card below is directly
                # underneath and a diagonal would point outside the column.
                dir_a = dir_b = "vertical"
                return ui.layout_columns(
                    ui.div(
                        {"style": "display: flex; justify-content: center; padding: 0; margin: 0;"},
                        arrow(from_section, to_section, dir_a, suffix="_A", extra_class="arrow-blue", model_type=model_type_A)
                    ),
                    ui.div(
                        {"style": "display: flex; justify-content: center; padding: 0; margin: 0;"},
                        arrow(from_section, target_b, dir_b, suffix="_B", extra_class="arrow-pink", model_type=model_type_B)
                    ),
                    col_widths=[6, 6]
                )

            # --- PANEL DEFINITIONS ---

            def create_overview_panel_compare():
                content = [
                     # Predictions
                     paired(ui.output_ui("render_mlm_predictions"), ui.output_ui("render_mlm_predictions_B")),
                     # Radar
                     paired(ui.output_ui("render_radar_view"), ui.output_ui("render_radar_view_B")),
                     # Global Metrics
                     paired(ui.output_ui("render_global_metrics"), ui.output_ui("render_global_metrics_B")),
                ]
                
                # Hidden States (if advanced) - In Single Mode this is in Overview
                if is_advanced:
                    content.append(paired(ui.output_ui("render_layer_output"), ui.output_ui("render_layer_output_B")))
                    
                return ui.div(*content)

            def create_explore_panel_compare():
                # Base content
                content = [
                    # Map
                    paired(ui.output_ui("attention_map"), ui.output_ui("attention_map_B")),
                    # Flow
                    paired(ui.output_ui("attention_flow"), ui.output_ui("attention_flow_B")),
                    
                    # Tree
                    paired(ui.output_ui("render_tree_view"), ui.output_ui("render_tree_view_B")),
                    
                    # ISA
                    paired(ui.output_ui("isa_scatter_A_compare"), ui.output_ui("isa_scatter_B_compare"))
                ]
                
                # Advanced: Scaled Attention (if advanced)
                if is_advanced:
                     content.append(ui.div(style="height: 20px;"))
                     content.append(paired(ui.output_ui("render_scaled_attention"), ui.output_ui("render_scaled_attention_B")))
                
                return ui.div(*content)

            def create_deep_dive_panel_compare():
                 # Res unpack to check for model types for dynamic Deep Dive layout
                 encoder_model_A = res_A.encoder_model
                 encoder_model_B = res_B.encoder_model
                 is_gpt2_A = not hasattr(encoder_model_A, "encoder")
                 is_gpt2_B = not hasattr(encoder_model_B, "encoder")
                 model_type_A = ui_model_type(encoder_model_A)
                 model_type_B = ui_model_type(encoder_model_B)
                 _dd = deep_dive_numbers(
                     ["Token Embeddings"]
                     + (["Segment Embeddings"] if not is_gpt2_A and not is_gpt2_B else [])
                     + ["Positional Embeddings", "Sum & Layer Normalization", "Q/K/V Projections",
                        "Add & Norm", "Feed-Forward Network", "Add & Norm (Post-FFN)"]
                     + (["Reranker Head & Relevance Score"]
                        if "reranker" in (model_type_A, model_type_B) else [])
                 )

                 # Get shared parameters
                 try: layer_idx = int(input.global_layer())
                 except Exception: layer_idx = 0
                 norm_mode = global_norm_mode.get()
                 use_global = global_metrics_mode.get() == "all"  # Ensure reactive dependency

                 rows = []

                 # Helper to create a card with content for A or B
                 def make_card(title, desc, content, side="a"):
                     card_class = "card compare-card-a" if side == "a" else "card compare-card-b"
                     return ui.div(
                         {"class": card_class, "style": "height: 100%; display: flex; flex-direction: column;"},
                         ui.h4(_dd.get(title, title)),
                         ui.p(desc, style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
                         content
                     )

                 # Embeddings - Arrow must be OUTSIDE the .card to avoid overflow: hidden clipping
                 row_A = ui.div(
                     {"style": "position: relative; height: 100%;"},
                     arrow("Input", "Token Embeddings", "vertical", suffix="_A", model_type=model_type_A, model_dims=aa_model_dims(encoder_model_A),
                           style="position: absolute; top: -32px; left: 50%; transform: translateX(-50%); width: auto; margin: 0; z-index: 100;"),
                      make_card("Token Embeddings", "Maps each token ID to a learned dense vector representation (d=768 for base models) that captures semantic meaning from the vocabulary embedding matrix. At this stage, representations are context-independent-contextual disambiguation occurs in subsequent attention layers.", get_embedding_table(res_A, top_k=top_k), "a")
                 )
                 row_B = ui.div(
                     {"style": "position: relative; height: 100%;"},
                     arrow("Input", "Token Embeddings", "vertical", suffix="_B", model_type=model_type_B, model_dims=aa_model_dims(encoder_model_B),
                           style="position: absolute; top: -32px; left: 50%; transform: translateX(-50%); width: auto; margin: 0; z-index: 100;"),
                      make_card("Token Embeddings", "Maps each token ID to a learned dense vector representation (d=768 for base models) that captures semantic meaning from the vocabulary embedding matrix. At this stage, representations are context-independent-contextual disambiguation occurs in subsequent attention layers.", get_embedding_table(res_B, top_k=top_k, suffix="_B"), "b")
                 )
                 rows.append(ui.layout_columns(row_A, row_B, col_widths=[6, 6]))

                 next_from = "Token Embeddings"

                 # Segment Embeddings (Show ONLY if both are BERT - neither is GPT-2)
                 if not is_gpt2_A and not is_gpt2_B:
                     rows.append(ui.div(paired_arrows(next_from, "Segment Embeddings"), class_="arrow-row"))
                     seg_desc = "Encodes sentence membership using binary embeddings (Segment A or Segment B), enabling BERT to distinguish between tokens from different sentences. Essential for sentence-pair tasks such as Natural Language Inference, Question Answering, and Next Sentence Prediction."
                     rows.append(ui.layout_columns(
                         make_card("Segment Embeddings", seg_desc, get_segment_embedding_view(res_A), "a"),
                         make_card("Segment Embeddings", seg_desc, get_segment_embedding_view(res_B), "b"),
                         col_widths=[6, 6]
                     ))
                     next_from = "Segment Embeddings"

                 # Positional
                 rows.append(ui.div(paired_arrows(next_from, "Positional Embeddings", model_type_A=model_type_A, model_type_B=model_type_B), class_="arrow-row"))
                 pos_desc = "Injects absolute position information into each token representation using learned embeddings. Without positional encoding, Transformers would be permutation-invariant-unable to distinguish word order. Both BERT and GPT-2 use learned (not sinusoidal) position embeddings."
                 rows.append(ui.layout_columns(
                    make_card("Positional Embeddings", pos_desc, get_posenc_table(res_A, top_k=top_k), "a"),
                    make_card("Positional Embeddings", pos_desc, get_posenc_table(res_B, top_k=top_k, suffix="_B"), "b"),
                    col_widths=[6, 6]
                ))

                 # Sum & Norm
                 rows.append(ui.div(paired_arrows("Positional Embeddings", "Sum & Layer Normalization"), class_="arrow-row"))
                 sum_desc = "Computes the element-wise sum of token, positional, and segment embeddings (where applicable). BERT then applies Layer Normalization before the first Transformer block; GPT-2 (pre-LN) does not normalize here; it applies LayerNorm inside each block (ln_1)."
                 rows.append(ui.layout_columns(
                     make_card("Sum & Layer Normalization", sum_desc, get_sum_layernorm_view(res_A, encoder_model_A), "a"),
                     make_card("Sum & Layer Normalization", sum_desc, get_sum_layernorm_view(res_B, encoder_model_B, suffix="_B"), "b"),
                     col_widths=[6, 6]
                 ))

                 # QKV
                 rows.append(ui.div(paired_arrows("Sum & Layer Normalization", "Q/K/V Projections"), class_="arrow-row"))
                 qkv_desc = "Transforms input hidden states into Query, Key, and Value representations through learned linear projections (Q=XW_Q, K=XW_K, V=XW_V). Queries encode 'what information to look for', Keys encode 'what information is available', and Values contain 'the information to aggregate'."
                 rows.append(ui.layout_columns(
                     make_card("Q/K/V Projections", qkv_desc, get_qkv_table(res_A, layer_idx, top_k=top_k, norm_mode=norm_mode, use_global=use_global), "a"),
                     make_card("Q/K/V Projections", qkv_desc, get_qkv_table(res_B, layer_idx, top_k=top_k, suffix="_B", norm_mode=norm_mode, use_global=use_global), "b"),
                     col_widths=[6, 6]
                 ))

                 # Add & Norm
                 rows.append(ui.div(paired_arrows("Q/K/V Projections", "Add & Norm"), class_="arrow-row"))
                 addnorm_desc = "Applies residual connection (x + Sublayer(x)) followed by Layer Normalization. Residual connections enable gradient flow through deep networks; normalization stabilizes activations across layers. Applied after both attention and FFN sublayers."
                 rows.append(ui.layout_columns(
                     make_card("Add & Norm", addnorm_desc, get_add_norm_view(res_A, layer_idx), "a"),
                     make_card("Add & Norm", addnorm_desc, get_add_norm_view(res_B, layer_idx, suffix="_B"), "b"),
                     col_widths=[6, 6]
                 ))

                 # FFN
                 rows.append(ui.div(paired_arrows("Add & Norm", "Feed-Forward Network"), class_="arrow-row"))
                 ffn_desc = "Position-wise two-layer MLP applied independently to each token: FFN(x) = GELU(xW₁+b₁)W₂+b₂. The intermediate dimension expands to 4× the hidden size, creating a bottleneck architecture believed to store factual knowledge learned during pre-training."
                 rows.append(ui.layout_columns(
                     make_card("Feed-Forward Network", ffn_desc, get_ffn_view(res_A, layer_idx), "a"),
                     make_card("Feed-Forward Network", ffn_desc, get_ffn_view(res_B, layer_idx, suffix="_B"), "b"),
                     col_widths=[6, 6]
                 ))

                 # Post FFN
                 rows.append(ui.div(paired_arrows("Feed-Forward Network", "Add & Norm (post-FFN)"), class_="arrow-row"))
                 is_reranker_A = model_type_A == "reranker"
                 is_reranker_B = model_type_B == "reranker"
                 target_A = "Reranker Head" if is_reranker_A else "Exit"
                 target_B = "Reranker Head" if is_reranker_B else "Exit"
                 addnorm_post_desc = "Second residual connection and Layer Normalization within the Transformer block, applied after the Feed-Forward Network. Completes the standard Transformer block architecture: Attention → Add&Norm → FFN → Add&Norm."
                 rows.append(ui.layout_columns(
                     make_card("Add & Norm (Post-FFN)", addnorm_post_desc, get_add_norm_post_ffn_view(res_A, layer_idx), "a"),
                     make_card("Add & Norm (Post-FFN)", addnorm_post_desc, get_add_norm_post_ffn_view(res_B, layer_idx, suffix="_B"), "b"),
                     col_widths=[6, 6],
                 ))
                 rows.append(ui.div(
                     paired_arrows(
                         "Add & Norm (post-FFN)", target_A,
                         model_type_A=model_type_A, model_type_B=model_type_B,
                         to_section_B=target_B,
                     ),
                     class_="arrow-row reranker-output-arrow-row",
                 ))

                 if is_reranker_A or is_reranker_B:
                     reranker_desc = (
                         "Takes the final [CLS] representation, applies the trained pooling and "
                         "classification head, and produces the single relevance logit used for ranking."
                     )
                     rows.append(ui.layout_columns(
                         make_card(
                             "Reranker Head & Relevance Score",
                             reranker_desc,
                             get_reranker_head_view(res_A, compact_compare=True),
                             "a",
                         ) if is_reranker_A else ui.div(),
                         make_card(
                             "Reranker Head & Relevance Score",
                             reranker_desc,
                             get_reranker_head_view(res_B, suffix="_B", compact_compare=True),
                             "b",
                         ) if is_reranker_B else ui.div(),
                         col_widths=[6, 6],
                     ))

                 return ui.div(*rows)

            # Load results
            res_A = get_active_result()
            res_B = get_active_result("_B")

            # If strictly waiting for data, show only preview row + loading message
            if not res_A or not res_B:
                 arch_type_a = "gpt2" if input.model_family() == "gpt2" else "bert"
                 arch_type_b = arch_type_a if compare_prompts else ("gpt2" if input.model_family_B() == "gpt2" else "bert")
                 return ui.div(
                     {"id": "dashboard-container-compare", "class": "dashboard-stack"},
                      ui.layout_columns(
                          ui.h3(header_a, style="font-size:16px; color:#3b82f6; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px; padding-bottom:8px; border-bottom: 2px solid #3b82f6;"),
                          ui.h3(header_b, style="font-size:16px; color:#ff5ca9; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px; padding-bottom:8px; border-bottom: 2px solid #ff5ca9;"),
                          col_widths=[6, 6]
                      ),
                    # Use output_ui - the renderers handle grey/colored states internally
                    paired_with_card("Sentence Preview", ui.output_ui("preview_text"), ui.output_ui("preview_text_B")),
                    # Architecture diagrams removed - they only appear before generation
                    ui.div(
                        {"style": "padding: 40px; text-align: center; color: #9ca3af;"},
                        ui.p("Generate comparison data...", style="font-size: 14px; animation: pulse 1.5s infinite;")
                    )
                 )

            # Render Paired Layout
            # Reconstruct text from tokenizers to avoid reactivity
            tokens_A = res_A.tokens
            tokenizer_A = res_A.tokenizer
            text_A_reconstructed = tokenizer_A.convert_tokens_to_string(tokens_A)
            tokens_B = res_B.tokens
            tokenizer_B = res_B.tokenizer
            text_B_reconstructed = tokenizer_B.convert_tokens_to_string(tokens_B)

            # Build Accordion Items
            accordion_items = [
                ui.accordion_panel(
                    ui.span(numbered_panel("attn.overview", "Overview"), ui.span({"class": "accordion-panel-badge essential"}, "Essential")),
                    create_overview_panel_compare(),
                    value="overview"
                ),
                ui.accordion_panel(
                    ui.span(numbered_panel("attn.explore", "Explore Attention"), ui.span({"class": "accordion-panel-badge explore"}, "Visual")),
                    create_explore_panel_compare(),
                    value="explore"
                ),
            ]
            
            if is_advanced:
                accordion_items.append(
                    ui.accordion_panel(
                        ui.span(numbered_panel("attn.deep_dive", "Deep Dive / Internals"), ui.span({"class": "accordion-panel-badge technical"}, "Technical")),
                        create_deep_dive_panel_compare(),
                        value="deep_dive"
                    )
                )

            # Detect GPT-2 for Model A and B independently to set footer notes for Preview
            encoder_model_A_local = res_A.encoder_model
            encoder_model_B_local = res_B.encoder_model
            
            # Note: GPT-2 notes are now handled in the header (preview_title / preview_title_B)
            # We only need to keep the tokenization info (WordPiece/BPE) in the footer if families differ.
            footer_A = tok_info_A if is_family_diff else ""
            footer_B = tok_info_B if is_family_diff else ""

            arch_type_a = "gpt2" if is_gpt2 else "bert"
            arch_type_b_val = "gpt2" if is_gpt2_B else "bert"
            if compare_prompts:
                arch_type_b_val = arch_type_a

            return ui.div(
                {"id": "dashboard-container-compare", "class": "dashboard-stack"},

                # Top Header: MODEL A | MODEL B
                ui.layout_columns(
                    ui.h3(header_a, style="font-size:16px; color:#3b82f6; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px; padding-bottom:8px; border-bottom: 2px solid #3b82f6;"),
                    ui.h3(header_b, style="font-size:16px; color:#ff5ca9; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px; padding-bottom:8px; border-bottom: 2px solid #ff5ca9;"),
                    col_widths=[6, 6]
                ),

                # Row 0: Sentence Preview
                ui.layout_columns(
                    ui.div({"class": "card compare-card-a"}, preview_title, get_preview_text_view(res_A, text_A_reconstructed, "", footer_html=footer_A)),
                    ui.div({"class": "card compare-card-b"}, preview_title_B, get_preview_text_view(res_B, text_B_reconstructed, "_B", footer_html=footer_B)),
                    col_widths=[6, 6]
                ),

                # Architecture diagrams removed - they only appear before generation

                # Accordion - use stored state to preserve open panels
                ui.accordion(
                    *accordion_items,
                    id="dashboard_accordion_compare",
                    open=accordion_state_compare.get() if accordion_state_compare.get() else ["overview"],
                    multiple=True,
                )
            )

    # ── ISA handlers (extracted to isa_handlers.py) ────────────────────
    register_isa_handlers(
        input=input,
        output=output,
        get_active_result=get_active_result,
        generate_export_filename=generate_export_filename,
        isa_selected_pair=isa_selected_pair,
        isa_selected_pair_B=isa_selected_pair_B,
    )


    @output
    @render.ui
    def attention_map():
        res = get_active_result()
        if not res: return None
        tokens, attentions, hidden_states, encoder_model = res.tokens, res.attentions, res.hidden_states, res.encoder_model
        if attentions is None or len(attentions) == 0: return None

        # Check if we're in global mode
        use_global = global_metrics_mode.get() == "all"

        # Get normalization mode
        norm_mode = global_norm_mode.get()

        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0

        layer_block = get_layer_block(encoder_model, layer_idx)

        if hasattr(layer_block, "attention"): # BERT
            num_heads = layer_block.attention.self.num_attention_heads
            num_layers = len(encoder_model.encoder.layer)
            is_causal = False
        else: # GPT-2
            num_heads = layer_block.attn.num_heads
            num_layers = len(encoder_model.h)
            is_causal = True

        # Get rollout layers setting
        use_all_layers = global_rollout_layers.get() == "all"

        # Get raw attention matrix - either specific layer/head or averaged across all
        if use_global:
            # Average attention across all layers and all heads
            att_layers = [layer[0].cpu().numpy() for layer in attentions]
            raw_att = np.mean(att_layers, axis=(0, 1))
        else:
            _li, _hi = _safe_lh(attentions, layer_idx, head_idx)
        raw_att = attentions[_li][0, _hi].cpu().numpy()

        # Apply normalization based on mode
        att = get_normalized_attention(raw_att, attentions, layer_idx, norm_mode, is_causal=is_causal, use_all_layers=use_all_layers)

        hs_in = hidden_states[layer_idx]

        Q, K, V = extract_qkv(layer_block, hs_in)

        L = len(tokens)

        # Handle causal masking for non-rollout modes
        causal_desc = ""
        if is_causal and norm_mode != "rollout":
            # Mask upper triangle (future tokens) - rollout already handles this
            att = att.copy()
            att[np.triu_indices_from(att, k=1)] = np.nan
            causal_desc = " <span style='color:#ef4444;font-weight:bold;'>(Causal Mask Applied)</span>"
        elif is_causal and norm_mode == "rollout":
            causal_desc = " <span style='color:#ef4444;font-weight:bold;'>(Causal Mask Applied)</span>"

        d_k = Q.shape[-1] // num_heads

        # ── Compare-mode delta: fetch Model B attention for same layer/head ──
        att_B_matrix = None
        is_comparing = active_compare_models.get()
        if is_comparing:
            try:
                res_B = get_active_result("_B")
                if res_B:
                    att_B_raw, enc_B = res_B.attentions, res_B.encoder_model
                    if att_B_raw and len(att_B_raw) > layer_idx:
                        if use_global:
                            att_B_layers = [layer[0].cpu().numpy() for layer in att_B_raw]
                            raw_B = np.mean(att_B_layers, axis=(0, 1))
                        else:
                            n_heads_B = att_B_raw[layer_idx].shape[1]
                            h_idx_B = min(head_idx, n_heads_B - 1)
                            raw_B = att_B_raw[layer_idx][0, h_idx_B].cpu().numpy()
                        is_causal_B = not hasattr(get_layer_block(enc_B, layer_idx), "attention")
                        att_B_matrix = get_normalized_attention(raw_B, att_B_raw, layer_idx, norm_mode, is_causal=is_causal_B, use_all_layers=use_all_layers)
            except Exception:
                att_B_matrix = None

        has_delta = att_B_matrix is not None and att_B_matrix.shape == att.shape

        custom = np.empty((L, L, 6), dtype=object)
        for i in range(L):
            for j in range(L):
                # For causal models, skip masked cells (future tokens)
                if is_causal and j > i:
                    custom[i, j, :] = [None, None, None, None, None, None]
                    continue

                dot_product = np.dot(Q[i], K[j])
                scaled = dot_product / np.sqrt(d_k)
                custom[i, j, 0] = np.array2string(Q[i][:5], precision=3, separator=", ")
                custom[i, j, 1] = np.array2string(K[j][:5], precision=3, separator=", ")
                custom[i, j, 2] = f"{dot_product:.4f}"
                custom[i, j, 3] = f"{scaled:.4f}"
                custom[i, j, 4] = f"{att[i, j]:.4f}"
                if has_delta and not (np.isnan(att[i, j]) if not isinstance(att[i, j], type(None)) else True):
                    delta = float(att[i, j]) - float(att_B_matrix[i, j])
                    sign = "+" if delta >= 0 else ""
                    custom[i, j, 5] = f"{sign}{delta:.4f}"
                else:
                    custom[i, j, 5] = None

        if has_delta:
            hover = (
                "<b>Query Token:</b> %{y}<br><b>Key Token:</b> %{x}<br><br><b>Calculation:</b><br>"
                "1. Dot Product: Q·K = %{customdata[2]}<br>2. Scaled: (Q·K)/√d_k = %{customdata[3]}<br>"
                "3. Softmax Result: <b>%{customdata[4]}</b><br>"
                "<br><b style='color:#3b82f6'>Δ (A − B): %{customdata[5]}</b>"
                "<br><br><b>Vectors (first 5 dims):</b><br>"
                "Q = %{customdata[0]}<br>K = %{customdata[1]}<extra></extra>"
            )
        else:
            hover = (
                "<b>Query Token:</b> %{y}<br><b>Key Token:</b> %{x}<br><br><b>Calculation:</b><br>"
                "1. Dot Product: Q·K = %{customdata[2]}<br>2. Scaled: (Q·K)/√d_k = %{customdata[3]}<br>"
                "3. Softmax Result: <b>%{customdata[4]}</b><br><br><b>Vectors (first 5 dims):</b><br>"
                "Q = %{customdata[0]}<br>K = %{customdata[1]}<extra></extra>"
            )
        # Custom colorscale for attention map (White -> Blue -> Dark Blue)
        att_colorscale = [
            [0.0, '#ffffff'],
            [0.1, '#f0f9ff'],
            [0.3, '#bae6fd'],
            [0.6, '#3b82f6'],
            [1.0, '#1e3a8a']
        ]

        # Clean tokens for display in the heatmap
        # Add index suffix ONLY to duplicate tokens (Plotly merges duplicate labels otherwise)
        base_tokens = [t.replace("##", "").replace("Ġ", "") for t in tokens]
        
        # Count occurrences of each token
        from collections import Counter
        token_counts = Counter(base_tokens)
        
        # Track occurrence number for each token
        occurrence_tracker = {}
        cleaned_tokens = []
        for t in base_tokens:
            if token_counts[t] > 1:
                # Duplicate token - add occurrence number
                occurrence_tracker[t] = occurrence_tracker.get(t, 0) + 1
                cleaned_tokens.append(f"{t}_{occurrence_tracker[t]}")
            else:
                # Unique token - no suffix
                cleaned_tokens.append(t)
        
        # Convert attention matrix: replace NaN with None for proper gap handling (no hover)
        att_list = []
        for i in range(len(att)):
            row = []
            for j in range(len(att[i])):
                if np.isnan(att[i, j]):
                    row.append(None)
                else:
                    row.append(float(att[i, j]))
            att_list.append(row)
        
        # Use go.Heatmap with list data for proper None/gap handling
        fig = go.Figure(data=go.Heatmap(
            z=att_list,
            x=cleaned_tokens,
            y=cleaned_tokens,
            colorscale=att_colorscale,
            zmin=0,
            zmax=1,
            customdata=custom,
            hovertemplate=hover,
            colorbar=dict(
                title=dict(
                    text="Attention",
                    font=dict(color="#64748b", size=11)
                ),
                tickfont=dict(color="#64748b", size=10)
            ),
            hoverongaps=False  # Don't show hover for None/gap cells
        ))
        
        # For causal models, add white rectangles to cover the forbidden cells (future tokens)
        if is_causal:
            n = len(cleaned_tokens)
            for i in range(n - 1):
                fig.add_shape(
                    type="rect",
                    x0=i + 0.5,
                    x1=n - 0.5,
                    y0=i - 0.5,
                    y1=i + 0.5,
                    fillcolor="white",
                    line=dict(width=0),
                    layer="above"
                )
        
        
        # --- Highlight Selected Token Logic (Span Support) ---
        selected_indices = []
        try:
            # Try to get span selection first
            val = input.global_selected_tokens()
            if val:
                selected_indices = json.loads(val)
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass
            
        # Fallback to single token if no span
        if not selected_indices:
            try: 
                single = int(input.global_focus_token())
                if single != -1:
                    selected_indices = [single]
            except Exception: 
                _logger.debug("Suppressed exception", exc_info=True)
                pass
        
        # Prepare styled ticks
        styled_tokens = []
        for i, tok in enumerate(cleaned_tokens):
            safe_tok = _html.escape(tok)
            if i in selected_indices:
                # Highlight selected token label (Pink & Bold)
                styled_tokens.append(f"<span style='color:#ec4899; font-weight:bold; font-size:12px'>{safe_tok}</span>")
            else:
                styled_tokens.append(safe_tok)

        # Highlight Row/Column Shapes for ALL selected tokens
        for selected_idx in selected_indices:
            if selected_idx >= 0 and selected_idx < len(cleaned_tokens):
                 # Highlight Row
                 fig.add_shape(type="rect", 
                    x0=-0.5, x1=len(cleaned_tokens)-0.5, 
                    y0=selected_idx-0.5, y1=selected_idx+0.5,
                    fillcolor="rgba(236, 72, 153, 0.15)", 
                    line=dict(color="#ec4899", width=1),
                    layer="above"
                 )
                 # Highlight Column
                 fig.add_shape(type="rect", 
                    x0=selected_idx-0.5, x1=selected_idx+0.5, 
                    y0=-0.5, y1=len(cleaned_tokens)-0.5,
                    fillcolor="rgba(236, 72, 153, 0.15)", 
                    line=dict(color="#ec4899", width=1),
                    layer="above"
                 )

        # Dynamic title based on mode and normalization
        norm_label = get_norm_mode_label(norm_mode, layer_idx, use_all_layers=use_all_layers, total_layers=num_layers)
        if use_global:
            title_text = f"Attention Heatmap - Averaged (All Layers · Heads)"
        else:
            title_text = f"Attention Heatmap - Layer {layer_idx}, Head {head_idx}"

        # Add normalization indicator to title
        if norm_mode == "col":
            title_text += " · <span style='color:#8b5cf6'>Column-normalized</span>"
        elif norm_mode == "rollout":
            rollout_end = num_layers - 1 if use_all_layers else layer_idx
            title_text += f" · <span style='color:#06b6d4'>Rollout (0→{rollout_end})</span>"
        
        fig.update_layout(
            xaxis_title="Key (attending to)", 
            yaxis_title="Query (attending from)",
            margin=dict(l=40, r=10, t=40, b=40), 
            plot_bgcolor="#ffffff", 
            paper_bgcolor="rgba(0,0,0,0)", 
            font=dict(color="#64748b", family="Inter, system-ui, sans-serif"),
            xaxis=dict(
                tickmode='array',
                tickvals=list(range(len(cleaned_tokens))),
                ticktext=styled_tokens,
                tickfont=dict(size=10), 
                title=dict(font=dict(size=11))
            ),
            yaxis=dict(
                tickmode='array',
                tickvals=list(range(len(cleaned_tokens))),
                ticktext=styled_tokens,
                tickfont=dict(size=10), 
                title=dict(font=dict(size=11)),
                autorange='reversed'
            ),
            title=dict(
                text=title_text,
                x=0.5,
                y=0.98,
                xanchor='center',
                yanchor='top',
                font=dict(size=14, color="#334155")
            )
        )
        return ui.div(
            {"class": "card", "style": "height: 100%; display: flex; flex-direction: column;"},
            viz_header(
                numbered("attn.multihead", "Multi-Head Attention"),
                "Full attention weight matrix for the selected head. Rows are query tokens, columns are key tokens.",
                """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Multi-Head Attention</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Shows how each token distributes its attention across all other tokens. Each cell (i,j) represents the attention weight from query token i to key token j.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> <code style='font-size:10px;background:rgba(255,255,255,0.1);padding:2px 6px;border-radius:4px'>Attention = softmax(QK<sup>T</sup>/√d<sub>k</sub>)V</code></p>
                
                <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                    <strong style='color:#8b5cf6;font-size:11px'>Color Scale (Blue):</strong>
                    <div style='display:flex;justify-content:space-between;margin-top:6px;font-size:11px'>
                        <span style='color:#1e40af'>● Dark blue: High weight</span>
                        <span style='color:#3b82f6'>● Medium: Moderate</span>
                        <span style='color:#93c5fd'>● Light: Low weight</span>
                    </div>
                </div>
                
                <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                    ⚠️ High attention ≠ importance
                </p>
                """,
                show_calc_title=False,
                controls=[
                    ui.download_button("export_multi_head_data", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px;"),
                    ui.tags.button(
                        "PNG",
                        onclick=f"downloadPlotlyPNG('multi-head-plot', 'multi_head_attention')",
                        style="padding: 2px 8px; font-size: 10px; height: 24px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 4px; cursor: pointer;"
                    )
                ]
            ),
            ui.div({"class": "viz-description", "style": "margin-top: 20px; flex-shrink: 0;"}, ui.HTML(
                f"<strong style='color:#64748b'>{norm_label}</strong><br>" +
                ("Displays how much each token attends to every other token (rows sum to 1)." if norm_mode == "raw" else
                 "Normalized by columns: shows which tokens receive the most attention overall (columns sum to 1)." if norm_mode == "col" else
                 f"Accumulated attention flow from input through layers 0→{layer_idx}, accounting for residual connections.") +
                f" Darker cells indicate stronger weights. ⚠️ Note that high attention ≠ importance or influence.{causal_desc}"
            )),
            ui.div(
                {"id": "multi-head-plot", "style": "flex: 1; display: flex; flex-direction: column; justify-content: center; width: 100%;"},
                ui.HTML(fig.to_html(include_plotlyjs='cdn', full_html=False, div_id="attention_map_plot"))
            ),
            # JavaScript to suppress hover on masked cells for causal models
            ui.HTML(f"""
            <script>
            (function() {{
                var isCausal = {'true' if is_causal else 'false'};
                if (!isCausal) return;
                
                function setupHoverSuppression() {{
                    var plot = document.getElementById('attention_map_plot');
                    if (!plot) {{
                        setTimeout(setupHoverSuppression, 100);
                        return;
                    }}
                    
                    plot.on('plotly_hover', function(data) {{
                        var pt = data.points[0];
                        var x = pt.pointIndex[1]; // column index
                        var y = pt.pointIndex[0]; // row index
                        
                        // If column > row, this is a masked cell - hide hover
                        if (x > y) {{
                            Plotly.Fx.hover(plot, []);
                        }}
                    }});
                }}
                setupHoverSuppression();
            }})();
            </script>
            """) if is_causal else ui.HTML("")
        )

    @output
    @render.ui
    def attention_flow():
        res = get_active_result()
        if not res: return None
        tokens, attentions, hidden_states, encoder_model = res.tokens, res.attentions, res.hidden_states, res.encoder_model
        if attentions is None or len(attentions) == 0: return None

        # Check if we're in global mode
        use_global = global_metrics_mode.get() == "all"

        # Get normalization mode
        norm_mode = global_norm_mode.get()

        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0

        # Determine if causal (GPT-2)
        layer_block = get_layer_block(encoder_model, layer_idx)
        is_causal = not hasattr(layer_block, "attention")

        # Get number of layers for rollout
        if is_causal:
            num_layers = len(encoder_model.h)
        else:
            num_layers = len(encoder_model.encoder.layer)

        # Get rollout layers setting
        use_all_layers = global_rollout_layers.get() == "all"

        # Use global_selected_tokens for span support
        selected_indices = []
        try:
            val = input.global_selected_tokens()
            if val:
                selected_indices = json.loads(val)
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

        # Fallback
        if not selected_indices:
            try:
                global_token = int(input.global_focus_token())
                if global_token >= 0:
                    selected_indices = [global_token]
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
                pass

        focus_indices = selected_indices if selected_indices else None # None means show all

        clean_tokens = tokens_data()

        # Get raw attention matrix - either specific layer/head or averaged across all
        if use_global:
            # Average attention across all layers and all heads
            att_layers = [layer[0].cpu().numpy() for layer in attentions]
            raw_att = np.mean(att_layers, axis=(0, 1))
        else:
            _li, _hi = _safe_lh(attentions, layer_idx, head_idx)
        raw_att = attentions[_li][0, _hi].cpu().numpy()

        # Apply normalization based on mode
        att = get_normalized_attention(raw_att, attentions, layer_idx, norm_mode, is_causal=False, use_all_layers=use_all_layers)
        # Note: We don't apply causal masking here as flow visualization handles it differently
        n_tokens = len(tokens)
        color_palette = ['#ff5ca9', '#3b82f6', '#8b5cf6', '#06b6d4', '#ec4899', '#6366f1', '#14b8a6', '#f43f5e', '#a855f7', '#0ea5e9']

        fig = go.Figure()

        # Calculate dynamic width based on token count to ensure enough horizontal space
        # Increased to 50 pixels per token for proper spacing even with long tokens
        min_pixels_per_token = 50
        calculated_width = max(1000, n_tokens * min_pixels_per_token)

        # Adjust block spacing to prevent horizontal overlap
        block_width = 0.95 / n_tokens  # Maximum spacing

        for i, tok in enumerate(tokens):
            # Clean token for display
            cleaned_tok = tok.replace("##", "").replace("Ġ", "")
            color = color_palette[i % len(color_palette)]
            x_pos = i / n_tokens + block_width / 2
            
            is_selected = (i in focus_indices) if focus_indices else True

            # Dynamically adjust font size for many tokens
            if n_tokens > 30:
                font_size = 9 if is_selected else 8
            elif n_tokens > 20:
                font_size = 11 if is_selected else 10
            else:
                font_size = 13 if is_selected else 10

            text_color = color if (focus_indices and is_selected) else "#111827"
            weight = 'bold' if (focus_indices and is_selected) else 'normal'
            
            fig.add_trace(go.Scatter(x=[x_pos], y=[1.05], mode='text', text=cleaned_tok, textfont=dict(size=font_size, color=text_color, family='monospace', weight=weight), showlegend=False, hoverinfo='skip'))
            fig.add_trace(go.Scatter(x=[x_pos], y=[-0.05], mode='text', text=cleaned_tok, textfont=dict(size=font_size, color=text_color, family='monospace', weight=weight), showlegend=False, hoverinfo='skip'))

        threshold = 0.04
        for i in range(n_tokens):
            for j in range(n_tokens):
                weight = att[i, j]
                if weight > threshold:
                    # Highlight line if source token is in selected set (or if no selection)
                    is_line_focused = (i in focus_indices) if focus_indices else True
                    
                    x_source = i / n_tokens + block_width / 2
                    x_target = j / n_tokens + block_width / 2
                    x_vals = [x_source, (x_source + x_target) / 2, x_target]
                    y_vals = [1, 0.5, 0]
                    if is_line_focused:
                        line_color = color_palette[i % len(color_palette)]
                        line_opacity = min(0.95, weight * 3)
                        line_width = max(2, weight * 15)
                    else:
                        line_color = '#2a2a2a'
                        line_opacity = 0.003
                        line_width = 0.1
                    
                    # Clean tokens for hovertext
                    cleaned_token_i = tokens[i].replace("##", "").replace("Ġ", "")
                    cleaned_token_j = tokens[j].replace("##", "").replace("Ġ", "")
                    
                    fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode='lines', line=dict(color=line_color, width=line_width), opacity=line_opacity, showlegend=False, hoverinfo='text' if is_line_focused else 'skip', hovertext=f"<b>{cleaned_token_i} to {cleaned_token_j}</b><br>Attention: {weight:.4f}"))

        # Build title with normalization indicator
        title_text = ""
        if norm_mode == "col":
            title_text = "<span style='color:#8b5cf6'>Column-normalized</span>"
        elif norm_mode == "rollout":
            rollout_end = num_layers - 1 if use_all_layers else layer_idx
            title_text = f"<span style='color:#06b6d4'>Rollout (0→{rollout_end})</span>"

        if focus_indices:
            token_spans = []
            for idx in focus_indices:
                focus_color = color_palette[idx % len(color_palette)]
                cleaned = tokens[idx].replace("##", "").replace("Ġ", "")
                token_spans.append(f"<span style='color:{focus_color}'>{cleaned}</span>")

            title_text += f" · <b>Focused: {', '.join(token_spans)}</b>"

        fig.update_layout(
            title=title_text,
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False, range=[-0.05, 1.05]),
            yaxis=dict(showgrid=False, showticklabels=False, zeroline=False, range=[-0.25, 1.25]),
            plot_bgcolor='#ffffff',
            paper_bgcolor='#ffffff',
            font=dict(color='#111827'),
            height=500,
            width=calculated_width,  # Dynamic width for horizontal spacing
            margin=dict(l=20, r=20, t=60, b=40),
            clickmode='event+select',
            hovermode='closest',
            dragmode=False,
            autosize=False  # Disable autosize to respect fixed width
        )

        # Configure the figure to prevent responsive resizing
        fig.update_layout(
            modebar=dict(orientation='v')
        )

        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            viz_header(
                numbered("attn.flow", "Attention Flow"),
                "Directed graph connecting tokens by attention weight. Only connections ≥0.04 displayed.", 
                """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Attention Flow</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Sankey-style diagram showing attention distribution. Line width is proportional to attention weight α<sub>ij</sub> between token pairs.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Threshold:</strong> Only connections with weight ≥ 0.04 are shown to reduce clutter.</p>
                
                <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                    <strong style='color:#8b5cf6;font-size:11px'>Line Width:</strong>
                    <div style='display:flex;justify-content:space-between;margin-top:6px;font-size:11px'>
                        <span style='color:#22c55e'>● Wide: High weight</span>
                        <span style='color:#eab308'>● Medium: Moderate</span>
                        <span style='color:#ef4444'>● Thin: Low weight</span>
                    </div>
                </div>
                
                <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                    ⚠️ Shows Query→Key, not information flow
                </p>
                """,
                show_calc_title=False,
                controls=[
                    ui.download_button("export_attention_flow_data", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px;"),
                    ui.tags.button(
                        "PNG",
                        onclick=f"downloadPlotlyPNG('attention-flow-plot', 'attention_flow')",
                        style="padding: 2px 8px; font-size: 10px; height: 24px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 4px; cursor: pointer;"
                    )
                ]
            ),
            ui.div({"class": "viz-description", "style": "margin-top: 20px; flex-shrink: 0;"}, ui.HTML(
                f"<strong style='color:#64748b'>{get_norm_mode_label(norm_mode, layer_idx, use_all_layers=use_all_layers, total_layers=num_layers)}</strong><br>" +
                "Traces attention weight patterns between tokens. Thicker lines indicate stronger attention. ⚠️ This shows weight distribution, not actual information flow through the network."
            )),
            ui.div(
                {"id": "attention-flow-plot", "style": "width: 100%; overflow-x: auto; overflow-y: hidden;"},
                ui.HTML(fig.to_html(include_plotlyjs='cdn', full_html=False, div_id="attention_flow_plot"))
            )
        )


    @output
    @render.ui
    def render_radar_view():
        res = get_active_result()
        if not res: return None
        # Restore input dependency for interactive updates
        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0
        
        # Use global mode from floating bar
        use_global = global_metrics_mode.get() == "all"
        mode = "cluster" if use_global else "single"

        # Get num_layers/heads for selector
        encoder_model = res.encoder_model
        is_gpt2 = not hasattr(encoder_model, "encoder")
        if is_gpt2: 
            num_layers = len(encoder_model.h)
            num_heads = encoder_model.h[0].attn.num_heads
        else: 
            num_layers = len(encoder_model.encoder.layer)
            num_heads = encoder_model.encoder.layer[0].attention.self.num_attention_heads
        
        return ui.div(
            {"class": "card card-compact-height", "style": "height: 100%;"},
            viz_header(
                numbered("attn.head_spec", "Head Specialization"),
                "Radar chart profiling this head's attention distribution across 7 linguistic dimensions.",
                """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Head Specialization</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Profiles what linguistic patterns each attention head focuses on-an approximation of functional specialization, not ground truth.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> Attention mass aggregated by token category using POS tagging.</p>

                <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                    <strong style='color:#8b5cf6;font-size:11px'>7 Dimensions:</strong>
                    <div style='display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-top:6px;font-size:10px'>
                        <span style='color:#3b82f6'>● Syntax</span>
                        <span style='color:#22c55e'>● Semantics</span>
                        <span style='color:#f59e0b'>● CLS Focus</span>
                        <span style='color:#8b5cf6'>● Punctuation</span>
                        <span style='color:#ef4444'>● Entities</span>
                        <span style='color:#06b6d4'>● Long-range</span>
                        <span style='color:#ec4899'>● Self-attention</span>
                    </div>
                </div>

                <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                    ⚠️ POS-based heuristic - may miss non-linguistic patterns
                </p>
                """,
                show_calc_title=False,
                controls=[
                    ui.download_button("export_head_spec_unique_legacy", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px; display: inline-flex; align-items: center; justify-content: center;"),
                    ui.tags.button(
                        "PNG",
                        onclick="downloadPlotlyPNG('radar-chart-container-legacy', 'head_specialization')",
                        style="padding: 2px 8px; font-size: 10px; height: 24px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 4px; cursor: pointer;"
                    )
                ]
            ),
            ui.div({"id": "radar-chart-container-legacy"}, head_specialization_radar(res, layer_idx, head_idx, mode)),
             ui.HTML(f"""
                <div class="radar-explanation" style="font-size: 11px; color: #64748b; line-height: 1.6; padding: 12px; background: white; border-radius: 8px; margin-top: auto; border: 1px solid #e2e8f0; padding-bottom: 4px; text-align: center;">
                    <strong style="color: #ff5ca9;">Specialization Dimensions</strong> - click any to see detailed explanation:<br>
                    <div style="display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; justify-content: center;">
                        <span class="metric-tag" onclick="showMetricModal('Syntax', 0, 0)">Syntax</span>
                        <span class="metric-tag" onclick="showMetricModal('Semantics', 0, 0)">Semantics</span>
                        <span class="metric-tag" onclick="showMetricModal('CLS Focus', 0, 0)">CLS Focus</span>
                        <span class="metric-tag" onclick="showMetricModal('Punctuation', 0, 0)">Punctuation</span>
                        <span class="metric-tag" onclick="showMetricModal('Entities', 0, 0)">Entities</span>
                        <span class="metric-tag" onclick="showMetricModal('Long-range', 0, 0)">Long-range</span>
                        <span class="metric-tag" onclick="showMetricModal('Self-attention', 0, 0)">Self-attention</span>
                    </div>
                </div>
            """)
        )



    @output
    @render.ui
    def radar_plot_internal():
        res = get_active_result()
        if not res: return None
        
        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0
        
        # Use global mode from floating bar: "all" -> cluster, otherwise -> single
        use_global = global_metrics_mode.get() == "all"
        mode = "cluster" if use_global else "single"
        
        return head_specialization_radar(res, layer_idx, head_idx, mode, suffix="")

    # -------------------------------------------------------------------------
    # RENDERERS
    # -------------------------------------------------------------------------

    @output
    @render.ui
    def render_tree_view():
        res = get_active_result()
        if not res: return None
        
        # Check if we're in global mode
        use_global = global_metrics_mode.get() == "all"
        
        # Use global inputs for layer and head
        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0
        
        # Use global_selected_tokens for span support - Tree View uses only the FIRST selected token as root
        selected_indices = []
        try:
            val = input.global_selected_tokens()
            if val:
                selected_indices = json.loads(val)
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass
            
        # Fallback
        if not selected_indices:
            try:
                global_token = int(input.global_focus_token())
                if global_token >= 0:
                    selected_indices = [global_token]
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
                pass
        
        root_idx = selected_indices[0] if selected_indices else 0
        
        try:
            top_k_val = int(input.global_topk())
        except Exception:
            top_k_val = 3

        # Get normalization mode
        norm_mode = global_norm_mode.get()

        tree_png_filename = generate_export_filename("attention_tree", "png", is_b=False, incl_timestamp=False, data_type="dependency")
        return ui.div(
            {"class": "card card-compact-height", "style": "height: 100%;"},
            viz_header(numbered("attn.tree", "Attention Dependency Tree"),
                        "Recursive expansion of the focus token's top-k attention connections into a multi-level tree.",
                        """
                        <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Attention Dependency Tree</strong>
                        <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Hierarchical view of which tokens the selected focus token attends to most strongly-shows attention structure, not syntactic dependencies.</p>
                        <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> Tree built recursively from attention weights starting at the selected root token.</p>

                        <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                            <strong style='color:#8b5cf6;font-size:11px'>Visual Encoding:</strong>
                            <div style='display:flex;justify-content:space-between;margin-top:6px;font-size:11px'>
                                <span style='color:#22c55e'>● Large node: High weight</span>
                                <span style='color:#eab308'>● Med node: Moderate</span>
                                <span style='color:#ef4444'>● Small: Low weight</span>
                            </div>
                        </div>

                        <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                            ⚠️ Attention structure ≠ syntactic dependency parse
                        </p>
                        """,
                        show_calc_title=False,
                        controls=[
                            ui.download_button("export_tree_data", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px; display: inline-flex; align-items: center; justify-content: center;"),
                            ui.download_button("export_topk_attention", "Top-K CSV", style="padding: 2px 8px; font-size: 10px; height: 24px; display: inline-flex; align-items: center; justify-content: center;"),
                            ui.tags.button(
                                "PNG",
                                onclick=f"downloadD3PNG('tree-viz-container', '{tree_png_filename}')",
                                style="padding: 2px 8px; font-size: 10px; height: 24px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 4px; cursor: pointer;"
                            )
                        ]
            ),
            ui.div({"class": "viz-description"}, "Edge labels show attention weights. Change root token via floating toolbar."),
            ui.div({"id": "tree-viz-container"}, get_influence_tree_ui(res, root_idx, layer_idx, head_idx, suffix="", use_global=use_global, max_depth=top_k_val, top_k=top_k_val, norm_mode=norm_mode))
        )

    # -------------------------------------------------------------------------
    # MODEL B RENDERERS (For Comparison Mode)
    # -------------------------------------------------------------------------

    @output
    @render.ui
    def render_embedding_table_B():
        res = get_active_result("_B")
        if not res:
            return None
        try: top_k = int(input.global_topk())
        except Exception: top_k = 3
        return get_embedding_table(res, top_k=top_k, suffix="_B")

    @output
    @render.ui
    def render_segment_table_B():
        res = get_active_result("_B")
        if not res:
            return None
        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4("Segment Embeddings"),
            ui.p("Encodes sentence membership (A or B), allowing BERT to reason about relationships between sentence pairs. When more than two sentences are provided, all sentences beyond the first are treated as Sentence B.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_segment_embedding_view(res)
        )

    @output
    @render.ui
    def render_posenc_table_B():
        res = get_active_result("_B")
        if not res:
            return None
        try: top_k = int(input.global_topk())
        except Exception: top_k = 3
        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4("Positional Embeddings"),
            ui.p("Position Lookup (Order)", style="font-size:11px; color:#6b7280; margin-bottom:8px;"),
            get_posenc_table(res, top_k=top_k, suffix="_B")
        )

    @output
    @render.ui
    def render_sum_layernorm_B():
        res = get_active_result("_B")
        if not res:
            return None
        encoder_model = res.encoder_model
        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4("Sum & Layer Normalization"),
            ui.p("Sum of all embeddings + layer normalization.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_sum_layernorm_view(res, encoder_model, suffix="_B")
        )

    @output
    @render.ui
    def render_qkv_table_B():
        res = get_active_result("_B")
        if not res:
            return None
        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: top_k = int(input.global_topk())
        except Exception: top_k = 3

        # Get normalization mode
        norm_mode = global_norm_mode.get()
        use_global = global_metrics_mode.get() == "all"

        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.div(
                {"class": "header-simple"},
                ui.h4("Q/K/V Projections")
            ),
            ui.p("Query, Key, Value projections with magnitude, alignment, and directional analysis.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_qkv_table(res, layer_idx, top_k=top_k, suffix="_B", norm_mode=norm_mode, use_global=use_global)
        )

    @output
    @render.ui
    def render_scaled_attention_B():
        res = get_active_result("_B")
        if not res:
            return None
            
        # Use global_selected_tokens_B for span support
        selected_indices = []
        try:
            val = input.global_selected_tokens_B()
            if val:
                selected_indices = json.loads(val)
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass
            
        # Fallback
        if not selected_indices:
             # Legacy fallback removed for B to ensure independence or default to [0]
             pass
        
        focus_indices = selected_indices if selected_indices else [0]

        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0
        try: top_k = int(input.global_topk())
        except Exception: top_k = 3

        # Get normalization mode
        norm_mode = global_norm_mode.get()
        use_global = global_metrics_mode.get() == "all"

        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            viz_header(
                numbered("attn.scaled", "Scaled Dot-Product Attention"),
                "Per-token breakdown of Q·K scoring and softmax weighting for the selected query position.",
                """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Scaled Dot-Product Attention</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Shows how attention scores are computed between token pairs, determining which tokens influence each other's representations.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> <code style='font-size:10px;background:rgba(255,255,255,0.1);padding:2px 6px;border-radius:4px'>softmax(QK<sup>T</sup>/√d<sub>k</sub>)</code> - scaling prevents gradient saturation</p>

                <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                    <strong style='color:#8b5cf6;font-size:11px'>Score Interpretation:</strong>
                    <div style='display:flex;justify-content:space-between;margin-top:6px;font-size:11px'>
                        <span style='color:#22c55e'>● High: Strong Q·K match</span>
                        <span style='color:#eab308'>● Med: Partial</span>
                        <span style='color:#ef4444'>● Low: Weak</span>
                    </div>
                </div>

                <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                    ⚠️ High score ≠ high influence (Value magnitudes matter)
                </p>
                """,
                subtitle=f"(Layer {layer_idx} · Head {head_idx})",
                show_calc_title=False,
                controls=[
                    ui.download_button("export_scaled_attention_B", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px;")
                ]
            ),
            get_scaled_attention_view(res, layer_idx, head_idx, focus_indices, top_k=top_k, norm_mode=norm_mode, use_global=use_global)
        )

    @output
    @render.ui
    def render_ffn_B():
        res = get_active_result("_B")
        if not res:
            return None
        try: layer = int(input.global_layer())
        except Exception: layer = 0
        return ui.div(
            {"class": "card", "style": "height: 100%;"}, 
            ui.h4("Feed-Forward Network"), 
            ui.p("Expansion -> Activation -> Projection", style="font-size:11px; color:#6b7280; margin-bottom:8px;"),
            get_ffn_view(res, layer, suffix="_B")
        )

    @output
    @render.ui
    def render_add_norm_B():
        res = get_active_result("_B")
        if not res:
            return None
        try: layer = int(input.global_layer())
        except Exception: layer = 0
        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4("Add & Norm"),
            ui.p("Residual Connection + Layer Normalization", style="font-size:11px; color:#6b7280; margin-bottom:8px;"),
            get_add_norm_view(res, layer, suffix="_B")
        )

    @output
    @render.ui
    def render_add_norm_post_ffn_B():
        res = get_active_result("_B")
        if not res:
            return None
        try: layer = int(input.global_layer())
        except Exception: layer = 0
        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4("Add & Norm (Post-FFN)"),
            ui.p("Second residual connection and Layer Normalization within the Transformer block, applied after the Feed-Forward Network. Completes the standard Transformer block architecture: Attention → Add&Norm → FFN → Add&Norm.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_add_norm_post_ffn_view(res, layer, suffix="_B")
        )

    @output
    @render.ui
    def render_layer_output_B():
        res = get_active_result("_B")
        if not res:
            return None
        encoder_model = res.encoder_model
        if hasattr(encoder_model, "encoder"): # BERT
            num_layers = len(encoder_model.encoder.layer)
        else: # GPT-2
            num_layers = len(encoder_model.h)
        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            ui.h4(numbered("attn.hidden_states", "Hidden States")),
            ui.p("Contextualized vector representations output by each Transformer layer. Unlike static embeddings, these encode both the token's original meaning and information aggregated from other positions through attention. Early layers capture syntax; deeper layers encode abstract semantics.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
            get_layer_output_view(res, num_layers - 1, suffix="_B")
        )

    @output
    @render.ui
    def render_mlm_predictions_B():
        res = get_active_result("_B")
        if not res:
            return None

        try:
            is_cpm = active_compare_prompts.get()
        except Exception:
            is_cpm = False

        # Determine if we should show predictions based on the ACTUAL loaded model for B
        # Use res_B directly if it exists, otherwise use Model Manager? No, res is source of truth.
        encoder_model_B_local = res.encoder_model
        model_family = ui_model_type(encoder_model_B_local)

        # Reconstruct text from tokenizer to avoid reactivity from input.text_input()
        tokens = res.tokens
        tokenizer = res.tokenizer
        text = tokenizer.convert_tokens_to_string(tokens)

        is_bert = model_family == "bert"
        use_mlm = True  # Always show predictions

        try: top_k = int(input.global_topk())
        except Exception: top_k = 3

        # Interactive Mode Logic (BERT only)
        manual_mode = False
        custom_mask_indices = None

        if is_bert:
            try: manual_mode = input.mlm_interactive_mode_B()
            except Exception: manual_mode = False

            if manual_mode:
                try: custom_mask_indices = input.manual_mask_indices_B()
                except Exception: custom_mask_indices = None

        # JS for Interactive Masking (Model B)
        js_script_B = ui.HTML("""
        <script>
        // Ensure toggleMask function exists (may already be defined by Model A)
        if (typeof window.toggleMask === 'undefined') {
            window.toggleMask = function(index, modelPrefix) {
                modelPrefix = modelPrefix || 'A';
                const chip = document.querySelector('.token-chip[data-idx="' + index + '"][data-prefix="' + modelPrefix + '"]');
                if (chip) {
                    chip.click();
                } else {
                    $('[data-index="' + index + '"][data-model="' + modelPrefix + '"]').toggleClass('masked-active');
                }
            };
        }

        // Handler for Model B Predict Masked button
        $(document).off('click', '#run_custom_mask_B').on('click', '#run_custom_mask_B', function() {
            var indices = [];
            $('.maskable-token[data-model="B"].masked-active').each(function() {
                indices.push(parseInt($(this).attr('data-index')));
            });
            Shiny.setInputValue('manual_mask_indices_B', indices, {priority: 'event'});
        });
        </script>
        """)

        # Prepare viz_header arguments
        if model_family == "reranker":
            title = "Query-Passage Relevance Score"
            desc = "Shows the reranker's raw relevance logit for the complete query-passage pair. Higher scores indicate that the passage is considered more relevant to the query."
            tooltip = """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Query-Passage Relevance Score (Reranker)</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> A single score measuring how relevant the passage is to the query after both are processed jointly by the cross-encoder.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> The final [CLS] representation is pooled and passed through the trained classification head to produce one relevance logit.</p>
                <p style='margin:0'><strong style='color:#3b82f6'>Interpretation:</strong> Higher means more relevant. The value is a raw logit, not a probability, and is most useful for comparing candidate passages scored by the same model.</p>
            """
            extra_controls = None
        elif is_bert:
            title = "Masked Token Predictions (MLM)"
            desc = "Demonstrates BERT's bidirectional language understanding by iteratively masking each token and predicting the most likely original based on full surrounding context from both directions."
            tooltip = """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Masked Token Predictions (MLM) (BERT)</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Reveals BERT's predictions when each token is masked, showing what the model considers plausible given bidirectional context.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> Each token is iteratively masked; the model predicts the most likely original using context from both left and right. Top-k predictions with probabilities are displayed.</p>
                <p style='margin:0'><strong style='color:#3b82f6'>Limitation:</strong> Predictions reflect training data statistics-high confidence in stereotypical associations may indicate learned biases rather than linguistic understanding.</p>
            """
            
            # Interactive Mode Toggle
            try: manual_mode = input.mlm_interactive_mode_B()
            except Exception: manual_mode = False
            
            if manual_mode:
                try: custom_mask_indices = input.manual_mask_indices_B()
                except Exception: custom_mask_indices = None
            
            # Custom Toggle Button for Interactive Mode (Style: Norm/Similarity)
            # User wants "Toggle Masks" text, pink style like Norm buttons.
            # We use radio-group styling for consistency.
            active_class = "active" if manual_mode else ""
            
            # Inject CSS for the button to ensure it looks correct even if classes are missing
            # Note: We reuse the same class names but ensure style is present
            button_style = """
            <style>
            .toggle-masks-btn {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                padding: 4px 12px;
                background: #f1f5f9;
                color: #64748b;
                border-radius: 6px;
                font-size: 11px;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.2s;
                border: 1px solid transparent;
                user-select: none;
            }
            .toggle-masks-btn:hover {
                background: #e2e8f0;
                color: #334155;
            }
            .toggle-masks-btn.active {
                background: #ff5ca9; /* Pink */
                color: white;
                box-shadow: 0 2px 6px rgba(255, 92, 169, 0.3);
            }
            .toggle-masks-btn.active:hover {
                background: #f43f8e;
            }
            </style>
            """
            
            extra_controls = [ui.HTML(f"""
            {button_style}
            <div class='control-group' style='display:flex; align-items:center;'>
                <div class='radio-group'>
                    <span class='toggle-masks-btn {active_class}' 
                          onclick="Shiny.setInputValue('mlm_interactive_mode_B', !{str(manual_mode).lower()}, {{priority: 'event'}});">
                        {'Go back' if manual_mode else 'Toggle Masks'}
                    </span>
                </div>
            </div>
            """)]
        else:
            title = "Next Token Predictions (Causal)"
            desc = "Shows GPT-2's autoregressive next-token probability distribution, predicting what token is most likely to follow the sequence based solely on preceding (left) context."
            tooltip = """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Next Token Predictions (Causal) (GPT-2)</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Displays the model's probabilistic forecast for the *next* token in the sequence, based on all preceding tokens.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> Standard causal language modeling: P(token_t | token_1...token_{t-1}). The model outputs a probability distribution over the vocabulary; top-k candidates shown.</p>
                <p style='margin:0'><strong style='color:#3b82f6'>Limitation:</strong> Purely statistical prediction based on training data; "plausible" continuations may not be factually correct or logically consistent.</p>
            """
            extra_controls = None

        return ui.div(
            {"class": "card card-compact-height", "style": "height: 100%;"},
            js_script_B,
            viz_header(
                numbered("attn.mlm", title), 
                desc, 
                tooltip, 
                controls=extra_controls
            ),
            get_output_probabilities(res, use_mlm, text, suffix="_B", top_k=top_k, manual_mode=manual_mode, custom_mask_indices=custom_mask_indices,
                                     candidates=_peer_candidates("_B"))
        )

    @output
    @render.ui
    def render_radar_view_B():
        res = get_active_result("_B")
        if not res:
            return None
        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0
        
        # Use global mode from floating bar for consistency with Model A
        use_global = global_metrics_mode.get() == "all"
        mode = "cluster" if use_global else "single"
        
        return ui.div(
            {"class": "card card-compact-height", "style": "height: 100%;"},
            viz_header(
                numbered("attn.head_spec", "Head Specialization"),
                "Radar chart profiling this head's attention distribution across 7 linguistic dimensions.",
                """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Head Specialization</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Profiles what linguistic patterns each attention head focuses on-an approximation of functional specialization, not ground truth.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> Attention mass aggregated by token category using POS tagging.</p>

                <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                    <strong style='color:#8b5cf6;font-size:11px'>7 Dimensions:</strong>
                    <div style='display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-top:6px;font-size:10px'>
                        <span style='color:#3b82f6'>● Syntax</span>
                        <span style='color:#22c55e'>● Semantics</span>
                        <span style='color:#f59e0b'>● CLS Focus</span>
                        <span style='color:#8b5cf6'>● Punctuation</span>
                        <span style='color:#ef4444'>● Entities</span>
                        <span style='color:#06b6d4'>● Long-range</span>
                        <span style='color:#ec4899'>● Self-attention</span>
                    </div>
                </div>

                <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                    ⚠️ POS-based heuristic - may miss non-linguistic patterns
                </p>
                """,
                show_calc_title=False,
                controls=[
                    ui.download_button("export_head_spec_unique_B", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px; display: inline-flex; align-items: center; justify-content: center;"),
                    ui.tags.button(
                        "PNG",
                        onclick="downloadPlotlyPNG('radar-chart-container-B', 'head_specialization_B')",
                        style="padding: 2px 8px; font-size: 10px; height: 24px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 4px; cursor: pointer;"
                    )
                ]
            ),
            ui.div({"id": "radar-chart-container-B"}, head_specialization_radar(res, layer_idx, head_idx, mode, suffix="_B")),
            ui.HTML("""
                <div class="radar-explanation" style="font-size: 11px; color: #64748b; line-height: 1.6; padding: 12px; background: white; border-radius: 8px; margin-top: auto; border: 1px solid #e2e8f0; padding-bottom: 4px; text-align: center;">
                    <strong style="color: #ff5ca9;">Specialization Dimensions</strong> - click any to see detailed explanation:<br>
                    <div style="display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; justify-content: center;">
                        <span class="metric-tag" onclick="showMetricModal('Syntax', 0, 0)">Syntax</span>
                        <span class="metric-tag" onclick="showMetricModal('Semantics', 0, 0)">Semantics</span>
                        <span class="metric-tag" onclick="showMetricModal('CLS Focus', 0, 0)">CLS Focus</span>
                        <span class="metric-tag" onclick="showMetricModal('Punctuation', 0, 0)">Punctuation</span>
                        <span class="metric-tag" onclick="showMetricModal('Entities', 0, 0)">Entities</span>
                        <span class="metric-tag" onclick="showMetricModal('Long-range', 0, 0)">Long-range</span>
                        <span class="metric-tag" onclick="showMetricModal('Self-attention', 0, 0)">Self-attention</span>
                    </div>
                </div>
            """)
        )


    @output
    @render.ui
    def render_tree_view_B():
        res = get_active_result("_B")
        if not res:
            return None

        # Use global_selected_tokens_B for span support - Tree View uses only the FIRST selected token as root
        selected_indices = []
        try:
            val = input.global_selected_tokens_B()
            if val:
                selected_indices = json.loads(val)
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass
            
        # Fallback
        if not selected_indices:
            try:
                global_token = int(input.global_focus_token())
                if global_token >= 0:
                    selected_indices = [global_token]
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
                pass
        
        
        # Safety: Filter indices to be within bounds
        tokens_B = res.tokens
        if selected_indices:
            selected_indices = [idx for idx in selected_indices if idx < len(tokens_B)]
            
        root_idx = selected_indices[0] if selected_indices else 0

        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0
        

        try: top_k = int(input.global_topk())
        except Exception: top_k = 3

        # Get normalization mode and global mode
        norm_mode = global_norm_mode.get()
        use_global = global_metrics_mode.get() == "all"  # Ensure reactive dependency

        clean_tokens = [t.replace("##", "") if t.startswith("##") else t.replace("Ġ", "") for t in tokens_B]
        choices = {str(i): f"{i}: {t}" for i, t in enumerate(clean_tokens)}

        tree_png_filename_b = generate_export_filename("attention_tree", "png", is_b=True, incl_timestamp=False, data_type="dependency")
        return ui.div(
            {"class": "card card-compact-height", "style": "height: 100%;"},
            viz_header(
                numbered("attn.tree", "Attention Dependency Tree"),
                "Recursive expansion of the focus token's top-k attention connections into a multi-level tree.",
                """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Attention Dependency Tree</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Hierarchical view of which tokens the selected focus token attends to most strongly-shows attention structure, not syntactic dependencies.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> Tree built recursively from attention weights starting at the selected root token.</p>

                <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                    <strong style='color:#8b5cf6;font-size:11px'>Visual Encoding:</strong>
                    <div style='display:flex;justify-content:space-between;margin-top:6px;font-size:11px'>
                        <span style='color:#22c55e'>● Large node: High weight</span>
                        <span style='color:#eab308'>● Med node: Moderate</span>
                        <span style='color:#ef4444'>● Small: Low weight</span>
                    </div>
                </div>

                <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                    ⚠️ Attention structure ≠ syntactic dependency parse
                </p>
                """,
                show_calc_title=False,
                controls=[
                    ui.download_button("export_tree_data_B", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px; display: inline-flex; align-items: center; justify-content: center;"),
                    ui.tags.button(
                        "PNG",
                        onclick=f"downloadD3PNG('tree-viz-container-B', '{tree_png_filename_b}')",
                        style="padding: 2px 8px; font-size: 10px; height: 24px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 4px; cursor: pointer;"
                    )
                ]
            ),
            ui.div({"class": "viz-description"}, "Edge labels show attention weights. Change root token via floating toolbar."),
            ui.div({"id": "tree-viz-container-B"}, get_influence_tree_ui(res, root_idx, layer_idx, head_idx, suffix="_B", use_global=use_global, top_k=top_k, max_depth=top_k, norm_mode=norm_mode))
        )


    @output
    @render.ui
    def render_global_metrics_B():
        res = get_active_result("_B")
        if not res:
            return None
        
        # Check if we should use all layers/heads or specific selection
        use_all = global_metrics_mode.get() == "all"
        
        if use_all:
            layer_idx = None
            head_idx = None
            subtitle = "All Layers · All Heads"
        else:
            try: layer_idx = int(input.global_layer())
            except Exception: layer_idx = 0
            try: head_idx = int(input.global_head())
            except Exception: head_idx = 0
            subtitle = f"Layer {layer_idx} · Head {head_idx}"

        # Get Scale
        try: use_full_scale = input.global_scale_full()
        except Exception: use_full_scale = False

        # Get normalization mode
        norm_mode = global_norm_mode.get()

        return ui.div(
            {"class": "card"},
            viz_header(
                numbered("attn.metrics", "Attention Metrics"),
                "Summary statistics for the selected head's attention distribution, or global aggregate across all heads.",
                """
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Attention Metrics</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Quantitative measures characterizing attention behavior-descriptive statistics, not quality judgments.</p>

                <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                    <strong style='color:#8b5cf6;font-size:11px'>Key Metrics:</strong>
                    <div style='display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-top:6px;font-size:10px'>
                        <span style='color:#22c55e'>● Confidence: max weight</span>
                        <span style='color:#3b82f6'>● Focus: entropy</span>
                        <span style='color:#f59e0b'>● Sparsity: % zeros</span>
                        <span style='color:#8b5cf6'>● Balance: distribution</span>
                    </div>
                </div>

                <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                    ⚠️ Describes shape, not whether attention is "correct"
                </p>
                """,
                subtitle=subtitle,
                show_calc_title=False,
                controls=[
                    ui.download_button("export_attention_metrics_single_B", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px;")
                ]
            ),
            get_metrics_display(res, layer_idx=layer_idx, head_idx=head_idx, use_full_scale=use_full_scale, baseline_stats=baseline_stats.get(), norm_mode=norm_mode)
        )

    @output
    @render.ui
    def attention_map_B():
        res = get_active_result("_B")
        if not res:
            return None
        tokens, attentions, hidden_states, encoder_model = res.tokens, res.attentions, res.hidden_states, res.encoder_model
        if attentions is None or len(attentions) == 0:
            return None

        # Get normalization mode
        norm_mode = global_norm_mode.get()

        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0

        layer_block = get_layer_block(encoder_model, layer_idx)
        is_causal = not hasattr(layer_block, "attention")

        # Get number of layers
        if is_causal:
            num_layers = len(encoder_model.h)
        else:
            num_layers = len(encoder_model.encoder.layer)

        # Get rollout layers setting
        use_all_layers = global_rollout_layers.get() == "all"

        # Get raw attention
        use_global = global_metrics_mode.get() == "all"
        if use_global:
            # Average attention across all layers and all heads
            att_layers = [layer[0].cpu().numpy() for layer in attentions]
            raw_att = np.mean(att_layers, axis=(0, 1))
        else:
            _li, _hi = _safe_lh(attentions, layer_idx, head_idx)
        raw_att = attentions[_li][0, _hi].cpu().numpy()

        # Apply normalization
        att = get_normalized_attention(raw_att, attentions, layer_idx, norm_mode, is_causal=is_causal, use_all_layers=use_all_layers)

        # Apply causal masking for non-rollout modes
        if is_causal and norm_mode != "rollout":
            att = att.copy()
            att[np.triu_indices_from(att, k=1)] = np.nan
        # The mask leaves the upper triangle blank, which has to be declared:
        # without the note the panel looks like a model that simply pays no
        # attention forwards. Side A says this already; side B did not, so a
        # GPT-2 in slot B showed a half-empty map with no explanation.
        causal_desc = (
            " <span style='color:#ef4444;font-weight:bold;'>(Causal Mask Applied)</span>"
            if is_causal else ""
        )

        # ── Compare-mode delta: fetch Model A attention for same layer/head ──
        att_A_matrix = None
        is_comparing = active_compare_models.get()
        if is_comparing:
            try:
                res_A = get_active_result()
                if res_A:
                    att_A_raw, enc_A = res_A.attentions, res_A.encoder_model
                    if att_A_raw and len(att_A_raw) > layer_idx:
                        if use_global:
                            att_A_layers = [layer[0].cpu().numpy() for layer in att_A_raw]
                            raw_A = np.mean(att_A_layers, axis=(0, 1))
                        else:
                            n_heads_A = att_A_raw[layer_idx].shape[1]
                            h_idx_A = min(head_idx, n_heads_A - 1)
                            raw_A = att_A_raw[layer_idx][0, h_idx_A].cpu().numpy()
                        is_causal_A = not hasattr(get_layer_block(enc_A, layer_idx), "attention")
                        att_A_matrix = get_normalized_attention(raw_A, att_A_raw, layer_idx, norm_mode, is_causal=is_causal_A, use_all_layers=use_all_layers)
            except Exception:
                att_A_matrix = None

        has_delta = att_A_matrix is not None and att_A_matrix.shape == att.shape

        # Clean tokens for display in the heatmap
        # Add index suffix ONLY to duplicate tokens (Plotly merges duplicate labels otherwise)
        base_tokens = [t.replace("##", "").replace("Ġ", "") for t in tokens]

        # Count occurrences of each token
        from collections import Counter
        token_counts = Counter(base_tokens)

        # Track occurrence number for each token
        occurrence_tracker = {}
        cleaned_tokens = []
        for t in base_tokens:
            if token_counts[t] > 1:
                # Duplicate token - add occurrence number
                occurrence_tracker[t] = occurrence_tracker.get(t, 0) + 1
                cleaned_tokens.append(f"{t}_{occurrence_tracker[t]}")
            else:
                # Unique token - no suffix
                cleaned_tokens.append(t)

        L_B = len(tokens)

        # Build customdata + hovertemplate with optional delta
        custom_B = np.empty((L_B, L_B, 2), dtype=object)
        for i in range(L_B):
            for j in range(L_B):
                if is_causal and j > i:
                    custom_B[i, j, :] = [None, None]
                    continue
                custom_B[i, j, 0] = f"{att[i, j]:.4f}" if not np.isnan(att[i, j]) else None
                if has_delta and not np.isnan(att[i, j]):
                    delta = float(att[i, j]) - float(att_A_matrix[i, j])
                    sign = "+" if delta >= 0 else ""
                    custom_B[i, j, 1] = f"{sign}{delta:.4f}"
                else:
                    custom_B[i, j, 1] = None

        if has_delta:
            hover_B = (
                "<b>Query Token:</b> %{y}<br><b>Key Token:</b> %{x}<br>"
                "<b>Attention:</b> %{customdata[0]}<br>"
                "<b style='color:#ff5ca9'>Δ (B − A): %{customdata[1]}</b>"
                "<extra></extra>"
            )
        else:
            hover_B = (
                "<b>Query Token:</b> %{y}<br><b>Key Token:</b> %{x}<br>"
                "<b>Attention:</b> %{customdata[0]}"
                "<extra></extra>"
            )

        # Custom colorscale for attention map (White -> Blue -> Dark Blue)
        att_colorscale = [
            [0.0, '#ffffff'],
            [0.1, '#f0f9ff'],
            [0.3, '#bae6fd'],
            [0.6, '#3b82f6'],
            [1.0, '#1e3a8a']
        ]

        # Convert attention matrix: replace NaN with None for proper gap handling (no hover)
        att_list = []
        rows, cols = att.shape
        for i in range(rows):
            row = []
            for j in range(cols):
                if np.isnan(att[i, j]):
                    row.append(None)
                else:
                    row.append(float(att[i, j]))
            att_list.append(row)

        # Use go.Heatmap with list data for proper None/gap handling
        fig = go.Figure(data=go.Heatmap(
            z=att_list,
            x=cleaned_tokens,
            y=cleaned_tokens,
            colorscale=att_colorscale,
            zmin=0,
            zmax=1,
            customdata=custom_B,
            hovertemplate=hover_B,
            hoverongaps=False,  # Don't show hover for None/gap cells
            colorbar=dict(
                title=dict(
                    text="Attention",
                    font=dict(color="#64748b", size=11)
                ),
                tickfont=dict(color="#64748b", size=10)
            ),
        ))

        # --- Highlight Selected Token Logic (Span Support) ---
        selected_indices = []
        try:
            val = input.global_selected_tokens_B()
            if val:
                selected_indices = json.loads(val)
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

        if not selected_indices:
            try:
                single = int(input.global_focus_token())
                if single != -1:
                    selected_indices = [single]
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
                pass

        # Prepare styled ticks
        styled_tokens = []
        for i, tok in enumerate(cleaned_tokens):
            safe_tok = _html.escape(tok)
            if i in selected_indices:
                styled_tokens.append(f"<span style='color:#ec4899; font-weight:bold; font-size:12px'>{safe_tok}</span>")
            else:
                styled_tokens.append(safe_tok)

        # Highlight Row/Column Shapes for ALL selected tokens
        for selected_idx in selected_indices:
            if selected_idx >= 0 and selected_idx < len(cleaned_tokens):
                 fig.add_shape(type="rect",
                    x0=-0.5, x1=len(cleaned_tokens)-0.5,
                    y0=selected_idx-0.5, y1=selected_idx+0.5,
                    fillcolor="rgba(236, 72, 153, 0.15)",
                    line=dict(color="#ec4899", width=1),
                    layer="above"
                 )
                 fig.add_shape(type="rect",
                    x0=selected_idx-0.5, x1=selected_idx+0.5,
                    y0=-0.5, y1=len(cleaned_tokens)-0.5,
                    fillcolor="rgba(236, 72, 153, 0.15)",
                    line=dict(color="#ec4899", width=1),
                    layer="above"
                 )

        # Consistent Layout
        # Dynamic title based on mode and normalization
        norm_label = get_norm_mode_label(norm_mode, layer_idx, use_all_layers=use_all_layers, total_layers=num_layers)
        if use_global:
            title_text = f"Attention Heatmap - Averaged (All Layers · Heads)"
        else:
            title_text = f"Attention Heatmap - Layer {layer_idx}, Head {head_idx}"

        # Add normalization indicator to title
        if norm_mode == "col":
            title_text += " · <span style='color:#8b5cf6'>Column-normalized</span>"
        elif norm_mode == "rollout":
            rollout_end = num_layers - 1 if use_all_layers else layer_idx
            title_text += f" · <span style='color:#06b6d4'>Rollout (0→{rollout_end})</span>"
        
        fig.update_layout(
             title=dict(
                text=title_text,
                x=0.5,
                y=0.98,
                xanchor='center',
                yanchor='top',
                font=dict(size=14, color="#334155")
            ),
            xaxis_title="Key (attending to)",
            yaxis_title="Query (attending from)",
            margin=dict(l=40, r=10, t=40, b=40),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#64748b", family="Inter"),
            xaxis=dict(
                tickfont=dict(size=10),
                ticktext=styled_tokens,
                tickvals=list(range(len(cleaned_tokens))),
                title=dict(font=dict(size=11))
            ),
            yaxis=dict(
                tickfont=dict(size=10),
                ticktext=styled_tokens,
                tickvals=list(range(len(cleaned_tokens))),
                autorange='reversed',
                title=dict(font=dict(size=11))
            ),

        )

        # Get normalization label
        norm_label = get_norm_mode_label(norm_mode, layer_idx, use_all_layers=use_all_layers, total_layers=num_layers)

        return ui.div(
            {"class": "card", "style": "height: 100%; display: flex; flex-direction: column;"},
            viz_header(
                numbered("attn.multihead", "Multi-Head Attention"),
                "Full attention weight matrix for the selected head. Rows are query tokens, columns are key tokens.",
                ui.HTML("""
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Multi-Head Attention</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Shows how each token distributes its attention across all other tokens. Each cell (i,j) represents the attention weight from query token i to key token j.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Calculation:</strong> <code style='font-size:10px;background:rgba(255,255,255,0.1);padding:2px 6px;border-radius:4px'>Attention = softmax(QK<sup>T</sup>/√d<sub>k</sub>)V</code></p>
                
                <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                    <strong style='color:#8b5cf6;font-size:11px'>Color Scale (Blue):</strong>
                    <div style='display:flex;justify-content:space-between;margin-top:6px;font-size:11px'>
                        <span style='color:#1e40af'>● Dark blue: High weight</span>
                        <span style='color:#3b82f6'>● Medium: Moderate</span>
                        <span style='color:#93c5fd'>● Light: Low weight</span>
                    </div>
                </div>
                
                <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                    ⚠️ High attention ≠ importance
                </p>
                """),
                show_calc_title=False,
                controls=[
                    ui.download_button("export_heatmap_data_B", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px; display: inline-flex; align-items: center; justify-content: center;"),
                    ui.tags.button(
                        "PNG",
                        onclick="downloadPlotlyPNG('attention_heatmap_B', 'multi_head_attention_B')",
                        style="padding: 2px 8px; font-size: 10px; height: 24px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 4px; cursor: pointer;"
                    )
                ]
            ),
            ui.div({"class": "viz-description", "style": "margin-top: 20px; flex-shrink: 0;"}, ui.HTML(
                f"<strong style='color:#64748b'>{norm_label}</strong><br>" +
                ("Displays how much each token attends to every other token (rows sum to 1)." if norm_mode == "raw" else
                 "Normalized by columns: shows which tokens receive the most attention overall (columns sum to 1)." if norm_mode == "col" else
                 f"Accumulated attention flow from input through layers 0→{layer_idx}, accounting for residual connections.") +
                f" Darker cells indicate stronger weights. ⚠️ Note that high attention ≠ importance or influence.{causal_desc}"
            )),
            ui.div(
                {"style": "flex: 1; display: flex; flex-direction: column; justify-content: center; width: 100%; height: 500px;"},
                ui.HTML(fig.to_html(include_plotlyjs='cdn', full_html=False, div_id="attention_heatmap_B")),
                ui.HTML("""<script>
                    (function() {
                        var attempts = 0;
                        function checkAndResize() {
                            var p = document.getElementById('attention_heatmap_B');
                            if(p && p.data) {
                                Plotly.Plots.resize(p);
                                console.log("Resized Heatmap B");
                            }
                            attempts++;
                            if (attempts < 10) setTimeout(checkAndResize, 200);
                        }
                        // Start polling for visibility/readiness
                        setTimeout(checkAndResize, 100);
                    })();
                </script>""")
            )
        )




    @output
    @render.ui
    def attention_flow_B():
        res = get_active_result("_B")
        if not res:
            return None
        tokens, attentions, hidden_states, encoder_model = res.tokens, res.attentions, res.hidden_states, res.encoder_model
        if attentions is None or len(attentions) == 0:
            return None

        # Get normalization mode
        norm_mode = global_norm_mode.get()

        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        try: head_idx = int(input.global_head())
        except Exception: head_idx = 0

        # Determine if causal
        layer_block = get_layer_block(encoder_model, layer_idx)
        is_causal = not hasattr(layer_block, "attention")

        # Get number of layers
        if is_causal:
            num_layers = len(encoder_model.h)
        else:
            num_layers = len(encoder_model.encoder.layer)

        # Get rollout layers setting
        use_all_layers = global_rollout_layers.get() == "all"

        # Use global_selected_tokens_B for span support
        selected_indices = []
        try:
            val = input.global_selected_tokens_B()
            if val:
                selected_indices = json.loads(val)
        except Exception:
            _logger.debug("Suppressed exception", exc_info=True)
            pass

        # Fallback
        if not selected_indices:
            try:
                global_token = int(input.global_focus_token())
                if global_token >= 0:
                    selected_indices = [global_token]
            except Exception:
                _logger.debug("Suppressed exception", exc_info=True)
                pass

        # Safety: Filter indices to be within bounds of current tokens (crucial for Compare Prompts)
        if selected_indices:
            selected_indices = [idx for idx in selected_indices if idx < len(tokens)]

        focus_indices = selected_indices if selected_indices else None # None means show all

        clean_tokens = [t.replace("##", "") if t.startswith("##") else t.replace("Ġ", "") for t in tokens]

        # Get raw attention and apply normalization - check global mode
        use_global = global_metrics_mode.get() == "all"
        if use_global:
            # Average attention across all layers and all heads
            att_layers = [layer[0].cpu().numpy() for layer in attentions]
            raw_att = np.mean(att_layers, axis=(0, 1))
        else:
            _li, _hi = _safe_lh(attentions, layer_idx, head_idx)
        raw_att = attentions[_li][0, _hi].cpu().numpy()

        att = get_normalized_attention(raw_att, attentions, layer_idx, norm_mode, is_causal=False, use_all_layers=use_all_layers)
        n_tokens = len(tokens)
        color_palette = ['#ff5ca9', '#3b82f6', '#8b5cf6', '#06b6d4', '#ec4899', '#6366f1', '#14b8a6', '#f43f5e', '#a855f7', '#0ea5e9']

        fig = go.Figure()

        min_pixels_per_token = 50
        calculated_width = max(1000, n_tokens * min_pixels_per_token)
        block_width = 0.95 / n_tokens 

        for i, tok in enumerate(tokens):
            cleaned_tok = tok.replace("##", "").replace("Ġ", "")
            color = color_palette[i % len(color_palette)]
            x_pos = i / n_tokens + block_width / 2
            is_selected = (i in focus_indices) if focus_indices else True

            if n_tokens > 30: font_size = 9 if is_selected else 8
            elif n_tokens > 20: font_size = 11 if is_selected else 10
            else: font_size = 13 if is_selected else 10

            text_color = color if (focus_indices and is_selected) else "#111827"
            fig.add_trace(go.Scatter(x=[x_pos], y=[1.05], mode='text', text=cleaned_tok, textfont=dict(size=font_size, color=text_color, family='monospace', weight='bold'), showlegend=False, hoverinfo='skip'))
            fig.add_trace(go.Scatter(x=[x_pos], y=[-0.05], mode='text', text=cleaned_tok, textfont=dict(size=font_size, color=text_color, family='monospace', weight='bold'), showlegend=False, hoverinfo='skip'))

        threshold = 0.04
        for i in range(n_tokens):
            for j in range(n_tokens):
                weight = att[i, j]
                if weight > threshold:
                    is_line_focused = (i in focus_indices) if focus_indices else True
                    x_source = i / n_tokens + block_width / 2
                    x_target = j / n_tokens + block_width / 2
                    x_vals = [x_source, (x_source + x_target) / 2, x_target]
                    y_vals = [1, 0.5, 0]
                    if is_line_focused:
                        line_color = color_palette[i % len(color_palette)]
                        line_opacity = min(0.95, weight * 3)
                        line_width = max(2, weight * 15)
                    else:
                        line_color = '#2a2a2a'
                        line_opacity = 0.003
                        line_width = 0.1
                    
                    cleaned_token_i = tokens[i].replace("##", "").replace("Ġ", "")
                    cleaned_token_j = tokens[j].replace("##", "").replace("Ġ", "")
                    
                    fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode='lines', line=dict(color=line_color, width=line_width), opacity=line_opacity, showlegend=False, hoverinfo='text' if is_line_focused else 'skip', hovertext=f"<b>{cleaned_token_i} to {cleaned_token_j}</b><br>Attention: {weight:.4f}"))

        # Build title with normalization indicator
        rollout_end = num_layers - 1 if use_all_layers else layer_idx
        title_text = ""
        if norm_mode == "col":
            title_text = "<span style='color:#8b5cf6'>Column-normalized</span>"
        elif norm_mode == "rollout":
            title_text = f"<span style='color:#06b6d4'>Rollout (0→{rollout_end})</span>"

        if focus_indices:
            token_spans = []
            for idx in focus_indices:
                focus_color = color_palette[idx % len(color_palette)]
                cleaned = tokens[idx].replace("##", "").replace("Ġ", "")
                token_spans.append(f"<span style='color:{focus_color}'>{cleaned}</span>")

            title_text += f" · <b>Focused: {', '.join(token_spans)}</b>"

        fig.update_layout(
             title=title_text,
             xaxis=dict(showgrid=False, showticklabels=False, zeroline=False, range=[-0.05, 1.05]),
             yaxis=dict(showgrid=False, showticklabels=False, zeroline=False, range=[-0.25, 1.25]),
             plot_bgcolor='#ffffff',
             paper_bgcolor='#ffffff',
             font=dict(color='#111827'),
             height=500, # Matches Model A
             width=calculated_width, 
             margin=dict(l=20, r=20, t=60, b=40),
             clickmode='event+select',
             hovermode='closest',
             dragmode=False,
             autosize=False
         )
         
        # Configure the figure to prevent responsive resizing (matches A)
        fig.update_layout(
            modebar=dict(orientation='v')
        )

        return ui.div(
            {"class": "card", "style": "height: 100%;"},
            viz_header(
                numbered("attn.flow", "Attention Flow"),
                "Directed graph connecting tokens by attention weight. Only connections ≥0.04 displayed.",
                ui.HTML("""
                <strong style='color:#ff5ca9;font-size:13px;display:block;margin-bottom:8px'>Attention Flow</strong>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Definition:</strong> Sankey-style diagram showing attention distribution. Line width is proportional to attention weight α<sub>ij</sub> between token pairs.</p>
                <p style='margin:0 0 10px 0'><strong style='color:#3b82f6'>Threshold:</strong> Only connections with weight ≥ 0.04 are shown to reduce clutter.</p>
                
                <div style='background:rgba(255,255,255,0.05);border-radius:6px;padding:10px;margin-top:8px'>
                    <strong style='color:#8b5cf6;font-size:11px'>Line Width:</strong>
                    <div style='display:flex;justify-content:space-between;margin-top:6px;font-size:11px'>
                        <span style='color:#22c55e'>● Wide: High weight</span>
                        <span style='color:#eab308'>● Medium: Moderate</span>
                        <span style='color:#ef4444'>● Thin: Low weight</span>
                    </div>
                </div>
                
                <p style='font-size:10px;color:#64748b;margin:10px 0 0 0;text-align:center;border-top:1px solid rgba(255,255,255,0.1);padding-top:8px'>
                    ⚠️ Shows Query→Key, not information flow
                </p>
                """),
                show_calc_title=False,
                controls=[
                    ui.download_button("export_flow_data_B", "CSV", style="padding: 2px 8px; font-size: 10px; height: 24px; display: inline-flex; align-items: center; justify-content: center;"),
                    ui.tags.button(
                        "PNG",
                        onclick="downloadPlotlyPNG('attention_flow_plot_B', 'attention_flow_B')",
                        style="padding: 2px 8px; font-size: 10px; height: 24px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 4px; cursor: pointer;"
                    )
                ]
            ),
            ui.div({"class": "viz-description", "style": "margin-top: -5px;"}, ui.HTML(
                f"<strong style='color:#64748b'>{get_norm_mode_label(norm_mode, layer_idx)}</strong><br>" +
                "Traces attention weight patterns between tokens. Thicker lines indicate stronger attention. ⚠️ This shows weight distribution, not actual information flow through the network."
            )),
            ui.div(
                {"id": "attention-flow-plot-B-legacy", "style": "width: 100%; overflow-x: auto; overflow-y: hidden;"},
                ui.HTML(fig.to_html(include_plotlyjs='cdn', full_html=False, div_id="attention_flow_plot_B"))
            )
        )

    @output
    @render.ui
    def render_deep_dive_bert_atomic():
        res = get_active_result()
        if not res:
            return ui.div(
                "Loading...",
                style="color: #cbd5e1; font-size: 18px; text-align: center; padding: 50px;"
            )
        suffix = ""

        try: top_k = int(input.global_topk())
        except Exception: top_k = 3
        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        norm_mode = global_norm_mode.get()
        use_global = global_metrics_mode.get() == "all"  # Ensure reactive dependency
        encoder_model = res.encoder_model
        model_type = ui_model_type(encoder_model)

        return ui.div(
            # Embeddings Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 26px; margin-top: 15px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    arrow("Input", "Token Embeddings", "vertical", suffix=suffix, model_type=model_type, model_dims=aa_model_dims(encoder_model), style="position: absolute; top: -28px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;"),
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Token Embeddings"), ui.p("Token Lookup (Meaning)", style="font-size:11px; color:#6b7280; margin-bottom:8px;"), get_embedding_table(res, top_k=top_k))
                ),
                arrow("Token Embeddings", "Segment Embeddings", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div(
                        {"class": "card", "style": "height: 100%;"},
                        ui.h4("Segment Embeddings"),
                        ui.p("Encodes sentence membership (A or B).", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
                        get_segment_embedding_view(res)
                    ),
                    arrow("Segment Embeddings", "Sum & Layer Normalization", "vertical", suffix=suffix, style="position: absolute; bottom: -30px; left: 50%; transform: translateX(-50%) rotate(45deg); width: auto; margin: 0; z-index: 10;")
                ),
                arrow("Segment Embeddings", "Positional Embeddings", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Positional Embeddings"), ui.p("Position Lookup (Order)", style="font-size:11px; color:#6b7280; margin-bottom:8px;"), get_posenc_table(res, top_k=top_k))
                ),
            ),
            # Sum & Norm Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 26px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Sum & Layer Normalization"), ui.p("Sum of all embeddings + layer normalization.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_sum_layernorm_view(res, encoder_model))
                ),
                arrow("Sum & Layer Normalization", "Q/K/V Projections", "horizontal", suffix=suffix, style="margin-top: 15px;"),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div(
                        {"class": "card", "style": "height: 100%;"},
                        ui.div({"class": "header-simple"}, ui.h4("Q/K/V Projections")),
                        ui.p("Query, Key, Value projections analysis.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
                        get_qkv_table(res, layer_idx, top_k=top_k, suffix=suffix, norm_mode=norm_mode, use_global=(global_metrics_mode.get() == "all"))
                    ),

                ),
            ),
            # Residual Connections Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 22px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Add & Norm (Pre-FFN)"), get_add_norm_view(res, layer_idx))
                ),
                arrow("Add & Norm", "Feed-Forward Network", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    arrow("Q/K/V Projections", "Add & Norm", "vertical", suffix=suffix, style="position: absolute; top: -30px; left: 50%; transform: translateX(-50%) rotate(45deg); width: auto; margin: 0; z-index: 10;"),
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Feed-Forward Network"), get_ffn_view(res, layer_idx))
                ),
                arrow("Feed-Forward Network", "Add & Norm (post-FFN)", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Add & Norm (Post-FFN)"), get_add_norm_post_ffn_view(res, layer_idx)),
                    arrow("Add & Norm (post-FFN)", "Exit", "vertical", suffix=suffix, model_type=model_type, style="position: absolute; bottom: -30px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;")
                ),
            ),
        )

    @output
    @render.ui
    def render_deep_dive_bert_atomic_B():
        res = get_active_result("_B")
        if not res:
            return ui.div(
                "Loading...",
                style="color: #cbd5e1; font-size: 18px; text-align: center; padding: 50px;"
            )
        suffix = "_B"

        try: top_k = int(input.global_topk())
        except Exception: top_k = 3
        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        norm_mode = global_norm_mode.get()
        use_global = global_metrics_mode.get() == "all"  # Ensure reactive dependency
        encoder_model = res.encoder_model
        model_type = ui_model_type(encoder_model)

        return ui.div(
            # Embeddings Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 26px; margin-top: 15px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    arrow("Input", "Token Embeddings", "vertical", suffix=suffix, model_type=model_type, model_dims=aa_model_dims(encoder_model), style="position: absolute; top: -28px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;"),
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Token Embeddings"), ui.p("Token Lookup (Meaning)", style="font-size:11px; color:#6b7280; margin-bottom:8px;"), get_embedding_table(res, top_k=top_k, suffix=suffix))
                ),
                arrow("Token Embeddings", "Segment Embeddings", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div(
                        {"class": "card", "style": "height: 100%;"},
                        ui.h4("Segment Embeddings"),
                        ui.p("Encodes sentence membership (A or B).", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
                        get_segment_embedding_view(res)
                    ),
                    arrow("Segment Embeddings", "Sum & Layer Normalization", "vertical", suffix=suffix, style="position: absolute; bottom: -30px; left: 50%; transform: translateX(-50%) rotate(45deg); width: auto; margin: 0; z-index: 10;")
                ),
                arrow("Segment Embeddings", "Positional Embeddings", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Positional Embeddings"), ui.p("Position Lookup (Order)", style="font-size:11px; color:#6b7280; margin-bottom:8px;"), get_posenc_table(res, top_k=top_k, suffix=suffix))
                ),
            ),
            # Sum & Norm Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 26px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Sum & Layer Normalization"), ui.p("Sum of all embeddings + layer normalization.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_sum_layernorm_view(res, encoder_model, suffix=suffix))
                ),
                arrow("Sum & Layer Normalization", "Q/K/V Projections", "horizontal", suffix=suffix, style="margin-top: 15px;"),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div(
                        {"class": "card", "style": "height: 100%;"},
                        ui.div({"class": "header-simple"}, ui.h4("Q/K/V Projections")),
                        ui.p("Query, Key, Value projections analysis.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
                        get_qkv_table(res, layer_idx, top_k=top_k, suffix=suffix, norm_mode=norm_mode)
                    ),

                ),
            ),
            # Residual Connections Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 25px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Add & Norm (Pre-FFN)"), get_add_norm_view(res, layer_idx, suffix=suffix))
                ),
                arrow("Add & Norm", "Feed-Forward Network", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    arrow("Q/K/V Projections", "Add & Norm", "vertical", suffix=suffix, style="position: absolute; top: -35px; left: 50%; transform: translateX(-50%) rotate(45deg); width: auto; margin: 0; z-index: 10;"),
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Feed-Forward Network"), get_ffn_view(res, layer_idx, suffix=suffix))
                ),
                arrow("Feed-Forward Network", "Add & Norm (post-FFN)", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Add & Norm (Post-FFN)"), get_add_norm_post_ffn_view(res, layer_idx, suffix=suffix)),
                    arrow("Add & Norm (post-FFN)", "Exit", "vertical", suffix=suffix, model_type=model_type, style="position: absolute; bottom: -30px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;")
                ),
            ),
        )

    @output
    @render.ui
    def render_deep_dive_gpt2_atomic():
        res = get_active_result()
        if not res:
            return ui.div(
                "Loading...",
                style="color: #cbd5e1; font-size: 18px; text-align: center; padding: 50px;"
            )
        suffix = ""

        try: top_k = int(input.global_topk())
        except Exception: top_k = 3
        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        norm_mode = global_norm_mode.get()
        use_global = global_metrics_mode.get() == "all"  # Ensure reactive dependency
        encoder_model = res.encoder_model
        model_type = getattr(encoder_model.config, 'model_type', 'gpt2')

        return ui.div(
            # Embeddings Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 26px; margin-top: 15px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    arrow("Input", "Token Embeddings", "vertical", suffix=suffix, model_type=model_type, model_dims=aa_model_dims(encoder_model), style="position: absolute; top: -28px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;"),
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Token Embeddings"), ui.p("Token Lookup (Meaning)", style="font-size:11px; color:#6b7280; margin-bottom:8px;"), get_embedding_table(res, top_k=top_k, suffix=suffix))
                ),
                ui.div(
                    {"style": "position: relative; display: flex; align-items: center; justify-content: center;"},
                    arrow("Token Embeddings", "Positional Embeddings", "horizontal", suffix=suffix)
                ),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Positional Embeddings"), ui.p("Position Lookup (Order)", style="font-size:11px; color:#6b7280; margin-bottom:8px;"), get_posenc_table(res, top_k=top_k, suffix=suffix))
                ),
            ),
            # Sum & Norm Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 26px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Sum & Layer Normalization"), ui.p("Sum of all embeddings + layer normalization.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_sum_layernorm_view(res, encoder_model, suffix=suffix))
                ),
                ui.div(
                    {"style": "position: relative; display: flex; align-items: center; justify-content: center;"},
                    arrow("Sum & Layer Normalization", "Q/K/V Projections", "horizontal", suffix=suffix, style="margin-top: 15px;"),
                    arrow("Positional Embeddings", "Sum & Layer Normalization", "vertical", suffix=suffix, style="position: absolute; top: -25px; left: 50%; transform: translateX(-50%) rotate(45deg); width: auto; margin: 0; z-index: 10;")
                ),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div(
                        {"class": "card", "style": "height: 100%;"},
                        ui.div({"class": "header-simple"}, ui.h4("Q/K/V Projections")),
                        ui.p("Query, Key, Value projections analysis.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
                        get_qkv_table(res, layer_idx, top_k=top_k, suffix=suffix, norm_mode=norm_mode, use_global=(global_metrics_mode.get() == "all"))
                    ),

                ),
            ),
            # Residual Connections Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 25px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Add & Norm (Pre-FFN)"), get_add_norm_view(res, layer_idx, suffix=suffix))
                ),
                arrow("Add & Norm", "Feed-Forward Network", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    arrow("Q/K/V Projections", "Add & Norm", "vertical", suffix=suffix, style="position: absolute; top: -35px; left: 50%; transform: translateX(-50%) rotate(45deg); width: auto; margin: 0; z-index: 10;"),
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Feed-Forward Network"), get_ffn_view(res, layer_idx, suffix=suffix))
                ),
                arrow("Feed-Forward Network", "Add & Norm (post-FFN)", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Add & Norm (Post-FFN)"), get_add_norm_post_ffn_view(res, layer_idx, suffix=suffix)),
                    arrow("Add & Norm (post-FFN)", "Exit", "vertical", suffix=suffix, model_type=model_type, style="position: absolute; bottom: -30px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;")
                ),
            ),
        )

    @output
    @render.ui
    def render_deep_dive_gpt2_atomic_B():
        res = get_active_result("_B")
        if not res:
            return ui.div(
                "Loading...",
                style="color: #cbd5e1; font-size: 18px; text-align: center; padding: 50px;"
            )
        suffix = "_B"

        try: top_k = int(input.global_topk())
        except Exception: top_k = 3
        try: layer_idx = int(input.global_layer())
        except Exception: layer_idx = 0
        norm_mode = global_norm_mode.get()
        use_global = global_metrics_mode.get() == "all"  # Ensure reactive dependency
        encoder_model = res.encoder_model
        model_type = getattr(encoder_model.config, 'model_type', 'gpt2')

        return ui.div(
            # Embeddings Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 26px; margin-top: 15px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    arrow("Input", "Token Embeddings", "vertical", suffix=suffix, model_type=model_type, model_dims=aa_model_dims(encoder_model), style="position: absolute; top: -28px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;"),
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Token Embeddings"), ui.p("Token Lookup (Meaning)", style="font-size:11px; color:#6b7280; margin-bottom:8px;"), get_embedding_table(res, top_k=top_k, suffix=suffix))
                ),
                ui.div(
                    {"style": "position: relative; display: flex; align-items: center; justify-content: center;"},
                    arrow("Token Embeddings", "Positional Embeddings", "horizontal", suffix=suffix),
                    arrow("Positional Embeddings", "Sum & Layer Normalization", "vertical", suffix=suffix, style="position: absolute; bottom: -25px; left: 50%; transform: translateX(-50%) rotate(45deg); width: auto; margin: 0; z-index: 10;")
                ),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Positional Embeddings"), ui.p("Position Lookup (Order)", style="font-size:11px; color:#6b7280; margin-bottom:8px;"), get_posenc_table(res, top_k=top_k, suffix=suffix))
                ),
            ),
            # Sum & Norm Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 26px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Sum & Layer Normalization"), ui.p("Sum of all embeddings + layer normalization.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"), get_sum_layernorm_view(res, encoder_model, suffix=suffix))
                ),
                arrow("Sum & Layer Normalization", "Q/K/V Projections", "horizontal", suffix=suffix, style="margin-top: 15px;"),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div(
                        {"class": "card", "style": "height: 100%;"},
                        ui.div({"class": "header-simple"}, ui.h4("Q/K/V Projections")),
                        ui.p("Query, Key, Value projections analysis.", style="font-size:10px; color:#6b7280; margin-bottom:8px;"),
                        get_qkv_table(res, layer_idx, top_k=top_k, suffix=suffix, norm_mode=norm_mode, use_global=(global_metrics_mode.get() == "all"))
                    ),

                ),
            ),
            # Residual Connections Row
            ui.div(
                {"class": "flex-row-container", "style": "margin-bottom: 25px;"},
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Add & Norm (Pre-FFN)"), get_add_norm_view(res, layer_idx, suffix=suffix))
                ),
                arrow("Add & Norm", "Feed-Forward Network", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    arrow("Q/K/V Projections", "Add & Norm", "vertical", suffix=suffix, style="position: absolute; top: -35px; left: 50%; transform: translateX(-50%) rotate(45deg); width: auto; margin: 0; z-index: 10;"),
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Feed-Forward Network"), get_ffn_view(res, layer_idx, suffix=suffix))
                ),
                arrow("Feed-Forward Network", "Add & Norm (post-FFN)", "horizontal", suffix=suffix),
                ui.div(
                    {"class": "flex-card", "style": "position: relative;"},
                    ui.div({"class": "card", "style": "height: 100%;"}, ui.h4("Add & Norm (Post-FFN)"), get_add_norm_post_ffn_view(res, layer_idx, suffix=suffix)),
                    arrow("Add & Norm (post-FFN)", "Exit", "vertical", suffix=suffix, model_type=model_type, style="position: absolute; bottom: -30px; left: 50%; transform: translateX(-50%); width: auto; margin: 0;")
                ),
            ),
        )

    # ── Export handlers (extracted to export_handlers.py) ──────────────
    register_export_handlers(
        input=input,
        auto_save_download=auto_save_download,
        get_active_result=get_active_result,
        global_norm_mode=global_norm_mode,
        global_metrics_mode=global_metrics_mode,
        global_rollout_layers=global_rollout_layers,
        get_normalized_attention=get_normalized_attention,
    )

__all__ = ["server"]
