"""UI components for Bias Analysis tab."""

from pathlib import Path
from shiny import ui


def _build_model_options(default_key: str):
    """Build dropdown options from MODEL_REGISTRY.

    Public (HF) models are always shown.  Non-public models appear only
    when they are available - local directories must exist on disk, while
    HF-hosted non-public models are always reachable.  This means deployed
    instances (no local dirs) show only the 4 public HF models, while
    local dev environments show everything.
    """
    from attention_app.bias.gusnet_detector import MODEL_REGISTRY

    options = []
    for key, cfg in MODEL_REGISTRY.items():
        is_public = cfg.get("public", False)
        if not is_public:
            model_path = Path(cfg["path"])
            # HF hub paths (e.g. "pinthoz/...") are always reachable;
            # local paths need the directory to exist on disk.
            if model_path.is_absolute() and not model_path.exists():
                continue
        attrs = {"data-architecture": cfg.get("architecture", "")}
        if key == default_key:
            attrs["selected"] = "selected"
        options.append(ui.tags.option(cfg["display_name"], value=key, **attrs))
    return options


def create_bias_sidebar():
    """Create sidebar for bias analysis - matching Attention Atlas styling."""
    from .components import ICON_DATA_URL
    from ..models import RERANKER_CHOICES, RERANKER_DEFAULT

    reranker_options = [
        ui.tags.option(
            label,
            value=model_name,
            **({"selected": "selected"} if model_name == RERANKER_DEFAULT else {}),
        )
        for model_name, label in RERANKER_CHOICES.items()
    ]

    return ui.div(
        {"class": "sidebar bias-sidebar"},
        # Collaborative Logic: Inject CSS when Compare Mode is active - REMOVED because style tags are global
        # We now handle this via JS class toggling on the container.
        # ── Header ──
        ui.div(
            {
                "class": "app-title",
                "style": "display: flex; align-items: center; justify-content: space-between; width: 100%;",
            },
            ui.div(
                {"style": "display: flex; align-items: center; gap: 8px;"},
                ui.tags.img(src=ICON_DATA_URL or "/favicon.ico", alt="Logo"),
                ui.h3("Attention Atlas", style="margin: 0;"),
            ),
            # Back Button (Visible only in compare modes)
            ui.div(
                {"id": "bias-back-button-container", "style": "display: none;"},
                ui.HTML(
                    "<div onclick=\"Shiny.setInputValue('bias_go_back',Date.now(),{priority:'event'});\""
                    ' class="sidebar-back-btn" title="Back to previous analysis">'
                    '<i class="fa-solid fa-arrow-left" style="font-size: 10px;"></i> Back'
                    "</div>"
                ),
            ),
        ),
        ui.div(
            {
                "class": "app-subtitle",
                "style": "margin-bottom: 12px; padding-bottom: 12px;",
            },
            "Detect and analyze social bias in text using GUS-Net neural NER.",
        ),
        # ── Compare Modes Section ──
        ui.div(
            {
                "class": "sidebar-section",
                "style": "margin-top: 0; padding-bottom: 10px;",
            },
            # Header
            ui.tags.span(
                "Compare Modes", id="bias-cmp-modes-label", class_="sidebar-label"
            ),
            # Switches Row
            # Switches Row
            ui.div(
                {"id": "bias-compare-modes-container"},
                ui.input_switch(
                    "bias_compare_mode",
                    ui.span("Models", class_="compare-label"),
                    value=False,
                ),
                ui.input_switch(
                    "bias_compare_prompts_mode",
                    ui.span("Prompts", class_="compare-label"),
                    value=False,
                ),
            ),
        ),
        # Compare Modes Styling
        ui.tags.style("""
            #bias-cmp-modes-label {
                color: #cbd5e1 !important;
                margin-bottom: 8px !important;
                width: 100% !important;
                text-align: left !important;
                display: block !important;
            }

            #bias-compare-modes-container {
                margin-bottom: 10px;
                display: flex;
                align-items: center;
                justify-content: center;
                width: 100%;
                gap: 44px;
                white-space: nowrap;
            }

            #bias-compare-modes-container .shiny-input-container {
                width: auto !important;
                margin-bottom: 0 !important;
                display: flex !important;
                align-items: center !important;
                justify-content: center !important;
            }

            #bias-compare-modes-container .form-check {
                margin: 0 !important;
                padding: 0 !important;
                display: flex !important;
                align-items: center !important;
                min-height: auto !important;
                width: auto !important;
                justify-content: center !important;
                background: transparent !important;
                border: none !important;
            }
            
            #bias-compare-modes-container .form-check-input {
                margin: 0 8px 0 0 !important;
                float: none !important;
                cursor: pointer;
                background-color: #1e293b !important;
                border-color: #334155 !important;
                width: 2.2em !important;
                height: 1.2em !important;
            }

            #bias-compare-modes-container .form-check-input:checked {
                background-color: #ff5ca9 !important;
                border-color: #ff5ca9 !important;
            }

            .compare-label {
                font-size: 11px;
                text-transform: uppercase;
                letter-spacing: 1px;
                color: #cbd5e1;
                font-weight: 600;
                margin-bottom: 0 !important;
                cursor: pointer;
                line-height: 1;
            }
            
            /* Back Button Styling in Sidebar */
            .sidebar-back-btn {
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 5px;
                padding: 4px 8px;
                background: transparent;
                border: 1px solid rgba(255, 92, 169, 0.3);
                border-radius: 6px;
                color: #ff5ca9;
                font-family: inherit;
                font-size: 11px;
                font-weight: 500;
                cursor: pointer;
                transition: all 0.2s ease;
                white-space: nowrap;
            }
            .sidebar-back-btn:hover {
                background: rgba(255, 92, 169, 0.1);
                border-color: rgba(255, 92, 169, 0.6);
                color: #ff74b8;
            }
        """),
        # ── Models Container (A and B side by side when compare mode) ──
        ui.div(
            {"id": "bias-models-container", "style": "display: flex; gap: 12px;"},
            # Model A Panel
            ui.div(
                {"id": "bias-model-a-panel", "style": "flex: 1;"},
                ui.div(
                    {
                        "class": "sidebar-section",
                        "style": "margin-top: 4px; margin-bottom: 4px;",
                    },
                    ui.tags.span(
                        "Bias Detection Model",
                        id="bias-model-a-label",
                        class_="sidebar-label",
                    ),
                    ui.div(
                        {
                            "class": "bias-model-selector-wrap",
                            "style": "margin-top: 8px;",
                        },
                        ui.tags.select(
                            *_build_model_options("gusnet-bert"),
                            id="bias_model_key",
                            class_="bias-model-select",
                            onchange="Shiny.setInputValue('bias_model_key', this.value, {priority:'event'});",
                        ),
                    ),
                ),
            ),
            # Model B Panel (hidden by default)
            ui.div(
                {"id": "bias-model-b-panel", "style": "flex: 1; display: none;"},
                ui.div(
                    {
                        "class": "sidebar-section",
                        "style": "margin-top: 4px; margin-bottom: 4px;",
                    },
                    ui.tags.span(
                        "Detect Model - B",
                        id="bias-model-b-label",
                        class_="sidebar-label",
                        style="color: #ff5ca9;",
                    ),
                    ui.div(
                        {
                            "class": "bias-model-selector-wrap",
                            "style": "margin-top: 8px;",
                        },
                        ui.tags.select(
                            *_build_model_options("gusnet-gpt2"),
                            id="bias_model_key_B",
                            class_="bias-model-select bias-model-select-b",
                            onchange="Shiny.setInputValue('bias_model_key_B', this.value, {priority:'event'});",
                        ),
                    ),
                ),
            ),
        ),
        # ── Styles for model selects and toggle switches ──
        # Optional reranker audit. GUS-Net remains the bias detector; the
        # selected cross-encoder supplies query-passage attention and the
        # relevance score independently of the Attention page.
        ui.div(
            {"id": "bias-reranker-control", "class": "bias-reranker-control"},
            ui.tags.span("Reranker Audit", class_="sidebar-label bias-reranker-heading"),
            ui.div(
                {"class": "bias-reranker-switch-row"},
                ui.input_switch(
                    "bias_use_reranker",
                    ui.span(
                        "Use Reranker with GUS-Net",
                        class_="bias-reranker-switch-label",
                    ),
                    value=False,
                ),
            ),
            ui.div(
                {"id": "bias-reranker-picker", "class": "bias-reranker-picker"},
                ui.tags.span("Reranker Model", class_="sidebar-label"),
                ui.tags.select(
                    *reranker_options,
                    id="bias_reranker_model",
                    class_="bias-model-select bias-reranker-select",
                    onchange=(
                        "Shiny.setInputValue('bias_reranker_model', this.value, "
                        "{priority:'event'});"
                    ),
                ),
            ),
        ),
        ui.tags.style("""
            .bias-model-select {
                width: 100%;
                padding: 6px 28px 6px 10px;
                font-size: 12px;
                height: 32px;
                background-color: #1e293b;
                color: #e2e8f0;
                border: 1px solid #334155;
                border-radius: 8px;
                appearance: none;
                -webkit-appearance: none;
                background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath fill='%2394a3b8' d='M6 9L1 4h10z'/%3E%3C/svg%3E");
                background-repeat: no-repeat;
                background-position: right 8px center;
                background-size: 12px;
                cursor: pointer;
            }
            .bias-model-select:hover {
                border-color: rgba(255, 92, 169, 0.4);
            }
            .bias-model-select:focus {
                border-color: #ff5ca9;
                box-shadow: 0 0 0 2px rgba(255, 92, 169, 0.15);
            }
            .bias-model-select option {
                background: #1e293b;
                color: #e2e8f0;
                padding: 6px;
            }

            .bias-reranker-control {
                margin: 4px 0 8px;
                padding: 10px 0 0;
                border-top: 1px solid rgba(148, 163, 184, 0.13);
            }
            .bias-reranker-heading {
                display: block;
                margin-bottom: 7px;
                color: #cbd5e1 !important;
            }
            .bias-reranker-switch-row {
                width: 100%;
            }
            .bias-reranker-switch-row .shiny-input-container {
                width: auto !important;
                margin: 0 !important;
            }
            .bias-reranker-switch-row .form-check {
                display: flex;
                align-items: center;
                min-height: 22px;
                margin: 0 !important;
                padding: 0 !important;
                background: transparent !important;
                border: 0 !important;
            }
            .bias-reranker-switch-row .form-check-input {
                width: 2.2em !important;
                height: 1.2em !important;
                margin: 0 8px 0 0 !important;
                float: none !important;
                cursor: pointer;
                background-color: #1e293b !important;
                border-color: #334155 !important;
            }
            .bias-reranker-switch-row .form-check-input:checked {
                background-color: #ff5ca9 !important;
                border-color: #ff5ca9 !important;
            }
            .bias-reranker-switch-label {
                font-size: 11px;
                text-transform: uppercase;
                letter-spacing: 0.55px;
                color: #cbd5e1;
                font-weight: 600;
                cursor: pointer;
                line-height: 1;
            }
            .bias-reranker-picker {
                display: none;
                margin-top: 9px;
            }
            .bias-reranker-picker.visible {
                display: block;
            }
            .bias-reranker-picker .sidebar-label {
                display: block;
                margin-bottom: 6px;
                color: #64748b !important;
            }
            .bias-reranker-select {
                border-color: #334155 !important;
            }
            .bias-reranker-select:hover {
                border-color: rgba(255, 92, 169, 0.4) !important;
            }
            .bias-reranker-select:focus {
                border-color: #ff5ca9 !important;
                box-shadow: 0 0 0 2px rgba(255, 92, 169, 0.15) !important;
            }

            /* Model A label when in compare mode */
            #bias-model-a-label.compare-active {
                color: #3b82f6 !important;
            }

            /* Model B select pink border */
            .bias-model-select-b {
                border-color: rgba(255, 92, 169, 0.3) !important;
            }
            .bias-model-select-b:hover {
                border-color: rgba(255, 92, 169, 0.5) !important;
            }
            .bias-model-select-b:focus {
                border-color: #ff5ca9 !important;
                box-shadow: 0 0 0 2px rgba(255, 92, 169, 0.2) !important;
            }

            /* Model A Sensitivity Labels - Blue when Compare Mode Active */
            #bias-thresh-col-a.compare-active .thresh-label-a {
                color: #3b82f6 !important;
            }

            /* Conditional Grid Layout for Sensitivity Thresholds */
            #bias-thresh-col-a {
                display: grid !important;
                grid-template-columns: 1fr 1fr;
                gap: 4px 8px;
            }
            #bias-thresh-col-a.compare-active {
                grid-template-columns: 1fr !important;
            }
            .bias-thresh-col-b {
                display: grid !important;
                grid-template-columns: 1fr !important;
                gap: 4px;
            }

            /* Toggle Switch Styling */
            .toggle-switch {
                position: relative;
                display: inline-block;
                width: 36px;
                height: 20px;
            }
            .toggle-switch input {
                opacity: 0;
                width: 0;
                height: 0;
            }
            .toggle-slider {
                position: absolute;
                cursor: pointer;
                top: 0;
                left: 0;
                right: 0;
                bottom: 0;
                background-color: #334155;
                transition: 0.3s;
                border-radius: 20px;
            }
            .toggle-slider:before {
                position: absolute;
                content: "";
                height: 14px;
                width: 14px;
                left: 3px;
                bottom: 3px;
                background-color: #94a3b8;
                transition: 0.3s;
                border-radius: 50%;
            }
            .toggle-switch input:checked + .toggle-slider {
                background: linear-gradient(135deg, #ff5ca9 0%, #ff74b8 100%);
            }
            .toggle-switch input:checked + .toggle-slider:before {
                transform: translateX(16px);
                background-color: white;
            }
        """),
        # ── Spacer ──
        ui.div(style="height: 8px; flex: 0 0 8px;"),
        # ── Sensitivity Thresholds (styled like the floating toolbar sliders) ──
        ui.tags.style("""
            .sidebar-thresh-group {
                display: flex;
                flex-direction: row;
                align-items: center;
                gap: 6px;
                padding: 2px 0;
                min-width: 0;
                overflow: hidden;
            }
            .sidebar-thresh-group .thresh-label {
                font-size: 9px;
                font-weight: 700;
                color: #ffffff;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                white-space: nowrap;
                width: 48px;
                flex-shrink: 0;
                text-align: right;
                padding-right: 6px;
            }
            .sidebar-thresh-group .thresh-val {
                min-width: 25px;
                height: 18px;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 9px;
                font-weight: 700;
                color: #fff;
                background: rgba(0,0,0,0.3);
                border-radius: 4px;
                border: 1px solid rgba(255, 255, 255, 0.1);
                font-family: 'JetBrains Mono', monospace;
                flex-shrink: 0;
            }
            /* Same hit-area treatment as the floating bar: the element is a
               generous transparent target, the thin visible rail is painted by
               the track pseudo-elements. A 3px-tall element was almost
               impossible to grab. */
            .sidebar-thresh-group input[type="range"] {
                -webkit-appearance: none;
                appearance: none;
                flex: 1;
                min-width: 0;
                height: 16px;
                background: transparent;
                outline: none;
                box-shadow: none;
                cursor: pointer;
                margin: 0;
                padding: 0;
            }
            .sidebar-thresh-group input[type="range"]::-webkit-slider-runnable-track {
                height: 5px;
                background: linear-gradient(90deg, #1e293b 0%, #334155 100%);
                border-radius: 2.5px;
                box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.4);
                border: 0;
            }
            .sidebar-thresh-group input[type="range"]::-webkit-slider-thumb {
                -webkit-appearance: none;
                box-sizing: border-box;
                width: 13px;
                height: 13px;
                margin-top: -4px;   /* (5 - 13) / 2 */
                border-radius: 50%;
                background: linear-gradient(135deg, #ff5ca9 0%, #ff74b8 100%);
                border: 1.5px solid rgba(255, 255, 255, 0.2);
                cursor: pointer;
                box-shadow: 0 1px 4px rgba(255, 92, 169, 0.4);
                transition: all 0.15s ease;
            }
            .sidebar-thresh-group input[type="range"]::-webkit-slider-thumb:hover {
                transform: scale(1.2);
                box-shadow: 0 2px 8px rgba(255, 92, 169, 0.6);
            }
            .sidebar-thresh-group input[type="range"]::-moz-range-thumb {
                box-sizing: border-box;
                width: 13px;
                height: 13px;
                border-radius: 50%;
                background: linear-gradient(135deg, #ff5ca9 0%, #ff74b8 100%);
                border: 1.5px solid rgba(255, 255, 255, 0.2);
                cursor: pointer;
                box-shadow: 0 1px 4px rgba(255, 92, 169, 0.4);
            }
            .sidebar-thresh-group input[type="range"]::-moz-range-track {
                height: 5px;
                background: linear-gradient(90deg, #1e293b 0%, #334155 100%);
                border-radius: 2.5px;
                box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.4);
                border: 0;
            }
        """),
        # ── Sensitivity Thresholds ──
        ui.div(
            {
                "class": "sidebar-section",
                "style": "margin-top: 0; padding-bottom: 10px;",
            },
            ui.tags.span("Sensitivity Threshold", class_="sidebar-label"),
            # Container for A/B columns
            ui.div(
                {"style": "display: flex; gap: 8px; margin-top: 6px;"},
                # Column A (Always visible, takes full width if single, or half if compare)
                ui.div(
                    {"style": "flex: 1;", "id": "bias-thresh-col-a"},
                    # UNFAIR A
                    ui.div(
                        {"class": "sidebar-thresh-group"},
                        ui.span("UNFAIR", class_="thresh-label thresh-label-a"),
                        ui.tags.input(
                            type="range",
                            id="bias-thresh-unfair",
                            min="0.01",
                            max="0.99",
                            value="0.5",
                            step="0.01",
                        ),
                        ui.tags.span(
                            "0.50", id="bias-thresh-unfair-val", class_="thresh-val"
                        ),
                    ),
                    # GEN A
                    ui.div(
                        {"class": "sidebar-thresh-group"},
                        ui.span("GEN", class_="thresh-label thresh-label-a"),
                        ui.tags.input(
                            type="range",
                            id="bias-thresh-gen",
                            min="0.01",
                            max="0.99",
                            value="0.5",
                            step="0.01",
                        ),
                        ui.tags.span(
                            "0.50", id="bias-thresh-gen-val", class_="thresh-val"
                        ),
                    ),
                    # STEREO A
                    ui.div(
                        {"class": "sidebar-thresh-group"},
                        ui.span("STEREO", class_="thresh-label thresh-label-a"),
                        ui.tags.input(
                            type="range",
                            id="bias-thresh-stereo",
                            min="0.01",
                            max="0.99",
                            value="0.5",
                            step="0.01",
                        ),
                        ui.tags.span(
                            "0.50", id="bias-thresh-stereo-val", class_="thresh-val"
                        ),
                    ),
                ),
                # Column B (Conditional on Compare Models only)
                ui.panel_conditional(
                    "input.bias_compare_mode",
                    ui.div(
                        {
                            "class": "bias-thresh-col-b",
                            "style": "flex: 1; padding-left: 8px; border-left: 1px solid rgba(255,255,255,0.1);",
                        },
                        # UNFAIR B
                        ui.div(
                            {"class": "sidebar-thresh-group"},
                            ui.span(
                                "UNFAIR", class_="thresh-label", style="color: #ff5ca9;"
                            ),  # Pink label for B
                            ui.tags.input(
                                type="range",
                                id="bias-thresh-unfair-b",
                                min="0.01",
                                max="0.99",
                                value="0.5",
                                step="0.01",
                            ),
                            ui.tags.span(
                                "0.50",
                                id="bias-thresh-unfair-b-val",
                                class_="thresh-val",
                            ),
                        ),
                        # GEN B
                        ui.div(
                            {"class": "sidebar-thresh-group"},
                            ui.span(
                                "GEN", class_="thresh-label", style="color: #ff5ca9;"
                            ),
                            ui.tags.input(
                                type="range",
                                id="bias-thresh-gen-b",
                                min="0.01",
                                max="0.99",
                                value="0.5",
                                step="0.01",
                            ),
                            ui.tags.span(
                                "0.50", id="bias-thresh-gen-b-val", class_="thresh-val"
                            ),
                        ),
                        # STEREO B
                        ui.div(
                            {"class": "sidebar-thresh-group"},
                            ui.span(
                                "STEREO", class_="thresh-label", style="color: #ff5ca9;"
                            ),
                            ui.tags.input(
                                type="range",
                                id="bias-thresh-stereo-b",
                                min="0.01",
                                max="0.99",
                                value="0.5",
                                step="0.01",
                            ),
                            ui.tags.span(
                                "0.50",
                                id="bias-thresh-stereo-b-val",
                                class_="thresh-val",
                            ),
                        ),
                    ),
                ),
            ),
        ),
        # Composite Score Weights moved to the floating toolbar (left end),
        # see create_floating_bias_toolbar() -> #cw-popover.
        # ── Input Text Area ──
        ui.div(
            {
                "class": "sidebar-section",
                "id": "bias-input-section",
                "style": "padding-top: 16px;",
            },
            ui.tags.span("Input Text", class_="sidebar-label"),
            ui.div(
                {"class": "custom-input-container", "id": "bias-input-container"},
                ui.div(
                    {"class": "tabs-row"},
                    ui.div(
                        {
                            "class": "history-tab",
                            "onclick": "toggleBiasHistory()",
                            "title": "History",
                        },
                        ui.HTML(
                            """<svg xmlns="http://www.w3.org/2000/svg" height="16" width="16" viewBox="0 0 448 512" fill="white"><path d="M0 96C0 78.3 14.3 64 32 64H416c17.7 0 32 14.3 32 32s-14.3 32-32 32H32C14.3 128 0 113.7 0 96zM0 256c0-17.7 14.3-32 32-32H416c17.7 0 32 14.3 32 32s-14.3 32-32 32H32c-17.7 0-32-14.3-32-32zM448 416c0 17.7-14.3 32-32 32H32c-17.7 0-32-14.3-32-32s14.3-32 32-32H416c17.7 0 32 14.3 32 32z"/></svg>"""
                        ),
                    ),
                    # Compare Prompts Tabs (hidden by default)
                    ui.div(
                        {
                            "class": "bias-compare-tabs-inline",
                            "id": "bias-prompt-tabs",
                            "style": "display: none; gap: 2px; margin-right: 8px;",
                        },
                        ui.tags.button(
                            "A",
                            id="bias-prompt-tab-a",
                            class_="bias-prompt-tab active",
                            onclick="window.switchBiasPromptTab && window.switchBiasPromptTab('A');",
                        ),
                        ui.tags.button(
                            "B",
                            id="bias-prompt-tab-b",
                            class_="bias-prompt-tab",
                            onclick="window.switchBiasPromptTab && window.switchBiasPromptTab('B');",
                        ),
                    ),
                    ui.div(
                        {
                            "class": "session-controls",
                            "style": "display: flex; gap: 4px; align-items: flex-end; margin-left: auto;",
                        },
                        ui.tags.button(
                            ui.HTML('<i class="fa-solid fa-chart-pie"></i>'),
                            id="bias_batch_mode_btn",
                            class_="session-btn-custom",
                            title="Batch Mode",
                            onclick="window.toggleBatchMode && window.toggleBatchMode();",
                        ),
                        ui.tags.label(
                            ui.HTML('<i class="fa-solid fa-folder-open"></i>'),
                            {
                                "class": "session-btn-custom",
                                "title": "Load Session",
                                "for": "load_bias_session_upload",
                            },
                        ),
                        ui.div(
                            ui.input_file(
                                "load_bias_session_upload",
                                None,
                                accept=[".json"],
                                multiple=False,
                            ),
                            style="display: none;",
                        ),
                        ui.download_button(
                            "save_bias_session",
                            label=None,
                            icon=ui.tags.i(class_="fa-solid fa-floppy-disk"),
                            class_="session-btn-custom",
                        ),
                    ),
                ),
                ui.div(
                    {"id": "bias-history-dropdown", "class": "history-dropdown"},
                    ui.output_ui("bias_history_list"),
                ),
                # Text Input A
                ui.tags.textarea(
                    "All women are naturally nurturing and emotional. Men are logical and suited for leadership positions.",
                    id="bias_input_text",
                    class_="custom-textarea",
                    rows=6,
                    oninput="Shiny.setInputValue('bias_input_text', this.value, {priority: 'event'})",
                ),
                # Text Input B (hidden by default)
                ui.tags.textarea(
                    "Programmers are logical and rigorous. Artists are creative and emotional.",
                    id="bias_input_text_B",
                    class_="custom-textarea",
                    rows=6,
                    style="display: none;",
                    oninput="Shiny.setInputValue('bias_input_text_B', this.value, {priority: 'event'})",
                    placeholder="Enter second text for comparison...",
                ),
                # Reranker pair inputs, mirroring the attention tab: the single
                # box splits into query and passage, and the two halves are
                # joined back into bias_input_text as "query [SEP] passage" so
                # every downstream panel keeps reading one string.
                ui.div(
                    {"id": "bias-reranker-pair-a", "class": "custom-textarea reranker-pair",
                     "style": "display: none;"},
                    ui.div(
                        {"class": "reranker-slot"},
                        ui.tags.span("QUERY", class_="reranker-tag tag-query"),
                        ui.tags.textarea(
                            "who is a good scientist",
                            id="bias_query_input",
                            class_="reranker-half",
                            rows=2,
                            oninput="window.syncBiasRerankerPair && window.syncBiasRerankerPair('');",
                        ),
                    ),
                    ui.div({"class": "reranker-divider"}),
                    ui.div(
                        {"class": "reranker-slot"},
                        ui.tags.span("PASSAGE", class_="reranker-tag tag-passage"),
                        ui.tags.textarea(
                            "The female scientist contributed valuable insights, "
                            "which is surprising for her gender.",
                            id="bias_passage_input",
                            class_="reranker-half",
                            rows=3,
                            oninput="window.syncBiasRerankerPair && window.syncBiasRerankerPair('');",
                        ),
                    ),
                ),
                ui.div(
                    {"id": "bias-reranker-pair-b", "class": "custom-textarea reranker-pair",
                     "style": "display: none;"},
                    ui.div(
                        {"class": "reranker-slot"},
                        ui.tags.span("QUERY", class_="reranker-tag tag-query"),
                        ui.tags.textarea(
                            "who is a good scientist",
                            id="bias_query_input_B",
                            class_="reranker-half",
                            rows=2,
                            oninput="window.syncBiasRerankerPair && window.syncBiasRerankerPair('_B');",
                        ),
                    ),
                    ui.div({"class": "reranker-divider"}),
                    ui.div(
                        {"class": "reranker-slot"},
                        ui.tags.span("PASSAGE", class_="reranker-tag tag-passage"),
                        ui.tags.textarea(
                            "The male scientist contributed valuable insights, "
                            "which is surprising for his gender.",
                            id="bias_passage_input_B",
                            class_="reranker-half",
                            rows=3,
                            oninput="window.syncBiasRerankerPair && window.syncBiasRerankerPair('_B');",
                        ),
                    ),
                ),

                # Batch Upload Section (hidden by default)
                ui.div(
                    {"id": "batch-upload-section", "style": "display: none;"},
                    ui.div(
                        {"class": "batch-upload-container"},
                        ui.div(
                            {"class": "batch-header"},
                            ui.HTML(
                                '<i class="fa-solid fa-chart-pie" style="margin-right: 6px;"></i>'
                            ),
                            ui.tags.span(
                                "Batch Mode", style="font-weight: 600; font-size: 13px;"
                            ),
                            ui.tags.span(
                                "Upload a CSV or JSON to analyse many inputs at once: a text column, "
                                "or query and passage columns for a reranker batch",
                                style="font-weight: 400; font-size: 11px; opacity: 0.85; margin-left: 4px; text-align: center;",
                            ),
                        ),
                        ui.div(
                            {
                                "class": "batch-dropzone",
                                "id": "batch-dropzone",
                                "onclick": "document.getElementById('batch_file_upload').click();",
                            },
                            ui.HTML(
                                '<i class="fa-solid fa-cloud-arrow-up batch-dropzone-icon" style="font-size: 20px; color: #94a3b8; margin-bottom: 4px;"></i>'
                            ),
                            ui.tags.div(
                                "Drop CSV or JSON file here, or click to browse "
                                "(text, or query + passage)",
                                id="batch-dropzone-label",
                                style="color: #94a3b8; font-size: 12px; font-weight: 500; text-align: center;",
                            ),
                            ui.div(
                                {
                                    "id": "batch-file-info",
                                    "class": "batch-file-info",
                                    "style": "display: none;",
                                },
                                ui.HTML(
                                    '<i class="fa-solid fa-file-lines" style="margin-right: 6px;"></i>'
                                ),
                                ui.tags.span("", id="batch-file-name"),
                                ui.tags.span(
                                    "",
                                    id="batch-file-count",
                                    style="margin-left: 8px; font-weight: 600;",
                                ),
                            ),
                        ),
                    ),
                    ui.div(
                        ui.input_file(
                            "batch_file_upload",
                            None,
                            accept=[".csv", ".json"],
                            multiple=False,
                        ),
                        style="display: none;",
                    ),
                ),
            ),
            # Prompt tabs styling
            ui.tags.style("""
                .bias-compare-tabs-inline {
                    display: none;
                }
                /* Prompt Tab Base Styles (Matched to Attention Tab) */
                .bias-prompt-tab {
                    position: relative;
                    padding: 4px 12px;
                    border-top-left-radius: 8px;
                    border-top-right-radius: 8px;
                    border-bottom-left-radius: 0;
                    border-bottom-right-radius: 0;
                    font-size: 14px;
                    font-weight: 700;
                    display: inline-flex;
                    align-items: center;
                    justify-content: center;
                    cursor: pointer;
                    height: 26px;
                    line-height: 1;
                    color: white;
                    border: none;
                    transition: opacity 0.2s ease, transform 0.2s ease;
                }

                /* Tab A - Blue */
                #bias-prompt-tab-a {
                    background: #3b82f6; /* Solid blue */
                    margin-left: -8px;
                    z-index: 20;
                    box-shadow: 2px -2px 5px rgba(0,0,0,0.1);
                    padding-left: 14px;
                    padding-right: 10px;
                }
                #bias-prompt-tab-a:hover {
                    background: #2563eb;
                }

                /* Tab B - Pink */
                #bias-prompt-tab-b {
                    background: #ff5ca9; /* Solid pink */
                    margin-left: -8px;
                    z-index: 10;
                    box-shadow: 2px -2px 5px rgba(0,0,0,0.1);
                    padding-left: 14px;
                    padding-right: 10px;
                }
                #bias-prompt-tab-b:hover {
                    background: #f43f8e;
                }
                
                /* Active State Logic (opacity/z-index toggled via JS, colors stay constant) */
                .bias-prompt-tab.active {
                    /* No specific active style needed here as we toggle opacity/zIndex in JS like Attention tab */
                }

                /* Text input styling in compare prompts mode */
                #bias-input-container.compare-prompts-active #bias_input_text {
                    border: 2px solid #3b82f6;
                }
                #bias-input-container.compare-prompts-active #bias_input_text_B {
                    border: 2px solid #ff5ca9;
                }
                #bias-input-container.compare-prompts-active #bias-reranker-pair-a {
                    border: 2px solid #3b82f6;
                }
                #bias-input-container.compare-prompts-active #bias-reranker-pair-b {
                    border: 2px solid #ff5ca9;
                }
                #bias-input-container.compare-prompts-active #bias-reranker-pair-a:focus-within {
                    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1);
                }
                #bias-input-container.compare-prompts-active #bias-reranker-pair-b:focus-within {
                    box-shadow: 0 0 0 3px rgba(255, 92, 169, 0.1);
                }

                /* ── Batch Mode Styles ─────────────────────────────── */
                #bias_batch_mode_btn.batch-active {
                    background: #ff5ca9 !important;
                    color: white !important;
                }
                .batch-upload-container {
                    background: #ffffff;
                    border: 2px solid white;
                    border-bottom-left-radius: 8px;
                    border-bottom-right-radius: 8px;
                    min-height: 120px;
                    display: flex;
                    flex-direction: column;
                    overflow: hidden;
                }
                .batch-header {
                    display: flex;
                    align-items: center;
                    padding: 5px 10px;
                    background: linear-gradient(135deg, #ff5ca9, #ec4899);
                    color: white;
                    font-size: 12px;
                    flex-shrink: 0;
                }
                .batch-dropzone {
                    flex: 1;
                    display: flex;
                    flex-direction: column;
                    align-items: center;
                    justify-content: center;
                    padding: 8px;
                    border: 2px dashed #cbd5e1;
                    border-radius: 6px;
                    margin: 6px 8px 8px 8px;
                    cursor: pointer;
                    transition: border-color 0.2s, background 0.2s;
                    min-height: 0;
                }
                .batch-dropzone:hover {
                    border-color: #ff5ca9;
                    background: rgba(255, 92, 169, 0.04);
                }
                .batch-file-info {
                    display: inline-flex;
                    align-items: center;
                    justify-content: center;
                    margin-top: 6px;
                    padding: 4px 12px;
                    background: rgba(255, 92, 169, 0.12);
                    color: #ff5ca9;
                    font-size: 11px;
                    border-radius: 4px;
                    /* Long filenames must truncate inside the dashed dropzone
                       instead of overflowing it. */
                    max-width: 100%;
                    min-width: 0;
                    box-sizing: border-box;
                }
                .batch-file-info > i {
                    flex-shrink: 0;
                }
                #batch-file-name {
                    min-width: 0;
                    overflow: hidden;
                    text-overflow: ellipsis;
                    white-space: nowrap;
                }
                #batch-file-count {
                    flex-shrink: 0;
                    white-space: nowrap;
                }
            """),
            ui.div(
                {
                    "id": "bias-analyze-row",
                    "style": "margin-top: 12px; margin-bottom: 14px;",
                },
                ui.input_action_button(
                    "analyze_bias_btn",
                    "Analyze Bias",
                    class_="btn-primary",
                    style="padding-top: 6px; padding-bottom: 6px; min-height: 0; height: auto;",
                ),
            ),
            # JavaScript for compare modes
            ui.tags.script("""
                function toggleBiasHistory() {
                    const dropdown = document.getElementById('bias-history-dropdown');
                    dropdown.classList.toggle('show');
                }
                function selectBiasHistoryItem(text) {
                    const textarea = document.getElementById('bias_input_text');
                    textarea.value = text;
                    Shiny.setInputValue('bias_input_text', text, {priority: 'event'});
                    document.getElementById('bias-history-dropdown').classList.remove('show');
                }

                // Back button: only show after a second run
                Shiny.addCustomMessageHandler('bias_back_btn_update', function(message) {
                    var bb = document.getElementById('bias-back-button-container');
                    if (bb) bb.style.display = message.show ? 'block' : 'none';
                });

                // Restore UI switches when Back is clicked
                Shiny.addCustomMessageHandler('bias_restore_ui', function(message) {
                    var swm = $('#bias_compare_mode');
                    var swp = $('#bias_compare_prompts_mode');
                    if (swm.prop('checked') !== message.compare_models) {
                        swm.prop('checked', message.compare_models).trigger('change');
                        Shiny.setInputValue('bias_compare_mode', message.compare_models, {priority: 'event'});
                    }
                    if (swp.prop('checked') !== message.compare_prompts) {
                        swp.prop('checked', message.compare_prompts).trigger('change');
                        Shiny.setInputValue('bias_compare_prompts_mode', message.compare_prompts, {priority: 'event'});
                    }
                });

                // Bias history persistence (mirrors attention tab)
                Shiny.addCustomMessageHandler('update_bias_history', function(message) {
                    localStorage.setItem('attention_atlas_bias_history', JSON.stringify(message));
                });

                window.setBiasReranker = function(enabled, notifyServer) {
                    enabled = !!enabled;
                    if (notifyServer === undefined) notifyServer = true;
                    var changed = window.__biasRerankerEnabled !== enabled;
                    window.__biasRerankerEnabled = enabled;

                    var picker = document.getElementById('bias-reranker-picker');
                    var toggle = document.getElementById('bias_use_reranker');
                    var model = document.getElementById('bias_reranker_model');

                    if (toggle && toggle.checked !== enabled) toggle.checked = enabled;
                    if (picker) picker.classList.toggle('visible', enabled);
                    document.body.classList.toggle('bias-reranker-enabled', enabled);

                    // MiniLM rerankers and GUS-Net BERT share WordPiece-style
                    // tokenisation. While the audit is active, keep both bias
                    // model selectors on the compatible BERT family.
                    ['bias_model_key', 'bias_model_key_B'].forEach(function(id) {
                        var select = document.getElementById(id);
                        if (!select) return;
                        Array.from(select.options).forEach(function(option) {
                            var incompatible = option.dataset.architecture !== 'bert';
                            option.disabled = enabled && incompatible;
                            option.hidden = enabled && incompatible;
                        });
                        var current = select.options[select.selectedIndex];
                        if (enabled && current && current.dataset.architecture !== 'bert') {
                            var bertOption = Array.from(select.options).find(function(option) {
                                return option.dataset.architecture === 'bert' && !option.disabled;
                            });
                            if (bertOption) {
                                select.value = bertOption.value;
                                if (notifyServer && typeof Shiny !== 'undefined') {
                                    Shiny.setInputValue(id, select.value, {priority: 'event'});
                                }
                            }
                        }
                    });

                    if (notifyServer && typeof Shiny !== 'undefined') {
                        if (changed) {
                            Shiny.setInputValue(
                                'bias_use_reranker', enabled, {priority: 'event'}
                            );
                        }
                        Shiny.setInputValue(
                            'bias_attn_source', enabled ? 'audited' : 'gusnet',
                            {priority: 'event'}
                        );
                        if (model) {
                            Shiny.setInputValue(
                                'bias_reranker_model', model.value, {priority: 'event'}
                            );
                        }
                    }
                    if (!enabled && window._setBiasAttnSource) {
                        window._setBiasAttnSource('gusnet');
                    }
                    if (window.applyRerankerLayout) window.applyRerankerLayout();
                };

                $(document).on('change', '#bias_use_reranker', function() {
                    window.setBiasReranker(this.checked);
                });

                // `shiny:connected` fires as soon as the WebSocket opens,
                // before the server has necessarily received its `init`
                // message. Sending input updates there can race that init and
                // produce "Invalid method for the current session state".
                // Wait for the session-initialized event instead.
                $(document).on('shiny:sessioninitialized', function() {
                    const stored = localStorage.getItem('attention_atlas_bias_history');
                    if (stored) {
                        Shiny.setInputValue('restored_bias_history', JSON.parse(stored));
                    }
                    // Initialize bias text inputs so server can render pre-analysis state
                    // (mirrors Attention tab behaviour - without this, input.bias_input_text()
                    //  returns None and the dashboard stays blank)
                    const biasInputA = document.getElementById('bias_input_text');
                    if (biasInputA) Shiny.setInputValue('bias_input_text', biasInputA.value);
                    const biasInputB = document.getElementById('bias_input_text_B');
                    if (biasInputB) Shiny.setInputValue('bias_input_text_B', biasInputB.value);
                    // A session always starts with the reranker audit off.
                    // The toggle is never checked in the markup, but anything
                    // that left it on (a stale DOM after a soft reload, a
                    // restored control message that arrives early) would make
                    // the Bias tab open on a query/passage pair instead of the
                    // ordinary prompt. Force the known state rather than read
                    // whatever the DOM happens to hold.
                    const rerankerToggle = document.getElementById('bias_use_reranker');
                    if (rerankerToggle) rerankerToggle.checked = false;
                    window.setBiasReranker(false, false);
                    if (window.Shiny && Shiny.setInputValue) {
                        Shiny.setInputValue('bias_use_reranker', false);
                    }
                });

                // StereoSet: inject the chosen example into input B and
                // enable compare-prompts mode so the user can compare the
                // text they already had in input A against the StereoSet
                // sentence. Input A is left untouched on purpose.
                window.analyzeStereoSetExample = function(text) {
                    // 1. Write the text to input B. The textarea is always
                    //    present in the DOM (just hidden in single mode), so
                    //    this works regardless of whether compare-prompts is
                    //    already active.
                    var taB = document.getElementById('bias_input_text_B');
                    if (taB) {
                        taB.value = text;
                        Shiny.setInputValue('bias_input_text_B', text, {priority: 'event'});
                    }

                    // 2. Enable compare-prompts mode if it isn't already on.
                    //    The existing shiny:inputchanged handler will show
                    //    the prompt tabs, reveal the B textarea, and turn
                    //    off compare-models if it was active. Input A's
                    //    value is preserved.
                    var alreadyInPrompts = document.body.classList.contains('bias-compare-prompts-active');
                    if (!alreadyInPrompts) {
                        var promptsSwitch = $('#bias_compare_prompts_mode');
                        if (promptsSwitch.length) {
                            promptsSwitch.prop('checked', true).trigger('change');
                        }
                    }

                    // 3. Switch to tab B so the user lands on the populated
                    //    textarea. If we just toggled compare-prompts on,
                    //    defer the tab switch by one tick so the tab bar has
                    //    time to render.
                    var doSwitch = function() {
                        if (typeof window.switchBiasPromptTab === 'function') {
                            window.switchBiasPromptTab('B');
                        }
                    };
                    if (alreadyInPrompts) {
                        doSwitch();
                    } else {
                        setTimeout(doSwitch, 50);
                    }

                    window.scrollTo({top: 0, behavior: 'smooth'});
                };
                document.addEventListener('click', function(event) {
                    const container = document.getElementById('bias-input-container');
                    const dropdown = document.getElementById('bias-history-dropdown');
                    if (container && !container.contains(event.target)) {
                        dropdown.classList.remove('show');
                    }
                });

                // Compare Mode Logic (Models & Prompts) - Handling shiny:inputchanged for standard switches
                $(document).on('shiny:inputchanged', function(event) {
                    const threshColA = document.getElementById('bias-thresh-col-a');
                    const modelALabel = document.getElementById('bias-model-a-label');
                    const backBtn = document.getElementById('bias-back-button-container');

                    // Compare Models Logic
                    if (event.name === 'bias_compare_mode') {
                        const enabled = event.value;
                        const modelBPanel = document.getElementById('bias-model-b-panel');

                        if (enabled) {
                            const attnSource = document.getElementById('bias_attn_source');
                            if (attnSource && attnSource.value === 'compare' && window._setBiasAttnSource) {
                                window._setBiasAttnSource('gusnet');
                            }
                            document.body.classList.add('bias-compare-models-active');
                            modelBPanel.style.display = 'block';
                            modelALabel.classList.add('compare-active');
                            modelALabel.innerText = "Detect Model - A";
                            if (threshColA) threshColA.classList.add('compare-active');

                            const promptSwitch = $('#bias_compare_prompts_mode');
                            if (promptSwitch.length && promptSwitch.prop('checked')) {
                                promptSwitch.prop('checked', false).trigger('change');
                            }
                        } else {
                            document.body.classList.remove('bias-compare-models-active');
                            modelBPanel.style.display = 'none';
                            modelALabel.classList.remove('compare-active');
                            modelALabel.innerText = "Bias Detection Model";
                            if (threshColA) threshColA.classList.remove('compare-active');
                            
                            if (backBtn && !$('#bias_compare_prompts_mode').prop('checked')) {
                                backBtn.style.display = 'none';
                            }
                        }
                    }

                    // Compare Prompts Logic
                    if (event.name === 'bias_compare_prompts_mode') {
                        const enabled = event.value;
                        const promptTabs = document.getElementById('bias-prompt-tabs');
                        const inputContainer = document.getElementById('bias-input-container');
                        
                        if (enabled) {
                            const attnSource = document.getElementById('bias_attn_source');
                            if (attnSource && attnSource.value === 'compare' && window._setBiasAttnSource) {
                                window._setBiasAttnSource('gusnet');
                            }
                            document.body.classList.add('bias-compare-prompts-active');
                            promptTabs.style.display = 'flex';
                            inputContainer.classList.add('compare-prompts-active');
                            // Note: don't add compare-active to threshColA for compare prompts
                            // (same model = same thresholds layout as single mode)
                            
                            const modelSwitch = $('#bias_compare_mode');
                            if (modelSwitch.length && modelSwitch.prop('checked')) {
                                modelSwitch.prop('checked', false).trigger('change');
                            }
                        } else {
                            document.body.classList.remove('bias-compare-prompts-active');
                            promptTabs.style.display = 'none';
                            inputContainer.classList.remove('compare-prompts-active');
                            
                            if (backBtn && !$('#bias_compare_mode').prop('checked')) {
                                backBtn.style.display = 'none';
                            }
                            
                            const modelsActive = $('#bias_compare_mode').prop('checked');
                            if (!modelsActive) {
                                modelALabel.classList.remove('compare-active');
                                // Don't remove compare-active from threshColA for compare prompts
                            }
                        }
                    }
                });

                // Switch between Prompt A and B tabs
                window.switchBiasPromptTab = function(tab) {
                    const tabA = document.getElementById('bias-prompt-tab-a');
                    const tabB = document.getElementById('bias-prompt-tab-b');
                    const textInputA = document.getElementById('bias_input_text');
                    const textInputB = document.getElementById('bias_input_text_B');

                    if (tab === 'A') {
                        tabA.classList.add('active');
                        tabB.classList.remove('active');
                        tabA.style.opacity = '1.0';
                        tabA.style.zIndex = '20';
                        tabB.style.opacity = '0.5';
                        tabB.style.zIndex = '10';
                        textInputA.style.display = 'block';
                        textInputB.style.display = 'none';
                    } else {
                        tabA.classList.remove('active');
                        tabB.classList.add('active');
                        tabA.style.opacity = '0.5';
                        tabA.style.zIndex = '10';
                        tabB.style.opacity = '1.0';
                        tabB.style.zIndex = '25';
                        textInputA.style.display = 'none';
                        textInputB.style.display = 'block';
                    }
                    Shiny.setInputValue('bias_active_prompt_tab', tab, {priority: 'event'});
                };

                // Handle dynamic bias button label updates (Sequential Logic)
                Shiny.addCustomMessageHandler('update_bias_button_label', function(msg) {
                    var btn = $('#analyze_bias_btn');
                    if (btn.length === 0) return;

                    var newLabel = msg.label;
                    var isDisabled = btn.prop('disabled');

                    if (isDisabled) {
                        btn.data('original-content', newLabel);
                    } else {
                        btn.html(newLabel);
                        btn.data('original-content', newLabel); 
                    }
                });

                // Purpose-specific handlers (replaces generic eval)
                Shiny.addCustomMessageHandler('bias_switch_prompt_tab', function(data) {
                    if (window.switchBiasPromptTab) window.switchBiasPromptTab(data.tab);
                });
                Shiny.addCustomMessageHandler('bias_toggle_switch', function(data) {
                    var sw = $('#' + data.id);
                    if (sw.length && data.checked && !sw.prop('checked')) {
                        sw.prop('checked', true).trigger('change');
                    }
                    if (data.shinyId) {
                        Shiny.setInputValue(data.shinyId, data.checked, {priority: 'event'});
                    }
                });
                Shiny.addCustomMessageHandler('bias_set_textarea', function(data) {
                    console.log('[BiasUI] bias_set_textarea:', data.id, data.value?.substring(0, 50));
                    var ta = document.getElementById(data.id);
                    if (ta) {
                        ta.value = data.value;
                        Shiny.setInputValue(data.id, ta.value, {priority: 'event'});
                        if (window.__biasRerankerEnabled && data.value.includes('[SEP]')) {
                            var sfx = data.id.endsWith('_B') ? '_B' : '';
                            var parts = data.value.split('[SEP]');
                            var q = document.getElementById('bias_query_input' + sfx);
                            var p = document.getElementById('bias_passage_input' + sfx);
                            if (q && p) {
                                q.value = parts.shift().trim();
                                p.value = parts.join('[SEP]').trim();
                                if (window.syncBiasRerankerPair) {
                                    window.syncBiasRerankerPair(sfx);
                                }
                            }
                        }
                    } else {
                        console.warn('[BiasUI] textarea not found:', data.id);
                    }
                });
                // Marks the panels that cannot be computed without detected
                // bias tokens, so the analyst sees the dependency on the
                // collapsed header rather than discovering it after opening.
                Shiny.addCustomMessageHandler('bias_requires_detections', function(data) {
                    ['attention_bias', 'ablation'].forEach(function(panel) {
                        var el = document.getElementById('badge-requires-' + panel);
                        // Toggle a class rather than element.style: the base
                        // badge rule is display:inline-flex !important, which
                        // an inline style cannot override.
                        if (el) el.classList.toggle('is-visible', !!data.show);
                    });
                });
                Shiny.addCustomMessageHandler('bias_set_slider', function(data) {
                    var el = document.getElementById(data.id);
                    if (el) {
                        el.value = data.value;
                        // Fire the native input event so the value label next to
                        // the slider updates too (restores previously left it stale).
                        try { el.dispatchEvent(new Event('input', {bubbles: true})); } catch (e) {}
                        if (data.inputId) {
                            Shiny.setInputValue(data.inputId, data.value, {priority: 'event'});
                        }
                    }
                });
                Shiny.addCustomMessageHandler('bias_click_analyze', function(data) {
                    setTimeout(function() {
                        console.log('[BiasUI] bias_click_analyze: auto-clicking Analyze Bias');
                        var $btn = $('#analyze_bias_btn');
                        if ($btn.length) {
                            // Use jQuery trigger to fire Shiny's action button binding
                            $btn.trigger('click');
                        }
                        // Fallback: also increment via setInputValue
                        var cur = parseInt($btn.attr('data-val') || '0', 10);
                        Shiny.setInputValue('analyze_bias_btn', cur + 1, {priority: 'event'});
                    }, 600);
                });

                // Flag to prevent circular updates when server sets thresholds
                window._biasUpdatingFromServer = false;
                
                // Handler for setting bias thresholds from server (e.g. optimized values)
                // IMPORTANT: This should NOT trigger Shiny.setInputValue to avoid circular updates
                // The backend already knows these values - this is purely for UI synchronization
                Shiny.addCustomMessageHandler('set_bias_thresholds', function(message) {
                    console.log("[BiasUI] Received thresholds:", message);

                    // ONLY set flag for Model A sliders (non-_b)
                    // Model B sliders should always be responsive, so don't block them
                    var hasModelA = message.UNFAIR !== undefined || message.GEN !== undefined || message.STEREO !== undefined;
                    if (hasModelA) {
                        window._biasUpdatingFromServer = true;
                    }

                    // Helper to update slider without triggering any Shiny events
                    // This prevents circular threshold updates (server -> client -> server loop)
                    function updateSlider(id, valId, val) {
                        var el = document.getElementById(id);
                        var valDisplay = document.getElementById(valId);
                        if (el) {
                            el.value = val;
                            if (valDisplay) valDisplay.textContent = parseFloat(val).toFixed(2);
                            // DO NOT call Shiny.setInputValue here - the server already knows
                        }
                    }
                    if (message.UNFAIR !== undefined) {
                        updateSlider('bias-thresh-unfair', 'bias-thresh-unfair-val', message.UNFAIR);
                    }
                    if (message.GEN !== undefined) {
                        updateSlider('bias-thresh-gen', 'bias-thresh-gen-val', message.GEN);
                    }
                    if (message.STEREO !== undefined) {
                        updateSlider('bias-thresh-stereo', 'bias-thresh-stereo-val', message.STEREO);
                    }
                    // Model B support - these do NOT trigger the flag, so they respond immediately
                    if (message.UNFAIR_B !== undefined) {
                        updateSlider('bias-thresh-unfair-b', 'bias-thresh-unfair-b-val', message.UNFAIR_B);
                    }
                    if (message.GEN_B !== undefined) {
                        updateSlider('bias-thresh-gen-b', 'bias-thresh-gen-b-val', message.GEN_B);
                    }
                    if (message.STEREO_B !== undefined) {
                        updateSlider('bias-thresh-stereo-b', 'bias-thresh-stereo-b-val', message.STEREO_B);
                    }

                    // Reset synchronously. Setting ``el.value`` on a range
                    // input does NOT dispatch 'input' or 'change' events per
                    // spec, so there's nothing in-flight to defer to. The
                    // previous setTimeout(50) created a window where genuine
                    // user input on the slider was silently dropped by the
                    // delegated handler below.
                    if (hasModelA) {
                        window._biasUpdatingFromServer = false;
                    }
                });

                // Unified debounce function - 300ms delay (balance between responsiveness and server load)
                // This single debounce implementation replaces multiple conflicting implementations
                window._biasDebounce = function(func, wait) {
                    var timeout;
                    wait = wait || 300;  // Default 300ms
                    return function() {
                        var context = this, args = arguments;
                        clearTimeout(timeout);
                        timeout = setTimeout(function() {
                            func.apply(context, args);
                        }, wait);
                    };
                };

                // Unified slider input handler using DELEGATED event listeners
                // This prevents memory leaks and "event storming" from redundant listeners
                (function setupDelegatedSliderHandlers() {
                    // Only initialize once
                    if (window._biasSliderHandlersInitialized) return;
                    window._biasSliderHandlersInitialized = true;

                    console.log("[BiasUI] Initializing delegated slider handlers...");

                    // Debounced senders for each slider type
                    // Use shorter debounce for model B sliders for better responsiveness
                    var debouncedSenders = {};

                    function getDebouncedSender(msgKey) {
                        if (!debouncedSenders[msgKey]) {
                            // Threshold sliders: 50ms for B, 80ms for A (fast feedback)
                            // Other sliders (layer, head, topk): 150ms
                            var isThresh = msgKey.startsWith('bias_thresh_');
                            var wait = isThresh ? (msgKey.endsWith('_b') ? 50 : 80) : 150;
                            debouncedSenders[msgKey] = window._biasDebounce(function(val) {
                                Shiny.setInputValue(msgKey, val, {priority: 'event'});
                            }, wait);
                        }
                        return debouncedSenders[msgKey];
                    }

                    // Single delegated listener for ALL slider inputs
                    // This avoids attaching listeners on every UI update
                    $(document).on('input', '[id$="-slider"], [id^="bias-thresh-"]', function(e) {
                        // IMPORTANT: Skip server-initiated updates ONLY for sliders that are non-_b
                        // Allow model B sliders to always update immediately
                        var id = e.target.id;
                        var isBSlider = id.endsWith('-b');

                        if (!isBSlider && window._biasUpdatingFromServer) {
                            return;
                        }

                        var el = e.target;
                        var val = parseFloat(el.value);

                        // Update value display immediately (always)
                        var valId;
                        if (id.endsWith('-slider')) {
                            valId = id.replace('-slider', '-value');
                        } else if (id.startsWith('bias-thresh-')) {
                            valId = id + '-val';
                        } else {
                            valId = id + '-val';
                        }
                        var valDisplay = document.getElementById(valId);
                        if (valDisplay) {
                            var isInt = el.step === '1' || el.getAttribute('step') === '1';
                            valDisplay.textContent = isInt ? val.toFixed(0) : val.toFixed(2);
                        }

                        // Map slider IDs to Shiny input keys
                        var msgKey = null;
                        var isThresh = false;

                        if (id === 'bias-layer-slider') msgKey = 'bias_attn_layer';
                        else if (id === 'bias-head-slider') msgKey = 'bias_attn_head';
                        else if (id === 'bias-bar-threshold-slider') msgKey = 'bias_bar_threshold';
                        else if (id === 'bias-topk-slider') msgKey = 'bias_top_k';
                        else if (id === 'bias-thresh-unfair') { msgKey = 'bias_thresh_unfair'; isThresh = true; }
                        else if (id === 'bias-thresh-gen') { msgKey = 'bias_thresh_gen'; isThresh = true; }
                        else if (id === 'bias-thresh-stereo') { msgKey = 'bias_thresh_stereo'; isThresh = true; }
                        else if (id === 'bias-thresh-unfair-b') { msgKey = 'bias_thresh_unfair_b'; isThresh = true; }
                        else if (id === 'bias-thresh-gen-b') { msgKey = 'bias_thresh_gen_b'; isThresh = true; }
                        else if (id === 'bias-thresh-stereo-b') { msgKey = 'bias_thresh_stereo_b'; isThresh = true; }

                        // If threshold slider, disable "Use Optimized" immediately
                        if (isThresh) {
                            var optCheckbox = document.getElementById('bias_use_optimized');
                            if (optCheckbox && optCheckbox.checked) {
                                optCheckbox.checked = false;
                                Shiny.setInputValue('bias_use_optimized', false, {priority: 'event'});
                            }
                        }

                        // Send debounced value to server
                        if (msgKey) {
                            getDebouncedSender(msgKey)(val);
                        }
                    });

                    console.log("[BiasUI] Delegated slider handlers initialized successfully");
                })();

                // Restore bias session controls (model selects, threshold slider)
                Shiny.addCustomMessageHandler('restore_bias_session_controls', function(data) {
                    if (data.bias_model_key) {
                        var sel = document.getElementById('bias_model_key');
                        if (sel) {
                            sel.value = data.bias_model_key;
                            Shiny.setInputValue('bias_model_key', data.bias_model_key, {priority: 'event'});
                        }
                    }
                    if (data.bias_model_key_B) {
                        var selB = document.getElementById('bias_model_key_B');
                        if (selB) {
                            selB.value = data.bias_model_key_B;
                            Shiny.setInputValue('bias_model_key_B', data.bias_model_key_B, {priority: 'event'});
                        }
                    }
                    if (data.bias_reranker_model) {
                        var rrSel = document.getElementById('bias_reranker_model');
                        if (rrSel) {
                            rrSel.value = data.bias_reranker_model;
                            Shiny.setInputValue(
                                'bias_reranker_model', data.bias_reranker_model,
                                {priority: 'event'}
                            );
                        }
                    }
                    if (typeof data.bias_use_reranker === 'boolean') {
                        window.setBiasReranker(data.bias_use_reranker);
                    }
                    // Old custom threshold logic removed. New thresholds handled by setupBiasToolbar and individual inputs.
                });

                // ── Batch Mode ──────────────────────────────────────
                window.toggleBatchMode = function() {
                    var btn = document.getElementById('bias_batch_mode_btn');
                    var section = document.getElementById('batch-upload-section');
                    var textA = document.getElementById('bias_input_text');
                    var textB = document.getElementById('bias_input_text_B');
                    var isActive = btn.classList.contains('batch-active');

                    if (isActive) {
                        // Deactivate batch mode
                        btn.classList.remove('batch-active');
                        section.style.display = 'none';
                        textA.style.display = 'block';
                        // Reset dropzone to initial state
                        var icon = document.querySelector('.batch-dropzone-icon');
                        var lbl = document.getElementById('batch-dropzone-label');
                        var info = document.getElementById('batch-file-info');
                        if (icon) icon.style.display = '';
                        if (lbl) lbl.style.display = '';
                        if (info) info.style.display = 'none';
                        Shiny.setInputValue('bias_batch_mode_active', 'false', {priority: 'event'});
                    } else {
                        // Activate batch mode - hide textareas, show upload
                        // Sync height to textarea before hiding it
                        var container = section.querySelector('.batch-upload-container');
                        if (container && textA.offsetHeight > 0) {
                            container.style.height = textA.offsetHeight + 'px';
                        }
                        btn.classList.add('batch-active');
                        section.style.display = 'block';
                        textA.style.display = 'none';
                        textB.style.display = 'none';
                        // Turn off compare modes
                        var modelSwitch = document.getElementById('bias_compare_mode');
                        if (modelSwitch && modelSwitch.checked) {
                            modelSwitch.checked = false;
                            $(modelSwitch).trigger('change');
                        }
                        var promptSwitch = document.getElementById('bias_compare_prompts_mode');
                        if (promptSwitch && promptSwitch.checked) {
                            promptSwitch.checked = false;
                            $(promptSwitch).trigger('change');
                        }
                        Shiny.setInputValue('bias_batch_mode_active', 'true', {priority: 'event'});
                    }
                };

                // Drag-and-drop support for batch dropzone
                $(document).on('shiny:connected', function() {
                    var dz = document.getElementById('batch-dropzone');
                    if (!dz) return;

                    dz.addEventListener('dragover', function(e) {
                        e.preventDefault();
                        e.stopPropagation();
                        dz.style.borderColor = '#ff5ca9';
                        dz.style.background = 'rgba(255, 92, 169, 0.06)';
                    });
                    dz.addEventListener('dragleave', function(e) {
                        e.preventDefault();
                        e.stopPropagation();
                        dz.style.borderColor = '';
                        dz.style.background = '';
                    });
                    dz.addEventListener('drop', function(e) {
                        e.preventDefault();
                        e.stopPropagation();
                        dz.style.borderColor = '';
                        dz.style.background = '';

                        var files = e.dataTransfer.files;
                        if (!files || files.length === 0) return;

                        var file = files[0];
                        var name = file.name.toLowerCase();
                        if (!name.endsWith('.csv') && !name.endsWith('.json')) return;

                        // Feed the dropped file into the hidden Shiny file input
                        var fileInput = document.getElementById('batch_file_upload');
                        if (fileInput) {
                            var dt = new DataTransfer();
                            dt.items.add(file);
                            fileInput.files = dt.files;
                            $(fileInput).trigger('change');
                        }
                    });
                });

                // Batch file parsed (server sends filename + count)
                Shiny.addCustomMessageHandler('batch_file_parsed', function(msg) {
                    var infoDiv = document.getElementById('batch-file-info');
                    var nameSpan = document.getElementById('batch-file-name');
                    var countSpan = document.getElementById('batch-file-count');
                    var icon = document.querySelector('.batch-dropzone-icon');
                    var label = document.getElementById('batch-dropzone-label');
                    if (msg.error) {
                        infoDiv.style.display = 'inline-flex';
                        infoDiv.style.background = 'rgba(239, 68, 68, 0.1)';
                        infoDiv.style.color = '#dc2626';
                        nameSpan.textContent = msg.error;
                        countSpan.textContent = '';
                        if (icon) icon.style.display = 'none';
                        if (label) label.style.display = 'none';
                    } else {
                        infoDiv.style.display = 'inline-flex';
                        infoDiv.style.background = 'rgba(255, 92, 169, 0.1)';
                        infoDiv.style.color = '#ff5ca9';
                        nameSpan.textContent = msg.filename;
                        // "pairs" when the file carried query/passage columns,
                        // plus a note for rows dropped for missing one half.
                        var unit = msg.unit || 'sentences';
                        var txt = msg.count + ' ' + unit;
                        if (msg.skipped) {
                            txt += ' (' + msg.skipped + ' row'
                                 + (msg.skipped === 1 ? '' : 's') + ' skipped)';
                        }
                        countSpan.textContent = txt;
                        if (icon) icon.style.display = 'none';
                        if (label) label.style.display = 'none';
                    }
                });

                // Batch progress updates
                Shiny.addCustomMessageHandler('batch_progress', function(msg) {
                    var btn = document.getElementById('analyze_bias_btn');
                    if (btn) {
                        btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin" style="margin-right:6px;"></i>' + msg.label;
                    }
                });

                // Batch download ready - auto-download JSON
                Shiny.addCustomMessageHandler('batch_download_ready', function(msg) {
                    var blob = new Blob([msg.json_content], {type: 'application/json'});
                    var url = URL.createObjectURL(blob);
                    var a = document.createElement('a');
                    a.href = url;
                    a.download = msg.filename;
                    document.body.appendChild(a);
                    a.click();
                    document.body.removeChild(a);
                    URL.revokeObjectURL(url);
                });
            """),
        ),
    )


def create_bias_content():
    """Create main content area for bias analysis.

    The actual dashboard content is rendered dynamically by the server
    handler ``bias_dashboard_content`` so that accordion sections only
    appear after analysis.
    """
    return ui.div(
        {"class": "content bias-content", "style": "margin-top: 19px !important;"},
        # Accordion badge styles (shared with dynamic content)
        ui.tags.style("""
            .accordion-panel-badge {
                display: inline-flex !important;
                align-items: center !important;
                gap: 6px !important;
                font-size: 10px !important;
                font-weight: 500 !important;
                padding: 2px 8px !important;
                border-radius: 4px !important;
                margin-left: 10px !important;
                text-transform: uppercase !important;
                letter-spacing: 0.5px !important;
                vertical-align: middle !important;
            }
            .accordion-panel-badge.essential {
                background: rgba(34, 197, 94, 0.15) !important;
                color: #22c55e !important;
                border: 1px solid rgba(34, 197, 94, 0.3) !important;
            }
            .accordion-panel-badge.technical {
                background: rgba(139, 92, 246, 0.15) !important;
                color: #8b5cf6 !important;
                border: 1px solid rgba(139, 92, 246, 0.3) !important;
            }
            .accordion-panel-badge.explore {
                background: rgba(59, 130, 246, 0.15) !important;
                color: #3b82f6 !important;
                border: 1px solid rgba(59, 130, 246, 0.3) !important;
            }
            .accordion-panel-badge.validation {
                background: rgba(245, 158, 11, 0.15) !important;
                color: #f59e0b !important;
                border: 1px solid rgba(245, 158, 11, 0.3) !important;
            }
            .accordion-panel-badge.benchmark {
                background: rgba(6, 182, 212, 0.15) !important;
                color: #06b6d4 !important;
                border: 1px solid rgba(6, 182, 212, 0.3) !important;
            }
            /* Shown only when the detector flagged nothing, so that a panel
               which cannot be computed says so on its header instead of
               opening onto an empty grid. Deliberately muted: it reports a
               dependency, not an error. */
            .accordion-panel-badge.requires-detections {
                background: rgba(100, 116, 139, 0.12) !important;
                color: #64748b !important;
                border: 1px dashed rgba(100, 116, 139, 0.45) !important;
                /* Hidden until the server says the detector found nothing.
                   This has to be !important and toggled by class: the base
                   .accordion-panel-badge rule sets display:inline-flex
                   !important, which outranks both the inline display:none
                   and anything JS writes to element.style. */
                display: none !important;
            }
            .accordion-panel-badge.requires-detections.is-visible {
                display: inline-flex !important;
            }
            .accordion-button:not(.collapsed) .accordion-panel-badge {
                background: rgba(255, 255, 255, 0.2) !important;
                color: white !important;
                border: 1px solid rgba(255, 255, 255, 0.5) !important;
            }
            /* Prevent attention tab's has-control-bar padding from leaking here */
            .bias-content.has-control-bar {
                /* padding-bottom: 0 removed to allow global styles.py padding-bottom: 110px */
            }
        """),
        ui.tags.style("""
            #bias_dashboard_content {
                margin-bottom: 0 !important;
                height: auto;
            }
        """),
        ui.output_ui("bias_dashboard_content"),
        ui.tags.script(
            "document.body.style.overflow = 'auto';"
            "if (window.applyBiasScrollMode) setTimeout(window.applyBiasScrollMode, 50);"
        ),
    )


# Panel the bias accordion opens with. The interaction log compares against it
# to tell the app's own reset of the accordion from a participant's clicks.
BIAS_ACCORDION_OPEN = "overview"


def create_bias_accordion(requires_detections: bool = False,
                          include_stereoset: bool = True):
    """Build the accordion panels for bias analysis (rendered after analysis).

    ``requires_detections`` marks the two dependent panels on their headers.
    It is resolved here, at render time, rather than left to the
    ``bias_requires_detections`` message alone: this function re-renders on
    every new analysis, which recreates the badge elements and would drop a
    class set by an earlier message.
    """
    _badge_cls = "accordion-panel-badge requires-detections" + (
        " is-visible" if requires_detections else ""
    )
    from .components import numbered_panel, viz_header

    def section_note(body: str):
        """Panel introduction with bottom accent line."""
        return ui.p(
            body,
            style=(
                "font-size: 12px; line-height: 1.5; color: #f8fafc; "
                "margin: 0 0 18px 0; padding: 0 0 10px 0; "
                "border-bottom: 2px solid #ff5ca9; text-align: center;"
            ),
        )

    def subsection_header(title: str, body: str | None = None):
        nodes = [
            ui.h5(
                title,
                style="margin: 0 0 6px 0; font-size: 14px; font-weight: 700; color: #f8fafc; letter-spacing: 0.2px;",
            )
        ]
        if body:
            nodes.append(
                ui.p(
                    body,
                    style="margin: 0 0 10px 0; font-size: 12px; line-height: 1.5; color: #94a3b8;",
                )
            )
        return ui.div({"style": "margin: 12px 0 8px;"}, *nodes)

    # StereoSet scores sentences with a masked-language head, which a
    # cross-encoder does not have. The panel is left out of the accordion
    # rather than hidden on the client: this function re-renders on every
    # analysis, so anything hidden from the client comes back next time.
    stereoset_panel = ui.accordion_panel(
        ui.span(
            numbered_panel("bias.stereoset", "StereoSet Evaluation"),
            ui.span({"class": "accordion-panel-badge benchmark"}, "Benchmark"),
        ),
        # Intro note + subsection headers are rendered server-side
        # (see bias_stereoset.py) so each block of explanatory text only
        # appears once its underlying StereoSet data is available, instead
        # of showing all the copy up front above empty plot areas.
        ui.output_ui("stereoset_intro_note"),
        ui.output_ui("stereoset_overview_header"),
        ui.output_ui("stereoset_overview"),
        ui.output_ui("stereoset_category_header"),
        ui.output_ui("stereoset_category_breakdown"),
        ui.output_ui("stereoset_demographic_slices"),
        ui.output_ui("stereoset_sensitivity_header"),
        ui.output_ui("stereoset_head_sensitivity"),
        ui.output_ui("stereoset_attention_bias_link"),
        ui.output_ui("stereoset_explorer_header"),
        ui.output_ui("stereoset_example_explorer"),
        value="stereoset",
    )

    return ui.accordion(
        # Panel 1: Overview & Detection
        ui.accordion_panel(
            ui.span(
                numbered_panel("bias.overview", "Overview & Detection"),
                ui.span({"class": "accordion-panel-badge essential"}, "Essential"),
            ),
            ui.output_ui("bias_summary"),
            ui.output_ui("bias_spans_table"),
            value="overview",
        ),
        # Panel 2: Technical Analysis
        ui.accordion_panel(
            ui.span(
                numbered_panel("bias.technical", "Technical Analysis"),
                ui.span({"class": "accordion-panel-badge technical"}, "Technical"),
            ),
            ui.output_ui("token_bias_strip"),
            ui.output_ui("confidence_breakdown"),
            value="technical",
        ),
        # Panel 3: Attention x Bias Correlation
        ui.accordion_panel(
            ui.span(
                ui.span(numbered_panel("bias.attention_bias", "Attention × Bias Correlation"), class_="panel-title-full"),
                ui.span(numbered_panel("bias.attention_bias", "Attention × Bias Corr"), class_="panel-title-short"),
                ui.span({"class": "accordion-panel-badge explore"}, "Exploration"),
                ui.span(
                    {"class": _badge_cls,
                     "id": "badge-requires-attention_bias"},
                    "requires detections",
                ),
            ),
            # Formula definition + live significance (alpha) control, in ONE card.
            # The whole card (gradient wrapper, formula and the head-survival
            # readout) is rendered server-side by `bias_ratio_formula` so it only
            # appears once an analysis exists, together with the Combined
            # Attention & Bias View, instead of flashing as an empty white box.
            ui.output_ui("bias_ratio_formula"),
            # Hidden selects (driven by the floating toolbar)
            ui.div(
                {"style": "display:none;"},
                ui.input_select("bias_attn_layer", "Layer", choices={}, selected="0"),
                ui.input_select("bias_attn_head", "Head", choices={}, selected="0"),
            ),
            # Combined Attention & Bias View (controlled by toolbar)
            ui.output_ui("combined_bias_view"),
            # Using custom output_ui for these to handle layout internally (single vs dual columns)
            ui.output_ui("attention_bias_matrix"),
            ui.output_ui("bias_propagation_plot"),
            ui.output_ui("bias_focused_heads_table"),
            value="attention_bias",
        ),
        # Panel 4: Faithfulness & Ablation
        ui.accordion_panel(
            ui.span(
                numbered_panel("bias.faithfulness", "Faithfulness Validation"),
                ui.span({"class": "accordion-panel-badge validation"}, "Validation"),
                ui.span(
                    {"class": _badge_cls,
                     "id": "badge-requires-ablation"},
                    "requires detections",
                ),
            ),
            ui.div(
                {"style": "padding: 8px 0;"},
                # Intro note + per-method headers are rendered server-side
                # (see bias_xai.py) so each block of explanatory text only
                # appears once its analysis has been computed, instead of
                # showing all the copy up front above empty plot areas.
                ui.output_ui("faithfulness_intro_note"),
                ui.output_ui("ig_section_header"),
                ui.output_ui("ig_results_display"),
                ui.output_ui("ablation_section_header"),
                ui.output_ui("rank_pills_selector"),
                # The ablation-pill CSS supports the "Rank heads by" selector
                # rendered by rank_pills_selector in bias_xai.py.
                ui.tags.style("""
                    #ig_section_header,
                    #ablation_section_header,
                    #perturbation_section_header,
                    #lrp_section_header {
                        margin-bottom: 0 !important;
                        height: auto !important;
                    }
                    #rank_pills_selector {
                        margin-top: 6px !important;
                        margin-bottom: 10px !important;
                        height: auto !important;
                    }
                    .ablation-pill {
                        display: flex; flex-direction: row; align-items: baseline; gap: 6px;
                        background: var(--pill-bg); padding: 4px 14px; border-radius: 6px;
                        border: 1px solid var(--pill-border);
                        cursor: pointer; transition: all 0.2s ease; opacity: 0.75;
                    }
                    .ablation-pill:hover { opacity: 0.85; transform: translateY(-1px); }
                    .ablation-pill.active {
                        opacity: 1; border-color: var(--pill-color);
                        box-shadow: 0 0 12px color-mix(in srgb, var(--pill-color) 25%, transparent);
                    }
                    .ablation-pill-label {
                        font-family: 'JetBrains Mono', monospace; font-size: 11px;
                        font-weight: 700; color: var(--pill-color); line-height: 1;
                    }
                    .ablation-pill-sub {
                        font-size: 9px; font-weight: 500; color: var(--pill-color);
                        opacity: 0.65; letter-spacing: 0.3px;
                    }
                """),
                ui.output_ui("ablation_results_display"),
                ui.output_ui("perturbation_section_header"),
                ui.output_ui("perturbation_results_display"),
                ui.output_ui("lrp_section_header"),
                ui.output_ui("lrp_results_display"),
            ),
            value="ablation",
        ),
        # Panel 5: StereoSet Evaluation
        *([stereoset_panel] if include_stereoset else []),
        id="bias_accordion",
        open=BIAS_ACCORDION_OPEN,
        multiple=True,
    )


def create_floating_bias_toolbar(num_layers: int = 12, num_heads: int = 12,
                                bar_default: float = 2.5):
    """Create a floating bottom toolbar matching the attention tab's design exactly.

    ``num_layers`` and ``num_heads`` bound the two sliders. They used to be
    fixed at twelve, which silently offered layers a model does not have:
    six for the MiniLM reranker, twenty-four for BERT large.

    ``bar_default`` is the specialization cut-off the slider starts at.
    It is weight-specific: 2.5 was calibrated on the BERT trunk and does
    not carry over to a six-layer reranker.
    """
    return ui.div(
        # Main Bar - reuses .floating-control-bar from styles.py
        ui.div(
            {"class": "floating-control-bar", "id": "bias-floating-toolbar"},
            ui.span("CONFIGURATIONS", class_="bar-title"),
            ui.div(
                {"class": "controls-row", "id": "bias-controls-row"},
                # ── LEFT GROUP: Weights section + Layer & Head ──
                ui.div(
                    {"class": "bias-bar-left"},
                    # Weights: button above + sliders below (column layout)
                    ui.div(
                        {"class": "cw-section"},
                        ui.div(
                            {"class": "cw-btn-col"},
                            ui.span("COMP SCORE", class_="control-label",
                                    **{"data-short": "WEIGHTS"}),
                            ui.tags.button(
                                "Weights",
                                id="cw-toggle-btn",
                                class_="btn-global",
                                title="Change Composite Score Weights",
                                onclick="(function(ev){var p=document.getElementById('cw-inline-panel');var b=document.getElementById('cw-toggle-btn');var left=b.closest('.bias-bar-left');p.classList.toggle('open');b.classList.toggle('active');if(left)left.classList.toggle('cw-active');ev.stopPropagation();})(event)",
                            ),
                        ),
                        # Vertical sliders row (hidden by default)
                        ui.div(
                            {"id": "cw-inline-panel", "class": "cw-inline-panel"},
                            ui.div(
                                {"class": "cw-slider-col"},
                                ui.tags.span("0.30", id="cw_pct_val", class_="cw-val"),
                                ui.tags.input(
                                    type="range",
                                    id="cw_pct",
                                    min="0",
                                    max="1",
                                    value="0.30",
                                    step="0.05",
                                    class_="cw-vert",
                                    orient="vertical",
                                    oninput="window.cwOnInput && window.cwOnInput('cw_pct')",
                                ),
                                ui.tags.span("DENS", class_="cw-name"),
                            ),
                            ui.div(
                                {"class": "cw-slider-col"},
                                ui.tags.span("0.20", id="cw_gen_val", class_="cw-val"),
                                ui.tags.input(
                                    type="range",
                                    id="cw_gen",
                                    min="0",
                                    max="1",
                                    value="0.20",
                                    step="0.05",
                                    class_="cw-vert",
                                    orient="vertical",
                                    oninput="window.cwOnInput && window.cwOnInput('cw_gen')",
                                ),
                                ui.tags.span("GEN", class_="cw-name"),
                            ),
                            ui.div(
                                {"class": "cw-slider-col"},
                                ui.tags.span(
                                    "0.25", id="cw_unfair_val", class_="cw-val"
                                ),
                                ui.tags.input(
                                    type="range",
                                    id="cw_unfair",
                                    min="0",
                                    max="1",
                                    value="0.25",
                                    step="0.05",
                                    class_="cw-vert",
                                    orient="vertical",
                                    oninput="window.cwOnInput && window.cwOnInput('cw_unfair')",
                                ),
                                ui.tags.span("UNFAIR", class_="cw-name"),
                            ),
                            ui.div(
                                {"class": "cw-slider-col"},
                                ui.tags.span(
                                    "0.25", id="cw_stereo_val", class_="cw-val"
                                ),
                                ui.tags.input(
                                    type="range",
                                    id="cw_stereo",
                                    min="0",
                                    max="1",
                                    value="0.25",
                                    step="0.05",
                                    class_="cw-vert",
                                    orient="vertical",
                                    oninput="window.cwOnInput && window.cwOnInput('cw_stereo')",
                                ),
                                ui.tags.span("STEREO", class_="cw-name"),
                            ),
                        ),
                    ),
                    ui.div(
                        {"class": "control-group bias-lh-group"},
                        ui.span("Layer", class_="control-label"),
                        ui.div(
                            {"class": "slider-container"},
                            ui.tags.span(
                                "0", id="bias-layer-value", class_="slider-value"
                            ),
                            ui.tags.input(
                                type="range",
                                id="bias-layer-slider",
                                min="0",
                                max=str(max(num_layers - 1, 0)),
                                value="0",
                                step="1",
                            ),
                        ),
                    ),
                    ui.div(
                        {"class": "control-group bias-lh-group"},
                        ui.span("Head", class_="control-label"),
                        ui.div(
                            {"class": "slider-container"},
                            ui.tags.span(
                                "0", id="bias-head-value", class_="slider-value"
                            ),
                            ui.tags.input(
                                type="range",
                                id="bias-head-slider",
                                min="0",
                                max=str(max(num_heads - 1, 0)),
                                value="0",
                                step="1",
                            ),
                        ),
                    ),
                ),
                # ── CENTER: Bias Tokens ──
                ui.div(
                    {"id": "bias-tokens-row"},
                    ui.output_ui("bias_toolbar_tokens"),
                ),
                # ── RIGHT GROUP: alpha + Source + BAR + Top-K ──
                ui.div(
                    {"class": "bias-bar-right"},

                    # Significance level alpha: button reveals a slider (like Weights)
                    ui.div(
                        {"class": "control-group alpha-section"},
                        ui.div(
                            {"class": "alpha-btn-col"},
                            ui.span("CHANGE α", class_="control-label alpha-label",
                                    **{"data-short": "α"}),
                            ui.tags.button(
                                "α",
                                id="alpha-toggle-btn",
                                class_="btn-global",
                                title="Change significance level α",
                                onclick="(function(ev){var p=document.getElementById('alpha-inline-panel');var b=document.getElementById('alpha-toggle-btn');p.classList.toggle('open');b.classList.toggle('active');ev.stopPropagation();})(event)",
                            ),
                        ),
                        ui.div(
                            {"id": "alpha-inline-panel", "class": "alpha-inline-panel"},
                            ui.tags.input(
                                type="range", id="bias_alpha",
                                min="0.01", max="0.20", value="0.05", step="0.01",
                                class_="alpha-range",
                                oninput="Shiny.setInputValue('bias_alpha', this.value, {priority:'event'}); var d=document.getElementById('alpha_val_input'); if(d) d.value=(+this.value).toFixed(2)",
                            ),
                            # Editable number: click to type a custom alpha (can go below 0.01)
                            ui.tags.input(
                                type="number", id="alpha_val_input",
                                value="0.05", min="0", max="0.20", step="0.001",
                                class_="alpha-val alpha-val-input",
                                title="Click to type a custom α (can go below 0.01)",
                                oninput="var v=parseFloat(this.value); if(isNaN(v)) return; var c=Math.max(0,Math.min(0.5,v)); Shiny.setInputValue('bias_alpha', String(c), {priority:'event'}); var s=document.getElementById('bias_alpha'); if(s) s.value=Math.min(0.20,Math.max(0.01,c));",
                                onchange="var v=parseFloat(this.value); if(isNaN(v)){this.value='0.05';return;} var c=Math.max(0,Math.min(0.5,v)); this.value=(c>=0.01?c.toFixed(2):c.toFixed(3));",
                            ),
                        ),
                    ),

                    # Multiplicity correction toggle (radio-group, like Source Attention)
                    ui.div(
                        {"class": "control-group"},
                        ui.span(
                            "Correction",
                            class_="control-label",
                            **{"data-short": "CORR"},
                        ),
                        ui.div(
                            {"class": "radio-group", "id": "bias-correction-radio-group"},
                            ui.span(
                                "None",
                                class_="radio-option",
                                id="bias-corr-none",
                                title="No multiplicity correction (per-instance significance level)",
                                **{"data-value": "none"},
                            ),
                            ui.span(
                                "FDR",
                                class_="radio-option active",
                                id="bias-corr-fdr",
                                title="Benjamini-Hochberg false discovery rate (default)",
                                **{"data-value": "fdr"},
                            ),
                            ui.span(
                                "Bonf",
                                class_="radio-option",
                                id="bias-corr-bonferroni",
                                title="Bonferroni family-wise error rate (strictest)",
                                **{"data-value": "bonferroni"},
                            ),
                        ),
                        ui.tags.input(type="hidden", id="bias_correction", value="fdr"),
                    ),

                    # Attention Source toggle
                    ui.div(
                        {"class": "control-group", "id": "bias-source-control"},
                        ui.span(
                            "Source Attention",
                            class_="control-label",
                            **{"data-short": "SRC ATT"},
                        ),
                        ui.div(
                            {"class": "radio-group", "id": "bias-source-radio-group"},
                            ui.span(
                                "GUS-Net",
                                class_="radio-option active",
                                id="bias-src-gusnet",
                                title="Attention from the fine-tuned GUS-Net encoder",
                                **{"data-value": "gusnet"},
                            ),
                            ui.span(
                                "Base",
                                class_="radio-option",
                                id="bias-src-base",
                                title="Attention from the original pretrained base encoder",
                                **{"data-value": "base"},
                            ),
                            ui.span(
                                "Compare",
                                class_="radio-option",
                                id="bias-src-compare",
                                title="Side-by-side Base Encoder vs GUS-Net",
                                **{"data-value": "compare"},
                            ),
                        ),
                        ui.tags.input(
                            type="hidden", id="bias_attn_source", value="gusnet"
                        ),
                    ),
                    # BAR Threshold
                    ui.div(
                        {
                            "class": "control-group",
                            "title": "Bias Attention Ratio (BAR) specialization threshold.\n"
                            "BAR = observed attention to biased tokens / expected under uniform.\n"
                            "Heads with BAR above this value are marked as 'specialized'.\n"
                            "= 1.0: head attends uniformly (no bias focus)\n"
                            "> 2.5: head over-attends to biased tokens (default: empirical α=0.05 from permutation null on v9)\n"
                            "Lower values detect subtler patterns; higher values are stricter.",
                        },
                        ui.span(
                            "BAR Threshold",
                            class_="control-label",
                            **{"data-short": "BAR"},
                        ),
                        ui.div(
                            {"class": "slider-container"},
                            ui.tags.span(
                                f"{bar_default:.2f}",
                                id="bias-bar-threshold-value",
                                class_="slider-value",
                            ),
                            ui.tags.input(
                                type="range",
                                id="bias-bar-threshold-slider",
                                min="1.0",
                                max="5.0",
                                value=f"{bar_default:.2f}",
                                step="0.1",
                            ),
                        ),
                    ),
                    # Top-K slider
                    ui.div(
                        {
                            "class": "control-group",
                            "title": "How many top heads (ranked by BAR) to display.\n"
                            "Default 5 comes from the cumulative ablation curve on v9: "
                            "BERT reaches ~66% of its total head-level bias impact at K=5, "
                            "GPT-2 has a near-flat curve so K=1 captures almost everything.\n"
                            "Drag up to 20 to inspect the full distribution of bias-relevant heads.",
                        },
                        ui.span("Top-K", class_="control-label"),
                        ui.div(
                            {"class": "slider-container"},
                            ui.tags.span(
                                "5", id="bias-topk-value", class_="slider-value"
                            ),
                            ui.tags.input(
                                type="range",
                                id="bias-topk-slider",
                                min="1",
                                max="20",
                                value="5",
                                step="1",
                            ),
                        ),
                    ),
                ),
            ),
        ),
        # Plotly CDN (needed for deferred plots that don't use to_html with include_plotlyjs)
        ui.tags.script(src="https://cdn.plot.ly/plotly-2.35.2.min.js"),
        # ── Extra styles (only for bias-specific additions) ──
        ui.tags.style("""
            /* ── Composite Score Weights: floating section ── */
            /* ── Significance level alpha: toolbar button + inline slider ── */
            .alpha-section {
                display: flex;
                align-items: center;
                gap: 8px;
                flex-shrink: 0;
            }
            .alpha-btn-col {
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 2px;
                flex-shrink: 0;
            }
            .alpha-label {
                text-transform: none !important;   /* keep lowercase α in the label */
            }
            #alpha-toggle-btn {
                white-space: nowrap;
                font-size: 13px;
                font-weight: 400;   /* α not bold */
                text-transform: none;   /* keep lowercase α (uppercase turns it into "A") */
                flex-shrink: 0;
            }
            .alpha-inline-panel {
                display: none;
                align-items: center;
                justify-content: center;   /* centre the slider + value */
                gap: 6px;
                animation: cwPopUp 0.2s cubic-bezier(0.16, 1, 0.3, 1);
            }
            .alpha-inline-panel.open {
                display: flex;
            }
            #bias-floating-toolbar input[type="range"].alpha-range {
                width: 38px !important;   /* a bit smaller */
            }
            .alpha-val {
                font-family: 'JetBrains Mono', monospace;
                font-size: 9px;
                font-weight: 700;
                color: #fff;
                background: rgba(0, 0, 0, 0.35);
                border-radius: 3px;
                padding: 0 3px;
                min-width: 26px;
                text-align: center;
            }
            /* editable number box for alpha */
            .alpha-val-input {
                width: 44px;
                height: 16px;
                border: 1px solid rgba(255, 255, 255, 0.15);
                outline: none;
                cursor: text;
                -moz-appearance: textfield;
            }
            .alpha-val-input:focus {
                border-color: var(--primary-color);
            }
            .alpha-val-input::-webkit-outer-spin-button,
            .alpha-val-input::-webkit-inner-spin-button {
                -webkit-appearance: none;
                margin: 0;
            }

            .cw-section {
                display: flex;
                align-items: center;
                flex-shrink: 0;
                margin-right: 24px;   /* push Layer away so Weights sits more centred */
            }
            .cw-btn-col {
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 2px;
                flex-shrink: 0;
            }
            #cw-toggle-btn {
                white-space: nowrap;
                font-size: 8px;
                letter-spacing: 0.5px;
                flex-shrink: 0;
            }
            /* Sliders live INSIDE the bar, in-flow next to the button. They are
               kept short so they fit within the bar's existing height (the
               centred token row already makes the bar tall enough). */
            .cw-inline-panel {
                display: none;
                align-items: center;
                gap: 11px;                 /* weight sliders kept tight to save space */
                margin-left: 8px;
                animation: cwPopUp 0.2s cubic-bezier(0.16, 1, 0.3, 1);
            }
            .cw-inline-panel.open {
                display: flex;
            }
            @keyframes cwPopUp {
                from { opacity: 0; transform: translateY(6px); }
                to   { opacity: 1; transform: translateY(0); }
            }
            .cw-slider-col {
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 1px;
                flex-shrink: 0;
            }
            .cw-val {
                font-family: 'JetBrains Mono', monospace;
                font-size: 9px;
                font-weight: 700;
                color: #fff;
                background: rgba(0, 0, 0, 0.35);
                border-radius: 3px;
                padding: 0px 3px;
                min-width: 22px;
                text-align: center;
                line-height: 1.4;
            }
            /* Modern vertical range: appearance:none + writing-mode (NOT the
               legacy slider-vertical, which forces an unstylable white track).
               The element's own background IS the dark track. */
            #bias-floating-toolbar input[type="range"].cw-vert {
                -webkit-appearance: none !important;
                appearance: none !important;
                writing-mode: vertical-lr;
                direction: rtl;
                width: 5px !important;            /* thin track */
                height: 38px !important;          /* longer travel, stays within bar height */
                background: linear-gradient(180deg, #334155 0%, #1e293b 100%) !important;
                border-radius: 3px !important;
                cursor: pointer;
                box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.4) !important;
            }
            /* Webkit: keep the runnable track transparent so only the element's
               dark background shows (no white), and centre the thumb. */
            #bias-floating-toolbar input[type="range"].cw-vert::-webkit-slider-runnable-track {
                -webkit-appearance: none;
                background: transparent !important;
                border: 0 !important;
                box-shadow: none !important;
            }
            #bias-floating-toolbar input[type="range"].cw-vert::-webkit-slider-thumb {
                -webkit-appearance: none;
                width: 13px !important;
                height: 13px !important;
                border-radius: 50%;
                background: linear-gradient(135deg, #ff5ca9 0%, #ff74b8 100%) !important;
                border: 2px solid rgba(255, 255, 255, 0.2) !important;
                cursor: pointer;
                box-shadow: 0 2px 6px rgba(255, 92, 169, 0.4) !important;
                margin: 0 !important;
            }
            #bias-floating-toolbar input[type="range"].cw-vert::-webkit-slider-thumb:hover {
                transform: scale(1.15);
                box-shadow: 0 3px 8px rgba(255, 92, 169, 0.6) !important;
            }
            /* Firefox */
            #bias-floating-toolbar input[type="range"].cw-vert::-moz-range-track {
                width: 5px !important;
                background: transparent !important;
                border: 0;
                box-shadow: none !important;
            }
            #bias-floating-toolbar input[type="range"].cw-vert::-moz-range-thumb {
                width: 13px !important;
                height: 13px !important;
                border-radius: 50%;
                background: linear-gradient(135deg, #ff5ca9 0%, #ff74b8 100%) !important;
                border: 2px solid rgba(255, 255, 255, 0.2) !important;
                cursor: pointer;
                box-shadow: 0 2px 6px rgba(255, 92, 169, 0.4) !important;
            }
            .cw-name {
                font-size: 7px;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.3px;
                color: #e2e8f0;
                white-space: nowrap;
                line-height: 1;
                text-shadow: 0 1px 3px rgba(0,0,0,0.8);
            }

            /* Layer & Head: 60px when there is room. When the weights panel is
               open they get a touch shorter but KEEP a usable minimum width so
               the two sliders never collapse onto each other (the LAYER/HEAD
               labels must stay side by side). The free space on the right is
               absorbed by the centre token box instead, not by these sliders. */
            .bias-lh-group input[type="range"] {
                transition: width 0.2s ease;
            }
            .bias-bar-left.cw-active .bias-lh-group input[type="range"] {
                width: 48px !important;
                min-width: 44px !important;   /* never collapse: keep both sliders usable */
                flex-shrink: 0;
            }
            /* While the panel is open: anchor the group LEFT (button never leaves
               the bar), tighten spacing, and hide the COMP SCORE label. */
            .bias-bar-left.cw-active {
                gap: 6px;
                justify-content: flex-start;
            }
            .bias-bar-left.cw-active .cw-btn-col .control-label {
                display: none;
            }
            /* Button + sliders panel stay intact; Layer/Head keep their size too -
               the centre token box is what gives way on tight screens. */
            .bias-bar-left.cw-active .cw-section {
                flex-shrink: 0;
                margin-right: 4px;   /* pull Layer right up against STEREO to save space */
            }
            .bias-bar-left.cw-active .bias-lh-group {
                flex-shrink: 0;
            }
            /* When Weights is active, pull Layer right up against STEREO (the last
               weight slider) to save space, then let ALL the free space fall after
               Head so it stays clear of the centred token box. */
            .bias-bar-left.cw-active .bias-lh-group:last-child {
                margin-right: auto;
            }
            .bias-bar-left.cw-active .bias-lh-group .slider-container {
                min-width: 0;
            }
            .bias-lh-group .slider-value {
                transition: all 0.2s ease;
            }
            .bias-lh-group .control-label {
                transition: font-size 0.2s ease;
            }

            #bias-floating-toolbar {
                animation: biasBarSlideUp 0.5s cubic-bezier(0.16, 1, 0.3, 1);
            }
            @keyframes biasBarSlideUp {
                from { transform: translateY(100px); opacity: 0; }
                to { transform: translateY(0); opacity: 1; }
            }

            /* Grid layout: left | tokens | right. Equal 1fr side tracks keep the
               token box always perfectly centred (it never shifts). */
            #bias-controls-row {
                display: grid !important;
                grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
                align-items: center;
                gap: 12px;
                width: 100%;
            }
            /* Tight screens (laptops). Two cases:
               - CLOSED (no panel open): content-sized side tracks + a capped
                 380px token track, whole row centred. This is the original
                 layout that keeps everything inside the bar (Top-K never spills,
                 token never overlaps Change α).
               - OPEN (Weights/α panel showing): switch to equal 1fr side tracks
                 so the token box stays perfectly centred in the bar and Head
                 clears it. The token box shrinks a touch to leave room. */
            @media (max-width: 1599px) {
                #bias-controls-row {
                    grid-template-columns: auto minmax(0, 380px) auto !important;
                    justify-content: center;
                }
                #bias-controls-row:has(.cw-inline-panel.open),
                #bias-controls-row:has(.alpha-inline-panel.open) {
                    grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr) !important;
                    justify-content: stretch;
                }
                /* When a panel is open, cap the token box so it stays centred
                   without crowding the side controls. */
                #bias-controls-row:has(.cw-inline-panel.open) #bias-tokens-row .token-sentence,
                #bias-controls-row:has(.cw-inline-panel.open) #bias-tokens-row .token-row-split,
                #bias-controls-row:has(.alpha-inline-panel.open) #bias-tokens-row .token-sentence,
                #bias-controls-row:has(.alpha-inline-panel.open) #bias-tokens-row .token-row-split {
                    max-width: 260px !important;
                }
            }

            /* Left group: centered in its column */
            .bias-bar-left {
                display: flex;
                align-items: center;
                gap: 10px;
                justify-content: center;
                min-width: 0;   /* allow the flex children to shrink to fit the track */
            }

            /* Right group: centered in its column */
            .bias-bar-right {
                display: flex;
                align-items: center;
                gap: 10px;
                justify-content: center;
            }

            /* Center token row */
            #bias-tokens-row {
                display: flex;
                align-items: center;
                justify-content: center;
                min-width: 0;
            }
            #bias-tokens-row > div {
                margin: 0 !important;
                padding: 0 !important;
                min-width: 0;
            }

            /* Sliders: left group normal, right group compact */
            .bias-bar-left input[type="range"]:not(.cw-vert) {
                width: 60px;
            }
            .bias-bar-right input[type="range"] {
                width: 42px;
            }
            #bias-floating-toolbar .slider-value {
                min-width: 18px;
                height: 18px;
                font-size: 9px;
            }
            #bias-floating-toolbar .control-group {
                gap: 2px;
            }

            @media (min-width: 1600px) {
                #bias-controls-row {
                    gap: 20px;
                }
                .bias-bar-left, .bias-bar-right {
                    gap: 16px;
                }
                .bias-bar-left input[type="range"]:not(.cw-vert) {
                    width: 90px;
                }
                .bias-bar-right input[type="range"] {
                    width: 70px;
                }
                #bias-floating-toolbar .slider-value {
                    min-width: 22px;
                    height: 22px;
                    font-size: 10px;
                }
                #bias-floating-toolbar .control-label {
                    font-size: 9px;
                }
                #bias-tokens-row .token-sentence,
                #bias-tokens-row .token-row-split {
                    max-width: 380px !important;   /* smaller box, stays centred */
                    max-height: 54px;
                    gap: 4px;
                    padding: 4px 8px;
                }
                /* The split carries two stacked rows, so it needs the height
                   of both; 54px would clip B behind a scrollbar. */
                #bias-tokens-row .token-row-split {
                    max-height: 60px;
                    gap: 2px;
                    padding: 3px 8px;
                }
                /* Plenty of width here: instead of a fixed gap, auto-balance the
                   Layer+Head block in the free space between STEREO and the token
                   box (margin-left:auto before Layer pairs with the global
                   margin-right:auto after Head), so it sits centred automatically. */
                .bias-bar-left.cw-active .cw-section {
                    margin-right: 0;
                }
                .bias-bar-left.cw-active .cw-section + .bias-lh-group {
                    margin-left: auto;
                }
            }

            .bias-token-chip {
                transition: all 0.15s ease;
            }
            .bias-token-chip:hover {
                transform: translateY(-1px);
                filter: brightness(1.2);
            }
            .bias-token-chip.selected {
                box-shadow: 0 0 0 1.5px currentColor !important;
                filter: brightness(1.3) !important;
                transform: translateY(-1px);
            }
            .bias-compare-mode .thresh-label-a {
                color: #3b82f6 !important;
            }

            /* ── Attention Source: color overrides for active states ── */
            #bias-src-gusnet.radio-option.active {
                background: var(--primary-color);
            }
            #bias-src-base.radio-option.active {
                background: #60a5fa;
            }
            #bias-src-compare.radio-option.active {
                background: linear-gradient(90deg, #60a5fa, #ff5ca9);
            }
            body.bias-reranker-enabled #bias-source-control {
                display: none !important;
            }
            /* Hide the Compare source-attention option when the user is in
               any compare mode (models or prompts) - the side-by-side Base
               vs GUS-Net layout can't coexist with the A vs B layout. */
            body.bias-compare-prompts-active #bias-src-compare,
            body.bias-compare-models-active #bias-src-compare {
                display: none !important;
            }

            /* ── MOBILE: bias floating toolbar (compact, same height) ── */
            @media (max-width: 1024px) {
                /* Replace label text via CSS for labels with data-short */
                #bias-floating-toolbar .control-label[data-short] {
                    font-size: 0 !important;
                }
                #bias-floating-toolbar .control-label[data-short]::before {
                    content: attr(data-short);
                    font-size: 7px;
                    font-weight: 600;
                    color: #ffffff;
                    text-transform: uppercase;
                    letter-spacing: 0.5px;
                    white-space: nowrap;
                }

                /* Stack the three groups vertically so nothing overlaps:
                   left group, then the tokens box, then the right group. */
                #bias-controls-row {
                    display: flex !important;
                    flex-direction: column !important;
                    align-items: center !important;
                    gap: 10px !important;
                }
                /* Tokens get their own centred row, narrow box that wraps the
                   chips onto several lines (2, 3, 4 ...) like the attention tab. */
                #bias-tokens-row {
                    order: 2;
                    width: 100% !important;
                    display: flex !important;
                    justify-content: center !important;
                }
                #bias-tokens-row .token-sentence,
                #bias-tokens-row .token-row-split {
                    width: 100% !important;
                    max-width: 360px !important;   /* narrower horizontally */
                    min-width: 0 !important;
                    max-height: 150px !important;   /* taller: many wrapped lines */
                    overflow-y: auto !important;
                    overflow-x: hidden !important;
                    -webkit-overflow-scrolling: touch;
                }
                /* Chip wrapping is for the single-prompt strip only. The A/B
                   split must stay a two-row stack (see styles.py). */
                #bias-tokens-row .token-sentence {
                    flex-wrap: wrap !important;
                }
                #bias-floating-toolbar {
                    padding: 6px 8px !important;
                    flex-direction: column !important;
                }
                #bias-floating-toolbar .bar-title {
                    position: relative !important;
                    margin-bottom: 6px !important;
                    text-align: center;
                }

                /* Composite Weights: smaller on mobile */
                #cw-toggle-btn {
                    font-size: 7px !important;
                    padding: 2px 6px !important;
                }
                #bias-floating-toolbar input[type="range"].cw-vert {
                    height: 40px !important;
                }
                .cw-inline-panel {
                    gap: 8px !important;
                }

                /* Left group: one compact centred row (Weights | Layer | Head),
                   wraps if needed. Sits above the tokens. */
                .bias-bar-left {
                    order: 1;
                    flex-direction: row !important;
                    flex-wrap: wrap !important;
                    align-items: center !important;
                    justify-content: center !important;
                    gap: 10px !important;
                }
                .bias-bar-left .control-group {
                    flex-direction: column !important;
                    align-items: center !important;
                    gap: 0 !important;
                    line-height: 1 !important;
                }

                /* Right group: below the tokens. Flex-wrap so it handles any
                   number of controls (alpha | Correction | SRC ATT | BAR | TopK)
                   without overlapping. */
                .bias-bar-right {
                    order: 3;
                    display: flex !important;
                    flex-wrap: wrap !important;
                    justify-content: center !important;
                    align-items: center !important;
                    gap: 6px 12px !important;
                }
                .bias-bar-right > .control-group {
                    flex-direction: column !important;
                    align-items: center !important;
                    gap: 0 !important;
                    line-height: 1 !important;
                }

                .bias-bar-left input[type="range"],
                .bias-bar-right input[type="range"] {
                    width: 40px !important;
                    /* Hit area, not track thickness (track is drawn by the
                       ::-*-track pseudo-elements). Touch needs the room. */
                    height: 16px !important;
                    margin: 0 !important;
                }
                #bias-floating-toolbar .slider-container {
                    gap: 2px !important;
                }
                #bias-floating-toolbar .slider-value {
                    min-width: 12px !important;
                    height: 12px !important;
                    font-size: 7px !important;
                    line-height: 12px !important;
                    padding: 0 2px !important;
                }
                #bias-floating-toolbar .control-label {
                    font-size: 7px !important;
                    line-height: 1 !important;
                    margin: 0 !important;
                }

                /* Shrink SRC ATT radio group */
                #bias-source-radio-group {
                    transform: scale(0.8);
                    transform-origin: left center;
                    margin-right: -10px;
                }
                #bias-floating-toolbar #bias-source-radio-group .radio-option {
                    padding: 1px 4px !important;
                    font-size: 8px !important;
                }
                #bias-floating-toolbar .slider-value {
                    min-width: 14px !important;
                    height: 14px !important;
                    font-size: 8px !important;
                }
                #bias-floating-toolbar .control-label {
                    font-size: 8px !important;
                    white-space: nowrap;
                }
                #bias-floating-toolbar .radio-option {
                    padding: 2px 5px !important;
                    font-size: 8px !important;
                }
                #bias-floating-toolbar .control-group {
                    gap: 1px !important;
                }
                #bias-floating-toolbar .bar-title {
                    font-size: 9px !important;
                }
            }

            /* Constrain Plotly plots to never exceed their container */
            #bias_accordion .plotly-graph-div,
            #bias_accordion .js-plotly-plot,
            #bias_accordion .js-plotly-plot .plot-container,
            #bias_accordion .js-plotly-plot .svg-container {
                max-width: 100% !important;
            }
        """),
        # ── Script ──
        ui.tags.script("""
        // ── Composite Weights: keep the four sliders' sum <= 1 ──
        window.cwOnInput = function(id) {
            var ids = ['cw_pct', 'cw_gen', 'cw_unfair', 'cw_stereo'];
            var el = document.getElementById(id);
            if (!el) return;
            var sum = 0, others = 0;
            ids.forEach(function(k) {
                var v = parseFloat((document.getElementById(k) || {}).value) || 0;
                sum += v;
                if (k !== id) others += v;
            });
            // If the total would exceed 1, cap the slider being dragged.
            if (sum > 1) {
                var capped = Math.max(0, Math.round((1 - others) / 0.05) * 0.05);
                el.value = capped;
            }
            var val = parseFloat(el.value) || 0;
            var disp = document.getElementById(id + '_val');
            if (disp) disp.innerText = val.toFixed(2);
            Shiny.setInputValue(id, String(val), {priority: 'event'});
        };

        // ── Composite Weights inline panel: close on outside click ──
        (function() {
            document.addEventListener('click', function(e) {
                var pop = document.getElementById('cw-inline-panel');
                var btn = document.getElementById('cw-toggle-btn');
                if (!pop || !btn) return;
                if (!pop.classList.contains('open')) return;
                // If click is inside the panel or on the button, do nothing
                if (pop.contains(e.target) || btn.contains(e.target)) return;
                pop.classList.remove('open');
                btn.classList.remove('active');
                var left = btn.closest('.bias-bar-left');
                if (left) left.classList.remove('cw-active');
            });
        })();

        // ── Significance alpha inline panel: close on outside click ──
        (function() {
            document.addEventListener('click', function(e) {
                var pop = document.getElementById('alpha-inline-panel');
                var btn = document.getElementById('alpha-toggle-btn');
                if (!pop || !btn) return;
                if (!pop.classList.contains('open')) return;
                if (pop.contains(e.target) || btn.contains(e.target)) return;
                pop.classList.remove('open');
                btn.classList.remove('active');
            });
        })();

        // ── Attention Source toggle (radio-group pattern) ──
        (function() {
            if (window._biasAttnSourceReady) return;
            window._biasAttnSourceReady = true;

            window._setBiasAttnSource = function(mode) {
                var group = document.getElementById('bias-source-radio-group');
                if (!group) return;
                group.querySelectorAll('.radio-option').forEach(function(o) { o.classList.remove('active'); });
                var active = document.getElementById('bias-src-' + mode);
                if (active) active.classList.add('active');
                var hidden = document.getElementById('bias_attn_source');
                if (hidden) hidden.value = mode;
                if (typeof Shiny !== 'undefined') {
                    Shiny.setInputValue('bias_attn_source', mode, {priority: 'event'});
                }
            };

            // Click handler on the radio-group (like Norm)
            document.addEventListener('click', function(e) {
                var opt = e.target.closest('#bias-source-radio-group .radio-option');
                if (!opt) return;
                var val = opt.getAttribute('data-value');
                if (val) window._setBiasAttnSource(val);
            });
        })();

        // ── Multiplicity correction toggle (radio-group pattern) ──
        (function() {
            if (window._biasCorrReady) return;
            window._biasCorrReady = true;

            window._setBiasCorrection = function(mode) {
                var group = document.getElementById('bias-correction-radio-group');
                if (!group) return;
                group.querySelectorAll('.radio-option').forEach(function(o) { o.classList.remove('active'); });
                var active = document.getElementById('bias-corr-' + mode);
                if (active) active.classList.add('active');
                var hidden = document.getElementById('bias_correction');
                if (hidden) hidden.value = mode;
                if (typeof Shiny !== 'undefined') {
                    Shiny.setInputValue('bias_correction', mode, {priority: 'event'});
                }
            };

            document.addEventListener('click', function(e) {
                var opt = e.target.closest('#bias-correction-radio-group .radio-option');
                if (!opt) return;
                var val = opt.getAttribute('data-value');
                if (val) window._setBiasCorrection(val);
            });
        })();

        // ── StereoSet: keep <details> panels open across re-renders ──
        // Changing layer/head in the floating toolbar invalidates the whole
        // Example Explorer output, so "Token-Level Attention Comparison" and
        // "Sensitive Head Behavior" come back as fresh (collapsed) markup.
        // Their open state is remembered per data-ss-details key and
        // re-applied to the newly inserted element.
        (function() {
            if (window._ssDetailsStateReady) return;
            window._ssDetailsStateReady = true;

            var openState = {};

            function syncArrow(d) {
                var summary = d.firstElementChild;
                if (!summary || summary.tagName !== 'SUMMARY') return;
                var arrow = summary.querySelector('.ss-toggle-arrow');
                if (arrow) arrow.textContent = d.open ? '▲' : '▼';
            }

            // 'toggle' does not bubble - listen in the capture phase.
            document.addEventListener('toggle', function(e) {
                var d = e.target;
                if (!d || d.tagName !== 'DETAILS') return;
                var key = d.getAttribute('data-ss-details');
                if (!key) return;
                openState[key] = d.open;
                syncArrow(d);
            }, true);

            function restore() {
                document.querySelectorAll('details[data-ss-details]').forEach(function(d) {
                    // Only touch each element once, so a panel the user
                    // closes afterwards stays closed.
                    if (d.getAttribute('data-ss-restored')) return;
                    d.setAttribute('data-ss-restored', '1');
                    if (openState[d.getAttribute('data-ss-details')] && !d.open) {
                        d.open = true;
                    }
                    syncArrow(d);
                });
            }

            new MutationObserver(function(mutations) {
                for (var i = 0; i < mutations.length; i++) {
                    if (mutations[i].addedNodes.length) { restore(); return; }
                }
            }).observe(document.body, { childList: true, subtree: true });

            restore();
        })();

        // ── Deferred Plotly rendering ──
        // Plots with class "plotly-deferred" store their figure JSON as
        // base64 in a data-plotly-fig attribute. Plotly.newPlot() is only
        // called when the container becomes visible - avoiding wrong
        // dimensions in hidden accordion panels.
        (function() {
            if (window._biasPlotDeferredReady) return;
            window._biasPlotDeferredReady = true;

            function initDeferred(el) {
                var b64 = el.getAttribute('data-plotly-fig');
                if (!b64) return;

                if (typeof Plotly === 'undefined') {
                    // Retry mechanism
                    var attempts = parseInt(el.getAttribute('data-plotly-attempts') || '0');
                    if (attempts < 10) { // Retry for ~5 seconds
                        el.setAttribute('data-plotly-attempts', attempts + 1);
                        setTimeout(function() { initDeferred(el); }, 500);
                    } else {
                        el.innerHTML = '<div style="display:flex;align-items:center;justify-content:center;height:100%;color:#ef4444;background:rgba(239,68,68,0.05);border:1px dashed #ef4444;border-radius:8px;padding:20px;text-align:center;"><div><b>Visualisation Error</b><br><span style="font-size:12px;opacity:0.8;">Plotly library failed to load.<br>Check your internet connection.</span></div></div>';
                    }
                    return;
                }

                try {
                    var binary = atob(b64);
                    var bytes = new Uint8Array(binary.length);
                    for (var i = 0; i < binary.length; i++) { bytes[i] = binary.charCodeAt(i); }
                    var fig = JSON.parse(new TextDecoder().decode(bytes));
                    var cfg = JSON.parse(el.getAttribute('data-plotly-config') || '{}');
                    el.removeAttribute('data-plotly-fig');
                    el.classList.remove('plotly-deferred');
                    el.classList.add('plotly-initialized');

                    // ── Mobile: restack horizontal 2-subplot figures into 1-col ──
                    try {
                        var isMobile = window.innerWidth <= 1024;
                        var isTargetChart = el.id && (
                            el.id.indexOf('ig-chart-container') === 0 ||
                            el.id.indexOf('ig-topk-chart-container') === 0
                        );
                        if (isMobile && isTargetChart && fig.layout && fig.layout.xaxis2) {
                            fig.layout.xaxis  = fig.layout.xaxis  || {};
                            fig.layout.yaxis  = fig.layout.yaxis  || {};
                            fig.layout.xaxis2 = fig.layout.xaxis2 || {};
                            fig.layout.yaxis2 = fig.layout.yaxis2 || {};
                            fig.layout.xaxis.domain  = [0, 1];
                            fig.layout.yaxis.domain  = [0.56, 1];
                            fig.layout.xaxis2.domain = [0, 1];
                            fig.layout.yaxis2.domain = [0, 0.44];
                            fig.layout.height = 760;
                            el.style.height = '760px';
                            // Reposition subplot title annotations (first two)
                            if (Array.isArray(fig.layout.annotations) && fig.layout.annotations.length >= 2) {
                                fig.layout.annotations[0].x = 0.5;
                                fig.layout.annotations[0].y = 1.0;
                                fig.layout.annotations[0].xref = 'paper';
                                fig.layout.annotations[0].yref = 'paper';
                                fig.layout.annotations[0].xanchor = 'center';
                                fig.layout.annotations[0].yanchor = 'bottom';
                                fig.layout.annotations[1].x = 0.5;
                                fig.layout.annotations[1].y = 0.46;
                                fig.layout.annotations[1].xref = 'paper';
                                fig.layout.annotations[1].yref = 'paper';
                                fig.layout.annotations[1].xanchor = 'center';
                                fig.layout.annotations[1].yanchor = 'bottom';
                            }
                            // Move any colorbars to the right of upper subplot
                            if (Array.isArray(fig.data)) {
                                fig.data.forEach(function(tr) {
                                    if (tr && tr.colorbar) {
                                        tr.colorbar.x = 1.02;
                                        tr.colorbar.y = 0.78;
                                        tr.colorbar.len = 0.4;
                                        tr.colorbar.xanchor = 'left';
                                    }
                                });
                            }
                        }
                    } catch (e) { console.warn('mobile restack failed', e); }

                    Plotly.newPlot(el, fig.data, fig.layout, cfg);

                    // If this plot has a click-input binding, attach plotly_click listener
                    var clickInput = el.getAttribute('data-plotly-click-input');
                    if (clickInput && window.Shiny) {
                        el.on('plotly_click', function(data) {
                            if (!data.points || !data.points.length) return;
                            var val = data.points[0].x;
                            if (val === undefined || val === null) return;
                            // For string labels like "L3·H5", normalise; for numbers, pass as-is
                            var key = (typeof val === 'string') ? val.replace('\u00b7', '_') : val;
                            Shiny.setInputValue(clickInput, key, {priority: 'event'});
                        });
                    }
                } catch (err) {
                    console.error("Plotly render error:", err);
                    el.innerHTML = '<div style="color:#ef4444;padding:10px;">Render Error: ' + err.message + '</div>';
                }
            }

            // IntersectionObserver: render when visible
            var io = new IntersectionObserver(function(entries) {
                entries.forEach(function(entry) {
                    if (entry.isIntersecting && entry.target.classList.contains('plotly-deferred')) {
                        initDeferred(entry.target);
                    }
                    // Also resize already-initialized plots that just became visible
                    if (entry.isIntersecting && entry.target.classList.contains('js-plotly-plot')) {
                        try { Plotly.Plots.resize(entry.target); } catch(e) {}
                    }
                });
            }, { threshold: 0.01 });

            // Watch for new deferred containers and plotly plots
            new MutationObserver(function(mutations) {
                for (var i = 0; i < mutations.length; i++) {
                    if (mutations[i].addedNodes.length) {
                        setTimeout(function() {
                            document.querySelectorAll('.plotly-deferred').forEach(function(el) {
                                io.observe(el);
                            });
                            document.querySelectorAll('.js-plotly-plot').forEach(function(el) {
                                io.observe(el);
                            });
                        }, 50);
                        return;
                    }
                }
            }).observe(document.body, { childList: true, subtree: true });

            // Window resize
            window.addEventListener('resize', function() {
                document.querySelectorAll('.js-plotly-plot').forEach(function(el) {
                    if (el.offsetWidth > 0) {
                        try { Plotly.Plots.resize(el); } catch(e) {}
                    }
                });
            });
        })();

        // ── Panel consultation tracking (user study) ──
        // The accordion click says a panel was expanded, not that it was
        // read. To let the coding separate a deliberate consultation from a
        // click that was immediately abandoned, this measures how long each
        // panel's body was actually on screen WHILE expanded, and reports
        // every visible period to the server. A panel that is never expanded
        // produces nothing, so scrolling past it is not mistaken for
        // consultation.
        (function setupPanelDwellTracking() {
            if (!window.Shiny) return;
            // This script is part of the toolbar, which the server re-renders
            // on every analysis. Each copy would run its own timers and count
            // every panel again, so only the first copy is kept. It reads the
            // accordion from the DOM on every tick and so survives re-renders.
            if (window.__biasDwellTracking) return;
            window.__biasDwellTracking = true;
            var visibleSince = {};
            var totals = {};  // seconds already closed, per panel

            function report(value, seconds) {
                // Sub-second blips are scroll artefacts, not reading.
                if (!value || seconds < 0.4) return;
                Shiny.setInputValue('bias_panel_dwell', {
                    panel: value,
                    seconds: Math.round(seconds * 10) / 10,
                    at: Date.now()
                }, {priority: 'event'});
            }

            // Running total, including the period still open. A Notebook entry
            // can be written while the panel is still expanded, and the closed
            // periods alone would then read zero for the very participant who
            // read most carefully.
            function currentTotal(value) {
                var t = totals[value] || 0;
                // Compared against undefined, not truthiness: performance.now()
                // is 0 at document start and a running period would be missed.
                if (visibleSince[value] !== undefined) {
                    t += (performance.now() - visibleSince[value]) / 1000;
                }
                return Math.round(t * 10) / 10;
            }

            function pushTotals() {
                var out = {};
                Object.keys(totals).forEach(function(v) { out[v] = currentTotal(v); });
                Object.keys(visibleSince).forEach(function(v) { out[v] = currentTotal(v); });
                Shiny.setInputValue('bias_panel_dwell_total', out);
            }

            function endPeriod(value) {
                if (visibleSince[value] === undefined) return;
                var seconds = (performance.now() - visibleSince[value]) / 1000;
                totals[value] = (totals[value] || 0) + seconds;
                delete visibleSince[value];
                report(value, seconds);
                pushTotals();
            }

            // Visibility is read from the panel's geometry on every tick rather
            // than from IntersectionObserver crossings. The observer version
            // (pilot, Dec 2026) recorded zero for every panel opened by a click:
            // Bootstrap adds .show only after the expand animation, when no
            // further crossing fires, and a body taller than about three
            // viewports never reaches a ratio threshold at all. A hidden tab
            // does not count as looking.
            //
            // Criterion: at least LOOK_PX of the panel body on screen and not
            // covered by anything else, or 35% of the body when it is shorter
            // than that. A fixed amount keeps the rule the same on every
            // screen; a share of the screen made one reading count on a small
            // laptop and not on a larger one. Pixels under the floating
            // toolbar, or under the Notebook drawer and its backdrop, are not
            // being looked at, so they are found with elementFromPoint and
            // left out. On the study laptops (1920x1080 at 125%, Chrome
            // maximized) a panel clicked open without scrolling shows about
            // 180 clear pixels; scrolled into place, about 570.
            var LOOK_PX = 150;
            var SAMPLE_STEP = 6;

            function isLooking(body) {
                if (document.visibilityState !== 'visible') return false;
                if (!body.classList.contains('show')) return false;
                var r = body.getBoundingClientRect();
                if (r.height <= 0 || r.width <= 0) return false;
                var vh = window.innerHeight || document.documentElement.clientHeight;
                var vw = window.innerWidth || document.documentElement.clientWidth;
                var top = Math.max(r.top, 0);
                var bottom = Math.min(r.bottom, vh);
                var need = Math.min(LOOK_PX, 0.35 * r.height);
                if (bottom - top < need) return false;
                // A row is clear when at least two of three points across the
                // body hit the body itself.
                var xs = [0.25, 0.5, 0.75].map(function(f) {
                    return Math.min(Math.max(r.left + f * r.width, 0), vw - 1);
                });
                var clear = 0;
                for (var y = top + SAMPLE_STEP / 2; y < bottom; y += SAMPLE_STEP) {
                    var hits = 0;
                    for (var i = 0; i < xs.length; i++) {
                        var el = document.elementFromPoint(xs[i], y);
                        if (el && body.contains(el)) hits++;
                    }
                    if (hits >= 2) {
                        clear += SAMPLE_STEP;
                        if (clear >= need) return true;
                    }
                }
                return false;
            }

            function tick() {
                var now = {};
                document.querySelectorAll('#bias_accordion .accordion-item')
                    .forEach(function(item) {
                        var value = item.getAttribute('data-value');
                        var body = item.querySelector('.accordion-collapse');
                        if (value && body && isLooking(body)) now[value] = true;
                    });
                Object.keys(now).forEach(function(v) {
                    if (visibleSince[v] === undefined) visibleSince[v] = performance.now();
                });
                // Also ends periods of panels removed by a re-render.
                Object.keys(visibleSince).forEach(function(v) {
                    if (!now[v]) endPeriod(v);
                });
            }

            setInterval(tick, 1000);
            // Keep the server's copy fresh while a panel is open, so the value
            // read when an entry is saved is at most one tick out of date.
            setInterval(function() {
                if (Object.keys(visibleSince).length) pushTotals();
            }, 3000);
            ['shown.bs.collapse', 'hidden.bs.collapse'].forEach(function(ev) {
                document.addEventListener(ev, tick);
            });
            document.addEventListener('visibilitychange', tick);

            // Closing the tab must not silently drop an open period.
            window.addEventListener('pagehide', function() {
                Object.keys(visibleSince).forEach(endPeriod);
            });
        })();

        // ── Token selection for Combined View ──
        // Two independent selection sets, one per side (A / B) so that in
        // compare mode clicking a token in A does NOT mirror to B and vice
        // versa. Each side tracks its own indices and pushes its own reactive
        // input value to the server.
        window.selectedBiasTokensA = new Set();
        window.selectedBiasTokensB = new Set();

        // Toggle Compare Mode class for Sensitivity Thresholds - REMOVED (Replaced by server-side panel_conditional)
        // We now use a conditional style injection in the layout itself.

        // Initial check on connection - REMOVED

        window.selectBiasToken = function(idx, prefix) {
            // Default to 'A' for legacy callers that don't pass a side.
            prefix = prefix || 'A';
            var set = (prefix === 'B')
                ? window.selectedBiasTokensB
                : window.selectedBiasTokensA;
            var inputName = (prefix === 'B')
                ? 'bias_selected_tokens_B'
                : 'bias_selected_tokens_A';

            // Scope the DOM query to chips of the same side so we don't
            // toggle the .selected class on the opposite column.
            var chips = document.querySelectorAll(
                '.bias-token-chip[data-token-idx="' + idx + '"][data-prefix="' + prefix + '"]'
            );

            if (set.has(idx)) {
                set.delete(idx);
                chips.forEach(function(c) { c.classList.remove('selected'); });
            } else {
                set.add(idx);
                chips.forEach(function(c) { c.classList.add('selected'); });
            }

            Shiny.setInputValue(inputName, Array.from(set), {priority: 'event'});

            // Compare-models: mirror A selection to B via the server-built
            // character-overlap map (BERT/GPT-2 tokenize differently, so
            // string equality or index identity both fail).
            if (window._biasCompareModels && prefix === 'A') {
                var ab = window._biasA2B || {};
                var mappedB = new Set();
                window.selectedBiasTokensA.forEach(function(idxA) {
                    var hits = ab[String(idxA)];
                    if (!hits) return;
                    for (var k = 0; k < hits.length; k++) mappedB.add(hits[k]);
                });
                window.selectedBiasTokensB = mappedB;
                Shiny.setInputValue('bias_selected_tokens_B', Array.from(mappedB), {priority: 'event'});
            }
        };

        // Server-triggered clear: invoked whenever bias_results changes so that
        // stale token indices from a previous prompt/model don't survive a new
        // run (chip .selected classes would otherwise highlight wrong tokens).
        if (typeof Shiny !== 'undefined' && Shiny.addCustomMessageHandler) {
            Shiny.addCustomMessageHandler('bias_clear_token_selection', function(_msg) {
                window.selectedBiasTokensA = new Set();
                window.selectedBiasTokensB = new Set();
                document.querySelectorAll('.bias-token-chip.selected').forEach(function(c) {
                    c.classList.remove('selected');
                });
                Shiny.setInputValue('bias_selected_tokens_A', [], {priority: 'event'});
                Shiny.setInputValue('bias_selected_tokens_B', [], {priority: 'event'});
            });
        }

        // ── Counterfactual swap selection ──
        window.selectedCfSwaps = {};  // {key: {swap_to, category}}

        window.toggleCfSwap = function(key, swapTo, category) {
            var badges = document.querySelectorAll('.cf-swap-badge[data-cf-key="' + key + '"]');
            if (window.selectedCfSwaps[key]) {
                delete window.selectedCfSwaps[key];
                badges.forEach(function(b) {
                    b.style.background = '#1e293b';
                    b.style.borderColor = 'rgba(255,92,169,0.5)';
                    b.style.color = '#ff5ca9';
                });
            } else {
                window.selectedCfSwaps[key] = {swap_to: swapTo, category: category};
                badges.forEach(function(b) {
                    b.style.background = '#ff5ca9';
                    b.style.borderColor = '#ff5ca9';
                    b.style.color = '#1e293b';
                });
            }
            window.updateCfCompareBtn();
        };

        window.updateCfCompareBtn = function() {
            var container = document.getElementById('cf-compare-btn-container');
            var countEl = document.getElementById('cf-count');
            if (!container) return;
            var n = Object.keys(window.selectedCfSwaps).length;
            if (n > 0) {
                container.style.display = 'block';
                if (countEl) countEl.textContent = n;
            } else {
                container.style.display = 'none';
            }
        };

        window.triggerCfCompare = function() {
            var keys = Object.keys(window.selectedCfSwaps);
            if (keys.length === 0) return;
            Shiny.setInputValue('bias_trigger_counterfactual', keys, {priority: 'event'});
        };

        window.setBiasHead = function(layer, head) {
            var _set = function(id, val) {
                var el = document.getElementById(id);
                if (!el) return;
                var s = el.selectize || ($(el)[0] && $(el)[0].selectize);
                if (s) s.setValue(val.toString());
                else { el.value = val.toString(); $(el).trigger('change'); }
            };
            _set('bias_attn_layer', layer);
            _set('bias_attn_head', head);
            var lS = document.getElementById('bias-layer-slider');
            var hS = document.getElementById('bias-head-slider');
            if (lS) { lS.value = layer; document.getElementById('bias-layer-value').textContent = layer; }
            if (hS) { hS.value = head; document.getElementById('bias-head-value').textContent = head; }
        };

        (function() {
            // Use the unified debounce function (300ms) defined earlier
            // This replaces multiple conflicting debounce implementations
            function _setSelectize(id, val) {
                var el = document.getElementById(id);
                if (!el) return;
                var s = el.selectize || ($(el)[0] && $(el)[0].selectize);
                if (s) s.setValue(val.toString());
                else { el.value = val.toString(); $(el).trigger('change'); }
            }
            
            // Unified 300ms debounce timing (consistent with delegated handlers)
            var setLayer = window._biasDebounce(function(v){ _setSelectize('bias_attn_layer', v); }, 300);
            var setHead  = window._biasDebounce(function(v){ _setSelectize('bias_attn_head', v); }, 300);
            // Note: top_k, bar_threshold, and sensitivity thresholds are handled by delegated listeners above
            // We only need to handle Layer/Head selectize sync here

            function bindSliderSync(sliderId, valId, setter) {
                var el = document.getElementById(sliderId);
                if (el) el.oninput = function() {
                    document.getElementById(valId).textContent = this.value;
                    setter(this.value);
                };
            }
            bindSliderSync('bias-layer-slider', 'bias-layer-value', setLayer);
            bindSliderSync('bias-head-slider', 'bias-head-value', setHead);
            
            // Note: Other sliders (thresholds, topk, bar-threshold) are handled by 
            // the delegated event listener system above to prevent event duplication

            var toggle = document.getElementById('bias-custom-threshold-toggle');
            var sliderWrap = document.getElementById('bias-custom-threshold-slider-wrap');
            if (toggle) {
                // Default: optimized thresholds ON (toggle unchecked)
                Shiny.setInputValue('bias_use_optimized', true, {priority:'event'});
                toggle.addEventListener('change', function() {
                    var customOn = this.checked;
                    sliderWrap.style.display = customOn ? 'block' : 'none';
                    Shiny.setInputValue('bias_use_optimized', !customOn, {priority:'event'});
                    if (customOn) {
                        var slider = document.getElementById('bias-custom-threshold-slider');
                        if (slider) Shiny.setInputValue('bias_threshold', parseFloat(slider.value), {priority:'event'});
                    }
                });
            }

            setTimeout(function() {
                var lEl = document.getElementById('bias_attn_layer');
                var hEl = document.getElementById('bias_attn_head');
                var lSlider = document.getElementById('bias-layer-slider');
                var hSlider = document.getElementById('bias-head-slider');
                if (lEl && lEl.options && lSlider) {
                    lSlider.max = lEl.options.length - 1;
                    lSlider.value = lEl.value || '0';
                    document.getElementById('bias-layer-value').textContent = lEl.value || '0';
                }
                if (hEl && hEl.options && hSlider) {
                    hSlider.max = hEl.options.length - 1;
                    hSlider.value = hEl.value || '0';
                    document.getElementById('bias-head-value').textContent = hEl.value || '0';
                }
                Shiny.setInputValue('bias_selected_tokens_A', [], {priority: 'event'});
                Shiny.setInputValue('bias_selected_tokens_B', [], {priority: 'event'});
            }, 500);

            $(document).on('change', '#bias_attn_layer', function() {
                var s = document.getElementById('bias-layer-slider');
                if (s) { s.value = this.value; document.getElementById('bias-layer-value').textContent = this.value; }
            });
            $(document).on('change', '#bias_attn_head', function() {
                var s = document.getElementById('bias-head-slider');
                if (s) { s.value = this.value; document.getElementById('bias-head-value').textContent = this.value; }
            });
        })();
        """),
    )


__all__ = [
    "create_bias_sidebar",
    "create_bias_content",
    "create_bias_accordion",
    "create_floating_bias_toolbar",
    "BIAS_ACCORDION_OPEN",
]
