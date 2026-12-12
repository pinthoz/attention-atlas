import base64
from pathlib import Path

from shiny import ui


# Reusable function for mini selects
def mini_select(id_, selected="0", options=None):
    """Create a compact select dropdown component.

    Args:
        id_: The element ID for the select
        selected: The initially selected value
        options: Dict of {value: label} pairs for options

    Returns:
        A Shiny UI div containing the select element
    """
    if options is None:
        options = {str(i): str(i) for i in range(12)}
    return ui.tags.div(
        {"class": "select-mini"},
        ui.tags.select(
            {"id": id_, "name": id_},
            *[ui.tags.option(label, value=value) for value, label in options.items()],
            selected=selected,
        ),
    )


# Depth numbering of the dashboard. Each view (Attention, Bias) starts at 1:
# panels are 1, 2, 3..., the blocks inside a panel 1.1, 1.2..., and a
# block split in two 1.1.1, 1.1.2. Asked for after the first study sessions
# (Dec 2026) so participants can see how deep each block sits. Only the
# visible titles change: panel values and output ids stay as they were, so
# the interaction log and its analysis are unaffected.
SECTION_NUMBERS = {
    # Attention view
    "attn.overview": "1",
    "attn.mlm": "1.1",
    "attn.head_spec": "1.2",
    "attn.metrics": "1.3",
    "attn.hidden_states": "1.4",      # advanced mode only
    "attn.explore": "2",
    "attn.multihead": "2.1",
    "attn.flow": "2.2",
    "attn.tree": "2.3",
    "attn.isa": "2.4",
    "attn.scaled": "2.5",             # advanced mode only
    "attn.deep_dive": "3",            # advanced mode only; cards numbered in order
    # Bias view
    "bias.overview": "1",
    "bias.summary": "1.1",
    "bias.spans": "1.2",
    "bias.technical": "2",
    "bias.token_strip": "2.1",
    "bias.confidence": "2.2",
    "bias.attention_bias": "3",
    "bias.bar_formula": "3.1",
    "bias.combined": "3.2",
    "bias.matrix": "3.3",
    "bias.propagation": "3.4",
    "bias.top_heads": "3.5",
    "bias.faithfulness": "4",
    "bias.ig": "4.1",
    "bias.ig_attention": "4.1.1",
    "bias.ig_topk": "4.1.2",
    "bias.ablation": "4.2",
    "bias.ablation_results": "4.2.1",
    "bias.perturbation": "4.3",
    "bias.perturbation_results": "4.3.1",
    "bias.lrp": "4.4",
    "bias.lrp_results": "4.4.1",
    "bias.stereoset": "5",
    "bias.ss_overview": "5.1",
    "bias.ss_category": "5.2",
    "bias.ss_sensitivity": "5.3",
    "bias.ss_head_sensitivity": "5.3.1",
    "bias.ss_correlation": "5.3.2",
    "bias.ss_explorer": "5.4",
}


def numbered(key, title):
    """Prefix a title with its depth number (plain text, safe inside HTML)."""
    number = SECTION_NUMBERS.get(key)
    return f"{number} {title}" if number else title


def numbered_panel(key, title):
    """Panel header title with its number in a rounded box (.section-number)."""
    number = SECTION_NUMBERS.get(key)
    if not number:
        return title
    return ui.TagList(ui.span({"class": "section-number"}, number), title)


def deep_dive_numbers(titles):
    """Map each Deep Dive card title to its numbered form, in display order.

    The cards differ by architecture (GPT-2 has no segment embeddings, a
    reranker adds a head), so the numbers follow the cards actually shown.
    """
    panel = SECTION_NUMBERS["attn.deep_dive"]
    return {t: f"{panel}.{i} {t}" for i, t in enumerate(titles, 1)}


# Setup icon data URL
_ICON_PATH = Path(__file__).resolve().parent.parent.parent / "static" / "favicon.ico"
try:
    _ICON_DATA = base64.b64encode(_ICON_PATH.read_bytes()).decode()
    ICON_DATA_URL = f"data:image/x-icon;base64,{_ICON_DATA}"
except Exception:
    ICON_DATA_URL = ""

# Auditor Notebook FAB icon - multi-resolution .ico embedded as a data
# URL so it loads without depending on the static-asset route.
_AUDIT_ICON_PATH = Path(__file__).resolve().parent.parent.parent / "static" / "audit-ico.ico"
try:
    _AUDIT_ICON_DATA = base64.b64encode(_AUDIT_ICON_PATH.read_bytes()).decode()
    AUDIT_ICON_DATA_URL = f"data:image/x-icon;base64,{_AUDIT_ICON_DATA}"
except Exception:
    AUDIT_ICON_DATA_URL = ""


def viz_header(title, definition, tooltip_text, limitation=None, controls=None, subtitle=None, show_calc_title=True):
    """Create a visualization header with semantic documentation and optional controls.
    
    This provides clear explanations of what visualizations show and don't show,
    helping users correctly interpret attention-based visualizations.
    
    Args:
        title: Visualization title (string)
        definition: Brief "This shows X, not Y" explanation
        tooltip_text: Technical calculation explanation for hover
        limitation: Optional 1-line limitation note
        controls: Optional list of UI elements (buttons, etc.) to display in the header
        subtitle: Optional text to display after the info icon (e.g. "(Layer 0 · Head 0)")
        show_calc_title: Whether to show "How is this calculated?" header in tooltip
    
    Returns:
        A Shiny UI div containing the header, info icon, definition, limitation, and controls
    """
    tooltip_content = [ui.HTML(tooltip_text)]
    # if show_calc_title:
    #     tooltip_content.insert(0, ui.tags.strong("How is this calculated?"))

    info_icon = ui.div(
        {"class": "info-tooltip-wrapper"},
        ui.span({"class": "info-tooltip-icon"}, "i"),
        ui.div(
            {"class": "info-tooltip-content"},
            *tooltip_content
        )
    )
    
    # Header row with title, info icon, subtitle, and optional controls
    header_content = [ui.h4(ui.HTML(title)), info_icon]
    
    if subtitle:
        header_content.append(
            ui.span(subtitle, style="font-size: 13px; color: #64748b; font-weight: 500; margin-left: 4px;")
        )
    
    if controls:
        header_content.append(
            ui.div(
                *controls,
                {"class": "header-controls", "style": "margin-left: auto; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; justify-content: flex-end;"}
            )
        )
    
    # Conditional spacing: Compact if controls exist (BERT), Expanded if not (GPT-2)
    if controls:
        pt = "4px"  # "Mete mais para cima" for BERT
        mt = "8px"
    else:
        pt = "18px"
        mt = "16px" # "Diminui o espaço" for GPT-2

    header_row = ui.div(
        {"class": "viz-header-with-info", "style": f"display: flex; align-items: center; gap: 8px; width: 100%; flex-wrap: wrap; padding-top: {pt}; min-height: 32px;"},
        *header_content
    )
    
    definition_box = ui.div(
        {"class": "viz-definition", "style": f"font-size:11px; color:#6b7280; margin-bottom:8px; margin-top: {mt};"},
        definition
    )
    
    elements = [header_row, definition_box]
    
    if limitation:
        limitation_box = ui.div(
            {"class": "viz-limitation"},
            limitation
        )
        elements.append(limitation_box)
    
    return ui.div(*elements)


__all__ = ["mini_select", "ICON_DATA_URL", "AUDIT_ICON_DATA_URL", "viz_header"]

