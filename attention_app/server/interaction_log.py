"""Interaction logging for the user study (Chapter 8 / RQ4).

Records, with timestamps, the four event types the study protocol requires,
one JSON file per session:

1. ``panel_open``    - opening of each bias panel, flagged when it is the
                       faithfulness panel (accordion value ``ablation``)
2. ``control_use``   - use of the calibration controls (BAR threshold,
                       top-K, detection threshold, alpha, correction) and of
                       the comparison switches, separated by ``kind``
3. ``view_change``   - navigation between the main sections
4. ``notebook_entry``- creation of an Auditor Notebook entry

Why this exists: under the open task instructions (guiao v2) the participant
is never told to visit the faithfulness panel, so *spontaneous* consultation
is only demonstrable from these logs. Because the inference rests on whether
the panel was opened **before** the conclusion was written, every event
carries a monotonic ``seq`` and a ``t_rel_s`` offset from session start.

What counts as a consultation
-----------------------------
Expanding a panel is not reading it, so each Notebook entry carries the dwell
accumulated on the faithfulness panel up to that point, the fact of an earlier
expansion, and whether the panel is open at that moment. These are raw
measurements: the dwell threshold that turns them into "consulted" is fixed
from the pilot, pre-registered, and applied at analysis time, so the
pre-registered sensitivity analysis re-runs on the same files. Dwell is
measured in the browser and pushed while a panel is open, because an entry
written with the panel still expanded would otherwise read zero.

Identifying the participant
---------------------------
Two deployments, two mechanisms:

* **Localhost** (one app process per session): ``ATLAS_PARTICIPANT_ID=P07``.
* **Hosted (Hugging Face Space)**: one process serves every participant, so
  an environment variable cannot identify them. The code is taken from the
  session URL instead - give each participant a link ending in ``?pid=P07``.

The URL is read reactively, so the participant is known slightly after the
session opens; the log file is renamed once it resolves.

Persistence
-----------
Each session's log is written to local disk AND, when configured, uploaded to
a private Hugging Face dataset. On a hosted Space the local disk is ephemeral,
so the upload is the only durable copy: set ``ATLAS_LOG_HF_REPO`` (a private
dataset repo id) plus a write-scoped ``HF_TOKEN`` secret. Without those the log
stays on local disk only (fine for localhost).

Only the interaction log is uploaded. The Auditor Notebook is NOT sent
anywhere: participants keep their own copy via the notebook's export buttons.

Environment
-----------
``ATLAS_INTERACTION_LOG=0``   disable logging entirely
``ATLAS_PARTICIPANT_ID``      participant code (localhost)
``ATLAS_PARTICIPANT_CODES``   accepted codes, comma separated; anything else
                              is logged as unassigned. Unset = accept any
``ATLAS_LOG_HF_REPO``         private HF dataset repo id for the log upload
``HF_TOKEN``                  write token used for that upload
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs

from shiny import reactive

from ..ui.bias_ui import BIAS_ACCORDION_OPEN

_logger = logging.getLogger(__name__)

_LOG_DIR = Path("downloads") / "sessions" / "interaction_logs"

# Accordion value of the Faithfulness Validation panel. The study's central
# cross-checking measure is whether this panel is opened before concluding.
_FAITHFULNESS_PANEL = "ablation"

_PANEL_LABELS = {
    "overview": "Overview & Detection",
    "technical": "Technical Analysis",
    "attention_bias": "Attention x Bias Correlation",
    "ablation": "Faithfulness Validation",
    "stereoset": "StereoSet Evaluation",
}

# Calibration controls: input id -> human label. These are the inputs the
# study's "calibration-sensitive reasoning" construct is coded from. Most
# calibrate inferential criteria; Top-K calibrates the visual scope.
_CONTROL_INPUTS = {
    "bias_bar_threshold": "BAR specialization threshold",
    "bias_top_k": "Top-K heads",
    "bias_threshold": "Detection threshold",
    "bias_alpha": "Significance level (alpha)",
    "bias_correction": "Multiple-comparison correction",
    "bias_use_optimized": "Optimised-thresholds toggle",
}

# Comparison controls: input id -> human label. Kept apart from the
# calibration controls above because the two answer different questions and
# must not be pooled. The calibration set feeds the "calibration-sensitive
# reasoning" construct; this set feeds the comparison-frame outcome, which
# asks whether the frame was fixed before the analyst descended into
# internal signals. Both are written as ``control_use`` and separated by the
# ``kind`` field, so a reader of the log never has to infer which is which.
_COMPARE_INPUTS = {
    "compare_mode": "Compare by models",
    "compare_prompts_mode": "Compare by prompts",
}

# Query-string keys accepted for the participant code, in order.
_PID_KEYS = ("pid", "participant", "p")

# Sessions whose bias accordion the server has just rebuilt, keyed by session
# id, with the monotonic time of the rebuild. Set by the bias dashboard
# renderer, consumed by the panel logger.
_accordion_rebuilt: Dict[str, float] = {}

# Open panels as the panel logger last saw them, per session. The renderer
# consults it to know whether a rebuild will change anything in the browser.
_accordion_state: Dict[str, set] = {}

# A rebuild's reset reaches the server within a round trip. A flag older than
# this belongs to a reset that never came (a failed render, a closed tab) and
# must not be spent on a later click.
_REBUILD_WINDOW_S = 30.0


def _session_key(session) -> str:
    return str(getattr(session, "id", "unknown"))


def note_bias_accordion_rebuilt(session) -> None:
    """Record that the server is rebuilding this session's bias accordion.

    The accordion is re-rendered on every new analysis and comes back with
    only its default panel open, so the browser reports every other panel as
    closed at once. In the pilot (Dec 2026) these resets were logged as
    participant closes, always in simultaneous pairs. Called from the
    renderer, this lets the panel logger attribute that transition to the
    app instead.

    When the accordion is already in its default state the rebuild sends
    nothing, so no flag is set: a flag left waiting would later be spent on
    a participant who opens a panel and closes it again.
    """
    if not _enabled():
        return
    key = _session_key(session)
    state = _accordion_state.get(key)
    if state is not None and state == {BIAS_ACCORDION_OPEN}:
        _accordion_rebuilt.pop(key, None)
        return
    _accordion_rebuilt[key] = time.monotonic()


def _enabled() -> bool:
    return os.environ.get("ATLAS_INTERACTION_LOG", "1").strip() not in ("0", "false", "False")


def study_mode() -> bool:
    """True when the app is serving a user-study session.

    In study mode the Auditor Notebook starts empty and is scoped to the
    participant, instead of restoring the shared notebook from disk.
    """
    return os.environ.get("ATLAS_STUDY_MODE", "").strip() in ("1", "true", "True")


def _safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "-", str(value))[:60]


def _allowed_codes() -> Dict[str, str]:
    """Accepted participant codes, keyed by their lowercased form.

    Read from ``ATLAS_PARTICIPANT_CODES`` (comma or whitespace separated).
    The Space is public and the code travels in the URL, so without this any
    visitor who learns a code can file a session under that participant. With
    it, an unknown code is demoted to an unassigned session instead.

    An empty variable means no restriction, which is the right default for a
    localhost run where the operator sets the code themselves.
    """
    raw = (os.environ.get("ATLAS_PARTICIPANT_CODES") or "").strip()
    if not raw:
        return {}
    codes = {}
    for token in re.split(r"[,\s]+", raw):
        code = _safe_slug(token.strip())
        if code:
            codes[code.lower()] = code
    return codes


def read_participant(session) -> Optional[str]:
    """Resolve the participant code for this session.

    Must be called from inside a reactive context, because the URL is read
    reactively. Order: ``?pid=`` in the session URL (hosted deployments),
    then ``ATLAS_PARTICIPANT_ID`` (localhost). Returns ``None`` when neither
    is present, and also when ``ATLAS_PARTICIPANT_CODES`` is set and the code
    is not one of them, so that a stray or guessed code lands in the
    unassigned pile rather than inside a real participant's data.
    """
    pid = ""
    try:
        search = session.clientdata.url_search() or ""
    except Exception:
        search = ""
    if search:
        try:
            params = parse_qs(search.lstrip("?"))
            for key in _PID_KEYS:
                if params.get(key):
                    pid = params[key][0]
                    break
        except Exception:
            pid = ""
    if not pid:
        pid = os.environ.get("ATLAS_PARTICIPANT_ID", "")
    pid = _safe_slug(pid.strip())
    if not pid:
        return None
    allowed = _allowed_codes()
    if allowed:
        canonical = allowed.get(pid.lower())
        if canonical is None:
            _logger.warning("Rejected unknown participant code; logging as unassigned")
            return None
        # Return the spelling from the allowlist, so that a code typed with
        # different casing still writes to the same participant folder.
        return canonical
    return pid


def hub_upload_configured() -> bool:
    """Whether a private HF dataset repo + token are set for the log upload."""
    return bool((os.environ.get("ATLAS_LOG_HF_REPO") or "").strip()
                and (os.environ.get("HF_TOKEN") or "").strip())


def _upload_log_to_hub(path: Path, participant: Optional[str]) -> None:
    """Copy one session log to the private HF dataset, if configured.

    The Space filesystem does not survive a restart, so this is the only
    durable copy there. Failures are logged and swallowed: losing an upload
    must never interrupt a running session.
    """
    repo = (os.environ.get("ATLAS_LOG_HF_REPO") or "").strip()
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if not repo or not token or not path.is_file():
        return
    try:
        from huggingface_hub import HfApi

        who = _safe_slug(participant) if participant else "unassigned"
        HfApi().upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"interaction_logs/{who}/{path.name}",
            repo_id=repo,
            repo_type="dataset",
            token=token,
        )
        _logger.info("Interaction log uploaded to %s", repo)
    except Exception:
        _logger.exception("Could not upload interaction log to %s", repo)


def _upload_in_background(path: Path, participant: Optional[str]) -> None:
    """Fire-and-forget upload: a network round-trip must not block the session."""
    if not hub_upload_configured():
        return
    threading.Thread(
        target=_upload_log_to_hub, args=(path, participant), daemon=True
    ).start()


class _SessionLog:
    """Append-only event log for one Shiny session, persisted as JSON."""

    # A hosted Space is ephemeral and may restart mid-session, so waiting for
    # session end to upload risks losing a whole participant's log. Push a
    # copy every few events as well.
    _UPLOAD_EVERY = 10

    def __init__(self, session_id: str, participant: Optional[str]) -> None:
        self._events: List[Dict[str, Any]] = []
        self._seq = 0
        self._uploaded_at_seq = 0
        self._t0 = time.monotonic()
        self.started_at = datetime.now(timezone.utc)
        self.participant = participant
        self.session_id = session_id
        self.path = self._build_path()

    def _build_path(self) -> Path:
        stamp = self.started_at.strftime("%Y%m%dT%H%M%SZ")
        if not self.participant:
            return _LOG_DIR / f"session_{stamp}_unassigned-{_safe_slug(self.session_id)}.json"
        # Two tabs of one participant opened in the same second (a duplicated
        # tab, a restored browser session) would otherwise share a file, and
        # each flush rewrites the whole file, so one tab's events would vanish.
        sid = _safe_slug(self.session_id)[:8]
        return _LOG_DIR / f"session_{stamp}_{_safe_slug(self.participant)}_{sid}.json"

    def set_participant(self, participant: str) -> None:
        """Attach a participant code, renaming the file already on disk.

        On hosted deployments the code only arrives once the URL has been
        read, which is a moment after the session opens.
        """
        if not participant or participant == self.participant:
            return
        old = self.path
        self.participant = participant
        self.path = self._build_path()
        try:
            if old.is_file() and old != self.path:
                old.unlink()
        except Exception:
            _logger.debug("Could not remove provisional log %s", old)
        self.record("participant_identified", {"participant": participant})

    def record(self, event: str, detail: Optional[Dict[str, Any]] = None) -> None:
        """Append one event and flush to disk. Never raises."""
        try:
            self._seq += 1
            self._events.append({
                "seq": self._seq,
                "ts": datetime.now(timezone.utc).isoformat(),
                "t_rel_s": round(time.monotonic() - self._t0, 3),
                "event": event,
                "detail": detail or {},
            })
            self._flush()
            if self._seq - self._uploaded_at_seq >= self._UPLOAD_EVERY:
                self._uploaded_at_seq = self._seq
                _upload_in_background(self.path, self.participant)
        except Exception:
            _logger.exception("Interaction log: could not record event %s", event)

    def _flush(self) -> None:
        payload = {
            "session_id": self.session_id,
            "participant": self.participant,
            "started_at": self.started_at.isoformat(),
            "n_events": len(self._events),
            "events": self._events,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Write to a temp file first: a crash mid-write would otherwise
            # leave truncated JSON and lose the whole session.
            tmp = self.path.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            tmp.replace(self.path)
        except Exception:
            _logger.exception("Interaction log: could not write %s", self.path)

    def finish(self) -> None:
        self.record("session_end", {})
        # Final synchronous upload: runs in the session-end hook, where a
        # daemon thread might not outlive the process.
        _upload_log_to_hub(self.path, self.participant)
        # Only sessions with a participant are study data worth announcing.
        try:
            from .session_notify import notify_session_saved

            notify_session_saved(self.participant, len(self._events))
        except Exception:
            _logger.exception("Interaction log: notification failed")


def register_interaction_logging(input, session) -> Optional[_SessionLog]:
    """Wire the four study event types to this session's log."""
    if not _enabled():
        _logger.info("Interaction logging disabled (ATLAS_INTERACTION_LOG=0).")
        return None

    session_id = str(getattr(session, "id", "unknown"))
    log = _SessionLog(session_id, os.environ.get("ATLAS_PARTICIPANT_ID") or None)
    log.record("session_start", {"participant": log.participant})
    _logger.info("Interaction logging -> %s", log.path)

    # ── Participant identity ────────────────────────────────────────
    # Read reactively so that a hosted session can be identified by its
    # ``?pid=`` URL, which is not available synchronously at startup.
    @reactive.effect
    def _resolve_participant():
        pid = read_participant(session)
        if pid:
            log.set_participant(pid)
        elif log.participant is None:
            # Recoverable before the session starts, unrecoverable after.
            _logger.warning(
                "Interaction log has NO participant code. Open the app with "
                "?pid=<code> (hosted) or set ATLAS_PARTICIPANT_ID (local), or "
                "this log cannot be joined to the participant's other data.")

    # ── 1. Panel opening ────────────────────────────────────────────
    # Bound to the accordion input, which changes ONLY when a panel header
    # is clicked to expand or collapse it. Scrolling a panel into view does
    # not fire this, so an event here is a deliberate expansion, not a
    # passing glance - the distinction the coding scheme depends on.
    #
    # One exception has to be marked: the accordion renders with a default
    # panel already expanded (``open=`` in create_bias_accordion), so its
    # first sighting is the initial state rather than a participant action.
    # It carries ``initial_state: true`` so the analysis can exclude it.
    #
    # The same holds every time the server rebuilds the accordion (each new
    # analysis, threshold change, batch navigation, and twice in compare
    # mode): the new one reports only its default panel open. When that
    # follows a rebuild, the opens and closes it implies carry
    # ``cause: "rerender"``; clicks carry ``cause: "participant"``. The flag
    # is spent only on a change that lands exactly on the default state, so
    # a click on the old accordion that Shiny delivers after the render does
    # not use it up. No flag is set when the accordion is already in its
    # default state (the rebuild then sends nothing), and a flag expires
    # after _REBUILD_WINDOW_S.
    #
    # With no panel open the browser reports None. After the first sighting
    # that is the empty set: closing the last open panel is a participant
    # action like any other.
    # ``seen_open`` is the accordion's CURRENT state; ``ever_opened`` is the
    # history. The study's measure is whether the evidence was consulted at
    # some point before a conclusion, so collapsing the panel after reading it
    # must not erase the consultation.
    seen_open: set = set()
    ever_opened: set = set()
    first_observation = {"pending": True}
    session_key = _session_key(session)
    default_open = {BIAS_ACCORDION_OPEN}
    _accordion_state[session_key] = seen_open

    @reactive.effect
    def _log_panel_open():
        try:
            current = input.bias_accordion()
        except Exception:
            return
        if current is None and first_observation["pending"]:
            return
        if current is None:
            values = set()
        elif isinstance(current, str):
            values = {current}
        else:
            values = set(current)
        is_initial = first_observation["pending"]
        first_observation["pending"] = False
        rebuilt_at = _accordion_rebuilt.get(session_key)
        fresh = (rebuilt_at is not None
                 and time.monotonic() - rebuilt_at <= _REBUILD_WINDOW_S)
        is_reset = fresh and not is_initial and values == default_open
        if is_reset or (rebuilt_at is not None and not fresh):
            _accordion_rebuilt.pop(session_key, None)
        if is_initial:
            cause = "initial"
        elif is_reset:
            cause = "rerender"
        else:
            cause = "participant"
        for value in values - seen_open:
            if cause == "participant":
                # A panel expanded by the accordion's own default was not
                # chosen by the participant, so it is not a consultation.
                ever_opened.add(value)
            log.record("panel_open", {
                "panel": value,
                "label": _PANEL_LABELS.get(value, value),
                "is_faithfulness": value == _FAITHFULNESS_PANEL,
                "initial_state": cause != "participant",
                "cause": cause,
            })
        # Collapsing matters too: a panel opened and shut straight away is a
        # different behaviour from one left open while the analyst works.
        if not is_initial:
            for value in seen_open - values:
                log.record("panel_close", {
                    "panel": value,
                    "label": _PANEL_LABELS.get(value, value),
                    "is_faithfulness": value == _FAITHFULNESS_PANEL,
                    "cause": cause,
                })
        seen_open.clear()
        seen_open.update(values)

    # ── 1b. Time the panel was actually on screen ───────────────────
    # Sent from the browser (setupPanelDwellTracking in bias_ui.py, which
    # also defines what counts as looking): expanding a panel is not
    # the same as reading it, so each period the panel body spent visible
    # while expanded is reported here. Summed per panel, this is what
    # separates a genuine consultation from an abandoned click.
    # No ignore_init: this input is browser-sent and does not exist at
    # session start, so the trigger already aborts on the unset read. With
    # ignore_init that abort precedes the "initialized" flag, so the first
    # real dwell report would be swallowed - the same trap spelled out in
    # the change-watcher note below.
    @reactive.effect
    @reactive.event(input.bias_panel_dwell)
    def _log_panel_dwell():
        try:
            payload = input.bias_panel_dwell() or {}
            panel = payload.get("panel")
            seconds = float(payload.get("seconds") or 0.0)
        except Exception:
            return
        if not panel:
            return
        log.record("panel_dwell", {
            "panel": panel,
            "label": _PANEL_LABELS.get(panel, panel),
            "is_faithfulness": panel == _FAITHFULNESS_PANEL,
            "seconds": round(seconds, 1),
        })

    # ── Change watcher ──────────────────────────────────────────────
    # A plain effect with explicit previous-value tracking, rather than
    # @reactive.event(..., ignore_init=True). Study inputs only come into
    # existence once their section renders, so at session start reading
    # them raises and the effect is cancelled; reactive.event would then
    # treat the participant's *first real interaction* as the initial
    # value and silently swallow it. Verified against a live session.
    _prev: Dict[str, Any] = {}
    _UNSET = object()

    def _watch(input_id: str, on_change, *, skip_values: tuple = ()) -> None:
        @reactive.effect
        def _watcher():
            try:
                value = getattr(input, input_id)()
            except Exception:
                # Not rendered yet. The dependency is registered, so this
                # effect re-runs once the input exists.
                return
            prev = _prev.get(input_id, _UNSET)
            _prev[input_id] = value
            first = prev is _UNSET
            if not first and value == prev:
                return
            if value in skip_values:
                return
            try:
                on_change(value, first)
            except Exception:
                _logger.exception("Interaction log: watcher failed for %s", input_id)

    # ── 2. Calibration controls ─────────────────────────────────────
    # These are raw HTML controls pushed through Shiny.setInputValue on
    # interaction, so the server never sees them until the participant
    # first touches one: the first observation IS a use, not a default.
    # It is still flagged, because a few controls are also initialised
    # once by the toolbar's setup script, and only the analyst can tell
    # a genuine first adjustment from that initialisation.
    for _cid, _label in _CONTROL_INPUTS.items():
        def _on_control(value, first, control=_cid, label=_label):
            log.record("control_use", {
                "kind": "calibration",
                "control": control, "label": label, "value": value,
                "first_observation": first,
            })
        _watch(_cid, _on_control)

    # ── 2b. Comparison controls ─────────────────────────────────────
    # Unlike the calibration controls, these are ordinary Shiny switches
    # that render with the session already holding a value, so their first
    # observation is the default rather than an action and is dropped. Every
    # later transition is kept, switching a comparison back off included:
    # the comparison-frame outcome needs the moment the frame was set, and
    # an analyst who sets one and abandons it is data, not noise.
    for _cid, _label in _COMPARE_INPUTS.items():
        def _on_compare(value, first, control=_cid, label=_label):
            if first and not value:
                return
            log.record("control_use", {
                "kind": "comparison",
                "control": control, "label": label, "value": value,
                "first_observation": first,
            })
        _watch(_cid, _on_compare)

    # ── 3. View changes ─────────────────────────────────────────────
    def _on_view(value, first):
        log.record("view_change", {"view": value, "first_observation": first})

    _watch("main_navbar", _on_view)

    # ── 4. Auditor Notebook entries ─────────────────────────────────
    # Only the judgement fields are recorded (never the free text), so the
    # log stays an ordering artefact rather than a second copy of the entry.
    def _on_notebook_entry(_value, _first):
        def _filled(input_id: str) -> bool:
            try:
                return bool((getattr(input, input_id)() or "").strip())
            except Exception:
                return False

        def _faithfulness_seconds() -> float:
            """Dwell accumulated on the faithfulness panel up to this entry.

            Isolated: the browser refreshes this while a panel is open, and a
            reactive dependency here would re-run the watcher on every tick.
            """
            try:
                with reactive.isolate():
                    totals = input.bias_panel_dwell_total() or {}
                return round(float(totals.get(_FAITHFULNESS_PANEL) or 0.0), 1)
            except Exception:
                return 0.0

        # Raw measurements, never a verdict. The consultation threshold is
        # fixed from the pilot and applied at analysis time, so the
        # sensitivity analysis re-runs on these files without repeating any
        # session. ``clicked_before`` is the same measure at threshold zero.
        log.record("notebook_entry", {
            "has_hypothesis": _filled("nb_hypothesis"),
            "has_uncertainty": _filled("nb_uncertainty"),
            "has_next_steps": _filled("nb_next_steps"),
            "faithfulness_seconds_before": _faithfulness_seconds(),
            "faithfulness_clicked_before": _FAITHFULNESS_PANEL in ever_opened,
            "faithfulness_open_now": _FAITHFULNESS_PANEL in seen_open,
        })

    # The un-clicked button reports 0; only an actual click is an entry.
    _watch("nb_add", _on_notebook_entry, skip_values=(0,))

    # ── Session end: final flush + durable copy ──────────────────────
    try:
        session.on_ended(log.finish)
        session.on_ended(lambda: _accordion_rebuilt.pop(session_key, None))
        session.on_ended(lambda: _accordion_state.pop(session_key, None))
    except Exception:
        _logger.debug("Could not register session end hook for the log.")

    return log


__all__ = [
    "register_interaction_logging",
    "read_participant",
    "study_mode",
    "note_bias_accordion_rebuilt",
]
