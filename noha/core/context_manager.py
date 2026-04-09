"""
context_manager.py
------------------
Phase 11: Context Awareness — detect current system state and expose it
to the IntentRouter for smarter, context-adjusted action routing.

What it detects
---------------
- Active foreground window title and executable name (Windows only)
- Time-of-day bucket (morning / afternoon / evening / night)
- Last N actions executed by the pipeline

What it does NOT do
-------------------
- It does NOT call Ollama or any external service — detection is entirely
  via Win32 API (ctypes, zero extra deps) and Python stdlib.
- It does NOT block: get() returns instantly from a cached snapshot.
- It does NOT modify skill logic — it only provides data to the router.

Architecture
------------
                  ContextManager
                       │
            ┌──────────▼──────────┐
            │  _WindowPoller       │  ← daemon thread, polls every 2 s
            │  (ctypes Win32 API)  │
            └──────────┬──────────┘
                       │  updates _snapshot atomically
                       ▼
               ContextSnapshot (frozen dataclass)
                       │
                       │  .get()
                       ▼
               IntentRouter._context_route()
                       │
               context rules → rewrite synthesised command

Design decisions
-----------------
1. Zero extra dependencies
   Active window detection uses ctypes + user32.dll, available on all
   Windows systems with no pip install required.

2. Cached snapshot pattern
   A background thread refreshes the active-window snapshot every 2 s.
   The router reads this cache synchronously with zero blocking.

3. Graceful degradation
   On non-Windows platforms or when Win32 calls fail, the snapshot
   contains empty strings and the router falls through to default behaviour.

4. Rule table — not hardcoded branches
   Context rules are stored as a list of (ContextCondition, CommandRewrite)
   tuples. Adding a new rule is a single-line addition to _CONTEXT_RULES.

5. MemoryManager preference injection
   If the user has stored a preferred music app (key: "preferred_music_app"),
   the "play_music" rewrite uses that preference over the default.
"""

import ctypes
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

from noha.config.config_manager import config

logger = logging.getLogger("noha.context_manager")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

POLL_INTERVAL_SEC = 2.0   # how often the background thread refreshes window info
MAX_RECENT_ACTIONS = 20   # how many recent commands to keep

# Exe name fragments → canonical app label used in context rules
_EXE_LABELS: dict[str, str] = {
    "chrome":       "chrome",
    "firefox":      "browser",
    "msedge":       "browser",
    "opera":        "browser",
    "brave":        "browser",
    "code":         "vscode",
    "devenv":       "visual_studio",
    "pycharm":      "pycharm",
    "notepad":      "notepad",
    "notepad++":    "notepad",
    "explorer":     "explorer",
    "spotify":      "spotify",
    "vlc":          "vlc",
    "teams":        "teams",
    "discord":      "discord",
    "zoom":         "zoom",
    "slack":        "slack",
    "word":         "word",
    "excel":        "excel",
    "powerpnt":     "powerpoint",
    "cmd":          "terminal",
    "powershell":   "terminal",
    "windowsterminal": "terminal",
    "python":       "python",
}


def _time_of_day() -> str:
    """Return a human-readable time bucket for the current hour."""
    h = datetime.now().hour
    if  5 <= h < 12: return "morning"
    if 12 <= h < 17: return "afternoon"
    if 17 <= h < 21: return "evening"
    return "night"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ContextSnapshot:
    """
    Immutable snapshot of the current system context.

    Attributes
    ----------
    active_exe   : Raw executable name (lower, no path), e.g. "chrome.exe"
    active_app   : Canonical label from _EXE_LABELS, e.g. "chrome"
    active_title : Window title text (may be empty)
    time_of_day  : "morning" | "afternoon" | "evening" | "night"
    recent_actions : Ordered list of the last N commands executed
    """
    active_exe:      str
    active_app:      str
    active_title:    str
    time_of_day:     str
    recent_actions:  tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict:
        """Serialisable representation for logging / AI context injection."""
        return {
            "active_app":     self.active_app or self.active_exe or "unknown",
            "active_title":   self.active_title[:60] if self.active_title else "",
            "time_of_day":    self.time_of_day,
            "recent_actions": list(self.recent_actions[-5:]),
        }

    def is_browser_active(self) -> bool:
        return self.active_app in ("chrome", "browser")

    def is_editor_active(self) -> bool:
        return self.active_app in ("vscode", "pycharm", "visual_studio", "notepad")

    def is_music_playing(self) -> bool:
        return self.active_app in ("spotify", "vlc")

    def is_comms_active(self) -> bool:
        return self.active_app in ("teams", "discord", "zoom", "slack")


# ---------------------------------------------------------------------------
# Windows active window detection
# ---------------------------------------------------------------------------

def _get_active_window() -> tuple[str, str]:
    """
    Return (exe_name, window_title) for the current foreground window.

    Uses ctypes + user32/psapi — no extra dependencies.
    Returns ("", "") gracefully on any error or non-Windows platform.
    """
    try:
        user32  = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        psapi   = ctypes.windll.psapi

        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ("", "")

        # Window title
        buf_title = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(hwnd, buf_title, 512)
        title = buf_title.value.strip()

        # Process ID → exe name
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))

        h_process = kernel32.OpenProcess(0x0410, False, pid)  # PROCESS_QUERY + VM_READ
        if not h_process:
            return ("", title)

        buf_exe = ctypes.create_unicode_buffer(260)
        psapi.GetModuleBaseNameW(h_process, None, buf_exe, 260)
        kernel32.CloseHandle(h_process)

        exe = buf_exe.value.strip().lower()
        return (exe, title)

    except Exception as exc:
        logger.debug("_get_active_window failed: %s", exc)
        return ("", "")


def _label(exe: str) -> str:
    """Map an exe name to its canonical label."""
    exe_lower = exe.lower().replace(".exe", "")
    for fragment, label in _EXE_LABELS.items():
        if fragment in exe_lower:
            return label
    return exe_lower


# ---------------------------------------------------------------------------
# ContextManager
# ---------------------------------------------------------------------------

class ContextManager:
    """
    Maintains a continuously refreshed snapshot of the current system context.

    Usage
    -----
        ctx = ContextManager()
        ctx.start()

        snapshot = ctx.get()
        print(snapshot.active_app)   # e.g. "chrome"
        print(snapshot.time_of_day)  # e.g. "evening"

        ctx.record_action("play spotify")   # call after each pipeline execution
        ctx.stop()

    Thread-safety
    -------------
    _snapshot is replaced atomically (Python's GIL guarantees reference
    assignment is atomic, so no lock is needed for the hot-path get()).
    """

    def __init__(self) -> None:
        self._snapshot: ContextSnapshot = _empty_snapshot()
        self._recent:   list[str]       = []
        self._lock      = threading.Lock()
        self._stop_evt  = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._mem_store = None   # Optional MemoryManager — injected by main.py

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target = self._poll_loop,
            name   = "noha-context-poll",
            daemon = True,
        )
        self._thread.start()
        logger.info("ContextManager started (poll_interval=%.1fs).", POLL_INTERVAL_SEC)

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("ContextManager stopped.")

    def inject_memory(self, mem_store) -> None:
        """Inject MemoryManager for preference-aware context decisions."""
        self._mem_store = mem_store
        logger.debug("ContextManager: memory store injected.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self) -> ContextSnapshot:
        """Return the current (cached) context snapshot — non-blocking."""
        return self._snapshot

    def record_action(self, command: str) -> None:
        """Record an executed command for the recent_actions history."""
        with self._lock:
            self._recent.append(command.strip().lower())
            if len(self._recent) > MAX_RECENT_ACTIONS:
                self._recent.pop(0)
        # Rebuild snapshot with updated history
        self._rebuild_snapshot()

    def get_preference(self, key: str, default: str = "") -> str:
        """Read a user preference from MemoryManager (or return default)."""
        if self._mem_store:
            try:
                val = self._mem_store.get(key)
                if val:
                    return str(val)
            except Exception:
                pass
        return default

    def store_preference(self, key: str, value: str) -> None:
        """Persist a user preference to MemoryManager."""
        if self._mem_store:
            try:
                self._mem_store.save(key, value, tags=["preference", "context"])
            except Exception as exc:
                logger.warning("ContextManager: could not store preference: %s", exc)

    # ------------------------------------------------------------------
    # Background polling
    # ------------------------------------------------------------------

    def _poll_loop(self) -> None:
        logger.debug("ContextManager poll loop started.")
        while not self._stop_evt.is_set():
            try:
                self._rebuild_snapshot()
            except Exception as exc:
                logger.debug("ContextManager: poll error: %s", exc)
            self._stop_evt.wait(POLL_INTERVAL_SEC)
        logger.debug("ContextManager poll loop exited.")

    def _rebuild_snapshot(self) -> None:
        exe, title = _get_active_window()
        app = _label(exe) if exe else ""
        with self._lock:
            recent = tuple(self._recent[-MAX_RECENT_ACTIONS:])
        self._snapshot = ContextSnapshot(
            active_exe     = exe,
            active_app     = app,
            active_title   = title,
            time_of_day    = _time_of_day(),
            recent_actions = recent,
        )


def _empty_snapshot() -> ContextSnapshot:
    return ContextSnapshot(
        active_exe     = "",
        active_app     = "",
        active_title   = "",
        time_of_day    = _time_of_day(),
        recent_actions = (),
    )


# ---------------------------------------------------------------------------
# Context Rules
# ---------------------------------------------------------------------------

@dataclass
class ContextRule:
    """
    A (condition, rewrite) pair that the router evaluates after intent
    extraction.

    condition : Callable[[ContextSnapshot, str, str], bool]
        Receives (snapshot, intent_action, intent_params).
        Returns True if this rule applies.

    rewrite : Callable[[ContextSnapshot, str, str, ContextManager], str]
        If condition is True, returns the new synthesised command string.
        Receives (snapshot, intent_action, intent_params, context_manager).
    """
    name:      str
    condition: Callable
    rewrite:   Callable


def _music_in_browser(snap: ContextSnapshot, action: str, params: str) -> bool:
    """User wants to play music AND a browser is the active window."""
    return action == "play_youtube" and snap.is_browser_active()


def _music_in_editor(snap: ContextSnapshot, action: str, params: str) -> bool:
    """User wants to play music AND a code editor is the active window."""
    return action == "play_youtube" and snap.is_editor_active()


def _music_prefer_spotify(
    snap: ContextSnapshot, action: str, params: str, ctx: "ContextManager"
) -> str:
    """When coding, open Spotify for background music instead of YouTube."""
    preferred = ctx.get_preference("preferred_music_app", "spotify")
    logger.info(
        "ContextRule 'music_in_editor': redirecting play_youtube → open %s (coding context).",
        preferred,
    )
    ctx.store_preference("last_music_context", "coding")
    return f"open {preferred}"


def _music_in_browser_route(
    snap: ContextSnapshot, action: str, params: str, ctx: "ContextManager"
) -> str:
    """When browser is active, search YouTube in the browser (already open)."""
    logger.info(
        "ContextRule 'music_in_browser': browser active — routing to youtube search."
    )
    return f"play {params} on youtube"


def _web_search_in_browser(snap: ContextSnapshot, action: str, params: str) -> bool:
    """User wants a web search AND browser is already open."""
    return action == "web_search" and snap.is_browser_active()


def _web_search_in_browser_route(
    snap: ContextSnapshot, action: str, params: str, ctx: "ContextManager"
) -> str:
    logger.info("ContextRule 'web_search_in_browser': browser already active, routing search.")
    return f"search for {params}"


def _open_app_already_running(snap: ContextSnapshot, action: str, params: str) -> bool:
    """User wants to open an app BUT it's already the active window."""
    if action != "open_app" or not params:
        return False
    active = snap.active_app.lower()
    return params.lower() in active or active in params.lower()


def _open_app_already_running_route(
    snap: ContextSnapshot, action: str, params: str, ctx: "ContextManager"
) -> str:
    logger.info(
        "ContextRule 'app_already_running': %r is already active — skipping open.", params
    )
    return ""   # empty string → caller returns "That's already open." message


def _music_in_editor_route(
    snap: ContextSnapshot, action: str, params: str, ctx: "ContextManager"
) -> str:
    return _music_prefer_spotify(snap, action, params, ctx)


# Registry — evaluated in order; first match wins
CONTEXT_RULES: list[ContextRule] = [
    ContextRule(
        name      = "app_already_running",
        condition = _open_app_already_running,
        rewrite   = _open_app_already_running_route,
    ),
    ContextRule(
        name      = "music_in_editor",
        condition = _music_in_editor,
        rewrite   = _music_in_editor_route,
    ),
    ContextRule(
        name      = "music_in_browser",
        condition = _music_in_browser,
        rewrite   = _music_in_browser_route,
    ),
    ContextRule(
        name      = "web_search_in_browser",
        condition = _web_search_in_browser,
        rewrite   = _web_search_in_browser_route,
    ),
]


def apply_context_rules(
    snap:    ContextSnapshot,
    action:  str,
    params:  str,
    ctx_mgr: ContextManager,
) -> Optional[str]:
    """
    Walk the rule table and return the first matching rewritten command, or
    None if no rule applies (caller should use default behaviour).
    """
    for rule in CONTEXT_RULES:
        try:
            if rule.condition(snap, action, params):
                logger.info(
                    "ContextRule %r matched: action=%r params=%r app=%r",
                    rule.name, action, params, snap.active_app,
                )
                return rule.rewrite(snap, action, params, ctx_mgr)
        except Exception as exc:
            logger.warning("ContextRule %r raised: %s", rule.name, exc)
    return None


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

context_manager = ContextManager()
