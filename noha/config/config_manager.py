"""
config_manager.py
-----------------
Phase 4: Full ConfigManager with runtime read/write/save support.

Replaces the read-only SettingsManager from Phase 3.  The module exports
a single `config` singleton that all code imports:

    from noha.config.config_manager import config

    config.get("youtube_control")          # → True / False
    config.set("youtube_control", False)   # → updates in-memory + log
    config.save()                          # → writes config/settings.json
    config.is_feature_enabled("web_search")  # → same as get() for booleans

Design decisions
----------------
1. Flat key space
   All feature flags live at the top level of settings.json (e.g.
   "youtube_control": true), not nested under "features".  This lets
   ToggleSkill do `config.get("youtube_control")` without path traversal,
   and makes the JSON file human-readable as a flat list of toggles.

2. Thread-safety
   A threading.RLock guards every read AND write because the VAD worker,
   processing pipeline, and potential future threads all share this object.
   RLock (re-entrant) is used so get() can be safely called from within set().

3. Write isolation
   set() updates in-memory immediately (skills see the change on the very
   next call) and marks the config dirty.  save() flushes to disk.
   ToggleSkill calls both atomically so changes survive a restart.

4. Critical components protection
   PROTECTED_KEYS defines config keys that may never be disabled via voice.
   Attempting to toggle them returns a clear refusal message.

5. Backward compatibility
   settings_manager.py is kept as a thin shim that re-exports `config` as
   `settings`.  All Phase 2/3 code (settings.online_mode, settings.feature(),
   settings.cooldown_sec) continues to work unchanged.
"""

import json
import logging
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger("noha.config_manager")

ROOT_DIR = Path(__file__).parent.parent.parent
_CONFIG_PATH = ROOT_DIR / "config" / "settings.json"

# Keys that cannot be disabled via voice command
PROTECTED_KEYS: frozenset[str] = frozenset({
    "cooldown_sec",     # numeric, not a toggle
    "ai_model",         # string, not a toggle
    "ai_context_turns", # numeric
    "ai_timeout_sec",   # numeric
    "shutdown_timeout_sec", # Phase 9: numeric
})

# Keys that disable internet access when set to False — so we can report
# cleanly rather than silently failing
ONLINE_GATE_KEYS: frozenset[str] = frozenset({
    "online_mode",
    "web_search",
    "youtube_search",
    "website_open",
})

_DEFAULTS: dict[str, Any] = {
    "online_mode":          True,
    "web_search":           True,
    "website_open":         True,
    "youtube_search":       True,
    "youtube_control":      True,
    "system_control":       True,
    "volume_control":       True,
    "app_launcher":         True,
    "time_skill":           True,
    "ai_chat":              True,      # Phase 5: AI fallback via Ollama
    "memory_enabled":       True,      # Phase 7: persistent memory
    "automation_enabled":   True,      # Phase 7: background automation
    "suggestions_enabled":  True,       # Phase 10: proactive suggestions
    "history_enabled":      True,        # Phase 12: command history & replay
    "learning_enabled":     True,        # Phase 13: behavioral learning
    "personality_enabled":  True,        # Phase 15: natural voice variations
    "hybrid_mode":          True,        # Phase 17: offline/online fallback
    "online_ai_enabled":    True,        # Phase 17: use cloud AI for complex queries
    "first_run":            True,        # Show welcome message once
    "cooldown_sec":         1.5,
    "ai_model":             "llama3",  # Ollama model name to use
    "ai_context_turns":     5,         # number of past turns to include
    "ai_timeout_sec":       30.0,      # max seconds to wait for LLM response
    "shutdown_timeout_sec": 2.0,       # Phase 9: seconds to wait for "Goodbye"
}


class ConfigManager:
    """
    Thread-safe runtime configuration manager.

    All skills read from and write to the same singleton instance.
    Changes are immediately visible across all threads.

    Example
    -------
        from noha.config.config_manager import config

        if config.get("youtube_control"):
            ...

        config.set("youtube_control", False)
        config.save()
    """

    def __init__(self) -> None:
        self._lock: threading.RLock = threading.RLock()
        self._data: dict[str, Any]  = {}
        self.reload()

    # ------------------------------------------------------------------
    # Load / save
    # ------------------------------------------------------------------

    def reload(self) -> None:
        """Read settings.json from disk; fall back to defaults on error."""
        try:
            with open(_CONFIG_PATH, "r", encoding="utf-8") as fh:
                loaded: dict = json.load(fh)
            with self._lock:
                # Start from defaults, then overlay file values
                merged = dict(_DEFAULTS)
                merged.update({k: v for k, v in loaded.items() if k in _DEFAULTS})
                self._data = merged
            logger.debug("Config loaded from %s.", _CONFIG_PATH)
        except FileNotFoundError:
            logger.warning("settings.json not found — using defaults.")
            with self._lock:
                self._data = dict(_DEFAULTS)
        except json.JSONDecodeError as exc:
            logger.error("settings.json malformed (%s) — using defaults.", exc)
            with self._lock:
                self._data = dict(_DEFAULTS)

    def save(self) -> None:
        """Persist current in-memory config to settings.json."""
        with self._lock:
            snapshot = dict(self._data)
        try:
            _CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(_CONFIG_PATH, "w", encoding="utf-8") as fh:
                json.dump(snapshot, fh, indent=2)
            logger.info("Config saved to %s.", _CONFIG_PATH)
        except OSError as exc:
            logger.error("Failed to save config: %s", exc)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get(self, key: str, default: Any = None) -> Any:
        """
        Return the value for `key`, or `default` if absent.

        Examples
        --------
            config.get("youtube_control")       # → True
            config.get("cooldown_sec")          # → 1.5
            config.get("unknown_key", False)    # → False
        """
        with self._lock:
            return self._data.get(key, default)

    def is_feature_enabled(self, key: str) -> bool:
        """Convenience bool wrapper around get()."""
        return bool(self.get(key, True))

    def all_features(self) -> dict[str, Any]:
        """Return a copy of the entire config dict (for display/debug)."""
        with self._lock:
            return dict(self._data)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def set(self, key: str, value: Any) -> None:
        """
        Update `key` in memory immediately.  Call save() to persist to disk.

        Raises
        ------
        KeyError
            If `key` is not a recognised config key.
        PermissionError
            If `key` is in PROTECTED_KEYS.
        TypeError
            If `value`'s type is incompatible with the default type for `key`.
        """
        if key not in _DEFAULTS:
            raise KeyError(f"Unknown config key: {key!r}")
        if key in PROTECTED_KEYS:
            raise PermissionError(f"Config key {key!r} is protected and cannot be changed.")

        # Type validation: value must be compatible with the default's type.
        # Allow int→float coercion (e.g. 5 is valid for a float default).
        expected_type = type(_DEFAULTS[key])
        if not isinstance(value, expected_type):
            if expected_type is float and isinstance(value, int):
                value = float(value)   # silent coercion — safe
            else:
                raise TypeError(
                    f"Config key {key!r} expects {expected_type.__name__}, "
                    f"got {type(value).__name__}: {value!r}"
                )

        with self._lock:
            old_value = self._data.get(key)
            self._data[key] = value

        logger.info(
            "Config changed: %s: %s → %s",
            key,
            _fmt(old_value),
            _fmt(value),
        )

    # ------------------------------------------------------------------
    # Backward-compat helpers (Phase 2/3 code used these)
    # ------------------------------------------------------------------

    @property
    def online_mode(self) -> bool:
        return self.is_feature_enabled("online_mode")

    @property
    def cooldown_sec(self) -> float:
        return float(self.get("cooldown_sec", 1.5))

    def feature(self, name: str) -> bool:
        """
        Phase 2/3 compat: `settings.feature("web_search")`.
        Equivalent to `config.is_feature_enabled(name)`.
        """
        return self.is_feature_enabled(name)


def _fmt(value: Any) -> str:
    """Human-readable value for log messages."""
    if isinstance(value, bool):
        return "enabled" if value else "disabled"
    return repr(value)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

# Exported as `config` — the canonical name from Phase 4 onward.
# settings_manager.py re-exports this as `settings` for backward compat.
config = ConfigManager()
