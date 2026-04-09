"""
main.py
-------
Noha Phase 10 - Proactive Suggestions + AI Intent Extraction

Architecture summary:
- AudioListener:      Mic capture + VAD (ring buffer pre-roll).
- ProcessingPipeline: Transcribe + execute skills + suggestion response handling.
- TTSWorker:          Asynchronous speech via pyttsx3.
- ShutdownSkill:      Priority-1 voice shutdown trigger.
- SuggestionEngine:   Background proactive suggestion loop.
- CommandTracker:     Logs every executed command for pattern analysis.

Phase 10 Additions:
1. SuggestionEngine wired with CommandTracker, executor, and delivery callback.
2. ProcessingPipeline intercepts "yes"/"no" for pending suggestion responses.
3. SuggestionEvent delivered to UI + TTS via a unified callback.
"""

import sys
import time
import queue
import signal
import logging
import threading
import subprocess
from typing import Optional

from noha.core import logging_setup
from noha.config.config_manager import config

from noha.core.audio_listener import AudioListener
from noha.core.whisper_engine import WhisperEngine
from noha.core.skill_executor import SkillExecutor
from noha.core.pipeline_state import PipelineState
from noha.core.watchdog import watchdog
from noha.core.suggestion_engine import suggestion_engine, command_tracker
from noha.core.context_manager import context_manager
from noha.core.usage_tracker import usage_tracker
from noha.core.learning_manager import learning

from ui.ui_events import (
    StateChangedEvent, UserSpokeEvent,
    NohaRespondedEvent, ErrorEvent, ShutdownEvent, SuggestionEvent,
)


logger = logging.getLogger("noha.main")

# Global stop flag
noha_running = True

# ---------------------------------------------------------------------------
# UI Dependency Management
# ---------------------------------------------------------------------------

UI_AVAILABLE = False

def ensure_ui_dependencies() -> bool:
    """
    Check if UI libraries are present. If not, attempt to install them.
    Returns True if UI can be launched.
    """
    global UI_AVAILABLE
    try:
        import customtkinter
        import pystray
        from PIL import Image
        UI_AVAILABLE = True
        return True
    except ImportError:
        logger.warning("UI dependencies missing. Attempting auto-installation...")
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "customtkinter", "pystray", "Pillow"],
                check=True, capture_output=True, text=True
            )
            import customtkinter
            import pystray
            from PIL import Image
            UI_AVAILABLE = True
            logger.info("UI dependencies installed successfully.")
            return True
        except Exception as exc:
            logger.error("Auto-installation of UI dependencies failed: %s", exc)
            UI_AVAILABLE = False
            return False

# ---------------------------------------------------------------------------
# ProcessingPipeline
# ---------------------------------------------------------------------------

# Phrases that confirm a pending suggestion
_CONFIRM_PHRASES = frozenset({"yes", "yeah", "yep", "sure", "ok", "okay", "do it", "go ahead"})
_DISMISS_PHRASES = frozenset({"no", "nope", "nah", "cancel", "skip", "ignore", "not now"})


class ProcessingPipeline:
    """
    Single-threaded pipeline: audio -> transcribe -> execute.
    Handles suggestions, recovery, safety, and context awareness.
    """

    def __init__(
        self,
        audio_queue:    "queue.Queue",
        whisper_engine: "WhisperEngine",
        executor:       "SkillExecutor",
        stop_event:     threading.Event,
        ui_queue:       "Optional[queue.Queue]" = None,
        suggestion_eng: "Optional[suggestion_engine]" = None,
        context_manager: "Optional[context_manager]" = None,
    ) -> None:
        self._audio_queue    = audio_queue
        self._whisper        = whisper_engine
        self._executor       = executor
        self._stop_event     = stop_event
        self._ui_queue       = ui_queue
        self._suggestion_eng = suggestion_eng
        self._ctx_mgr        = context_manager

        self.running         = True
        self._state          = PipelineState.IDLE
        self._last_text      = ""
        self._last_time      = 0.0
        self._thread         = None
        self._pending_safety_cmd = None
        self._text_queue     = queue.Queue()

        # First run experience
        from noha.config.config_manager import config
        if config.get("first_run", True):
            config.set("first_run", False)
            self._root_startup_msg = (
                "Hi there, I'm Noha. You can ask me to open an app, play music, "
                "find a file, or just ask a general question. I'm ready when you are."
            )
        else:
            self._root_startup_msg = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self.running = True
        self._thread = threading.Thread(target=self.run, args=(self._stop_event,), name="noha-pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        self._stop_event.set()

    def is_alive(self) -> bool:
        """Return True if the pipeline worker thread is running."""
        return self._thread is not None and self._thread.is_alive()

    def restart(self) -> None:
        """Stop and restart the pipeline cleanly."""
        logger.warning("ProcessingPipeline: restarting after unexpected stop.")
        self.stop()
        if self._thread:
            self._thread.join(timeout=2.0)
        self.start()

    def submit_text(self, text: str) -> None:
        """External entry point for typed text input."""
        if not text or not text.strip():
            return
        logger.debug("Pipeline: text command submitted: %r", text)
        self._text_queue.put(text)

    def _process_text_command(self, text: str, is_voice: bool = True) -> None:
        """
        The core command processing logic shared by both voice and text inputs.
        
        Phase 10/14/18 logic (suggestions, recovery, safety) is applied here.
        """

        # Deduplication (voice only to prevent loop artifacts, text is intentional)
        if is_voice:
            if text == self._last_text and (time.monotonic() - self._last_time) < 3.0:
                self._set_state(PipelineState.LISTENING)
                return
            self._last_text = text
            self._last_time = time.monotonic()

        self._emit_user_spoke(text)
        self._set_state(PipelineState.EXECUTING)

        normalised = text.strip().lower()

        # ---- Phase 10: Suggestion yes/no interception ----
        if self._suggestion_eng and self._suggestion_eng.has_pending():
            if normalised in _CONFIRM_PHRASES:
                result = self._suggestion_eng.confirm()
                self._emit_response(result or "Done!")
                command_tracker.record(text)
                usage_tracker.record_command("suggestion")
                self._set_state(PipelineState.LISTENING)
                return
            elif normalised in _DISMISS_PHRASES:
                self._suggestion_eng.dismiss()
                self._emit_response("Okay, ignoring that.")
                self._set_state(PipelineState.LISTENING)
                return
            self._suggestion_eng.dismiss()

        # ---- Phase 14: Error recovery interception ----
        try:
            from noha.core.recovery_engine import recovery_engine
            if recovery_engine.has_pending():
                resolved_cmd = recovery_engine.resolve(normalised)
                if resolved_cmd:
                    logger.info("Pipeline: user selected recovery option → %r", resolved_cmd)
                    self._emit_response("Got it, executing now.")
                    response = self._executor.execute(resolved_cmd)
                    command_tracker.record(resolved_cmd)
                    if self._ctx_mgr: self._ctx_mgr.record_action(resolved_cmd)
                    learning.observe(resolved_cmd)
                    usage_tracker.record_command("recovery")
                    self._emit_response(response)
                    self._set_state(PipelineState.LISTENING)
                    return
                elif normalised in ("cancel", "no", "nevermind", "stop", "ignore", "skip", "none"):
                    self._emit_response("Okay, nevermind.")
                    self._set_state(PipelineState.LISTENING)
                    return
        except Exception as exc:
            logger.warning("Pipeline: recovery interception failed: %s", exc)

        # ---- Phase 18: Safety Confirmations ----
        if self._pending_safety_cmd:
            if normalised in ("yes", "do it", "sure", "yeah", "okay", "yep"):
                cmd_to_run = self._pending_safety_cmd
                self._pending_safety_cmd = None
                response = self._executor.execute(cmd_to_run)
                usage_tracker.record_command("safety_approved")
                self._emit_response(response)
            else:
                self._pending_safety_cmd = None
                self._emit_response("Action cancelled.")
            self._set_state(PipelineState.LISTENING)
            return

        risky_keywords = ["shutdown", "restart pc", "log off", "format", "delete"]
        if any(k in normalised for k in risky_keywords):
            self._pending_safety_cmd = text
            self._emit_response("That sounds like a risky action. Are you sure you want to do that?")
            self._set_state(PipelineState.LISTENING)
            return

        # ---- Normal skill/AI execution ----
        try:
            response = self._executor.execute(text)
            command_tracker.record(text)
            if self._ctx_mgr: self._ctx_mgr.record_action(text)
            usage_tracker.record_command("pipeline")
            learning.observe(text)
            self._emit_response(response)
        except Exception as exc:
            logger.error("Pipeline execution error: %s", exc)
            usage_tracker.record_error()
            self._emit_response("I encountered a critical error while executing that.")
            
        self._set_state(PipelineState.LISTENING)

    def run(self, stop_event: threading.Event) -> None:
        """Main loop: listens, processes, speaks, repeats."""
        logger.info("ProcessingPipeline loop begin.")
        self._set_state(PipelineState.LISTENING)
        
        if self._root_startup_msg:
            # Welcome the user on first launch
            self._emit_response(self._root_startup_msg)
            self._root_startup_msg = None

        while not stop_event.is_set() and self.running:
            # 1. Check for typed text commands first (high priority, zero transcription latency)
            try:
                cmd_text = self._text_queue.get(timeout=0.05)
                self._process_text_command(cmd_text, is_voice=False)
                continue
            except queue.Empty:
                pass

            # 2. Check for voice audio
            try:
                pcm_bytes = self._audio_queue.get(timeout=0.05)
                if not pcm_bytes:
                    continue
                    
                self._set_state(PipelineState.PROCESSING)
                text = self._whisper.transcribe(pcm_bytes)
                if not text:
                    self._set_state(PipelineState.LISTENING)
                    continue

                self._process_text_command(text, is_voice=True)

            except queue.Empty:
                continue
            except Exception as exc:
                logger.error("Pipeline loop error: %s", exc, exc_info=True)
                self._set_state(PipelineState.LISTENING)

        self._set_state(PipelineState.IDLE)
        self._emit(ShutdownEvent())
        logger.info("ProcessingPipeline loop end.")

    def _set_state(self, state: PipelineState) -> None:
        if state == self._state: return
        self._state = state
        self._emit(StateChangedEvent(state))
        if self._ui_queue is None:
            print(f"\n  >> [{state.name}]")

    def _emit_user_spoke(self, text: str) -> None:
        logger.info("Recognised: %r", text)
        if self._ui_queue: self._emit(UserSpokeEvent(text))
        else: print(f'\n  You said: "{text}"')

    def _emit_response(self, text: str) -> None:
        try:
            from noha.core.response_formatter import response_formatter
            final_text = response_formatter.format(text)
        except Exception as exc:
            logger.warning("Response formatting failed: %s", exc)
            final_text = text

        logger.info("Response: %r", final_text)
        if self._ui_queue: self._emit(NohaRespondedEvent(final_text))
        else: print(f'  Noha:     "{final_text}"')

    def _emit(self, event) -> None:
        if self._ui_queue:
            try: self._ui_queue.put_nowait(event)
            except: pass

# ---------------------------------------------------------------------------
# Main Logic
# ---------------------------------------------------------------------------

def main() -> None:
    global noha_running

    verbose           = "--verbose" in sys.argv or "-v" in sys.argv
    headless_requested = "--headless" in sys.argv or "--no-ui" in sys.argv

    logging_setup.configure(verbose=verbose)

    # UI availability check
    ui_ready = False
    if not headless_requested:
        ui_ready = ensure_ui_dependencies()
        if not ui_ready:
            logger.warning("Noha starting in headless mode (UI dependencies unavailable)")
        else:
            logger.info("Noha starting in GUI mode")
    else:
        logger.info("Noha starting in headless mode (user requested)")

    try:
        whisper  = WhisperEngine()
        executor = SkillExecutor()
        whisper.load()
        executor.load_skills()
        executor.attach_ai()
    except Exception as exc:
        logger.critical("Fatal startup error: %s", exc, exc_info=True)
        sys.exit(1)

    # ---- Context Manager setup ----
    try:
        if config.is_feature_enabled("memory_enabled"):
            from noha.core.memory_manager import memory as mem_store
            context_manager.inject_memory(mem_store)
        context_manager.start()
        executor.attach_context(context_manager)
        logger.info("ContextManager started and wired to router.")
    except Exception as exc:
        logger.warning("ContextManager failed to start: %s — context-aware routing disabled.", exc)

    stop_event = threading.Event()

    def _trigger_shutdown(reason="signal") -> None:
        global noha_running
        if stop_event.is_set(): return
        logger.info("Shutdown triggered: %s", reason)
        print("\n\n  Shutting down Noha... please wait.")
        
        # Speak farewell if it wasn't already spoken by ShutdownSkill
        if tts is not None and reason != "voice command":
            try:
                tts.speak("Goodbye.")
                # Give the TTS queue a tiny fraction of a second to fetch and enqueue
                time.sleep(0.5) 
            except Exception:
                pass

        timeout = float(config.get("shutdown_timeout_sec", 2.0))
        time.sleep(timeout)
        noha_running = False
        stop_event.set()

    signal.signal(signal.SIGINT,  lambda s, f: _trigger_shutdown("SIGINT"))
    signal.signal(signal.SIGTERM, lambda s, f: _trigger_shutdown("SIGTERM"))

    ui_queue = queue.Queue(maxsize=128) if ui_ready else None

    # ---- TTS setup ----
    tts = None
    try:
        from ui.tts_worker import TTSWorker
        tts = TTSWorker()
        tts.start()
    except Exception as exc:
        logger.warning("TTS failed: %s", exc)

    # ---- Suggestion Engine wiring ----
    def _deliver_suggestion(suggestion) -> None:
        """Deliver a proactive suggestion to UI and TTS."""
        logger.info("Suggestion delivered: %r", suggestion.text[:80])
        # Speak it
        if tts:
            try: tts.speak(suggestion.text)
            except Exception as exc:
                logger.warning("TTS failed during suggestion: %s", exc)
        # Post to UI queue
        if ui_queue:
            try:
                ui_queue.put_nowait(SuggestionEvent(
                    text   = suggestion.text,
                    action = suggestion.action,
                    params = suggestion.params,
                ))
            except queue.Full:
                logger.warning("UI queue full — suggestion event dropped.")
        # Headless: print to console
        if not ui_queue:
            print(f'\n  [Suggestion] "{suggestion.text}"')

    suggestion_engine.set_tracker(command_tracker)
    suggestion_engine.inject_executor(executor)
    suggestion_engine.set_delivery_callback(_deliver_suggestion)

    # ---- Listener + Pipeline ----
    listener = AudioListener()
    pipeline = ProcessingPipeline(
        audio_queue     = listener.audio_queue,
        whisper_engine  = whisper,
        executor        = executor,
        stop_event      = stop_event,
        ui_queue        = ui_queue,
        suggestion_eng  = suggestion_engine,
        context_manager  = context_manager,
    )
    listener._state_callback = (
        lambda s: pipeline._set_state(PipelineState.RECORDING)
        if s == PipelineState.RECORDING else None
    )

    executor.inject_shutdown_callback(
        fn         = lambda: _trigger_shutdown("voice command"),
        tts_worker = tts,
    )
    executor.inject_history(tts_worker=tts)

    pipeline.start()
    listener.start()
    suggestion_engine.start()

    watchdog.register("Pipeline",    pipeline.is_alive,          pipeline.restart)
    watchdog.register("Listener",    listener.is_alive,          listener.restart)
    watchdog.register("Suggestions", suggestion_engine.is_alive, suggestion_engine.start)
    watchdog.start()

    # ---- UI or headless loop ----
    if ui_ready:
        try:
            from ui.main_window import NohaWindow
            from ui.system_tray import SystemTrayIcon
            window = NohaWindow(ui_queue, tts, lambda: _trigger_shutdown("window close"), pipeline)
            tray   = SystemTrayIcon(window, lambda: _trigger_shutdown("tray exit"), tts)
            window._tray = tray
            tray.start()
            window.run()
        except Exception as exc:
            logger.error("UI runtime failure: %s. Falling back to headless.", exc)
            while noha_running: stop_event.wait(1.0)
    else:
        print("\n  +----------------------------------------------------+")
        print("  |   NOHA [HEADLESS MODE] - No GUI, No Tray           |")
        print("  |   Say 'exit noha' or 'shutdown' to stop.           |")
        print("  +----------------------------------------------------+\n")
        try:
            while noha_running: stop_event.wait(1.0)
        except KeyboardInterrupt:
            _trigger_shutdown("KeyboardInterrupt")

    # ---- Cleanup ----
    logger.info("Shutdown sequence starting...")
    watchdog.stop()
    context_manager.stop()
    suggestion_engine.stop()
    pipeline.stop()
    listener.stop()
    if tts: tts.stop()
    logger.info("Noha stopped cleanly.")

if __name__ == "__main__":
    main()
