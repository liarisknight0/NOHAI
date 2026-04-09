"""
main_window.py
--------------
Phase 6: Noha desktop UI built with CustomTkinter.

Architecture
------------
The window runs on the MAIN THREAD.  All backend (audio/whisper/skills)
runs in DAEMON worker threads.  Communication is strictly one-way:

    Worker threads  →  ui_queue (Queue[UIEvent])  →  Main thread (_poll loop)

The _poll() method is scheduled every POLL_MS milliseconds via after().
It drains the queue and dispatches each event to the appropriate handler.
This is the ONLY safe way to update Tkinter widgets from outside its thread.

Layout
------
┌──────────────────────────────────────────────────────┐
│  HEADER  [Noha logo]  [status pill]  [controls]      │
├──────────────────────────────────────────────────────┤
│                                                      │
│  CHAT AREA (scrollable, chat bubbles)                │
│                                                      │
├──────────────────────────────────────────────────────┤
│  STATUS BAR  [animated text]  [mute btn] [settings]  │
└──────────────────────────────────────────────────────┘

Design system
-------------
- Dark slate background (#0f1117)
- Accent: electric blue (#3b82f6)
- User bubbles: dark charcoal (#1e2130) right-aligned
- Noha bubbles: dark navy (#131929) left-aligned
- Font: system sans-serif stack (Inter → Segoe UI → Helvetica)
- Smooth scroll via canvas+frame pattern (CTkScrollableFrame)
"""

import queue
import logging
import threading
import tkinter as tk
from datetime import datetime
from typing import Optional

import customtkinter as ctk

from noha.core.pipeline_state import PipelineState
from ui.ui_events import (
    UIEvent, StateChangedEvent, UserSpokeEvent,
    NohaRespondedEvent, ErrorEvent, ShutdownEvent, SuggestionEvent,
)

logger = logging.getLogger("noha.ui.main_window")

# ---------------------------------------------------------------------------
# Configure CustomTkinter defaults
# ---------------------------------------------------------------------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
POLL_MS       = 60          # event queue drain interval
MAX_MESSAGES  = 200         # evict oldest messages beyond this count
APP_TITLE     = "Noha — AI Voice Assistant"

# Color palette (not a theme — used directly for precise control)
C_BG          = "#0f1117"
C_HEADER      = "#13161e"
C_PANEL       = "#1a1d2e"
C_USER_BUBBLE = "#1e2130"
C_NOHA_BUBBLE = "#131929"
C_ACCENT      = "#3b82f6"
C_ACCENT_DIM  = "#1d4ed8"
C_TEXT        = "#e2e8f0"
C_TEXT_DIM    = "#64748b"
C_SUCCESS     = "#10b981"
C_WARNING     = "#f59e0b"
C_ERROR       = "#ef4444"
C_RECORDING   = "#06b6d4"

# State → status pill colour + text
_STATE_PILL: dict[PipelineState, tuple[str, str]] = {
    PipelineState.IDLE:       (C_TEXT_DIM,  "Standby"),
    PipelineState.LISTENING:  (C_ACCENT,    "Listening"),
    PipelineState.RECORDING:  (C_RECORDING, "Hearing you..."),
    PipelineState.PROCESSING: (C_WARNING,   "Transcribing..."),
    PipelineState.EXECUTING:  (C_SUCCESS,   "Executing..."),
}

# Font shorthand
_FONT_BODY  = ("Segoe UI", 13)
_FONT_SMALL = ("Segoe UI", 11)
_FONT_BOLD  = ("Segoe UI", 13, "bold")
_FONT_TITLE = ("Segoe UI", 16, "bold")
_FONT_MONO  = ("Consolas", 11)


class NohaWindow:
    """
    Main application window.

    Parameters
    ----------
    ui_queue : queue.Queue[UIEvent]
        Thread-safe channel from which backend events are consumed.
    tts_worker : optional
        If provided, responses are spoken via TTS.
    on_close : callable, optional
        Called when the window is closed (used to set stop_event).
    """

    def __init__(
        self,
        ui_queue:   queue.Queue,
        tts_worker  = None,
        on_close    = None,
        pipeline    = None,
    ) -> None:
        self._queue       = ui_queue
        self._tts         = tts_worker
        self._on_close    = on_close
        self._pipeline    = pipeline
        self._state       = PipelineState.IDLE
        self._msg_count   = 0
        self._tray        = None     # set externally by SystemTrayIcon

        # Build window
        self._root = ctk.CTk()
        self._root.title(APP_TITLE)
        self._root.geometry("720x820")
        self._root.minsize(560, 600)
        self._root.configure(fg_color=C_BG)
        self._root.protocol("WM_DELETE_WINDOW", self._on_window_close)

        # Set taskbar icon if available
        try:
            self._root.iconbitmap(default="")
        except Exception:
            pass

        self._build_layout()
        self._start_poll()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Block on Tk main loop (call from main thread)."""
        self._root.mainloop()

    def post_event(self, event: UIEvent) -> None:
        """Thread-safe: enqueue an event from any thread."""
        self._queue.put_nowait(event)

    def hide_to_tray(self) -> None:
        self._root.withdraw()
        logger.debug("UI hidden to tray.")

    def show_from_tray(self) -> None:
        self._root.deiconify()
        self._root.lift()
        self._root.focus_force()
        logger.debug("UI restored from tray.")

    # ------------------------------------------------------------------
    # Layout construction
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        # ---- Header ----
        self._header = self._build_header()
        self._header.pack(fill="x", padx=0, pady=0)

        # ---- Chat area ----
        self._chat_frame = ctk.CTkScrollableFrame(
            self._root,
            fg_color       = C_BG,
            scrollbar_fg_color   = C_PANEL,
            scrollbar_button_color = C_TEXT_DIM,
        )
        self._chat_frame.pack(fill="both", expand=True, padx=16, pady=(8, 0))
        self._chat_frame.columnconfigure(0, weight=1)

        # ---- Input area ----
        self._input_frame = self._build_input_frame()
        self._input_frame.pack(fill="x", padx=16, pady=(0, 8))

        # ---- Status bar ----
        self._statusbar = self._build_statusbar()
        self._statusbar.pack(fill="x", padx=0, pady=0, side="bottom")

        # ---- Orb (created here, lives as child of root) ----
        from ui.orb_widget import OrbWidget
        self._orb = OrbWidget(self._root)

    def _build_header(self) -> ctk.CTkFrame:
        header = ctk.CTkFrame(self._root, fg_color=C_HEADER, height=60, corner_radius=0)
        header.pack_propagate(False)

        # Left: logo / wordmark
        logo_frame = ctk.CTkFrame(header, fg_color="transparent")
        logo_frame.pack(side="left", padx=16, pady=8)

        ctk.CTkLabel(
            logo_frame, text="N", font=("Segoe UI", 22, "bold"),
            text_color=C_ACCENT, width=32, height=32,
            fg_color=C_ACCENT_DIM, corner_radius=8,
        ).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(
            logo_frame, text="Noha", font=_FONT_TITLE, text_color=C_TEXT,
        ).pack(side="left")

        # Centre: state pill
        pill_frame = ctk.CTkFrame(header, fg_color="transparent")
        pill_frame.place(relx=0.5, rely=0.5, anchor="center")

        self._state_dot = ctk.CTkLabel(
            pill_frame, text="●", font=("Segoe UI", 12),
            text_color=C_ACCENT, width=14,
        )
        self._state_dot.pack(side="left", padx=(0, 4))

        self._state_label = ctk.CTkLabel(
            pill_frame, text="Listening",
            font=_FONT_SMALL, text_color=C_TEXT,
        )
        self._state_label.pack(side="left")

        # Right: controls
        ctrl_frame = ctk.CTkFrame(header, fg_color="transparent")
        ctrl_frame.pack(side="right", padx=12, pady=8)

        self._mute_btn = ctk.CTkButton(
            ctrl_frame, text="Mute TTS", width=90, height=30,
            fg_color=C_PANEL, hover_color=C_ACCENT_DIM,
            font=_FONT_SMALL, corner_radius=8,
            command=self._toggle_tts,
        )
        self._mute_btn.pack(side="left", padx=4)

        ctk.CTkButton(
            ctrl_frame, text="Clear", width=70, height=30,
            fg_color=C_PANEL, hover_color="#2d2d45",
            font=_FONT_SMALL, corner_radius=8,
            command=self._clear_chat,
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            ctrl_frame, text="Settings", width=75, height=30,
            fg_color=C_PANEL, hover_color="#2d2d45",
            font=_FONT_SMALL, corner_radius=8,
            command=self._open_settings,
        ).pack(side="left", padx=4)

        return header

    def _open_settings(self) -> None:
        from ui.settings_window import SettingsWindow
        SettingsWindow(self._root)

    def _build_statusbar(self) -> ctk.CTkFrame:
        bar = ctk.CTkFrame(self._root, fg_color=C_HEADER, height=36, corner_radius=0)
        bar.pack_propagate(False)

        self._status_text = ctk.CTkLabel(
            bar, text="Ready — speak a command or ask anything.",
            font=_FONT_SMALL, text_color=C_TEXT_DIM, anchor="w",
        )
        self._status_text.pack(side="left", padx=16, fill="x", expand=True)

        ctk.CTkLabel(
            bar, text="Phase 6", font=_FONT_SMALL, text_color=C_TEXT_DIM,
        ).pack(side="right", padx=16)

        return bar

    def _build_input_frame(self) -> ctk.CTkFrame:
        frame = ctk.CTkFrame(self._root, fg_color="transparent", height=50)
        frame.pack_propagate(False)

        # Background for input box
        inner = ctk.CTkFrame(frame, fg_color=C_PANEL, corner_radius=12)
        inner.pack(fill="both", expand=True)

        self._input_entry = ctk.CTkEntry(
            inner,
            placeholder_text = "Type a command or ask me something...",
            font             = _FONT_BODY,
            fg_color         = "transparent",
            border_width     = 0,
            text_color       = C_TEXT,
        )
        self._input_entry.pack(side="left", padx=(12, 0), fill="both", expand=True)
        self._input_entry.bind("<Return>", self._on_submit)

        self._send_btn = ctk.CTkButton(
            inner, 
            text="Send", 
            width=60, 
            height=32,
            fg_color=C_ACCENT, 
            hover_color=C_ACCENT_DIM,
            font=_FONT_SMALL,
            corner_radius=8,
            command=self._on_submit,
        )
        self._send_btn.pack(side="right", padx=8, pady=8)

        return frame

    def _on_submit(self, event=None) -> None:
        text = self._input_entry.get().strip()
        if not text:
            return
        
        # Clear input immediately for responsiveness
        self._input_entry.delete(0, "end")
        
        if self._pipeline:
            self._pipeline.submit_text(text)
        else:
            # In headless or just detached mode, at least show it in UI
            self._add_user_bubble(text)
            self._add_noha_bubble("I'm sorry, I'm currently in a mode where I can't process typed commands.")

    # ------------------------------------------------------------------
    # Chat messages
    # ------------------------------------------------------------------

    def _add_user_bubble(self, text: str) -> None:
        """Right-aligned user speech bubble."""
        self._add_bubble(
            text       = text,
            sender     = "You",
            bg_color   = C_USER_BUBBLE,
            text_color = C_TEXT,
            anchor     = "e",
            name_color = C_ACCENT,
        )

    def _add_noha_bubble(self, text: str) -> None:
        """Left-aligned Noha response bubble."""
        self._add_bubble(
            text       = text,
            sender     = "Noha",
            bg_color   = C_NOHA_BUBBLE,
            text_color = C_TEXT,
            anchor     = "w",
            name_color = C_SUCCESS,
        )

    def _add_system_message(self, text: str, color: str = C_TEXT_DIM) -> None:
        """Centred system note (errors, state notices)."""
        row = ctk.CTkFrame(self._chat_frame, fg_color="transparent")
        row.grid(sticky="ew", padx=8, pady=2,
                 row=self._msg_count, column=0)
        self._msg_count += 1

        ctk.CTkLabel(
            row, text=text, font=_FONT_SMALL,
            text_color=color, anchor="center",
            fg_color="transparent",
        ).pack(fill="x", pady=2)

        self._scroll_to_bottom()

    def _add_bubble(
        self, text: str, sender: str,
        bg_color: str, text_color: str,
        anchor: str, name_color: str,
    ) -> None:
        """Render a chat bubble row."""
        if self._msg_count > MAX_MESSAGES:
            self._prune_oldest_messages()

        row = ctk.CTkFrame(self._chat_frame, fg_color="transparent")
        row.grid(sticky="ew", padx=8, pady=4,
                 row=self._msg_count, column=0)
        self._msg_count += 1

        # Outer alignment wrapper
        outer = ctk.CTkFrame(row, fg_color="transparent")
        side  = "right" if anchor == "e" else "left"
        outer.pack(fill="x")

        # Bubble card
        card = ctk.CTkFrame(
            outer, fg_color=bg_color, corner_radius=14,
        )
        card.pack(side=side, padx=4, pady=2, anchor=anchor, fill="none")

        # Sender name + timestamp on one line
        meta = ctk.CTkFrame(card, fg_color="transparent")
        meta.pack(fill="x", padx=10, pady=(8, 0))

        ctk.CTkLabel(
            meta, text=sender, font=_FONT_BOLD,
            text_color=name_color, anchor="w",
        ).pack(side="left")

        ctk.CTkLabel(
            meta, text=datetime.now().strftime("%H:%M"),
            font=("Segoe UI", 9), text_color=C_TEXT_DIM, anchor="e",
        ).pack(side="right")

        # Message text — wraplength derived from window width
        ctk.CTkLabel(
            card, text=text, font=_FONT_BODY,
            text_color=text_color,
            anchor="w", justify="left",
            wraplength=460,
        ).pack(padx=12, pady=(4, 10), fill="x")

        self._scroll_to_bottom()

    def _prune_oldest_messages(self) -> None:
        """Remove the oldest 20 message rows to enforce MAX_MESSAGES cap."""
        children = self._chat_frame.winfo_children()
        to_remove = children[:20]
        for child in to_remove:
            child.grid_forget()
            child.destroy()

    def _clear_chat(self) -> None:
        for child in self._chat_frame.winfo_children():
            child.grid_forget()
            child.destroy()
        self._msg_count = 0
        self._add_system_message("Chat cleared.", C_TEXT_DIM)

    def _scroll_to_bottom(self) -> None:
        """Scroll the chat area to the newest message."""
        self._root.after(50, lambda: self._chat_frame._parent_canvas.yview_moveto(1.0))

    # ------------------------------------------------------------------
    # State display
    # ------------------------------------------------------------------

    def _update_state_pill(self, state: PipelineState) -> None:
        color, label = _STATE_PILL.get(state, (C_TEXT_DIM, state.name))
        self._state_label.configure(text=label)
        self._state_dot.configure(text_color=color)
        # Pass to orb too
        self._orb.set_state(state)

    def _update_status_bar(self, text: str) -> None:
        self._status_text.configure(text=text)

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    def _toggle_tts(self) -> None:
        if self._tts is None:
            return
        new_muted = not self._tts.is_muted
        self._tts.set_muted(new_muted)
        label = "Unmute TTS" if new_muted else "Mute TTS"
        self._mute_btn.configure(text=label)

    # ------------------------------------------------------------------
    # Event polling loop
    # ------------------------------------------------------------------

    def _start_poll(self) -> None:
        self._root.after(POLL_MS, self._poll)

    def _poll(self) -> None:
        """Drain the UI event queue on the main thread."""
        try:
            while True:
                event = self._queue.get_nowait()
                self._dispatch(event)
        except queue.Empty:
            pass
        except Exception as exc:
            logger.error("Error in UI poll: %s", exc, exc_info=True)
        finally:
            self._root.after(POLL_MS, self._poll)

    def _dispatch(self, event: UIEvent) -> None:
        """Route a single event to the correct handler."""
        if isinstance(event, StateChangedEvent):
            self._on_state_changed(event)
        elif isinstance(event, UserSpokeEvent):
            self._on_user_spoke(event)
        elif isinstance(event, NohaRespondedEvent):
            self._on_noha_responded(event)
        elif isinstance(event, ErrorEvent):
            self._on_error(event)
        elif isinstance(event, SuggestionEvent):
            self._on_suggestion(event)
        elif isinstance(event, ShutdownEvent):
            self._root.quit()
        else:
            logger.debug("Unhandled UIEvent: %r", event)

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _on_state_changed(self, event: StateChangedEvent) -> None:
        self._state = event.state
        self._update_state_pill(event.state)

        status_map = {
            PipelineState.IDLE:       "Ready — speak a command or ask anything.",
            PipelineState.LISTENING:  "Listening for your voice...",
            PipelineState.RECORDING:  "Capturing your speech...",
            PipelineState.PROCESSING: "Transcribing with Whisper...",
            PipelineState.EXECUTING:  "Running command...",
        }
        self._update_status_bar(status_map.get(event.state, ""))

    def _on_user_spoke(self, event: UserSpokeEvent) -> None:
        self._add_user_bubble(event.text)

    def _on_noha_responded(self, event: NohaRespondedEvent) -> None:
        self._add_noha_bubble(event.text)
        if self._tts:
            self._tts.speak(event.text)

    def _on_error(self, event: ErrorEvent) -> None:
        self._add_system_message(f"Error: {event.message}", C_ERROR)

    def _on_suggestion(self, event: SuggestionEvent) -> None:
        """Show a proactive suggestion as a distinct amber system message."""
        self._add_system_message(f"💡 {event.text}", C_WARNING)

    # ------------------------------------------------------------------
    # Close handling
    # ------------------------------------------------------------------

    def _on_window_close(self) -> None:
        """User pressed the X button."""
        if self._tray:
            # Hide rather than quit if tray exists
            self.hide_to_tray()
        else:
            if self._on_close:
                self._on_close()
            self._root.quit()
