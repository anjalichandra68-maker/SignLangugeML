"""
Blink Command Processor
Tracks blink durations, intervals, and states to recognize specific command gestures:
- 1 Slow Blink: YES
- 2 Consecutive Slow Blinks: AND
- 3 Consecutive Slow Blinks: NO
- Long Blink: HELP
- Normal/Involuntary Blink: Ignored
"""

import time
from .config import (
    SLOW_BLINK_MIN_MS,
    SLOW_BLINK_MAX_MS,
    DOUBLE_BLINK_INTERVAL_MIN_MS,
    DOUBLE_BLINK_INTERVAL_MAX_MS,
    LONG_BLINK_DURATION_MS,
    COMMAND_DISPLAY_DURATION_SEC
)


class BlinkCommandProcessor:
    """State machine to decode eyes open/closed states and durations into user commands."""

    def __init__(self) -> None:
        # Current active command ("YES", "AND", "NO", "HELP", "NONE")
        self.current_command: str = "NONE"
        self.command_trigger_time: float = 0.0

        # Eye closure state tracking
        self.is_closed: bool = False
        self.closed_start_time: float = 0.0

        # Timing-based multi-blink tracking variables
        self.slow_blink_count: int = 0
        self.last_blink_end_time: float = 0.0
        self.pending_blinks: bool = False
        self.is_potential_consecutive_blink: bool = False

        # Long blink state tracking
        self.long_blink_triggered: bool = False

    def trigger_command(self, command: str) -> None:
        """Sets the active command and updates the trigger timestamp."""
        self.current_command = command
        self.command_trigger_time = time.time()
        self.slow_blink_count = 0
        self.pending_blinks = False
        self.is_potential_consecutive_blink = False

    def trigger_previous_blinks(self) -> None:
        """Helper to trigger the command associated with the current slow_blink_count."""
        if self.slow_blink_count == 1:
            self.trigger_command("YES")
        elif self.slow_blink_count == 2:
            self.trigger_command("AND")
        elif self.slow_blink_count >= 3:
            self.trigger_command("NO")
        else:
            self.slow_blink_count = 0
            self.pending_blinks = False

    def update(self, eyes_currently_closed: bool) -> str:
        """
        Updates the state machine based on the current eye closure state.
        
        Args:
            eyes_currently_closed: True if eyes are closed in the current frame.

        Returns:
            The current active command ("YES", "AND", "NO", "HELP", or "NONE").
        """
        current_time = time.time()

        # ── State Transition: Eyes Closed ────────────────────────────────────
        if eyes_currently_closed:
            if not self.is_closed:
                # Eyes just transitioned from open to closed
                self.is_closed = True
                self.closed_start_time = current_time

                # Check if this new closure is a potential consecutive blink in the window
                if self.pending_blinks:
                    gap = current_time - self.last_blink_end_time
                    min_gap = DOUBLE_BLINK_INTERVAL_MIN_MS / 1000.0
                    max_gap = DOUBLE_BLINK_INTERVAL_MAX_MS / 1000.0

                    if min_gap <= gap <= max_gap:
                        self.is_potential_consecutive_blink = True
                    else:
                        # Gap is outside the consecutive window.
                        # Trigger the command for whatever count we accumulated before.
                        self.trigger_previous_blinks()
                        # Start a new blink sequence
                        self.slow_blink_count = 0
                        self.pending_blinks = False
            else:
                # Eyes remain closed. Check for Long Blink (HELP)
                closure_duration = current_time - self.closed_start_time
                if closure_duration >= (LONG_BLINK_DURATION_MS / 1000.0):
                    if not self.long_blink_triggered:
                        self.trigger_command("HELP")
                        self.long_blink_triggered = True

        # ── State Transition: Eyes Open ──────────────────────────────────────
        else:
            if self.is_closed:
                # Eyes just transitioned from closed to open
                self.is_closed = False
                closure_duration = current_time - self.closed_start_time

                # Reset long blink triggers
                if self.long_blink_triggered:
                    self.long_blink_triggered = False
                else:
                    # Determine if the blink is a slow blink
                    is_slow = (SLOW_BLINK_MIN_MS / 1000.0) <= closure_duration <= (SLOW_BLINK_MAX_MS / 1000.0)

                    if is_slow:
                        # Increment slow blink count if it's consecutive or starting a new sequence
                        if self.is_potential_consecutive_blink or self.slow_blink_count == 0:
                            self.slow_blink_count += 1
                            self.last_blink_end_time = current_time
                            self.pending_blinks = True
                            self.is_potential_consecutive_blink = False
                            
                            # If we hit 3 slow blinks, trigger immediately!
                            if self.slow_blink_count >= 3:
                                self.trigger_command("NO")
                        else:
                            # We had blinks pending but this blink didn't meet the gap criteria
                            self.trigger_previous_blinks()
                            self.slow_blink_count = 1
                            self.last_blink_end_time = current_time
                            self.pending_blinks = True
                    else:
                        # Non-matching/noisy closure. Trigger any pending blinks, then reset.
                        if self.pending_blinks:
                            self.trigger_previous_blinks()
                        self.slow_blink_count = 0
                        self.pending_blinks = False
                        self.is_potential_consecutive_blink = False

            else:
                # Eyes remain open. Check if the timeout window has closed.
                if self.pending_blinks:
                    time_since_last = current_time - self.last_blink_end_time
                    max_gap = DOUBLE_BLINK_INTERVAL_MAX_MS / 1000.0
                    if time_since_last > max_gap:
                        self.trigger_previous_blinks()

        # ── Command Display Timeout ──────────────────────────────────────────
        if self.current_command != "NONE":
            if (current_time - self.command_trigger_time) > COMMAND_DISPLAY_DURATION_SEC:
                if not (self.current_command == "HELP" and self.is_closed):
                    self.current_command = "NONE"

        return self.current_command

