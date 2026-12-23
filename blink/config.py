"""
Configuration settings for the modular Eye Blink Detection system.
All parameters, thresholds, timings, and UI colors are defined here.
"""

from typing import Tuple

# ── EYE ASPECT RATIO (EAR) THRESHOLDS ─────────────────────────────────────────
# The threshold below which an eye is considered "closed"
EAR_THRESHOLD: float = 0.21

# The minimum number of consecutive frames the eye must be closed to count as a blink
# This filters out single-frame camera noise / tracking glitches
MIN_BLINK_FRAMES: int = 2


# ── TIMING AND INTERVAL THRESHOLDS (in Milliseconds) ─────────────────────────
# Slow Blink: Deliberate closure to trigger "YES" command
SLOW_BLINK_MIN_MS: int = 300
SLOW_BLINK_MAX_MS: int = 500

# Double Blink: Two slow blinks to trigger "NO" command
# Calculated as the duration from the end of the first slow blink to the start of the second
DOUBLE_BLINK_INTERVAL_MIN_MS: int = 600
DOUBLE_BLINK_INTERVAL_MAX_MS: int = 800

# Long Blink: Eyes closed continuously for this duration to trigger "HELP"
LONG_BLINK_DURATION_MS: int = 2000

# Time duration that a recognized command (YES, NO, HELP) remains visible on screen (in seconds)
COMMAND_DISPLAY_DURATION_SEC: float = 3.0


# ── EYE LANDMARK INDEX MAPPINGS (MediaPipe Face Mesh) ────────────────────────
# Left Eye indices: outer corner, upper landmarks, inner corner, lower landmarks
# In order: [p1, p2, p3, p4, p5, p6] for EAR formula
LEFT_EYE_LANDMARKS: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)

# Right Eye indices: inner corner, upper landmarks, outer corner, lower landmarks
# In order: [p1, p2, p3, p4, p5, p6] for EAR formula
RIGHT_EYE_LANDMARKS: Tuple[int, ...] = (362, 385, 387, 263, 373, 380)


# ── UI GRAPHICS & DISPLAY CONFIGURATIONS ──────────────────────────────────────
FONT_SCALE: float = 0.8
FONT_THICKNESS: int = 2

# Colors represented in BGR format
COLOR_GREEN: Tuple[int, int, int] = (0, 255, 0)
COLOR_RED: Tuple[int, int, int] = (0, 0, 255)
COLOR_YELLOW: Tuple[int, int, int] = (0, 255, 255)
COLOR_WHITE: Tuple[int, int, int] = (255, 255, 255)
COLOR_ORANGE: Tuple[int, int, int] = (0, 165, 255)
COLOR_BLACK: Tuple[int, int, int] = (0, 0, 0)
COLOR_BLUE: Tuple[int, int, int] = (255, 0, 0)
