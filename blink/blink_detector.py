"""
Blink Detector Controller
Initializes MediaPipe Face Mesh and coordinates the workflow:
Frame Processing -> Landmark Extraction -> EAR Computation -> Command Update -> Visual Overlay
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Tuple, Optional, Any

from .config import (
    EAR_THRESHOLD,
    MIN_BLINK_FRAMES,
    LEFT_EYE_LANDMARKS,
    RIGHT_EYE_LANDMARKS,
    COLOR_YELLOW
)
from .eye_utils import get_eye_landmarks
from .ear import calculate_average_ear
from .commands import BlinkCommandProcessor


class BlinkDetector:
    """Coordinates eye mesh tracking, EAR calculation, and blink pattern commands."""

    def __init__(self) -> None:
        self.mp_face_mesh = mp.solutions.face_mesh
        # Initialize FaceMesh with refined landmarks for precise eyelid details
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.command_processor = BlinkCommandProcessor()

        # Blink counting variables
        self.total_blink_count: int = 0
        self.consecutive_closed_frames: int = 0
        self.blink_incremented: bool = False

    def process(self, frame: np.ndarray, rgb_frame: np.ndarray) -> Tuple[float, str, str, int, bool]:
        """
        Processes a single camera frame to detect eye blink actions and commands.

        Args:
            frame: The OpenCV BGR display frame (mutated in-place to draw visual markers).
            rgb_frame: The RGB formatted frame needed for MediaPipe processing.

        Returns:
            A tuple of:
            - average_ear: The average Eye Aspect Ratio of both eyes (float).
            - eye_status: Text representation of current state ("OPEN", "CLOSED", "BLINK!", "UNKNOWN").
            - current_command: The current active command ("YES", "NO", "HELP", "NONE").
            - total_blink_count: Cumulative valid blink count (int).
            - long_blink_state: True if a long blink (HELP) is currently active (bool).
        """
        # Execute face mesh tracking
        results = self.face_mesh.process(rgb_frame)

        # Default values if face is not detected
        average_ear: float = 0.0
        eye_status: str = "UNKNOWN"
        long_blink_state: bool = False

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            height, width, _ = frame.shape

            # Extract left and right eye coordinates scaled to pixel dimensions
            left_coords = get_eye_landmarks(face_landmarks, LEFT_EYE_LANDMARKS, width, height)
            right_coords = get_eye_landmarks(face_landmarks, RIGHT_EYE_LANDMARKS, width, height)

            # Compute average EAR
            average_ear = calculate_average_ear(left_coords, right_coords)

            # Check if eyes are closed based on threshold
            eyes_closed = average_ear < EAR_THRESHOLD

            # Manage blink counter
            if eyes_closed:
                self.consecutive_closed_frames += 1
                if self.consecutive_closed_frames >= MIN_BLINK_FRAMES and not self.blink_incremented:
                    self.total_blink_count += 1
                    self.blink_incremented = True
                
                # Report "BLINK!" state if consecutive frames exceed threshold
                eye_status = "CLOSED" if self.consecutive_closed_frames >= MIN_BLINK_FRAMES else "OPEN"
            else:
                self.consecutive_closed_frames = 0
                self.blink_incremented = False
                eye_status = "OPEN"

            # Update command state machine
            current_command = self.command_processor.update(eyes_closed)
            long_blink_state = self.command_processor.long_blink_triggered

            # Draw subtle cyan tracking circles on eye landmarks for visual verification
            for x, y, _ in left_coords + right_coords:
                cv2.circle(frame, (int(x), int(y)), 1, COLOR_YELLOW, -1)
        else:
            # If no face is detected, tick command processor with eyes open to process timeouts
            current_command = self.command_processor.update(False)

        # Adjust status label for visualization
        if eye_status == "CLOSED":
            eye_status = "BLINK!"

        return average_ear, eye_status, current_command, self.total_blink_count, long_blink_state

    def close(self) -> None:
        """Releases the MediaPipe Face Mesh resource."""
        self.face_mesh.close()
