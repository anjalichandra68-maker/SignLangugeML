"""
Utility functions for eye coordinate mapping, normalization, and distance metrics.
Does not contain UI drawing or state machine logic.
"""

import math
from typing import List, Tuple, Any

# Define a coordinate type as a tuple of 3 floats (x, y, z)
Coord = Tuple[float, float, float]


def get_eye_landmarks(
    face_landmarks: Any,
    eye_indices: Tuple[int, ...],
    frame_width: int,
    frame_height: int
) -> List[Coord]:
    """
    Extracts eye landmarks from MediaPipe face landmarks and converts them to pixel coordinates.

    Args:
        face_landmarks: MediaPipe Face Mesh landmarks for a detected face.
        eye_indices: Tuple of indices defining the eye landmarks to extract.
        frame_width: Width of the camera frame in pixels.
        frame_height: Height of the camera frame in pixels.

    Returns:
        List of 3D coordinates (x, y, z) scaled to pixel dimensions.
    """
    coords: List[Coord] = []
    for index in eye_indices:
        landmark = face_landmarks.landmark[index]
        # Scale x, y to pixel coordinates, keep z as scaled depth
        px_x = landmark.x * frame_width
        px_y = landmark.y * frame_height
        px_z = landmark.z * frame_width  # scale z depth proportionally to width
        coords.append((px_x, px_y, px_z))
    return coords


def calculate_distance(p1: Coord, p2: Coord) -> float:
    """
    Calculates the 3D Euclidean distance between two points.

    Args:
        p1: Coordinates of first point (x, y, z).
        p2: Coordinates of second point (x, y, z).

    Returns:
        The Euclidean distance between the two points.
    """
    return math.sqrt(
        (p1[0] - p2[0]) ** 2 +
        (p1[1] - p2[1]) ** 2 +
        (p1[2] - p2[2]) ** 2
    )
