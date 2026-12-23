"""
Mathematical functions for calculating the Eye Aspect Ratio (EAR).
Contains no UI, drawing, or IO dependencies.
"""

from typing import List
from .eye_utils import calculate_distance, Coord


def calculate_ear(eye_landmarks: List[Coord]) -> float:
    """
    Calculates the Eye Aspect Ratio (EAR) for a single eye given its 6 landmarks.
    
    The landmarks must be ordered as follows:
    - Index 0: Outer corner of the eye (p1)
    - Index 1: Upper-left eyelid landmark (p2)
    - Index 2: Upper-right eyelid landmark (p3)
    - Index 3: Inner corner of the eye (p4)
    - Index 4: Lower-right eyelid landmark (p5)
    - Index 5: Lower-left eyelid landmark (p6)

    Formula:
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2.0 * ||p1 - p4||)
    """
    if len(eye_landmarks) < 6:
        return 0.0

    p1 = eye_landmarks[0]
    p2 = eye_landmarks[1]
    p3 = eye_landmarks[2]
    p4 = eye_landmarks[3]
    p5 = eye_landmarks[4]
    p6 = eye_landmarks[5]

    # Calculate vertical distances
    d_v1 = calculate_distance(p2, p6)
    d_v2 = calculate_distance(p3, p5)

    # Calculate horizontal distance
    d_h = calculate_distance(p1, p4)

    if d_h < 1e-6:
        return 0.0

    ear = (d_v1 + d_v2) / (2.0 * d_h)
    return ear


def calculate_average_ear(left_eye_landmarks: List[Coord], right_eye_landmarks: List[Coord]) -> float:
    """
    Calculates the average Eye Aspect Ratio (EAR) of both eyes.

    Args:
        left_eye_landmarks: The 6 landmark coordinates for the left eye.
        right_eye_landmarks: The 6 landmark coordinates for the right eye.

    Returns:
        The average EAR of both eyes.
    """
    left_ear = calculate_ear(left_eye_landmarks)
    right_ear = calculate_ear(right_eye_landmarks)
    return (left_ear + right_ear) / 2.0
