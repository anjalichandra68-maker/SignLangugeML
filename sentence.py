"""
Real-Time Sign Language Sentence Builder & Visual Communication Interface
Designed specifically for Deaf and Mute/Speech-Impaired individuals.

Features:
- Live Hand Landmark Tracking & Prediction (MediaPipe + Trained Hybrid Deep Learning Model)
- Gesture Hold Detection & Auto-Commit for seamless word-by-word sentence formation
- Word Debouncing & Anti-Flicker Temporal Voting
- Eye Blink Command & Emergency Detection Integration (BlinkDetector)
- Large Visual Live Captions / Subtitle Bar (High-Contrast, Accessible UI)
- Quick Visual Controls (Clear, Backspace/Delete, Save/Export Transcript, Space)
- 100% Visual Interface (No Text-to-Speech / No Audio Dependencies)

Usage:
    python sentence.py
"""

import os
import sys
import time
from collections import deque, Counter
import cv2
import numpy as np
import tensorflow as tf
import joblib
import mediapipe as mp

# Add local path for imports
sys.path.insert(0, os.path.dirname(__file__))

from blink import BlinkDetector
from src.config import CAMERA_INDEX


# ═══════════════════════════════════════════════════════════════════════════════
#  Feature Extraction & Normalization (Matching Training Pipeline)
# ═══════════════════════════════════════════════════════════════════════════════
def extract_features(results):
    """
    Extract 126 raw features from MediaPipe hand results.
    Format: [left_hand_63 + right_hand_63]
    Each hand = 21 landmarks × 3 coords (x, y, z) in raw MediaPipe scale.
    """
    left_hand = np.zeros(63)
    right_hand = np.zeros(63)

    if results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            if idx >= len(results.multi_handedness):
                continue

            hand_label = results.multi_handedness[idx].classification[0].label
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            landmarks = np.array(landmarks)

            if hand_label == 'Left':
                left_hand = landmarks
            else:
                right_hand = landmarks

    return np.concatenate([left_hand, right_hand])


def normalize_hand_features(features_126):
    """
    Per-sample hand normalization (wrist subtraction + separate 2D and depth L2-norm).
    """
    result = features_126.copy().astype(np.float64)

    for start in [0, 63]:
        hand = result[start:start + 63].copy()
        if np.any(hand != 0):
            landmarks = hand.reshape(21, 3)
            wrist = landmarks[0].copy()
            landmarks = landmarks - wrist

            non_wrist = landmarks[1:]  # 20 landmarks

            # L2-normalize (x, y) 2D hand shape
            xy = non_wrist[:, :2].flatten()
            xy_norm = np.linalg.norm(xy)
            if xy_norm > 1e-6:
                non_wrist[:, :2] = non_wrist[:, :2] / xy_norm

            # L2-normalize depth z separately
            z = non_wrist[:, 2]
            z_norm = np.linalg.norm(z)
            if z_norm > 1e-6:
                non_wrist[:, 2] = z / z_norm
            else:
                non_wrist[:, 2] = 0.0

            landmarks[1:] = non_wrist
            result[start:start + 63] = landmarks.flatten()

    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  Sentence Builder Class
# ═══════════════════════════════════════════════════════════════════════════════
class SentenceBuilder:
    """Manages sentence construction, word committing, timing, and editing."""

    def __init__(self, hold_threshold=1.5, cooldown_threshold=0.8):
        self.words = []
        self.hold_threshold = hold_threshold          # seconds to hold a sign before commit (1.5s)
        self.cooldown_threshold = cooldown_threshold  # cooldown before same sign can be added again
        self.is_recording = True                      # Sentence building ON/OFF toggle
        
        self.candidate_sign = None
        self.candidate_start_time = None
        self.last_committed_sign = None
        self.last_commit_time = 0.0
        self.toast_message = "Sentence Building is ON. Press [O] to Pause/Resume."
        self.toast_time = time.time()
        self.toast_duration = 3.5

    def toggle_recording(self):
        self.is_recording = not self.is_recording
        if self.is_recording:
            self.set_toast("▶️ Sentence Recording: ON")
        else:
            self.candidate_sign = None
            self.candidate_start_time = None
            self.set_toast("⏸️ Sentence Recording: OFF (PAUSED)")
        return self.is_recording

    def set_toast(self, msg, duration=2.5):
        self.toast_message = msg
        self.toast_time = time.time()
        self.toast_duration = duration

    def get_toast(self):
        if time.time() - self.toast_time < self.toast_duration:
            return self.toast_message
        return None

    def update(self, current_sign, confidence, hand_detected):
        """
        Process current frame prediction and update word commit state.
        Returns: hold_progress (0.0 to 1.0)
        """
        if not self.is_recording:
            self.candidate_sign = None
            self.candidate_start_time = None
            return 0.0

        curr_time = time.time()

        if not hand_detected or not current_sign or confidence < 0.35:
            self.candidate_sign = None
            self.candidate_start_time = None
            return 0.0

        # If it's a new candidate sign
        if current_sign != self.candidate_sign:
            self.candidate_sign = current_sign
            self.candidate_start_time = curr_time
            return 0.0

        # Candidate is being held
        elapsed = curr_time - self.candidate_start_time
        progress = min(1.0, elapsed / self.hold_threshold)

        # Check if hold completed
        if progress >= 1.0:
            # Check cooldown against last committed sign to prevent spam
            if (current_sign != self.last_committed_sign) or (curr_time - self.last_commit_time > self.cooldown_threshold):
                self.commit_word(current_sign)
                self.last_committed_sign = current_sign
                self.last_commit_time = curr_time
                # Reset candidate so user must re-gesture or hold anew
                self.candidate_start_time = curr_time

        return progress

    def commit_word(self, word):
        word_formatted = word.strip().upper()
        self.words.append(word_formatted)
        self.set_toast(f"Word Added: +{word_formatted}")

    def delete_last_word(self):
        if self.words:
            removed = self.words.pop()
            self.set_toast(f"Removed: -{removed}")
            return removed
        self.set_toast("Sentence is already empty")
        return None

    def clear(self):
        if self.words:
            self.words.clear()
            self.candidate_sign = None
            self.candidate_start_time = None
            self.set_toast("Sentence Cleared")
        else:
            self.set_toast("Already empty")

    def get_sentence_text(self):
        if not self.words:
            return "..."
        return " ".join(self.words)

    def save_transcript(self, output_dir="outputs"):
        """Save current sentence and history to a text file."""
        if not self.words:
            self.set_toast("Nothing to save (empty sentence)")
            return None

        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, "saved_sentences.txt")
        sentence_str = self.get_sentence_text()
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

        with open(file_path, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {sentence_str}\n")

        self.set_toast("Saved to outputs/saved_sentences.txt")
        return file_path


# ═══════════════════════════════════════════════════════════════════════════════
#  UI Drawing Utilities
# ═══════════════════════════════════════════════════════════════════════════════
def draw_rounded_rect(img, pt1, pt2, color, thickness=1, r=10):
    """Draw a rectangle with rounded corners."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = min(r, abs(x2 - x1) // 2, abs(y2 - y1) // 2)

    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)


def draw_glass_panel(img, pt1, pt2, bg_color=(20, 20, 25), border_color=(70, 70, 80), alpha=0.75, radius=12):
    """Draw a semi-transparent glassmorphic panel with high contrast border."""
    overlay = img.copy()
    draw_rounded_rect(overlay, pt1, pt2, bg_color, thickness=-1, r=radius)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    draw_rounded_rect(img, pt1, pt2, border_color, thickness=2, r=radius)


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Application Execution
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "=" * 70)
    print("  🧏 SIGN LANGUAGE SENTENCE BUILDER (VISUAL ASSISTIVE SYSTEM)")
    print("     Built for Deaf & Mute Communication • 100% Visual Interface")
    print("=" * 70)
    print("  Controls:")
    print("    • [C]          -> Clear sentence")
    print("    • [BACKSPACE]  -> Delete last word")
    print("    • [S]          -> Save/Export sentence transcript to text file")
    print("    • [Q] or [ESC] -> Quit")
    print("=" * 70 + "\n")

    # Paths
    base_dir = os.path.dirname(__file__)
    model_path  = os.path.join(base_dir, 'models', 'saved', 'hybrid_model.h5')
    le_path     = os.path.join(base_dir, 'models', 'saved', 'label_encoder.pkl')
    scaler_path = os.path.join(base_dir, 'models', 'saved', 'scaler.pkl')

    if not os.path.exists(model_path):
        print(f"❌ Error: Model not found at {model_path}")
        return

    print("Loading models and preprocessors...")
    model = tf.keras.models.load_model(model_path)
    label_encoder = joblib.load(le_path)
    scaler = joblib.load(scaler_path)
    print(f"✅ Loaded model with {len(label_encoder.classes_)} sign vocabulary classes.")

    # MediaPipe Hands
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    # Blink Detector for emergency & assistive commands
    blink_detector = BlinkDetector()

    # Sentence & Smoothing Buffers
    builder = SentenceBuilder(hold_threshold=1.5, cooldown_threshold=0.8)
    pred_buffer = deque(maxlen=7)

    # Initialize Camera with fallbacks
    cap = None
    camera_indices = [CAMERA_INDEX] + [i for i in [0, 1, 2] if i != CAMERA_INDEX]
    for idx in camera_indices:
        print(f"Attempting camera on index {idx}...")
        temp_cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if temp_cap.isOpened():
            ret, test_frame = temp_cap.read()
            if ret and test_frame is not None:
                cap = temp_cap
                print(f"✅ Connected to camera index {idx} (DirectShow)")
                break
            temp_cap.release()

        temp_cap = cv2.VideoCapture(idx)
        if temp_cap.isOpened():
            ret, test_frame = temp_cap.read()
            if ret and test_frame is not None:
                cap = temp_cap
                print(f"✅ Connected to camera index {idx} (Default backend)")
                break
            temp_cap.release()

    if cap is None or not cap.isOpened():
        print("❌ Error: Could not open any webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time = time.time()
    fps = 0.0

    current_sign = ""
    current_conf = 0.0
    hold_progress = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Camera frame capture failed.")
            break

        # Flip horizontally for natural mirror feel
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ── 1. Process Blink Tracking ─────────────────────────────────────────
        ear, eye_status, current_cmd, total_blinks, long_blink = blink_detector.process(frame, rgb)

        # ── 2. Process Hand Tracking ──────────────────────────────────────────
        results = hands.process(rgb)
        hand_detected = results.multi_hand_landmarks is not None and len(results.multi_hand_landmarks) > 0

        # Draw hand landmarks
        if hand_detected:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 128), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(240, 240, 240), thickness=2)
                )

            # Feature extraction & prediction
            raw_features = extract_features(results)
            norm_features = normalize_hand_features(raw_features)
            features_2d = scaler.transform(norm_features.reshape(1, -1))
            preds = model.predict(features_2d, verbose=0)[0]

            best_idx = np.argmax(preds)
            best_conf = float(preds[best_idx])
            best_sign = label_encoder.classes_[best_idx]

            pred_buffer.append((best_sign, best_conf))

            # Majority voting smoothing
            signs = [s for s, _ in pred_buffer]
            most_common_sign, _ = Counter(signs).most_common(1)[0]
            avg_conf = np.mean([c for s, c in pred_buffer if s == most_common_sign])

            if avg_conf >= 0.20:
                current_sign = most_common_sign
                current_conf = avg_conf
            else:
                current_sign = ""
                current_conf = 0.0
        else:
            pred_buffer.clear()
            current_sign = ""
            current_conf = 0.0

        # ── 3. Update Sentence Construction State ─────────────────────────────
        hold_progress = builder.update(current_sign, current_conf, hand_detected)

        # ── 4. Calculate FPS ──────────────────────────────────────────────────
        curr_time = time.time()
        time_diff = curr_time - prev_time
        if time_diff > 0:
            fps = 1.0 / time_diff
        prev_time = curr_time

        # ══════════════════════════════════════════════════════════════════════
        #  VISUAL RENDERING (High-Contrast Accessibility HUD)
        # ══════════════════════════════════════════════════════════════════════

        # ── Top Left: Live Sign Badge & Hold Progress ────────────────────────
        panel_w = 420
        panel_h = 160
        draw_glass_panel(frame, (15, 15), (15 + panel_w, 15 + panel_h), bg_color=(15, 15, 20), border_color=(60, 60, 80))

        if hand_detected and current_sign:
            # Color coding by confidence
            if current_conf >= 0.60:
                accent_color = (0, 255, 0)      # Green
            elif current_conf >= 0.40:
                accent_color = (0, 220, 255)    # Yellow
            else:
                accent_color = (0, 140, 255)    # Orange

            cv2.putText(frame, "DETECTED SIGN", (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
            cv2.putText(frame, current_sign.upper(), (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.2, accent_color, 3)

            # Confidence bar
            conf_bar_w = 200
            conf_fill = int(conf_bar_w * current_conf)
            cv2.rectangle(frame, (30, 100), (30 + conf_bar_w, 110), (50, 50, 50), -1)
            cv2.rectangle(frame, (30, 100), (30 + conf_fill, 110), accent_color, -1)
            cv2.putText(frame, f"{int(current_conf * 100)}%", (30 + conf_bar_w + 10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

            # Hold Progress Bar or Paused Status
            hold_bar_w = 360
            if builder.is_recording:
                hold_fill = int(hold_bar_w * hold_progress)
                hold_color = (0, 255, 128) if hold_progress >= 0.9 else (255, 200, 0)
                cv2.putText(frame, f"Hold to Add (1.5s): {int(hold_progress * 100)}%", (30, 135),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                cv2.rectangle(frame, (30, 145), (30 + hold_bar_w, 155), (40, 40, 40), -1)
                if hold_fill > 0:
                    cv2.rectangle(frame, (30, 145), (30 + hold_fill, 155), hold_color, -1)
            else:
                cv2.putText(frame, "[REC OFF] Press [O] to Resume Adding", (30, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 180, 255), 1)
        else:
            rec_hint = "REC: ON" if builder.is_recording else "REC: OFF (Paused)"
            rec_hint_color = (0, 255, 128) if builder.is_recording else (120, 120, 180)
            cv2.putText(frame, "SIGN DETECTION", (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)
            cv2.putText(frame, "Show Hand Gesture", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}  •  {rec_hint}", (30, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.55, rec_hint_color, 1)

        # ── Top Right: Eye Blink & Emergency Status Panel ─────────────────────
        blink_w = 380
        blink_h = 160
        blink_x = w - blink_w - 15
        draw_glass_panel(frame, (blink_x, 15), (w - 15, 15 + blink_h), bg_color=(15, 15, 20), border_color=(60, 60, 80))

        eye_color = (0, 255, 0) if eye_status == "OPEN" else (0, 0, 255)
        cmd_color = (0, 255, 0) if current_cmd == "YES" else (0, 220, 255) if current_cmd == "AND" else (0, 0, 255) if current_cmd == "NO" else (0, 165, 255) if current_cmd == "HELP" else (220, 220, 220)

        cv2.putText(frame, "EYE BLINK COMMANDS", (blink_x + 20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
        cv2.putText(frame, f"Eye: {eye_status}", (blink_x + 20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, eye_color, 2)
        cv2.putText(frame, f"Blinks: {total_blinks}", (blink_x + 200, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
        cv2.putText(frame, f"Command: {current_cmd}", (blink_x + 20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.75, cmd_color, 2)
        cv2.putText(frame, f"EAR: {ear:.2f}", (blink_x + 260, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)

        # ── Center Notification Toast (if active) ────────────────────────────
        toast = builder.get_toast()
        if toast:
            toast_w = 540
            toast_h = 45
            toast_x = (w - toast_w) // 2
            toast_y = 185
            draw_glass_panel(frame, (toast_x, toast_y), (toast_x + toast_w, toast_y + toast_h),
                             bg_color=(30, 40, 60), border_color=(0, 200, 255), alpha=0.85, radius=8)
            cv2.putText(frame, toast, (toast_x + 20, toast_y + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # ── Emergency Visual Flashing Banner (if HELP active) ────────────────
        if current_cmd == "HELP":
            flash_color = (0, 0, 255) if int(time.time() * 3) % 2 == 0 else (0, 165, 255)
            draw_glass_panel(frame, (20, 240), (w - 20, 310), bg_color=(40, 10, 10), border_color=flash_color, alpha=0.9, radius=12)
            cv2.putText(frame, "🚨 EMERGENCY ALERT: HELP REQUESTED 🚨", (w // 2 - 380, 285),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, flash_color, 3)

        # ── Bottom Live Sentence Bar (Accessible Subtitle Panel) ─────────────
        sentence_h = 140
        sentence_y1 = h - sentence_h - 15
        sentence_y2 = h - 15
        draw_glass_panel(frame, (15, sentence_y1), (w - 15, sentence_y2),
                         bg_color=(10, 12, 18), border_color=(0, 200, 255), alpha=0.9, radius=14)

        # Header of Sentence Panel
        word_count = len(builder.words)
        if builder.is_recording:
            status_tag = "[REC: ON]"
            status_color = (0, 255, 128)
        else:
            status_tag = "[REC: PAUSED]"
            status_color = (100, 180, 255)

        cv2.putText(frame, f"💬 LIVE SENTENCE ({word_count} words)  {status_tag}", (30, sentence_y1 + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
        cv2.putText(frame, "[O] Toggle ON/OFF  |  [C] Clear  |  [Backspace] Del  |  [S] Save  |  [Q] Quit",
                    (w - 710, sentence_y1 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)

        # Display Constructed Sentence
        sentence_text = builder.get_sentence_text()
        
        # Text wrapping if sentence is long
        max_chars_per_line = 48
        if len(sentence_text) > max_chars_per_line:
            # Show last part of long sentence
            display_text = "..." + sentence_text[-(max_chars_per_line - 3):]
        else:
            display_text = sentence_text

        text_color = (255, 255, 255) if builder.words else (120, 120, 120)
        cv2.putText(frame, display_text, (30, sentence_y1 + 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.25, text_color, 3)

        # Show frame
        cv2.imshow('Sign Language Sentence Builder (Deaf & Mute Accessible)', frame)

        # ── 5. Keyboard Handling ──────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in [ord('q'), 27]:            # 'q' or ESC
            print("\nExiting Sign Language Sentence Builder...")
            break
        elif key in [ord('o'), ord('O'), ord('t'), ord('T'), ord('p'), ord('P')]:  # Toggle ON/OFF
            builder.toggle_recording()
        elif key in [ord('c'), ord('C')]:    # Clear
            builder.clear()
        elif key in [8, ord('b'), ord('B')]: # Backspace or 'b'
            builder.delete_last_word()
        elif key in [ord('s'), ord('S')]:    # Save transcript
            builder.save_transcript()
        elif key == 32:                      # Space bar manually commits word (if ON)
            if builder.is_recording and current_sign:
                builder.commit_word(current_sign)

    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    blink_detector.close()
    print("✅ System shutdown safely.\n")


if __name__ == "__main__":
    main()
