"""
Time-Series Sign Sequence Detection
Detects multiple hand signs over time and builds sentences
Timestamps 5-second window for sign detection
"""

import cv2
import numpy as np
import tensorflow as tf
from collections import deque
import time
import sys
import os

from .config import (
    SIGNS, SIGN_LABELS, CONFIDENCE_THRESHOLD,
    CAMERA_WIDTH, CAMERA_HEIGHT, DISPLAY_COLORS,
    HYBRID_MODEL_PATH, CAMERA_INDEX
)
from .data_collection import HandDetector
from .preprocessing import DataPreprocessor


class SignSequenceDetector:
    """Detect multiple signs over 5-second window and build sentences"""
    
    def __init__(self, model_path, preprocessor_path=None):
        self.model_path = model_path
        self.model = None
        self.detector = HandDetector()
        self.preprocessor = DataPreprocessor()
        
        # Sequence tracking with 5-second timestamp window
        self.TIME_WINDOW = 5.0  # 5 seconds
        self.sign_history = deque(maxlen=int(30 * self.TIME_WINDOW))  # 5 sec @ 30 FPS = 150 frames
        self.detected_sequence = []  # Final sequence of signs
        self.current_sign = None
        self.current_sign_start_time = None
        self.sign_hold_threshold = 1.2  # seconds - minimum hold time for accuracy
        
        # Prediction buffer for frame-level voting (temporal smoothing)
        self.frame_predictions = deque(maxlen=8)  # Vote across last 8 frames (~0.27 sec)
        self.confidence_threshold = 0.65  # HIGH threshold for accuracy
        self.min_frame_confidence = 0.55  # Minimum per-frame confidence
        self.smoothing_enabled = True
        
        # Timestamp tracking
        self.window_start_time = None
        self.sequence_start_time = None
        
        # Debug mode
        self.debug = False
        
        # Load model
        self.load_model()
        try:
            self.preprocessor.load_preprocessors()
        except:
            print("⚠️  Preprocessor not fitted - will normalize on the fly")
    
    def load_model(self):
        """Load trained model"""
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"✅ Model loaded: {self.model_path}")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def preprocess_features(self, features):
        """Preprocess features for prediction"""
        features = features.reshape(1, -1)
        
        if self.preprocessor and hasattr(self.preprocessor, 'scaler') and self.preprocessor.scaler:
            try:
                features = self.preprocessor.scaler.transform(features)
            except:
                pass
        
        # Handle 3D input if needed (for LSTM/Temporal models)
        if len(self.model.input_shape) == 3:
            n_timesteps = self.model.input_shape[1]
            expected_features = n_timesteps * self.model.input_shape[2]
            
            if features.shape[1] < expected_features:
                pad_size = expected_features - features.shape[1]
                features = np.pad(features, ((0, 0), (0, pad_size)), mode='constant')
            elif features.shape[1] > expected_features:
                features = features[:, :expected_features]
            
            features = features.reshape(-1, n_timesteps, self.model.input_shape[2])
        
        return features
    
    def predict(self, features):
        """Make prediction on features with confidence filtering"""
        features = self.preprocess_features(features)
        predictions = self.model.predict(features, verbose=0)
        
        class_idx = np.argmax(predictions[0])
        confidence = predictions[0][class_idx]
        
        # Store frame-level prediction for voting
        self.frame_predictions.append({
            'class_idx': class_idx,
            'confidence': confidence,
            'all_probs': predictions[0]
        })
        
        return class_idx, confidence, predictions[0]
    
    def get_smoothed_prediction(self):
        """
        Get smoothed prediction through temporal voting.
        Returns the most common sign across recent frames with confidence > threshold.
        More accurate than single-frame prediction.
        """
        if not self.frame_predictions:
            return None, 0.0
        
        # Filter frames by minimum confidence
        high_conf_frames = [
            fp for fp in self.frame_predictions 
            if fp['confidence'] >= self.min_frame_confidence
        ]
        
        if len(high_conf_frames) == 0:
            return None, 0.0
        
        # Majority voting on class indices
        class_votes = {}
        for fp in high_conf_frames:
            cls = fp['class_idx']
            class_votes[cls] = class_votes.get(cls, 0) + 1
        
        # Most voted class
        best_class = max(class_votes, key=class_votes.get)
        vote_count = class_votes[best_class]
        confidence = vote_count / len(high_conf_frames)  # Voting confidence
        
        # Also check if we have strong agreement on best class
        if confidence < 0.5:  # Less than 50% agreement
            return None, 0.0
        
        if self.debug:
            print(f"  [VOTE] Class {best_class}: {vote_count}/{len(high_conf_frames)} frames, conf={confidence:.2f}")
        
        return best_class, confidence
    
    def get_sign_name(self, class_idx):
        """Get sign name from class index"""
        try:
            if self.preprocessor and hasattr(self.preprocessor, 'label_encoder'):
                if self.preprocessor.label_encoder.classes_ is not None:
                    return self.preprocessor.label_encoder.inverse_transform([class_idx])[0]
        except:
            pass
        
        if class_idx < len(SIGN_LABELS):
            return SIGN_LABELS[class_idx]
        return f"Class_{class_idx}"
    
    def update_sequence(self, sign_name, confidence, current_time):
        """
        Update the sequence based on current sign prediction.
        Only add a sign to sequence when:
        1. Hand is held for at least sign_hold_threshold seconds
        2. Sign changes
        3. Confidence is above threshold
        """
        
        # Record in history with timestamp
        self.sign_history.append({
            'sign': sign_name,
            'confidence': confidence,
            'time': current_time
        })
        
        # Initialize current sign
        if self.current_sign is None:
            self.current_sign = sign_name
            self.current_sign_start_time = current_time
            return
        
        # Check if sign changed
        if sign_name != self.current_sign:
            hold_duration = current_time - self.current_sign_start_time
            
            # Only add if held long enough AND confidence was acceptable
            if hold_duration >= self.sign_hold_threshold:
                self.detected_sequence.append({
                    'sign': self.current_sign,
                    'duration': hold_duration,
                    'time': self.current_sign_start_time,
                    'timestamp': f"{self.current_sign_start_time:.1f}s"
                })
                if self.debug:
                    print(f"✅ Added: {self.current_sign} (held {hold_duration:.2f}s)")
            elif self.debug:
                print(f"❌ Skipped: {self.current_sign} (held only {hold_duration:.2f}s, need {self.sign_hold_threshold}s)")
            
            # Switch to new sign
            self.current_sign = sign_name
            self.current_sign_start_time = current_time
        
        # Check for very long holds (>10 seconds = likely user holding same sign)
        else:
            hold_duration = current_time - self.current_sign_start_time
            if hold_duration > 10:  # Reset after 10 seconds
                if hold_duration >= self.sign_hold_threshold:
                    self.detected_sequence.append({
                        'sign': self.current_sign,
                        'duration': hold_duration,
                        'time': self.current_sign_start_time,
                        'timestamp': f"{self.current_sign_start_time:.1f}s"
                    })
                self.current_sign = None
                self.current_sign_start_time = None
    
    def get_current_sentence(self):
        """Build current sentence from detected sequence"""
        if not self.detected_sequence:
            return ""
        
        signs = [s['sign'] for s in self.detected_sequence]
        return " → ".join(signs)  # Arrow separator for clarity
    
    def get_sequence_with_timestamps(self):
        """Get sequence with timestamps"""
        if not self.detected_sequence:
            return []
        
        result = []
        for item in self.detected_sequence:
            result.append(f"{item['sign']} ({item['duration']:.1f}s @ {item['timestamp']})")
        
        return result
    
    def clear_sequence(self):
        """Clear the detected sequence"""
        self.detected_sequence = []
        self.current_sign = None
        self.current_sign_start_time = None
    
    def reset_window(self):
        """Reset 5-second window"""
        self.sign_history.clear()
        self.window_start_time = None
    
    def draw_ui(self, frame, sign_name, confidence, hand_detected, fps, 
                current_time):
        """Draw UI with sequence information and 5-second timestamp"""
        h, w = frame.shape[:2]
        
        # Calculate time in window
        if self.window_start_time is None:
            self.window_start_time = current_time
        
        time_in_window = min(current_time - self.window_start_time, self.TIME_WINDOW)
        window_progress = time_in_window / self.TIME_WINDOW
        
        # ==================== HEADER ====================
        cv2.rectangle(frame, (0, 0), (w, 220), (40, 40, 40), -1)
        
        cv2.putText(frame, "SIGN SEQUENCE DETECTOR (5-SEC WINDOW)", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        
        # Hand status indicator
        if hand_detected:
            cv2.circle(frame, (w - 100, 25), 12, (0, 255, 0), -1)
            cv2.putText(frame, "HAND OK", (w - 85, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        else:
            cv2.circle(frame, (w - 100, 25), 12, (0, 0, 255), -1)
            cv2.putText(frame, "NO HAND", (w - 85, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        # Timeline bar (5-second window progress)
        bar_height = 25
        bar_y = 55
        cv2.rectangle(frame, (20, bar_y), (w - 20, bar_y + bar_height), (80, 80, 80), 2)
        
        progress_width = int((w - 40) * window_progress)
        color = (0, 200, 255) if window_progress < 1.0 else (0, 255, 100)
        cv2.rectangle(frame, (20, bar_y), (20 + progress_width, bar_y + bar_height), color, -1)
        
        cv2.putText(frame, f"Window: {time_in_window:.1f}s / {self.TIME_WINDOW:.1f}s", 
                   (30, bar_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Current sign being held
        if hand_detected and sign_name:
            hold_time = current_time - self.current_sign_start_time if self.current_sign_start_time else 0
            color = (0, 255, 0) if confidence >= 0.5 else (0, 255, 255)
            
            cv2.rectangle(frame, (15, 100), (w - 15, 170), color, 3)
            cv2.putText(frame, f"Current: {sign_name.upper()}", (30, 135),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)
            cv2.putText(frame, f"Hold: {hold_time:.2f}s | Confidence: {confidence*100:.0f}%",
                       (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        else:
            cv2.putText(frame, "Show your hand and hold a sign", (30, 135),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)
        
        # Built sentence (LARGE, at top center)
        sentence = self.get_current_sentence()
        if sentence:
            # Semi-transparent background for sentence
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 185), (w - 10, 220), (50, 50, 100), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            
            cv2.putText(frame, f"Sentence: {sentence}", (20, 210),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # ==================== FOOTER ====================
        cv2.rectangle(frame, (0, h - 60), (w, h), (40, 40, 40), -1)
        
        cv2.putText(frame, 
                   "Q=Quit | C=Clear | R=Reset | SPACE=Pause | FPS=" + f"{fps:.0f}",
                   (20, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        
        cv2.putText(frame,
                   f"Signs Detected: {len(self.detected_sequence)} | Total Samples: {len(self.sign_history)}",
                   (20, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)
        
        return frame
    
    def run(self):
        """Run real-time sequence detection"""
        print("\n" + "=" * 70)
        print("🎥 SIGN SEQUENCE DETECTION (5-SECOND WINDOW)")
        print("=" * 70)
        print("\n📋 INSTRUCTIONS (HIGH ACCURACY MODE):")
        print("  • Show your hand to camera steadily")
        print("  • Hold each sign for at least 1.2+ seconds")
        print("  • System uses 8-frame voting for accuracy")
        print("  • Requires 65%+ confidence per sign")
        print("  • All signs in 5-second window are displayed")
        print("\n⌨️  CONTROLS:")
        print("  Q - Quit application")
        print("  C - Clear current sentence")
        print("  R - Reset all signs & window")
        print("  SPACE - Pause/Resume detection")
        print("  D - Toggle debug mode")
        print("=" * 70 + "\n")
        
        cap = None
        for idx in [CAMERA_INDEX] + [i for i in [0, 1, 2] if i != CAMERA_INDEX]:
            temp_cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if temp_cap.isOpened():
                ret, test_frame = temp_cap.read()
                if ret and test_frame is not None:
                    cap = temp_cap
                    break
                temp_cap.release()
            temp_cap = cv2.VideoCapture(idx)
            if temp_cap.isOpened():
                ret, test_frame = temp_cap.read()
                if ret and test_frame is not None:
                    cap = temp_cap
                    break
                temp_cap.release()
        
        if cap is None or not cap.isOpened():
            print("❌ Cannot open camera. Please check your camera connection.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        paused = False
        prev_time = time.time()
        fps = 30
        frame_count = 0
        
        print("✅ Camera opened. Starting detection...\n")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)
                current_time = time.time()
                
                # Calculate FPS
                fps = 1 / (current_time - prev_time + 1e-6)
                prev_time = current_time
                
                if not paused:
                    # Extract landmarks
                    features, results, hand_detected = self.detector.extract_landmarks(frame)
                    frame = self.detector.draw_landmarks(frame, results)
                    
                    sign_name = None
                    confidence = 0.0
                    
                    if hand_detected and features is not None:
                        try:
                            # Make raw prediction to build voting buffer
                            class_idx, conf, probs = self.predict(features)
                            
                            # Get smoothed prediction (temporal voting across frames)
                            smoothed_class, vote_confidence = self.get_smoothed_prediction()
                            
                            if smoothed_class is not None and vote_confidence >= self.confidence_threshold:
                                sign_name = self.get_sign_name(smoothed_class)
                                confidence = vote_confidence
                                
                                # Update sequence with smoothed prediction
                                self.update_sequence(sign_name, confidence, current_time)
                            # else: not confident enough yet, wait for more frames
                            
                        except Exception as e:
                            print(f"⚠️  Prediction error: {e}")
                    else:
                        # No hand - finalize current sign
                        if self.current_sign and self.current_sign_start_time:
                            hold_duration = current_time - self.current_sign_start_time
                            if hold_duration >= self.sign_hold_threshold:
                                self.detected_sequence.append({
                                    'sign': self.current_sign,
                                    'duration': hold_duration,
                                    'time': self.current_sign_start_time,
                                    'timestamp': f"{self.current_sign_start_time:.1f}s"
                                })
                            self.current_sign = None
                            self.current_sign_start_time = None
                        self.frame_predictions.clear()  # Clear voting buffer when hand is lost
                else:
                    hand_detected = False
                    sign_name = None
                    confidence = 0.0
                
                # Draw UI
                frame = self.draw_ui(frame, sign_name if not paused else None, 
                                    confidence if not paused else 0, 
                                    hand_detected if not paused else False, 
                                    fps, current_time)
                
                if paused:
                    cv2.putText(frame, "PAUSED", (CAMERA_WIDTH // 2 - 80, 100),
                               cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
                
                cv2.imshow('Sign Sequence Detection (5-Second Window)', frame)
                frame_count += 1
                
                # Reset window every 5 seconds
                if self.window_start_time and (current_time - self.window_start_time) >= self.TIME_WINDOW:
                    print(f"\n⏱️  5-SECOND WINDOW COMPLETE!")
                    print(f"   Detected Sentence: {self.get_current_sentence()}")
                    for item in self.get_sequence_with_timestamps():
                        print(f"   • {item}")
                    self.reset_window()
                    # Auto-clear for next window
                    self.clear_sequence()
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    print("\n📝 Cleared sentence")
                    self.clear_sequence()
                elif key == ord('r'):
                    print("\n🔄 Reset all")
                    self.clear_sequence()
                    self.reset_window()
                elif key == ord(' '):
                    paused = not paused
                    print(f"\n⏸️  {'Paused' if paused else 'Resumed'}")
                elif key == ord('d'):
                    self.debug = not self.debug
                    print(f"\n🐛 Debug mode: {'ON' if self.debug else 'OFF'}")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.detector.hands.close()
            
            print("\n✅ Detection stopped")
            if self.detected_sequence:
                print(f"📊 Final sentence: {self.get_current_sentence()}")
            print("\n" + "=" * 70 + "\n")


def detect_sequence(model_path=None):
    """Utility function to run sequence detection"""
    if model_path is None:
        model_path = HYBRID_MODEL_PATH
    
    detector = SignSequenceDetector(model_path)
    detector.run()


if __name__ == "__main__":
    detect_sequence()
