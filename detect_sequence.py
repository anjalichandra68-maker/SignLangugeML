"""
Standalone launcher for Sign Sequence Detection
Detects multiple hand signs over 5-second window and builds sentences

Usage: python detect_sequence.py

🎯 ACCURACY FEATURES:
- 8-frame temporal voting for stable predictions
- Requires 65% confidence threshold 
- Minimum 1.2 second hold time per sign
- 5-second auto-resetting window
- Real-time debug mode (press D)

📊 What You'll See:
- Progress bar for 5-second window
- Current sign being held with confidence
- Live sentence building as you make signs
- Auto-reset and summary every 5 seconds
"""

import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.dirname(__file__))

from src.detect_sequence import detect_sequence
from src.config import HYBRID_MODEL_PATH

if __name__ == "__main__":
    print("\n" + "=" * 75)
    print("🚀 STARTING SIGN SEQUENCE DETECTOR (HIGH ACCURACY MODE)")
    print("   5-Second Window • Frame Voting • Sentence Building")
    print("=" * 75)
    
    # Check if model exists
    if not os.path.exists(HYBRID_MODEL_PATH):
        print(f"\n❌ ERROR: Model not found at {HYBRID_MODEL_PATH}")
        print("   Please train the model first using: python src/train.py")
        sys.exit(1)
    
    print(f"\n✅ Model: {HYBRID_MODEL_PATH}")
    print("   Starting camera...\n")
    
    try:
        detect_sequence(HYBRID_MODEL_PATH)
    except KeyboardInterrupt:
        print("\n\n⛔ Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("Cleanup complete.\n")
