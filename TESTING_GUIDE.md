# 🧪 Web Interface Testing Guide

## Before Running the Web Server

### ✅ Pre-Flight Checklist

```bash
# 1. Check Python version (should be 3.8+)
python --version

# 2. Check virtual environment is active
# Windows:
echo %VIRTUAL_ENV%

# Mac/Linux:
echo $VIRTUAL_ENV

# 3. Check Flask is installed
pip show Flask

# 4. Check TensorFlow/Keras
python -c "import tensorflow as tf; print(f'TensorFlow: {tf.__version__}')"

# 5. Check OpenCV
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"

# 6. Check MediaPipe
python -c "import mediapipe as mp; print('MediaPipe: OK')"
```

---

## 🎬 Step-by-Step Testing

### Test 1: Model Loading

```bash
# Run this script
python -c "
import os
from src.preprocessing import DataPreprocessor
from src.models import get_model
import tensorflow as tf

print('Testing model loading...')

# Check if model exists
model_path = 'models/saved/hybrid_model.h5'
if os.path.exists(model_path):
    print(f'✓ Model found: {model_path}')
else:
    print(f'✗ Model NOT found: {model_path}')
    exit(1)

# Try loading model
try:
    model = tf.keras.models.load_model(model_path)
    print(f'✓ Model loaded successfully')
    print(f'  Input shape: {model.input_shape}')
    print(f'  Output shape: {model.output_shape}')
except Exception as e:
    print(f'✗ Failed to load model: {e}')
    exit(1)

# Check data
try:
    preprocessor = DataPreprocessor()
    class_names = preprocessor.get_class_names()
    print(f'✓ Loaded {len(class_names)} sign classes')
    print(f'  Signs: {class_names[:5]}...')
except Exception as e:
    print(f'✗ Failed to load data: {e}')
    exit(1)

print('✓ All pre-flight checks passed!')
"
```

### Test 2: Camera Access

```bash
# Run this script
python -c "
import cv2

print('Testing camera access...')

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('✗ Cannot open camera (camera may be blocked or in use)')
    exit(1)

# Try to read a frame
ret, frame = cap.read()
if ret:
    print(f'✓ Camera working')
    print(f'  Resolution: {frame.shape[1]}x{frame.shape[0]}')
else:
    print('✗ Camera opened but cannot read frames')
    cap.release()
    exit(1)

cap.release()
print('✓ Camera test passed!')
"
```

### Test 3: Flask Application

```bash
# Run this to start the server in test mode
python -c "
import sys
from app import app, init_model

print('Testing Flask application...')

# Test model initialization
if init_model():
    print('✓ Model initialized')
else:
    print('✗ Model loading failed')
    sys.exit(1)

# Test Flask app
try:
    with app.test_client() as client:
        # Test status endpoint
        response = client.get('/api/status')
        if response.status_code == 200:
            print('✓ /api/status endpoint works')
        else:
            print(f'✗ /api/status returned {response.status_code}')
        
        # Test config endpoint
        response = client.get('/api/config')
        if response.status_code == 200:
            data = response.get_json()
            print(f'✓ /api/config endpoint works')
            print(f'  Signs loaded: {data.get(\"total_signs\", 0)}')
        else:
            print(f'✗ /api/config returned {response.status_code}')

except Exception as e:
    print(f'✗ Flask test failed: {e}')
    sys.exit(1)

print('✓ Flask tests passed!')
"
```

### Test 4: Full Server Startup

```bash
# This is the actual command to run
python app.py
```

Expected output:
```
============================================================
Sign Language Detection - Web Server
============================================================
✓ 27 sign classes loaded

Starting server: http://localhost:5000
 * Running on http://0.0.0.0:5000
```

---

## 🌐 Browser Testing

Once server is running, test these in order:

### Test 1: Home Page Loads
1. Open: http://localhost:5000
2. Should see beautiful web interface
3. Check browser console (F12) for errors

### Test 2: Status Check
```javascript
// In browser console (F12):
fetch('/api/status')
  .then(r => r.json())
  .then(d => console.log(d))
```

Expected:
```json
{
  "camera_active": false,
  "model_loaded": true,
  "current_detections": [],
  "history_count": 0
}
```

### Test 3: Config Check
```javascript
// In browser console (F12):
fetch('/api/config')
  .then(r => r.json())
  .then(d => console.log(d))
```

Expected:
```json
{
  "confidence_threshold": 0.6,
  "signs": ["yes", "no", "hello", ...],
  "total_signs": 27
}
```

### Test 4: Start Camera
1. Click "Start Detection" button
2. Wait 2-3 seconds
3. Check browser console for errors
4. Should see "Live" status

### Test 5: Check Frame Updates
```javascript
// In browser console (F12):
setInterval(() => {
  fetch('/api/frame')
    .then(r => r.json())
    .then(d => console.log('Frame:', d.frame ? 'YES' : 'NO'))
}, 1000)
```

---

## 🔍 Debugging Tips

### Check Server Logs
```bash
# Terminal where Flask is running shows:
- API requests
- Model inference time
- Errors and warnings
- Frame processing info
```

### Enable Flask Debug Mode
```python
# In app.py, change:
app.run(debug=True)  # Shows detailed request info
```

### Check Browser Network
1. Open DevTools (F12)
2. Go to Network tab
3. Refresh page (F5)
4. Watch API calls:
   - `/` - HTML page
   - `/static/css/style.css` - Styling
   - `/static/js/main.js` - JavaScript
   - `/api/status` - API calls
   - `/api/frame` - Camera frames

### Monitor Performance
```python
# In app.py, add timing:
import time

start = time.time()
# ... your code ...
print(f"Detection took {time.time() - start:.3f}s")
```

---

## 🐛 Common Issues and Fixes

### Issue: "ModuleNotFoundError: No module named 'Flask'"

**Fix:**
```bash
pip install Flask
# If using requirements.txt:
pip install -r requirements.txt
```

### Issue: "Address already in use"

**Fix:**
```bash
# Find and kill the process using port 5000:
# Windows:
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# Mac/Linux:
lsof -i :5000
kill -9 <PID>

# OR change port in app.py:
app.run(port=5001)
```

### Issue: "Cannot open camera" or "No hands detected"

**Fix:**
```bash
# Test camera first:
python -c "
import cv2
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
print('Camera OK' if ret else 'Camera FAILED')
cap.release()
"
```

### Issue: "Model not found"

**Fix:**
```bash
# Check if model exists:
ls models/saved/
# Should see: best_model.h5, hybrid_model.h5, etc.

# If missing, retrain:
python recollect_and_retrain.py
```

### Issue: "TensorFlow cannot find GPU"

**Fix:**
```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
# If empty, GPU is not available, CPU will be used (slower)
```

### Issue: Very slow detection (1 FPS or less)

**Fix:**
```python
# In web_config.py:
DEFAULT_CONFIDENCE_THRESHOLD = 0.85  # Stricter = faster
FRAME_SKIP = 3  # Process every 3rd frame
```

---

## 📊 Performance Benchmarking

```python
# Add to app.py to measure inference time:

import time

def benchmark_inference():
    import numpy as np
    
    print("\n" + "="*60)
    print("PERFORMANCE BENCHMARK")
    print("="*60)
    
    # Generate dummy input
    dummy_input = np.random.rand(1, 126).astype('float32')
    
    # Warm up
    model.predict(dummy_input, verbose=0)
    
    # Benchmark
    times = []
    for _ in range(100):
        start = time.time()
        model.predict(dummy_input, verbose=0)
        times.append(time.time() - start)
    
    avg_time = np.mean(times) * 1000  # ms
    max_time = np.max(times) * 1000   # ms
    fps = 1000 / avg_time
    
    print(f"Average inference: {avg_time:.2f}ms")
    print(f"Max inference: {max_time:.2f}ms")
    print(f"Estimated FPS: {fps:.1f}")
    print("="*60 + "\n")

# Call in init_model():
benchmark_inference()
```

---

## ✅ Success Indicators

### ✓ Server Running
```
✓ Running on http://0.0.0.0:5000
```

### ✓ Model Loaded
```
✓ 27 sign classes loaded
```

### ✓ Browser Connected
- Status shows "Ready" or "Detecting"
- Web page displays properly
- No JavaScript errors (F12 console)

### ✓ Detection Working
- Camera feed visible
- "Current Detection" updates
- History shows detections
- Statistics updating

---

## 🎯 Final Test Sequence

1. **Run:** `python app.py`
2. **Wait:** 3 seconds for model to load
3. **Open:** http://localhost:5000
4. **Click:** "Start Detection"
5. **Show:** Hand gesture to camera
6. **See:** Sign appears in "Current Detection"
7. **Check:** History updates with detections
8. **Adjust:** Confidence threshold slider
9. **Try:** Different signs
10. **Stop:** Click "Stop Detection"

---

## 📝 Test Report Template

```
Date: _______________
Computer: ___________
Python Version: ______
TensorFlow Version: ___

Pre-flight Checks:
[ ] Python 3.8+
[ ] Flask installed
[ ] TensorFlow installed
[ ] OpenCV installed
[ ] MediaPipe installed
[ ] Model file exists
[ ] Camera works

Server Tests:
[ ] Server starts without errors
[ ] Model loads successfully
[ ] 27 sign classes loaded
[ ] Flask endpoints respond

Browser Tests:
[ ] Home page loads
[ ] /api/status works
[ ] /api/config works
[ ] Start Detection button works
[ ] Camera feed appears
[ ] Detection working
[ ] History updating
[ ] Statistics updating

Performance:
Frame Rate: _____ FPS
Inference Time: _____ ms
Model Size: _____ MB

Issues Found:
_________________________
_________________________

Overall: [PASS] [FAIL]
```

---

Good luck! 🤟
