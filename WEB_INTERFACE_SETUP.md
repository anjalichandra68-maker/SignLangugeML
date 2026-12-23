# 🤟 Sign Language Detection - Web Interface Setup Guide

## Overview
This is a modern web-based interface for real-time sign language detection. It provides:
- **Live camera feed** with real-time detection
- **Detection history** with confidence scores
- **Statistics dashboard** showing detected signs
- **Configurable confidence threshold**
- **Responsive design** (works on desktop and mobile)

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Web Browser (Frontend)                    │
│  HTML/CSS/JavaScript - Modern UI with live updates          │
└─────────────────────┬───────────────────────────────────────┘
                      │ HTTP/REST API
                      ↓
┌─────────────────────────────────────────────────────────────┐
│          Flask Backend Server (app.py)                       │
│  - Routes & API endpoints                                   │
│  - WebSocket for real-time updates                         │
│  - Camera access via OpenCV                                │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ↓
┌─────────────────────────────────────────────────────────────┐
│            ML Model (Your Trained LSTM)                      │
│  - Sign detection inference                                │
│  - Confidence scoring                                       │
│  - Hand landmark extraction (MediaPipe)                    │
└─────────────────────────────────────────────────────────────┘
```

## Setup Instructions

### 1. Install Additional Dependencies

```bash
# Activate your virtual environment first
pip install Flask>=3.0.0 Flask-CORS>=4.0.0 python-dotenv>=1.0.0

# Or install from updated requirements.txt
pip install -r requirements.txt
```

### 2. Verify Model Files

Make sure your trained model exists:
```
models/saved/hybrid_model.h5  (or best_model.h5)
data/collected_signs/all_27_signs_data.json
```

### 3. Start the Server

```bash
python app.py
```

You should see:
```
============================================================
Sign Language Detection - Web Server
============================================================
✓ 27 sign classes loaded

Starting server: http://localhost:5000
```

### 4. Open in Browser

- **Local Access**: Visit `http://localhost:5000`
- **Network Access**: Visit `http://your-pc-ip:5000` (e.g., `http://192.168.1.100:5000`)

## Features

### 📹 Live Camera Feed
- Real-time video stream from your webcam
- Hand landmark visualization (green dots)
- Frame rate display

### 🎯 Current Detection
- Displays the currently detected sign
- Shows confidence score (0-100%)
- Updates in real-time

### 📊 Statistics
- Total detections count
- Unique signs detected
- Top 10 most detected signs with counts

### ⚙️ Configuration Panel
- **Confidence Threshold Slider**: Adjust detection sensitivity
  - Lower (30%): More detections, some false positives
  - Higher (99%): Fewer detections, higher accuracy
- Clear detection history button

### 📜 Detection History
- Last 50 detections in chronological order
- Shows sign name, confidence, and timestamp
- Auto-updates as new detections happen

## API Endpoints

### Status & Control
```
GET  /api/status              - Get current server status
POST /api/start-camera        - Start detection
POST /api/stop-camera         - Stop detection
```

### Data
```
GET /api/frame                - Get current camera frame (base64)
GET /api/detections           - Get current and historical detections
GET /api/stats                - Get detection statistics
```

### Configuration
```
GET  /api/config              - Get current config
POST /api/config              - Update config (e.g., confidence_threshold)
POST /api/clear-history       - Clear detection history
```

## Performance Tips

### Optimize for Smooth Detection:

1. **Adjust Confidence Threshold**
   - Set to 70-80% for balanced accuracy vs. speed
   - Too low (30-50%) = slower, more false positives
   - Too high (95%+) = very strict, might miss real signs

2. **Frame Processing**
   - System processes every 2nd frame by default (improves speed)
   - Modify in `app.py` line ~190 if needed

3. **Model Selection**
   - Uses `hybrid_model.h5` by default
   - Falls back to `best_model.h5` if not found
   - Ensure your best model is in `models/saved/`

4. **Hardware**
   - GPU: Much faster inference (10-15 FPS possible)
   - CPU: Slower but works (5-10 FPS)
   - Ensure GPU is enabled in TensorFlow:
     ```python
     import tensorflow as tf
     print(tf.config.list_physical_devices('GPU'))
     ```

## Troubleshooting

### Camera Not Working
```python
# Test camera in terminal:
python -c "import cv2; cap = cv2.VideoCapture(0); print(cap.isOpened())"
# Should print: True
```

### Model Not Loading
```
✗ No model found at models/saved/hybrid_model.h5
```
**Solution**: Train a new model or ensure the model file exists

### Port Already in Use
```bash
# Change port in app.py (last line):
app.run(port=5001)  # Use 5001 instead of 5000
```

### Slow Detection
- Lower the confidence threshold
- Ensure GPU is available
- Close other browser tabs
- Check system CPU/memory usage

### "No hands detected"
- Ensure good lighting
- Keep hands in view of camera
- Hand must be clearly visible (not partially out of frame)
- Check MediaPipe min_detection_confidence (line 35 in app.py)

## File Structure

```
SignLanguageML/
├── app.py                          # Flask server (main entry point)
├── templates/
│   └── index.html                  # Web interface UI
├── static/
│   ├── css/
│   │   └── style.css               # Styling and themes
│   └── js/
│       └── main.js                 # Frontend logic & API calls
├── src/                            # Your existing ML code
│   ├── models.py
│   ├── preprocessing.py
│   ├── config.py
│   └── ...
├── models/
│   └── saved/
│       ├── hybrid_model.h5
│       └── best_model.h5
└── data/
    └── collected_signs/
        └── all_27_signs_data.json
```

## Development Notes

### Running in Debug Mode
```python
# In app.py, change last line:
app.run(debug=True, host='0.0.0.0', port=5000)
```

### Accessing from Mobile
1. Find your PC's local IP: `ipconfig` (Windows) or `ifconfig` (Mac/Linux)
2. Connect mobile to same WiFi network
3. Visit: `http://your-pc-ip:5000` on mobile browser

### Deploying to Production
Consider these for production:
- Use Gunicorn: `pip install gunicorn`
- Run: `gunicorn -w 4 -b 0.0.0.0:5000 app:app`
- Use HTTPS/SSL certificate
- Set `debug=False`
- Use environment variables for config

## Next Steps

✅ **Web Interface Setup Complete!**

Now you can:
1. Train more sign data using `collect_missing_signs.py`
2. Improve model accuracy in `src/train.py`
3. Add more features to the web interface
4. Deploy to a server (AWS, Heroku, etc.)

## Support

For issues:
1. Check the troubleshooting section above
2. Verify model and data files exist
3. Check browser console (F12) for JavaScript errors
4. Check server terminal for Python errors

---

**Enjoy using the Sign Language Detection Web Interface! 🤟**
