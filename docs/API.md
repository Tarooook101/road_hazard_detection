# API Documentation

Base URL: `http://localhost:8000`

## GET /health
Returns whether trained weights are loaded.
```json
{"status": "ok", "weights_path": "weights/yolov8n_best.pt", "weights_loaded": true}
```

## POST /predict/image
Multipart form upload, field name `file`. Returns JSON:
```json
{
  "alerts": [
    {"damage_type": "Pothole", "damage_code": "D40", "confidence": 0.87,
     "estimated_distance_m": 4.3, "severity": "High",
     "message": "Warning! Pothole ahead, approximately 4.3 meters."}
  ],
  "num_detections": 1,
  "annotated_image_path": "/tmp/xyz.jpg"
}
```

## POST /predict/video
Multipart form upload, field name `file` (mp4/avi/mov). Returns summary +
path to the annotated output video.

## POST /predict/webcam
Accepts one JPEG frame per call (field `file`). Intended to be called in a
loop by a client that owns the camera (browser `getUserMedia`, or the
Streamlit dashboard's Live Camera page) — a stateless REST endpoint can't
push a live stream itself.

## GET /download/{filename}
Retrieve any annotated output file by path.

If `/health` reports `weights_loaded: false`, the predict endpoints return
HTTP 503 with an explanatory message rather than silently returning
meaningless output.
