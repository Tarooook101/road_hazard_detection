"""
FastAPI backend for the Smart Road Hazard Detection system.

Run:
    uvicorn api.main:app --reload --port 8000

Requires trained weights at WEIGHTS_PATH (see training/train_yolo.py).
"""
import os
import shutil
import tempfile
import sys

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inference.detector import RoadHazardDetector

WEIGHTS_PATH = os.environ.get("RHD_WEIGHTS", "weights/best.pt")

app = FastAPI(
    title="Smart Road Hazard Detection API",
    description="Detects potholes and road cracks (D00/D10/D20/D40) from RDD2022-trained models.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

_detector = None


def get_detector():
    global _detector
    if _detector is None:
        _detector = RoadHazardDetector(WEIGHTS_PATH)
    return _detector


@app.get("/health")
def health():
    weights_exist = os.path.exists(WEIGHTS_PATH)
    return {
        "status": "ok" if weights_exist else "degraded",
        "weights_path": WEIGHTS_PATH,
        "weights_loaded": weights_exist,
        "message": None if weights_exist else "No trained weights found yet -- run training first.",
    }


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    try:
        detector = get_detector()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    contents = await file.read()
    npimg = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    result = detector.detect_image(image)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        cv2.imwrite(tmp.name, result["annotated_image"])
        annotated_path = tmp.name

    return JSONResponse({
        "alerts": result["alerts"],
        "num_detections": len(result["alerts"]),
        "annotated_image_path": annotated_path,
        "inference_ms": result["inference_ms"],
    })


@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):
    try:
        detector = get_detector()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_in:
        shutil.copyfileobj(file.file, tmp_in)
        input_path = tmp_in.name

    output_path = input_path.replace(".mp4", "_annotated.mp4")
    result = detector.detect_video(input_path, output_path)

    total_alerts = sum(len(f["alerts"]) for f in result["detections_by_frame"])
    return JSONResponse({
        "total_frames": result["total_frames"],
        "frames_with_detections": len(result["detections_by_frame"]),
        "total_alerts": total_alerts,
        "annotated_video_path": output_path,
        "pothole_frames": result["pothole_frames"],
        "avg_processing_fps": result["avg_fps"],
    })


@app.post("/predict/webcam")
async def predict_webcam_frame(file: UploadFile = File(...)):
    """
    Accepts a single JPEG frame (sent repeatedly by a client-side webcam
    loop) and returns detections for that frame. True server-pushed live
    webcam access isn't possible over a stateless REST endpoint, so the
    client (browser/dashboard) captures frames and posts them here one at
    a time -- this endpoint does the real detection work per frame.
    """
    try:
        detector = get_detector()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    contents = await file.read()
    npimg = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode frame.")

    result = detector.detect_webcam_frame(frame)
    return JSONResponse({
        "alerts": result["alerts"],
        "num_detections": len(result["alerts"]),
        "inference_ms": result["inference_ms"],
    })


@app.get("/download/{filename:path}")
def download_file(filename: str):
    if not os.path.exists(filename):
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(filename)
