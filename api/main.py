import os
import cv2
import torch
import base64
import tempfile
from typing import Optional
from pydantic import BaseModel, Field
from fastapi.responses import JSONResponse
from fastapi import FastAPI, UploadFile, File, Form


from src.logger import logger
from src.exception import CustomException
from api.schemas import VideoStreamRequest
from src.utils.general import parse_class_list
from src.monitors.abandon_monitor import AbandonMonitor
from fastapi.responses import StreamingResponse, JSONResponse

app = FastAPI(title="AI Surveillance Streaming API")


OUTPUT_DIR = "outputs"


def get_monitor(yolo_model: str, out_dir: str = "outputs"):
    """
    Factory to create AbandonMonitor with default params.
    """
    monitor = AbandonMonitor(
        yolo_weights=yolo_model,
        device="cuda" if torch.cuda.is_available() else "cpu",
        out_dir=out_dir,
        person_cls=0,
        luggage_classes=parse_class_list("24,25,26,28,73"),
        det_conf=0.45,
        iou_match_thresh=0.3,
        resize_factor=1.0,
        abandon_seconds=5,
        sim_thresh=0.75,
        snapshot_cooldown=10.0,
        clip_model_name="ViT-B-32",
        clip_ckpt="laion2b_s34b_b79k",
        owner_dist_frac=0.12,
        stationary_seconds=4,
        stationary_speed_pxps=7,
        grace_seconds=0.45,
        smooth_alpha=0.7,
        min_stable_frames=8,
        jitter_px=6.0,
        run_frac=0.12,
        run_min=1.0,
        movement_cooldown=3.0,
        debug_overlay=True,
        roi_pts=[],
        loiter_sec=45.0,
        trip_a=None,
        trip_b=None,
        allow_dir="any",
        err_win=1.5,
        err_var=0.20,
    )
    return monitor


alert_frames = []
monitor = get_monitor(r"yolov5lu.pt")


@app.post("/stream-video")
async def stream_video(file: UploadFile = File(...)):
    """
    Accepts uploaded video + optional YOLO model, streams processed frames with metadata.
    """

    # save uploaded file temporarily
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".avi") as tmp:
            temp_path = tmp.name
            content = await file.read()
            tmp.write(content)
            
        
        #Remove older results from the output directory
        for outImg in os.listdir(OUTPUT_DIR):
            path = os.path.join(OUTPUT_DIR, outImg)
            if os.path.exists(path=path):
                os.remove(path)
        
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # monitor = get_monitor(yolo_model)

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            return JSONResponse({"error": "Could not open video"}, status_code=400)

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx = 0

        global alert_frames
        alert_frames = []

        def generate():
            nonlocal frame_idx
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                now_s = (
                    ts_ms / 1000.0
                    if ts_ms and ts_ms > 0
                    else frame_idx / max(1e-6, fps)
                )

                result = monitor.step_stream(frame, now_s, frame_idx)
                if result is None:
                    continue

                jpeg_bytes, metadata = result

                # if alert detected → store frame
                if metadata["alert"]:
                    alert_frames.append(jpeg_bytes)

                # Multipart streaming (frame + metadata in headers)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"X-Metadata: {metadata}\r\n\r\n".encode()
                    + jpeg_bytes
                    + b"\r\n"
                )

                frame_idx += 1

            cap.release()
            os.remove(temp_path)

        return StreamingResponse(
            generate(), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    except Exception as e:
        logger.error(f"Error in /stream-video: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/alerts")
async def get_alerts():
    """
    Return all alert images from outputs folder (base64 encoded).
    """
    try:
        if not os.path.exists(OUTPUT_DIR):
            return {"images": []}

        image_files = [
            f
            for f in os.listdir(OUTPUT_DIR)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".svg", ".tif"))
        ]

        images = []
        for img_file in image_files:
            img_path = os.path.join(OUTPUT_DIR, img_file)
            with open(img_path, "rb") as f:
                img_bytes = f.read()
                img_b64 = base64.b64encode(img_bytes).decode("utf-8")
                images.append({"filename": img_file, "data": img_b64})

        return {"images": images}

    except Exception as e:
        logger.error(f"Error in /alerts: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)
