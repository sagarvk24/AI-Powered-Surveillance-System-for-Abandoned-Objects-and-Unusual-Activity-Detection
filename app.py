import cv2
import torch
from typing import Optional
from pydantic import BaseModel, Field
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import StreamingResponse, JSONResponse

import os
import tempfile

from src.logger import logger
from src.exception import CustomException
from src.utils.general import parse_class_list
from src.monitors.abandon_monitor import AbandonMonitor

app = FastAPI(title="AI Surveillance Streaming API")


class VideoStreamRequest(BaseModel):
    video_path: str = Field(..., description="Path to the input video file")
    yolo_model: Optional[str] = Field(
        default="configs\yolov5lu.pt", description="YOLO model weights file"
    )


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
        det_conf=0.5,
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
        grace_seconds=0.5,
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


@app.post("/stream-video")
async def stream_video(
    file: UploadFile = File(...), yolo_model: str = Form("yolov5lu.pt")
):
    """
    Accepts uploaded video + optional YOLO model, streams processed frames with metadata.
    """

    # save uploaded file temporarily
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".avi") as tmp:
            temp_path = tmp.name
            content = await file.read()
            tmp.write(content)

        monitor = get_monitor(yolo_model)

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            return JSONResponse({"error": "Could not open video"}, status_code=400)

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx = 0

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
