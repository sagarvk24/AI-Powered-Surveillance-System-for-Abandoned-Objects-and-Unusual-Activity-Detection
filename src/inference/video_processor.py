import cv2
import sys
import torch
from typing import Optional

from src.logger import logger
from src.exception import CustomException
from src.utils.geometry import parse_points
from src.utils.general import parse_class_list
from src.monitors.abandon_monitor import AbandonMonitor


class VideoProcessor:
    def __init__(
        self,
        video_path: str,
        monitor: AbandonMonitor,
        display: bool = False,
    ):
        self.video_path = video_path
        self.monitor = monitor
        self.display = display

    def run(self) -> None:
        try:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video: {self.video_path}")

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_idx = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                now_s = ts_ms / 1000.0 if ts_ms and ts_ms > 0 else frame_idx / max(1e-6, fps)

                vis = self.monitor.step(frame, now_s, frame_idx, show_display=self.display)

                if self.display:
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27 or key == ord("q"):
                        break

                frame_idx += 1

            cap.release()
            cv2.destroyAllWindows()

        except Exception as e:
            logger.error(f"Error in VideoProcessor: {e}")
            raise CustomException(e, sys)