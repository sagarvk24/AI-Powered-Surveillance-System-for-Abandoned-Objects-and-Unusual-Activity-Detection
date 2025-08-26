import os
import cv2
import sys
import csv
import uuid
import math
import torch
import numpy as np
from typing import List, Tuple, Dict, Optional

from ultralytics import YOLO

from src.utils.general import (
    sec_to_hhmmss,
    iou_xyxy,
    center_xyxy,
    l2,
    ema_bbox,
)
from src.utils.geometry import (
    point_in_poly,
    seg_side,
    dir_okay,
    heading_variance,
)
from src.reid.clip_reid import CLIPReID
from src.logger import logger
from src.exception import CustomException


class AbandonMonitor:
    def __init__(
        self,
        yolo_weights: str,
        device: str,
        out_dir: str,
        person_cls: int,
        luggage_classes: List[int],
        det_conf: float,
        iou_match_thresh: float,
        resize_factor: float,
        abandon_seconds: float,
        sim_thresh: float,
        snapshot_cooldown: float,
        clip_model_name: str,
        clip_ckpt: str,
        owner_dist_frac: float,
        stationary_seconds: float,
        stationary_speed_pxps: float,
        grace_seconds: float,
        smooth_alpha: float,
        min_stable_frames: int,
        jitter_px: float,
        run_frac: float,
        run_min: float,
        movement_cooldown: float,
        debug_overlay: bool,
        roi_pts: List[Tuple[float, float]],
        loiter_sec: float,
        trip_a: Optional[Tuple[float, float]],
        trip_b: Optional[Tuple[float, float]],
        allow_dir: str,
        err_win: float,
        err_var: float,
    ):
        try:
            self.model = YOLO(yolo_weights)
            self.device = (
                device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
            )
            self.person_cls = person_cls
            self.luggage_classes = set(luggage_classes)
            self.det_conf = det_conf
            self.iou_match_thresh = iou_match_thresh
            self.resize = resize_factor

            # timers/logic
            self.abandon_s = abandon_seconds
            self.sim_thresh = sim_thresh
            self.cooldown = snapshot_cooldown
            self.owner_dist_frac = owner_dist_frac
            self.stationary_seconds = stationary_seconds
            self.stationary_speed_pxps = stationary_speed_pxps
            self.grace_seconds = grace_seconds

            # anti-jitter
            self.smooth_alpha = float(np.clip(smooth_alpha, 0.0, 1.0))
            self.min_stable_frames = max(0, int(min_stable_frames))
            self.jitter_px = max(0.0, float(jitter_px))

            # movement tag
            self.run_frac = run_frac
            self.run_min = run_min
            self.movement_cooldown = movement_cooldown
            self.debug_overlay = debug_overlay

            # outputs
            self.out_dir = out_dir
            os.makedirs(out_dir, exist_ok=True)
            self.log_abandon_path = os.path.join(out_dir, "abandoned_log.csv")
            self.log_move_path = os.path.join(out_dir, "movement_log.csv")
            self._init_logs()

            # reid
            self.reid = CLIPReID(
                self.device, model_name=clip_model_name, ckpt=clip_ckpt
            )

            # state
            self.persons: Dict[str, dict] = {}
            self.luggage: Dict[str, dict] = {}
            self.last_snapshot_time: Dict[str, float] = {}
            self.person_event_last: Dict[Tuple[str, str], float] = {}

            # unusual movements config + state
            self.roi = roi_pts
            self.loiter_sec = loiter_sec
            self.trip_a = trip_a
            self.trip_b = trip_b
            self.allow_dir = allow_dir
            self.err_win = err_win
            self.err_var = err_var

            self.person_loiter_since: Dict[str, Optional[float]] = {}
            self.person_last_side: Dict[str, Optional[float]] = {}

        except Exception as e:
            logger.error(f"Error initializing AbandonMonitor: {e}")
            raise CustomException(e, sys)

    # ---------------- LOGGING ----------------
    def _init_logs(self) -> None:
        if not os.path.exists(self.log_abandon_path):
            with open(self.log_abandon_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "timestamp_s",
                        "timestamp_hhmmss",
                        "frame_idx",
                        "luggage_id",
                        "bbox_x1",
                        "bbox_y1",
                        "bbox_x2",
                        "bbox_y2",
                        "img_path",
                    ]
                )
        if not os.path.exists(self.log_move_path):
            with open(self.log_move_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "timestamp_s",
                        "timestamp_hhmmss",
                        "frame_idx",
                        "person_id",
                        "event",
                        "speed_pxps",
                    ]
                )

    def _log_abandon(
        self, ts_s: float, frame_idx: int, lug_id: str, bbox: List[float], img_path: str
    ) -> None:
        with open(self.log_abandon_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    f"{ts_s:.3f}",
                    sec_to_hhmmss(ts_s),
                    int(frame_idx),
                    lug_id,
                    int(bbox[0]),
                    int(bbox[1]),
                    int(bbox[2]),
                    int(bbox[3]),
                    img_path,
                ]
            )

    def _log_movement(
        self, ts_s: float, frame_idx: int, person_id: str, event: str, speed_pxps: float
    ) -> None:
        with open(self.log_move_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    f"{ts_s:.3f}",
                    sec_to_hhmmss(ts_s),
                    int(frame_idx),
                    person_id,
                    event,
                    f"{speed_pxps:.2f}",
                ]
            )

    # ---------------- PERSON TRACKING ----------------
    def _match_persons(self, feats: np.ndarray) -> List[str]:
        matched_ids = []
        for i in range(feats.shape[0]):
            f = feats[i : i + 1]
            best_id, best_sim = None, -1.0
            for pid, pdata in self.persons.items():
                sim = float(np.dot(f, pdata["feat"].T))
                if sim > best_sim:
                    best_sim, best_id = sim, pid
            if best_sim >= self.sim_thresh:
                matched_ids.append(best_id)
            else:
                matched_ids.append(str(uuid.uuid4()))
        return matched_ids

    def _update_persons(
        self, boxes: List[List[float]], feats: np.ndarray, now_s: float
    ) -> None:
        ids = self._match_persons(feats)
        new_persons = {}
        for pid, b, f in zip(ids, boxes, feats):
            cx, cy = center_xyxy(b)
            prev = self.persons.get(pid, {})
            pos_hist = prev.get("pos_hist", [])
            pos_hist.append((now_s, (cx, cy)))
            if len(pos_hist) > 90:
                pos_hist = pos_hist[-90:]
            new_persons[pid] = {
                "bbox": b,
                "feat": f.reshape(1, -1),
                "last": now_s,
                "pos_hist": pos_hist,
            }
        self.persons = new_persons

    def _median_speed(
        self, pos_hist: List[Tuple[float, Tuple[float, float]]], window_s: float = 1.0
    ) -> float:
        if not pos_hist or len(pos_hist) < 2:
            return 0.0
        t_end = pos_hist[-1][0]
        pts = [p for p in pos_hist if p[0] >= t_end - window_s]
        if len(pts) < 2:
            pts = pos_hist[-5:]
        ds = []
        for (t0, (x0, y0)), (t1, (x1, y1)) in zip(pts[:-1], pts[1:]):
            dt = max(1e-6, t1 - t0)
            ds.append(math.hypot(x1 - x0, y1 - y0) / dt)
        if not ds:
            return 0.0
        ds.sort()
        return ds[len(ds) // 2]

    # ---------------- LUGGAGE TRACKING ----------------
    def _update_luggage(
        self, boxes: List[List[float]], now_s: float, frame_diag: float
    ) -> None:
        new = {}
        taken = set()

        for b in boxes:
            best_iou, best_key = 0.0, None
            for k, ld in self.luggage.items():
                if k in taken:
                    continue
                i = iou_xyxy(b, ld["raw_bbox"])
                if i > best_iou:
                    best_iou, best_key = i, k

            def owner_near(center_xy):
                max_dist = self.owner_dist_frac * frame_diag
                for pdata in self.persons.values():
                    pc = center_xyxy(pdata["bbox"])
                    if (
                        l2(pc, center_xy) <= max_dist
                        or iou_xyxy(pdata["bbox"], b) >= self.iou_match_thresh
                    ):
                        return True
                return False

            if best_iou > self.iou_match_thresh and best_key not in taken:
                taken.add(best_key)
                prev = self.luggage[best_key]

                sm_bbox = ema_bbox(prev.get("smoothed_bbox"), b, self.smooth_alpha)
                sm_center = center_xyxy(sm_bbox)
                prev_center = prev.get("smoothed_center")
                jump = 0.0 if prev_center is None else l2(prev_center, sm_center)

                stable_frames = prev.get("stable_frames", 0)
                if jump <= self.jitter_px:
                    stable_frames += 1
                else:
                    stable_frames = max(0, stable_frames - 1)

                near = owner_near(sm_center)
                cand_prev = prev.get("candidate_unattended_since")
                if near:
                    candidate_unattended_since = None
                    abandoned_since = None
                else:
                    if stable_frames >= self.min_stable_frames:
                        candidate_unattended_since = cand_prev or now_s
                        abandoned_since = prev.get("abandoned_since")
                        if (now_s - candidate_unattended_since) >= self.grace_seconds:
                            abandoned_since = abandoned_since or now_s
                    else:
                        candidate_unattended_since = None
                        abandoned_since = None

                pos_hist = prev.get("pos_hist", [])
                pos_hist.append((now_s, sm_center))
                if len(pos_hist) > 120:
                    pos_hist = pos_hist[-120:]
                spd = self._median_speed(pos_hist, window_s=1.0)
                stationary_since = prev.get("stationary_since")
                if spd < self.stationary_speed_pxps:
                    stationary_since = stationary_since or now_s
                else:
                    stationary_since = None

                ever_moved = prev.get("ever_moved", False)
                if len(pos_hist) >= 5:
                    (x0, y0) = pos_hist[0][1]
                    (xk, yk) = pos_hist[-1][1]
                    if abs(xk - x0) + abs(yk - y0) > 1.0:
                        ever_moved = True

                new[best_key] = {
                    "raw_bbox": b,
                    "smoothed_bbox": sm_bbox,
                    "smoothed_center": sm_center,
                    "stable_frames": stable_frames,
                    "candidate_unattended_since": candidate_unattended_since,
                    "abandoned_since": abandoned_since,
                    "pos_hist": pos_hist,
                    "stationary_since": stationary_since,
                    "ever_moved": ever_moved,
                    "last": now_s,
                }

            else:
                sm_bbox = list(b)
                sm_center = center_xyxy(sm_bbox)
                new_id = str(uuid.uuid4())
                new[new_id] = {
                    "raw_bbox": b,
                    "smoothed_bbox": sm_bbox,
                    "smoothed_center": sm_center,
                    "stable_frames": 1,
                    "candidate_unattended_since": None,
                    "abandoned_since": None,
                    "pos_hist": [(now_s, sm_center)],
                    "stationary_since": None,
                    "ever_moved": False,
                    "last": now_s,
                }

        self.luggage = new

    def _save_snapshot(
        self, frame, lug_id: str, bbox: List[float], ts_s: float
    ) -> Optional[str]:
        last = self.last_snapshot_time.get(lug_id, -1e9)
        if ts_s - last < self.cooldown:
            return None
        self.last_snapshot_time[lug_id] = ts_s
        x1, y1, x2, y2 = [int(v) for v in bbox]
        vis = frame.copy()
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            vis,
            f"ABANDONED {sec_to_hhmmss(ts_s)}",
            (x1, max(0, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )
        name = f"abandoned_{sec_to_hhmmss(ts_s).replace(':','-')}_{lug_id[:8]}.jpg"
        path = os.path.join(self.out_dir, name)
        cv2.imwrite(path, vis)
        return path

    def step_stream(self, frame, now_s: float, frame_idx: int):
        """
        Process a frame and return encoded JPEG + metadata for FastAPI streaming.
        Includes alert flag if abnormal activity detected.
        """
        vis = self.step(frame, now_s, frame_idx, show_display=False)

        # encode frame
        ret, buffer = cv2.imencode(".jpg", vis)
        if not ret:
            return None

        # check if any alerts (abandoned objects OR unusual movement logs)
        alert_detected = False
        for lid, ld in self.luggage.items():
            stable_ok = ld.get("stable_frames", 0) >= self.min_stable_frames
            stationary_ok = (ld.get("stationary_since") is not None) and (
                now_s - ld["stationary_since"] >= self.stationary_seconds
            )
            unattended_ok = (ld.get("abandoned_since") is not None) and (
                now_s - ld["abandoned_since"] >= self.abandon_s
            )
            moved_ok = ld.get("ever_moved", False)
            if stable_ok and stationary_ok and unattended_ok and moved_ok:
                alert_detected = True
                break

        if not alert_detected:
            # check if any unusual movements
            for (_, event), last_time in self.person_event_last.items():
                if now_s - last_time < 1.0:  # recent unusual activity
                    alert_detected = True
                    break

        metadata = {
            "frame_idx": frame_idx,
            "timestamp_s": round(now_s, 3),
            "persons": len(self.persons),
            "luggage": len(self.luggage),
            "alert": alert_detected,
        }

        return buffer.tobytes(), metadata

    def step(self, frame, now_s: float, frame_idx: int, show_display: bool = False):
        try:
            h0, w0 = frame.shape[:2]
            if self.resize != 1.0:
                frame = cv2.resize(
                    frame, (int(w0 * self.resize), int(h0 * self.resize))
                )
            H, W = frame.shape[:2]
            frame_diag = math.hypot(W, H)

            # detection
            results = self.model(
                frame, verbose=False, device=self.device, conf=self.det_conf
            )[0]

            if results.boxes is None:
                persons = []
                luggage = []
            else:
                boxes_xyxy = results.boxes.xyxy.cpu().numpy()
                conf = results.boxes.conf.cpu().numpy()
                cls = results.boxes.cls.cpu().numpy().astype(int)

                persons = [
                    boxes_xyxy[i]
                    for i in range(len(cls))
                    if cls[i] == self.person_cls and conf[i] >= self.det_conf
                ]
                luggage = [
                    boxes_xyxy[i]
                    for i in range(len(cls))
                    if cls[i] in self.luggage_classes and conf[i] >= self.det_conf
                ]

            # persons (reid + update)
            feats = self.reid.extract(frame, persons)
            self._update_persons(persons, feats, now_s)

            # luggage update
            self._update_luggage(luggage, now_s, frame_diag)

            # ------------------- abandonment decisions -------------------
            for lid, ld in list(self.luggage.items()):
                stable_ok = ld.get("stable_frames", 0) >= self.min_stable_frames
                stationary_ok = (ld.get("stationary_since") is not None) and (
                    now_s - ld["stationary_since"] >= self.stationary_seconds
                )
                unattended_ok = (ld.get("abandoned_since") is not None) and (
                    now_s - ld["abandoned_since"] >= self.abandon_s
                )
                moved_ok = ld.get("ever_moved", False)
                if stable_ok and stationary_ok and unattended_ok and moved_ok:
                    img_path = self._save_snapshot(
                        frame, lid, ld["smoothed_bbox"], now_s
                    )
                    if img_path is not None:
                        rb = ld["smoothed_bbox"]
                        self._log_abandon(now_s, frame_idx, lid, rb, img_path)

            # ------------------- visualization -------------------
            vis = frame.copy()

            # draw luggage
            for lid, ld in self.luggage.items():
                x1, y1, x2, y2 = [
                    int(v) for v in ld.get("smoothed_bbox", ld["raw_bbox"])
                ]
                stable_ok = ld.get("stable_frames", 0) >= self.min_stable_frames
                st_t = (
                    0.0
                    if ld.get("stationary_since") is None
                    else now_s - ld["stationary_since"]
                )
                un_t = (
                    0.0
                    if ld.get("abandoned_since") is None
                    else now_s - ld["abandoned_since"]
                )
                stationary_ok = st_t >= self.stationary_seconds
                unattended_ok = un_t >= self.abandon_s
                moved_ok = bool(ld.get("ever_moved", False))
                abandoned = stable_ok and stationary_ok and unattended_ok and moved_ok

                color = (0, 0, 255) if abandoned else (255, 0, 0)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                tag = "Abandoned" if abandoned else "Luggage"
                cv2.putText(
                    vis,
                    tag,
                    (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

                if self.debug_overlay:
                    sf = ld.get("stable_frames", 0)
                    dbg = f"sf:{sf} st:{st_t:.1f}/{self.stationary_seconds:.0f} un:{un_t:.1f}/{self.abandon_s:.0f} mv:{int(moved_ok)}"
                    cv2.putText(
                        vis,
                        dbg,
                        (x1, max(0, y1 - 24)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 0),
                        2,
                    )

            # draw persons + RUNNING tag
            run_speed_thresh = self.run_frac * frame_diag
            for pid, pd in self.persons.items():
                x1, y1, x2, y2 = [int(v) for v in pd["bbox"]]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    vis,
                    "Person",
                    (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                spd = self._median_speed(
                    pd.get("pos_hist", []), window_s=max(0.5, self.run_min)
                )
                if spd > run_speed_thresh:
                    cv2.putText(
                        vis,
                        "RUNNING",
                        (x1, max(0, y1 - 24)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 165, 255),
                        2,
                    )
                    last = self.person_event_last.get((pid, "RUNNING"), -1e9)
                    if now_s - last >= self.movement_cooldown:
                        self.person_event_last[(pid, "RUNNING")] = now_s
                        self._log_movement(now_s, frame_idx, pid, "RUNNING", spd)

            # loitering
            for pid, pd in self.persons.items():
                c = center_xyxy(pd["bbox"])
                inside = point_in_poly(c, self.roi)
                prev_t0 = self.person_loiter_since.get(pid)
                if inside:
                    t0 = prev_t0 or now_s
                    self.person_loiter_since[pid] = t0
                    if (now_s - t0) >= self.loiter_sec:
                        last = self.person_event_last.get((pid, "LOITERING"), -1e9)
                        if now_s - last >= self.movement_cooldown:
                            self.person_event_last[(pid, "LOITERING")] = now_s
                            self._log_movement(now_s, frame_idx, pid, "LOITERING", 0.0)
                        cv2.putText(
                            vis,
                            "LOITERING",
                            (int(c[0]), int(c[1] - 28)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 165, 255),
                            2,
                        )
                else:
                    self.person_loiter_since[pid] = None

            # tripwire / wrong-way
            if self.trip_a is not None and self.trip_b is not None:
                a, b = self.trip_a, self.trip_b
                cv2.line(
                    vis,
                    (int(a[0]), int(a[1])),
                    (int(b[0]), int(b[1])),
                    (200, 200, 0),
                    2,
                )
                for pid, pd in self.persons.items():
                    c = center_xyxy(pd["bbox"])
                    s = seg_side(c, a, b)
                    prev_s = self.person_last_side.get(pid)
                    if prev_s is None:
                        self.person_last_side[pid] = s
                        continue
                    if s * prev_s < 0:
                        ph = pd.get("pos_hist", [])
                        if len(ph) >= 2:
                            prev_c = ph[-2][1]
                            if dir_okay(prev_c, c, self.allow_dir):
                                last = self.person_event_last.get(
                                    (pid, "WRONG_WAY"), -1e9
                                )
                                if now_s - last >= self.movement_cooldown:
                                    self.person_event_last[(pid, "WRONG_WAY")] = now_s
                                    self._log_movement(
                                        now_s, frame_idx, pid, "WRONG_WAY", 0.0
                                    )
                                cv2.putText(
                                    vis,
                                    "WRONG-WAY",
                                    (int(c[0]), int(c[1] - 46)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    (0, 0, 255),
                                    2,
                                )
                    self.person_last_side[pid] = s

            # erratic motion
            for pid, pd in self.persons.items():
                var = heading_variance(pd.get("pos_hist", []), self.err_win)
                if var >= self.err_var:
                    last = self.person_event_last.get((pid, "ERRATIC"), -1e9)
                    if now_s - last >= self.movement_cooldown:
                        self.person_event_last[(pid, "ERRATIC")] = now_s
                        self._log_movement(now_s, frame_idx, pid, "ERRATIC", 0.0)
                    c = center_xyxy(pd["bbox"])
                    cv2.putText(
                        vis,
                        "ERRATIC",
                        (int(c[0]), int(c[1] - 64)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )

            if show_display:
                cv2.imshow("AI Surveillance (Abandonment + Unusual Movements)", vis)

            return vis

        except Exception as e:
            logger.error(f"Error during AbandonMonitor.step: {e}")
            raise CustomException(e, sys)
