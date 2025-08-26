import torch
import argparse

from src.logger import logger
from src.exception import CustomException
from src.utils.geometry import parse_points
from src.utils.general import parse_class_list
from src.monitors.abandon_monitor import AbandonMonitor
from src.inference.video_processor import VideoProcessor


def main():
    try:
        parser = argparse.ArgumentParser(
            description="AI Surveillance System: Abandoned Object & Unusual Activity Detection"
        )
        parser.add_argument("--yolo-weights", default="yolov5lu.pt", type=str)
        parser.add_argument("--video", required=True, type=str)
        parser.add_argument("--out-dir", default="outputs", type=str)

        parser.add_argument("--person-class", default=0, type=int)
        parser.add_argument("--luggage-classes", default="24,25,26,28,73", type=str)

        parser.add_argument("--conf", default=0.45, type=float)
        parser.add_argument("--iou", default=0.3, type=float)
        parser.add_argument("--resize", default=1.0, type=float)

        parser.add_argument("--abandon", default=12.0, type=float)
        parser.add_argument("--sim", default=0.75, type=float)
        parser.add_argument("--snapshot-cooldown", default=10.0, type=float)

        parser.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"]
        )
        parser.add_argument("--clip-model", default="ViT-B-32", type=str)
        parser.add_argument("--clip-ckpt", default="laion2b_s34b_b79k", type=str)

        parser.add_argument("--owner-dist-frac", default=0.12, type=float)
        parser.add_argument("--stationary-sec", default=8.0, type=float)
        parser.add_argument("--stationary-speed", default=5.0, type=float)
        parser.add_argument("--grace", default=2.0, type=float)

        # anti-jitter
        parser.add_argument("--smooth-alpha", default=0.7, type=float)
        parser.add_argument("--min-stable-frames", default=8, type=int)
        parser.add_argument("--jitter-px", default=6.0, type=float)

        # movement tag
        parser.add_argument("--run-frac", default=0.12, type=float)
        parser.add_argument("--run-min", default=1.0, type=float)
        parser.add_argument("--movement-cooldown", default=3.0, type=float)

        # unusual movements
        parser.add_argument("--roi", default="", type=str)
        parser.add_argument("--loiter-sec", default=45.0, type=float)
        parser.add_argument("--tripwire", default="", type=str)
        parser.add_argument("--allow-dir", default="any", choices=["any", "L2R", "R2L", "T2B", "B2T"])
        parser.add_argument("--erratic-window", default=1.5, type=float)
        parser.add_argument("--erratic-var", default=0.20, type=float)

        parser.add_argument("--display", action="store_true")
        parser.add_argument("--debug", action="store_true")

        args = parser.parse_args()

        # parse luggage classes
        luggage_classes = parse_class_list(args.luggage_classes)

        # parse ROI/tripwire
        roi_pts = parse_points(args.roi)
        tw = parse_points(args.tripwire)
        trip_a, trip_b = (tuple(tw[0]), tuple(tw[1])) if len(tw) >= 2 else (None, None)

        # build monitor
        monitor = AbandonMonitor(
            yolo_weights=args.yolo_weights,
            device=args.device,
            out_dir=args.out_dir,
            person_cls=args.person_class,
            luggage_classes=luggage_classes,
            det_conf=args.conf,
            iou_match_thresh=args.iou,
            resize_factor=args.resize,
            abandon_seconds=args.abandon,
            sim_thresh=args.sim,
            snapshot_cooldown=args.snapshot_cooldown,
            clip_model_name=args.clip_model,
            clip_ckpt=args.clip_ckpt,
            owner_dist_frac=args.owner_dist_frac,
            stationary_seconds=args.stationary_sec,
            stationary_speed_pxps=args.stationary_speed,
            grace_seconds=args.grace,
            smooth_alpha=args.smooth_alpha,
            min_stable_frames=args.min_stable_frames,
            jitter_px=args.jitter_px,
            run_frac=args.run_frac,
            run_min=args.run_min,
            movement_cooldown=args.movement_cooldown,
            debug_overlay=args.debug,
            roi_pts=roi_pts,
            loiter_sec=args.loiter_sec,
            trip_a=trip_a,
            trip_b=trip_b,
            allow_dir=args.allow_dir,
            err_win=args.erratic_window,
            err_var=args.erratic_var,
        )

        # run video processor
        processor = VideoProcessor(video_path=args.video, monitor=monitor, display=args.display)
        processor.run()

    except Exception as e:
        logger.error(f"Fatal error in run.py: {e}")
        raise CustomException(e, sys)


if __name__ == "__main__":
    main()