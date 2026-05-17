# VISION-PF: Computer Vision for Injury Prevention in Physical Fitness
"""CLI entry point for VISION-PF exercise safety analysis."""

import argparse
import sys

from src.video_processor import VideoProcessor


SUPPORTED_EXERCISES = ["squat", "pushup", "deadlift", "lunge", "plank"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="VISION-PF: Computer Vision for Injury Prevention in Physical Fitness"
    )
    parser.add_argument(
        "--exercise", "-e",
        type=str,
        required=True,
        choices=SUPPORTED_EXERCISES,
        help="Exercise type to analyze",
    )
    parser.add_argument(
        "--camera", "-c",
        type=int,
        default=None,
        help="Camera device ID for real-time analysis (default: 0)",
    )
    parser.add_argument(
        "--video", "-v",
        type=str,
        default=None,
        help="Path to input video file",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Path to save output video (only with --video)",
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default="exercises",
        help="Directory containing exercise YAML configs",
    )
    parser.add_argument(
        "--detection-confidence",
        type=float,
        default=0.5,
        help="Minimum pose detection confidence (0-1)",
    )
    parser.add_argument(
        "--tracking-confidence",
        type=float,
        default=0.5,
        help="Minimum pose tracking confidence (0-1)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    processor = VideoProcessor(
        exercise_name=args.exercise,
        config_dir=args.config_dir,
        min_detection_confidence=args.detection_confidence,
        min_tracking_confidence=args.tracking_confidence,
    )

    if args.video:
        processor.run_video(args.video, args.output)
    elif args.camera is not None:
        processor.run_camera(args.camera)
    else:
        # Default to camera 0
        processor.run_camera(0)


if __name__ == "__main__":
    main()
