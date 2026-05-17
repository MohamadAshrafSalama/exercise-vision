"""
Extract body keypoints from exercise videos using MediaPipe Pose.

For each video, produces a numpy array of shape (T, 132) where T is the
number of frames and 132 = 33 landmarks * 4 values (x, y, z, visibility).
"""

import argparse
import os
import numpy as np
import cv2
import mediapipe as mp
from tqdm import tqdm


def extract_keypoints_from_video(video_path, pose_model):
    """Extract MediaPipe pose landmarks from every frame of a video.

    Args:
        video_path: Path to the input video file.
        pose_model: Initialized MediaPipe Pose instance.

    Returns:
        np.ndarray of shape (T, 132) or None if the video cannot be read.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Warning: could not open {video_path}")
        return None

    keypoints = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose_model.process(frame_rgb)

        if results.pose_landmarks:
            frame_kp = []
            for lm in results.pose_landmarks.landmark:
                frame_kp.extend([lm.x, lm.y, lm.z, lm.visibility])
            keypoints.append(frame_kp)
        else:
            # No pose detected — fill with zeros to keep frame alignment
            keypoints.append([0.0] * 132)

    cap.release()

    if len(keypoints) == 0:
        return None

    return np.array(keypoints, dtype=np.float32)


def process_directory(video_dir, output_dir):
    """Process all videos in a directory tree, preserving folder structure.

    Expects the layout:
        video_dir/correct/*.mp4
        video_dir/incorrect/*.mp4
    """
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    video_extensions = {".mp4", ".avi", ".mov", ".mkv"}

    for class_name in os.listdir(video_dir):
        class_path = os.path.join(video_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        out_class_dir = os.path.join(output_dir, class_name)
        os.makedirs(out_class_dir, exist_ok=True)

        video_files = [
            f for f in sorted(os.listdir(class_path))
            if os.path.splitext(f)[1].lower() in video_extensions
        ]

        print(f"Processing class '{class_name}': {len(video_files)} videos")

        for fname in tqdm(video_files, desc=class_name):
            video_path = os.path.join(class_path, fname)
            keypoints = extract_keypoints_from_video(video_path, pose)

            if keypoints is not None:
                out_name = os.path.splitext(fname)[0] + ".npy"
                out_path = os.path.join(out_class_dir, out_name)
                np.save(out_path, keypoints)

    pose.close()
    print("Keypoint extraction complete.")


def main():
    parser = argparse.ArgumentParser(
        description="Extract MediaPipe pose keypoints from exercise videos."
    )
    parser.add_argument(
        "--video_dir", type=str, required=True,
        help="Root directory containing class subfolders with videos."
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Output directory for extracted keypoint arrays."
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    process_directory(args.video_dir, args.output_dir)


if __name__ == "__main__":
    main()


def get_video_info(video_path):
    """Return frame count and FPS for a video file."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count, fps
