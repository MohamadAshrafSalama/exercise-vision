"""Real-time video pipeline with FPS counter and frame processing."""

import time
import cv2

from .pose_estimator import PoseEstimator
from .exercise_analyzer import ExerciseAnalyzer
from .feedback import FeedbackOverlay


class VideoProcessor:
    """Processes video frames through the pose estimation and analysis pipeline."""

    def __init__(self, exercise_name, config_dir="exercises",
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.pose_estimator = PoseEstimator(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.analyzer = ExerciseAnalyzer(exercise_name, config_dir)
        self.overlay = FeedbackOverlay()
        self.exercise_name = exercise_name
        self._fps_start = time.time()
        self._frame_count = 0
        self._fps = 0.0

    def process_frame(self, frame):
        """Process a single BGR frame through the full pipeline.

        Returns the annotated frame.
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        landmarks = self.pose_estimator.detect(frame_rgb)
        raw_results = self.pose_estimator.get_raw_results(frame_rgb)

        errors, angles, rep_count = self.analyzer.analyze(landmarks)

        # Draw MediaPipe skeleton as base layer
        self.pose_estimator.draw_landmarks(frame, raw_results)

        # Draw custom overlays
        frame = self.overlay.draw(
            frame, landmarks, angles, errors, rep_count, self.exercise_name
        )

        # FPS counter
        self._update_fps()
        cv2.putText(frame, f"FPS: {self._fps:.1f}", (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        return frame

    def run_camera(self, camera_id=0):
        """Run real-time processing from webcam."""
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_id}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print(f"Starting {self.exercise_name} analysis from camera {camera_id}")
        print("Press 'q' to quit, 'r' to reset rep counter")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = self.process_frame(frame)
                cv2.imshow("VISION-PF Exercise Safety", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    self.analyzer.reset()
                    print("Rep counter reset")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.pose_estimator.release()

    def run_video(self, video_path, output_path=None):
        """Run processing on a video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print(f"Processing video: {video_path}")
        print(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")

        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = self.process_frame(frame)

                if writer:
                    writer.write(frame)

                cv2.imshow("VISION-PF Exercise Safety", frame)

                frame_idx += 1
                if frame_idx % 100 == 0:
                    progress = (frame_idx / total_frames) * 100
                    print(f"Progress: {progress:.1f}% ({frame_idx}/{total_frames})")

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            self.pose_estimator.release()

        print(f"Processed {frame_idx} frames. Reps counted: {self.analyzer.rep_count}")

    def _update_fps(self):
        """Update FPS calculation."""
        self._frame_count += 1
        elapsed = time.time() - self._fps_start
        if elapsed >= 1.0:
            self._fps = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_start = time.time()
