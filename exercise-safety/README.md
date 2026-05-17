# VISION-PF: Computer Vision for Injury Prevention in Physical Fitness

Real-time exercise form analysis system using computer vision and pose estimation. Detects common exercise form errors and provides visual feedback to help prevent injuries during physical fitness activities.

Published at **IEEE ICHMS 2022** (International Conference on Human-Machine Systems).

## Overview

VISION-PF uses MediaPipe pose estimation to track body landmarks in real-time at 30 FPS, computes joint angles, and applies per-exercise rule engines to detect form errors. Visual feedback is provided through color-coded skeleton overlays, angle annotations, and error panels.

### Supported Exercises

- **Squat** - Knee valgus, insufficient depth, excessive forward lean, knee overtravel
- **Push-up** - Hip sag/pike, insufficient depth, hand placement, elbow flare
- **Deadlift** - Back rounding, excessive hip flexion, stiff legs, arm bending
- **Lunge** - Knee overflexion, knee valgus, forward lean, knee past toes
- **Plank** - Hip sag/pike, shoulder collapse, body alignment

The system detects 15+ distinct form errors across all exercises.

## Setup

```bash
pip install -r requirements.txt
```

Requirements:
- Python 3.8+
- Webcam (for real-time analysis) or video file

## Usage

### Real-time webcam analysis
```bash
python main.py --exercise squat --camera 0
```

### Video file analysis
```bash
python main.py --exercise deadlift --video path/to/video.mp4
```

### Save annotated output
```bash
python main.py --exercise pushup --video input.mp4 --output output.mp4
```

### Controls
- `q` - Quit
- `r` - Reset rep counter

### Options
```
--exercise, -e     Exercise type (squat, pushup, deadlift, lunge, plank)
--camera, -c       Camera device ID (default: 0)
--video, -v        Input video file path
--output, -o       Output video file path
--config-dir       Exercise config directory (default: exercises/)
--detection-confidence   Pose detection confidence threshold (default: 0.5)
--tracking-confidence    Pose tracking confidence threshold (default: 0.5)
```

## Architecture

```
src/
  pose_estimator.py    - MediaPipe pose detection wrapper
  angle_calculator.py  - Joint angle computation
  exercise_analyzer.py - Rule engine with YAML-driven error detection
  feedback.py          - Visual overlay generation
  video_processor.py   - Real-time video pipeline
exercises/
  squat.yaml           - Squat form rules and thresholds
  pushup.yaml          - Push-up form rules and thresholds
  deadlift.yaml        - Deadlift form rules and thresholds
  lunge.yaml           - Lunge form rules and thresholds
  plank.yaml           - Plank form rules and thresholds
```

## Citation

```bibtex
@inproceedings{ouf2022visionpf,
  title={VISION-PF: Computer Vision for Injury Prevention in Physical Fitness},
  author={Ouf, Mohamed A.},
  booktitle={2022 IEEE International Conference on Human-Machine Systems (ICHMS)},
  year={2022},
  organization={IEEE}
}
```

## License

MIT
