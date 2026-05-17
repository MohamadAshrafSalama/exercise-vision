# exercise-vision

A collection of computer vision projects for exercise analysis, movement feedback, and safety monitoring.

## Subprojects

### pose-feedback

A virtual coaching system that uses pose estimation to analyze exercise form and deliver real-time feedback. The system tracks joint positions during movement, compares them against reference postures, and flags deviations that could indicate poor form or injury risk.

Key components:
- Pose keypoint extraction using a pretrained estimation model
- Rule-based and learned feedback generation
- Session logging and performance tracking

### exercise-safety

A vision-based system for monitoring exercise safety in real time. The system detects unsafe movement patterns during common exercises and can trigger alerts when a user's posture or range of motion falls outside safe thresholds.

Key components:
- Frame-level pose analysis pipeline
- Safety threshold configuration per exercise type
- Alert and logging mechanisms

### exercise-classification

An LSTM-based model for classifying exercise types from sequential pose data. The model takes time-series joint coordinate inputs and predicts the exercise being performed, supporting dataset construction and downstream labeling workflows.

Key components:
- Pose sequence preprocessing and windowing
- LSTM model definition and training scripts
- Dataset construction and export utilities

## Repository Structure

```
exercise-vision/
├── README.md
├── .gitignore
├── pose-feedback/          # Virtual coach pose feedback system
├── exercise-safety/        # Vision-based exercise safety monitoring
└── exercise-classification/ # LSTM exercise classification model
```

## Requirements

Each subproject has its own dependencies. Refer to the `requirements.txt` or equivalent file inside each subdirectory.

Common dependencies across projects include Python 3.8+, OpenCV, NumPy, and a pose estimation backend (MediaPipe or OpenPose).
