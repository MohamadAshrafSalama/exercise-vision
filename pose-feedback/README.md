# V-Coach: Real-Time Exercise Form Correction

Pose-estimation system for real-time exercise form feedback, built for Alfa AI. Detects 15+ common exercise form errors at 30 FPS using MediaPipe pose estimation and a temporal classifier (LSTM/1D-CNN), deployed with ONNX Runtime for low-latency inference.

## Architecture

```
Camera/Video -> MediaPipe Pose -> Keypoint Smoothing -> Feature Extraction
    -> ONNX Classifier -> Error Detection -> Visual Overlay Feedback
```

**Pose Detection:** MediaPipe Pose extracts 15 upper/lower body landmarks per frame with normalized coordinates and visibility scores.

**Keypoint Processing:** Moving-average temporal smoothing reduces frame-to-frame jitter. Joint angles are computed for configurable triplets of landmarks (e.g., hip-knee-ankle for squat depth).

**Form-Error Classification:** A bidirectional LSTM (or 1D-CNN) takes a sliding window of keypoint features and outputs multi-label predictions over exercise-specific error classes. Trained with BCEWithLogitsLoss on annotated exercise video clips.

**Inference:** The trained PyTorch model is exported to ONNX and served through ONNX Runtime with automatic CPU fallback. Supports both real-time streaming (webcam/video) and batch offline processing.

**Feedback:** Skeleton overlay with color-coded error highlighting, angle annotations at joints, rep counting via angle-threshold state machine, and per-session error statistics.

## Config-Driven Pipeline

Each exercise is defined by a YAML config in `configs/`:

- Joint triplets for angle computation
- Rep detection parameters (which joint, angle thresholds)
- Error class definitions
- Detection/tracking confidence thresholds

Adding a new exercise requires only a new config file and annotated training data.

## Training Pipeline

```bash
# Train LSTM classifier on squat data
python scripts/train.py --data-root data/squat --config configs/squat.yaml --arch lstm --epochs 50

# Evaluate on test set
python scripts/evaluate.py --data-root data/squat --checkpoint models/lstm_best.pt

# Export to ONNX
python -m src.training.export_onnx --checkpoint models/lstm_best.pt --output models/squat.onnx
```

## Deployment

```bash
# Real-time webcam
python scripts/run_inference.py --config configs/squat.yaml --model models/squat.onnx

# Process video file
python scripts/run_inference.py --config configs/squat.yaml --model models/squat.onnx --source workout.mp4

# Batch processing
python scripts/run_inference.py --config configs/squat.yaml --model models/squat.onnx --batch-dir videos/ --output-dir reports/
```

## Results

- **F1 Score:** 90% macro F1 across 15+ error classes
- **Latency:** 30 FPS real-time processing on CPU (ONNX Runtime)
- **Exercises:** Squat, deadlift, push-up (extensible via config)

## Project Structure

```
src/
  pose/           Pose detection and keypoint processing
  training/       Dataset, model training, ONNX export
  inference/      ONNX engine, streaming and batch processors
  feedback/       Visual overlay and error tracking
configs/          Exercise-specific YAML configurations
scripts/          Training, evaluation, and inference entry points
```

## Requirements

- Python 3.8+
- MediaPipe >= 0.8.7
- ONNX Runtime >= 1.8.0
- PyTorch >= 1.9.0
- OpenCV >= 4.5.3
