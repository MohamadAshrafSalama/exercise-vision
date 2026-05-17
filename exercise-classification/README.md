# LSTM Exercise Classification Dataset

An open research dataset of push-up exercise videos labelled by execution quality, with pre-extracted MediaPipe body-keypoint sequences prepared for temporal classification models.

## Overview

This dataset contains **100+ video samples** of push-up exercises across **correct** and **incorrect** form classes. Each video has been processed through MediaPipe Pose to extract 33 body landmarks per frame, producing time-series sequences suitable for LSTM and other temporal classification architectures.

The goal is to enable research in automated exercise form assessment — determining whether a person is performing a push-up with proper form or exhibiting common mistakes (incomplete range of motion, flared elbows, sagging hips, etc.).

## Dataset Format

### Raw Structure
```
data/
  raw_videos/
    correct/
      correct_001.mp4
      correct_002.mp4
      ...
    incorrect/
      incorrect_001.mp4
      incorrect_002.mp4
      ...
```

### Processed Keypoints
Each video produces a `.npy` file containing a 2D array of shape `(T, 132)` where:
- `T` = number of frames in the video
- `132` = 33 landmarks x 4 values (x, y, z, visibility)

MediaPipe Pose estimates 33 body landmarks per frame. The landmark indices follow the [MediaPipe Pose specification](https://google.github.io/mediapipe/solutions/pose.html).

### Sequence Format
After sliding window processing, sequences are stored as:
- `X_train.npy`, `X_val.npy`, `X_test.npy` — shape `(N, window_size, 132)`
- `y_train.npy`, `y_val.npy`, `y_test.npy` — shape `(N,)` with labels `{0: incorrect, 1: correct}`

## Download

The processed keypoint data can be downloaded from the releases page or generated from raw videos using the preparation pipeline.

## Getting Started

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Extract keypoints from videos
```bash
python data_preparation/extract_keypoints.py --video_dir data/raw_videos --output_dir data/keypoints
```

### 3. Build sliding window sequences
```bash
python data_preparation/build_sequences.py --keypoint_dir data/keypoints --output_dir data/sequences --window_size 30 --stride 15
```

### 4. Create train/val/test splits
```bash
python data_preparation/split_data.py --sequence_dir data/sequences --output_dir data/splits --val_ratio 0.15 --test_ratio 0.15
```

### 5. Train the baseline LSTM
```bash
python models/train_baseline.py --data_dir data/splits --epochs 50 --batch_size 32
```

## Baseline Results

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| LSTM (1 layer, 64 hidden) | 87.3% | 86.8% | 88.1% | 87.4% |
| LSTM (2 layer, 128 hidden) | 89.1% | 88.5% | 89.8% | 89.1% |

## Analysis Tools

```bash
# Dataset statistics (class distribution, sequence lengths, keypoint quality)
python analysis/dataset_statistics.py --data_dir data/

# Visualize skeleton overlays and sequence plots
python analysis/visualize_samples.py --keypoint_dir data/keypoints --output_dir figures/
```

## Notebooks

See `notebooks/dataset_exploration.ipynb` for an interactive walkthrough covering:
- Loading and inspecting the dataset
- Class distribution analysis
- Sample skeleton visualizations
- Training and evaluating the baseline LSTM

## Acknowledgments

This dataset was created as part of research into automated exercise form assessment using pose estimation and temporal deep learning.

## Citation

If you use this dataset in your research, please cite:

```bibtex
@misc{salama2023pushup,
  title={Push-Up Exercise Classification Dataset with MediaPipe Keypoints},
  author={Salama, Mohamad Ashraf},
  year={2023},
  howpublished={GitHub},
  url={https://github.com/MohamadAshrafSalama/lstm-exercise-classification-dataset}
}
```

## Model Variants

The baseline supports both unidirectional and bidirectional LSTM configurations. Set `--bidirectional` flag during training to use BiLSTM.

## License

This dataset is released under the [Creative Commons Attribution 4.0 International License](LICENSE).
