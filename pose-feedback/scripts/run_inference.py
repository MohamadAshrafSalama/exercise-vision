"""
Run inference on a video file or webcam stream.

Usage:
    python scripts/run_inference.py --config configs/squat.yaml --model models/squat.onnx
    python scripts/run_inference.py --config configs/squat.yaml --model models/squat.onnx --source video.mp4
    python scripts/run_inference.py --config configs/squat.yaml --model models/squat.onnx --batch-dir videos/ --output-dir reports/
"""

import argparse
import yaml

from src.inference.stream_processor import StreamProcessor
from src.inference.batch_processor import BatchProcessor


def main():
    parser = argparse.ArgumentParser(description="Run form-error inference")
    parser.add_argument("--config", required=True, help="Exercise config YAML")
    parser.add_argument("--model", required=True, help="ONNX model path")
    parser.add_argument("--source", default="0",
                        help="Video source: camera index or file path")
    parser.add_argument("--batch-dir", default=None,
                        help="Directory of videos for batch processing")
    parser.add_argument("--output-dir", default="outputs/",
                        help="Output directory for batch reports")
    args = parser.parse_args()

    if args.batch_dir:
        with open(args.config) as f:
            config = yaml.safe_load(f)
        processor = BatchProcessor(args.model, config)
        processor.process_directory(args.batch_dir, args.output_dir)
    else:
        source = int(args.source) if args.source.isdigit() else args.source
        processor = StreamProcessor(args.config, args.model)
        processor.run(source=source)


if __name__ == "__main__":
    main()
