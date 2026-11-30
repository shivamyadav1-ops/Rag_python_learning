"""Train and evaluate a YOLO11n model on the AP KAVACH dataset."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for YOLO training."""
    parser = argparse.ArgumentParser(description="Train YOLO11n on AP KAVACH dataset")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/detection/yolo11n.pt"),
        help="Path to pretrained YOLO weights (default: models/detection/yolo11n.pt)",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("datasets/yolo_dataset/data.yaml"),
        help="Path to dataset YAML config (default: datasets/yolo_dataset/data.yaml)",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early-stopping patience: stop if no val improvement for N epochs (0 disables)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default="cpu", help="Training device (cpu or 0)")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker threads")
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("models/detection"),
        help="Output directory for training runs",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="ap_kavach_yolo11n",
        help="Run name inside the project directory",
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Skip evaluation on the unseen test split after training",
    )
    return parser.parse_args()


def main() -> None:
    """Run YOLO training and optional test-split evaluation."""
    args = parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model weights not found: {args.model}")
    if not args.data.exists():
        raise FileNotFoundError(f"Dataset config not found: {args.data}")

    print(f"Loading model: {args.model}")
    model = YOLO(str(args.model))

    print(
        f"Starting training | data={args.data} | epochs={args.epochs} | "
        f"patience={args.patience} | imgsz={args.imgsz} | batch={args.batch} | device={args.device}"
    )
    train_results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
    )

    save_dir = Path(train_results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights saved to: {best_weights}")

    if not args.skip_test and best_weights.exists():
        print("\nEvaluating best weights on the unseen test split...")
        best_model = YOLO(str(best_weights))
        metrics = best_model.val(
            data=str(args.data),
            split="test",
            imgsz=args.imgsz,
            device=args.device,
        )
        print(
            f"Test metrics | mAP50: {metrics.box.map50:.4f} | "
            f"mAP50-95: {metrics.box.map:.4f}"
        )


if __name__ == "__main__":
    main()
