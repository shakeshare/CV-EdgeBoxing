import argparse

from .inference import load_detector, predict_image, save_detection_overlay


def main():
    parser = argparse.ArgumentParser(description="Run the trained PyTorch detector on one image")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument(
        "--output",
        default=None,
        help="Annotated image path (default: <input-stem>_detections.png beside the input)",
    )
    args = parser.parse_args()
    model, class_names, image_size = load_detector(args.checkpoint, args.device)
    detections = predict_image(
        model, args.image, image_size, args.device, args.confidence, args.iou
    )
    output_path = save_detection_overlay(args.image, detections, class_names, args.output)
    for x1, y1, x2, y2, score, class_id in detections.tolist():
        print(
            f"{class_names[int(class_id)]}: {score:.3f} "
            f"xyxy=({x1:.4f}, {y1:.4f}, {x2:.4f}, {y2:.4f})"
        )
    print(f"Annotated image saved to: {output_path}")


if __name__ == "__main__":
    main()
