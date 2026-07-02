from ultralytics import YOLO
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description="Train custom YOLOv8-Pose model for smart lock hinge detection")
    default_data_path = os.path.join(os.path.dirname(__file__), 'dataset', 'data.yaml')
    parser.add_argument('--data', type=str, default=default_data_path, help="Path to dataset YAML file")
    parser.add_argument('--model', type=str, default='yolov8n-pose.pt', help="Pretrained pose model weights")
    parser.add_argument('--epochs', type=int, default=120, help="Number of training epochs")
    parser.add_argument('--batch', type=int, default=16, help="Batch size")
    parser.add_argument('--imgsz', type=int, default=640, help="Training image size")
    parser.add_argument('--device', type=str, default='cpu', help="Device to train on, e.g. 'cpu' or '0'")
    parser.add_argument('--project', type=str, default='runs/pose', help="Save results to project directory")
    parser.add_argument('--name', type=str, default='train', help="Name of the training run")
    args = parser.parse_args()

    print(f"🚀 Starting YOLOv8-Pose training using dataset config: {args.data}")
    print(f"   - Model: {args.model}")
    print(f"   - Epochs: {args.epochs}")
    print(f"   - Batch size: {args.batch}")
    print(f"   - Image size: {args.imgsz}")
    print(f"   - Device: {args.device}")

    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True
    )

    print("\n✅ Training complete!")
    print(f"Best weights are saved in '{os.path.abspath(os.path.join(args.project, args.name, 'weights', 'best.pt'))}'.")
    print("If you want to run inference from Streamlit, copy it to your working model path or update the sidebar model path accordingly.")


if __name__ == '__main__':
    main()
