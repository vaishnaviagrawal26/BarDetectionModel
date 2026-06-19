from ultralytics import YOLO
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description="Train custom YOLOv8-Pose model for Bar Detection")
    default_data_path = os.path.join(os.path.dirname(__file__), 'dataset', 'data.yaml')
    parser.add_argument('--data', type=str, default=default_data_path, help="Path to your data.yaml file")
    parser.add_argument('--epochs', type=int, default=100, help="Number of training epochs")
    parser.add_argument('--batch', type=int, default=8, help="Batch size")
    args = parser.parse_args()

    print(f"🚀 Starting YOLOv8-Pose training using dataset config: {args.data}")
    
    # Load the pre-trained nano pose model weights as a starting point
    # Nano is very fast and usually sufficient, but you can change to 'yolov8s-pose.pt' for a larger model
    model = YOLO('yolov8n-pose.pt')

    # Train the model
    results = model.train(
        data=args.data, 
        epochs=200,#args.epochs,
        batch= 16, #args.batch,
        imgsz=640,
        device='cpu' # Will automatically use CPU. If you have an NVIDIA GPU, you can change this to device=0
    )
    
    print("\n✅ Training Complete!")
    print("The best model weights have been saved in the 'runs/pose/train/weights/' directory.")
    print("Please copy 'best.pt' to your main directory and rename it to 'yolov8_model.pt'")

if __name__ == "__main__":
    main()
