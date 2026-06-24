import os
import sys
try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics is not installed. Please run: pip install ultralytics")
    sys.exit(1)

def create_yaml():
    # Create the data.yaml file needed by YOLO
    abs_path = os.path.abspath('dataset').replace('\\', '/')
    yaml_content = f"""
path: {abs_path}
train: images/train
val: images/train
nc: 2
names: ['Lock', 'Bar']
"""
    with open('data.yaml', 'w') as f:
        f.write(yaml_content.strip())
    print("✅ Created data.yaml configuration.")

def main():
    print("--- YOLOv8 Training Script ---")
    create_yaml()
    
    print("✅ Loading YOLOv8 nano model (yolov8n.pt)...")
    # Load the base model
    model = YOLO('yolov8n.pt') 
    
    print("\n🚀 Starting training for 50 epochs! This might take a few minutes...")
    # Start training
    # epochs=50 is good for a small dataset. It will auto-stop if it stops improving.
    results = model.train(
        data='data.yaml', 
        epochs=100, 
        imgsz=640, 
        plots=True, # Will generate loss and accuracy plots
        name='bar_detector' # Saves results inside runs/detect/bar_detector
    )
    
    print("\n🎉 Training Finished!")
    print("Your trained model is saved at: runs/detect/bar_detector/weights/best.pt")

if __name__ == '__main__':
    # Fix for multiprocessing on Windows
    import multiprocessing
    multiprocessing.freeze_support()
    main()
