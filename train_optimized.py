\BarDetection\dataset_augmented\data.yaml", help="Path to your data.yaml file")
    parser.add_argument('--epochs', type=int, default=200, help="Number of training epochs")
    parser.add_argument('--batch', type=int, default=4, help="Batch size (smaller for small dataset)")
    parser.add_argument('--patience', type=int, default=50, help="Early stopping patience")
    args = parser.parse_args()

    print(f"🚀 Starting optimized YOLOv8-Pose training using dataset config: {args.data}")
    
    # Load the pre-trained nano pose model weights
    model = YOLO('yolov8n-pose.pt')

    # Train with optimized hyperparameters for small datasets
    results = model.train(
        data=args.data, 
        epochs=args.epochs,
        batch=args.batch,
        imgsz=640,
        device='cpu',
        patience=args.patience,  # Early stopping
        
        # Optimization for small datasets
        augment=True,  # Enable built-in augmentation
        hsv_h=0.015,  # HSV Hue augmentation
        hsv_s=0.7,    # HSV Saturation augmentation  
        hsv_v=0.4,    # HSV Value augmentation
        degrees=25,   # Rotation degrees
        translate=0.15,  # Translation
        scale=0.5,    # Scale augmentation
        flipud=0.5,   # Vertical flip
        fliplr=0.5,   # Horizontal flip
        mosaic=1.0,   # Mosaic augmentation
        
        # Learning rate optimization
        lr0=0.001,    # Initial learning rate
        lrf=0.0001,   # Final learning rate
        momentum=0.937,
        weight_decay=0.0005,
        
        # Loss weighting
        cls_pw=1.5,   # Class loss power
        obj_pw=1.0,   # Object loss power
        
        # Validation
        val=True,
        save=True,
        save_period=10,
        device='cpu'
    )
    
    print("\n✅ Training Complete!")
    print("The best model weights have been saved in the 'runs/pose/train/weights/' directory.")
    print("Please copy 'best.pt' to your main directory.")

if __name__ == "__main__":
    main()
