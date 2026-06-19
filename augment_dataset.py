import cv2
import numpy as np
import os
from pathlib import Path

def augment_image_and_keypoints(image_path, label_path, output_dir, multiplier=5):
    """
    Augment a single image and its keypoint annotations multiple times.
    Supports rotations, brightness/contrast adjustments, and flips.
    """
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    
    # Read keypoints from YOLO format label
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    output_images = Path(output_dir) / "images" / "train"
    output_labels = Path(output_dir) / "labels" / "train"
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)
    
    base_name = Path(image_path).stem
    
    for aug_idx in range(multiplier):
        augmented_img = img.copy()
        augmented_keypoints = []
        
        # Parse keypoints from YOLO format
        keypoints_norm = []
        for line in lines:
            parts = line.strip().split()
            # YOLO format: class_id x1 y1 conf x2 y2 conf x3 y3 conf x4 y4 conf
            if len(parts) >= 13:  # We need at least class + 4 keypoints with confidence
                keypoints_norm = [float(p) for p in parts[1:]]  # Skip class_id
        
        # **Augmentation 1: Rotation (±15 degrees)**
        if aug_idx % 5 == 0:
            angle = np.random.uniform(-15, 15)
            center = (w // 2, h // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            augmented_img = cv2.warpAffine(augmented_img, matrix, (w, h))
            # Transform keypoints
            keypoints_norm = rotate_keypoints(keypoints_norm, angle, w, h)
        
        # **Augmentation 2: Brightness/Contrast**
        elif aug_idx % 5 == 1:
            brightness = np.random.uniform(0.7, 1.3)
            contrast = np.random.uniform(0.7, 1.3)
            augmented_img = cv2.convertScaleAbs(augmented_img, alpha=contrast, beta=brightness * 30)
        
        # **Augmentation 3: Gaussian Blur**
        elif aug_idx % 5 == 2:
            augmented_img = cv2.GaussianBlur(augmented_img, (5, 5), 0)
        
        # **Augmentation 4: Horizontal Flip**
        elif aug_idx % 5 == 3:
            augmented_img = cv2.flip(augmented_img, 1)
            # Flip keypoints (swap left/right and mirror x-coordinates)
            keypoints_norm = flip_keypoints_horizontal(keypoints_norm)
        
        # **Augmentation 5: Noise**
        elif aug_idx % 5 == 4:
            noise = np.random.normal(0, 15, augmented_img.shape).astype(np.uint8)
            augmented_img = cv2.add(augmented_img, noise)
        
        # Save augmented image
        output_img_path = output_images / f"{base_name}_aug{aug_idx}.jpg"
        cv2.imwrite(str(output_img_path), augmented_img)
        
        # Save augmented label
        output_label_path = output_labels / f"{base_name}_aug{aug_idx}.txt"
        with open(output_label_path, 'w') as f:
            f.write(' '.join(map(str, keypoints_norm)))
    
    print(f"✅ Augmented {base_name}: created {multiplier} variations")

def rotate_keypoints(keypoints, angle, w, h):
    """Rotate keypoints around image center."""
    angle_rad = np.radians(angle)
    center_x, center_y = w / 2, h / 2
    
    rotated = []
    for i in range(0, len(keypoints), 3):
        x, y, conf = keypoints[i], keypoints[i+1], keypoints[i+2]
        # Normalize to center
        x_centered = x * w - center_x
        y_centered = y * h - center_y
        # Rotate
        x_rot = x_centered * np.cos(angle_rad) - y_centered * np.sin(angle_rad)
        y_rot = x_centered * np.sin(angle_rad) + y_centered * np.cos(angle_rad)
        # Denormalize
        x_new = (x_rot + center_x) / w
        y_new = (y_rot + center_y) / h
        rotated.extend([x_new, y_new, conf])
    
    return rotated

def flip_keypoints_horizontal(keypoints):
    """Flip keypoints horizontally and swap left/right bars."""
    flipped = []
    for i in range(0, len(keypoints), 3):
        x, y, conf = keypoints[i], keypoints[i+1], keypoints[i+2]
        # Mirror x-coordinate
        x_flipped = 1 - x
        flipped.extend([x_flipped, y, conf])
    
    # Swap keypoint pairs (left ↔ right)
    # Keypoints: 0,1 = left_top, left_bot; 2,3 = right_top, right_bot
    result = []
    result.extend(flipped[6:9])    # right_top → left_top
    result.extend(flipped[9:12])   # right_bot → left_bot
    result.extend(flipped[0:3])    # left_top → right_top
    result.extend(flipped[3:6])    # left_bot → right_bot
    
    return result

def augment_all_images(dataset_dir, output_dir, multiplier=5):
    """Augment all training images."""
    train_images = Path(dataset_dir) / "images" / "train"
    train_labels = Path(dataset_dir) / "labels" / "train"
    
    image_files = sorted(train_images.glob("*.jpg")) + sorted(train_images.glob("*.png"))
    
    print(f"🔄 Augmenting {len(image_files)} images with {multiplier}x multiplier...")
    
    for img_path in image_files:
        label_path = train_labels / (img_path.stem + ".txt")
        if label_path.exists():
            augment_image_and_keypoints(str(img_path), str(label_path), output_dir, multiplier)

if __name__ == "__main__":
    dataset_dir = r"c:\Users\agraw\BarDetection\dataset"
    output_dir = r"c:\Users\agraw\BarDetection\dataset_augmented"
    
    augment_all_images(dataset_dir, output_dir, multiplier=5)
    
    print(f"\n✅ Augmentation complete! New dataset in: {output_dir}")
    print(f"Original: 18 images")
    print(f"Augmented: ~90 images (18 × 5)")
