import cv2
import numpy as np
import os
from pathlib import Path

def compute_bbox_from_keypoints(keypoints, padding=0.25):
    """
    Computes a bounding box enclosing all keypoints with a given padding percentage.
    keypoints: list of keypoints [x1, y1, conf1, x2, y2, conf2, ...]
    """
    xs = [keypoints[i] for i in range(0, len(keypoints), 3)]
    ys = [keypoints[i+1] for i in range(0, len(keypoints), 3)]
    
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    
    bw = xmax - xmin
    bh = ymax - ymin
    
    # Padding
    pad_x = max(bw * padding, 0.02)
    pad_y = max(bh * padding, 0.02)
    
    box_xmin = max(0.0, xmin - pad_x)
    box_xmax = min(1.0, xmax + pad_x)
    box_ymin = max(0.0, ymin - pad_y)
    box_ymax = min(1.0, ymax + pad_y)
    
    bx_center = (box_xmin + box_xmax) / 2.0
    by_center = (box_ymin + box_ymax) / 2.0
    b_width = box_xmax - box_xmin
    b_height = box_ymax - box_ymin
    
    return [bx_center, by_center, b_width, b_height]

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
    
    # Parse class, bbox, and keypoints
    class_id = 0
    original_bbox = []
    original_keypoints = []
    
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 29:  # class + 4 bbox coords + 8 keypoints * 3 (x, y, conf)
            class_id = int(parts[0])
            original_bbox = [float(p) for p in parts[1:5]]
            original_keypoints = [float(p) for p in parts[5:]]
            break
            
    if not original_keypoints:
        print(f"⚠️ Warning: Could not parse 8 keypoints from {label_path}")
        return
    
    for aug_idx in range(multiplier):
        augmented_img = img.copy()
        keypoints_norm = list(original_keypoints)
        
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
            augmented_img = cv2.convertScaleAbs(augmented_img, alpha=contrast, beta=int(brightness * 30))
        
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
        
        # Calculate new bbox from the augmented keypoints
        bx_center, by_center, b_width, b_height = compute_bbox_from_keypoints(keypoints_norm)
        
        # Save augmented image
        output_img_path = output_images / f"{base_name}_aug{aug_idx}.jpg"
        cv2.imwrite(str(output_img_path), augmented_img)
        
        # Prepare YOLO label line
        kpt_str = ' '.join(f"{p:.6f}" if idx % 3 != 2 else str(int(p)) for idx, p in enumerate(keypoints_norm))
        yolo_line = f"{class_id} {bx_center:.6f} {by_center:.6f} {b_width:.6f} {b_height:.6f} {kpt_str}\n"
        
        # Save augmented label
        output_label_path = output_labels / f"{base_name}_aug{aug_idx}.txt"
        with open(output_label_path, 'w') as f:
            f.write(yolo_line)
    
    print(f"Augmented {base_name}: created {multiplier} variations")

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
    """Flip keypoints horizontally and swap left/right pairs for 8 keypoints."""
    flipped = []
    for i in range(0, len(keypoints), 3):
        x, y, conf = keypoints[i], keypoints[i+1], keypoints[i+2]
        # Mirror x-coordinate
        x_flipped = 1.0 - x
        flipped.extend([x_flipped, y, conf])
    
    # Swap keypoint pairs (left <-> right)
    # Keypoints:
    # 0: left_top,  1: left_bot,  2: right_top, 3: right_bot
    # 4: wbox_tl,   5: wbox_tr,   6: wbox_bl,   7: wbox_br
    result = [0.0] * 24
    # Left bar <-> Right bar
    result[0:3] = flipped[6:9]     # left_top = old right_top
    result[3:6] = flipped[9:12]    # left_bot = old right_bot
    result[6:9] = flipped[0:3]     # right_top = old left_top
    result[9:12] = flipped[3:6]    # right_bot = old left_bot
    # White box left <-> right
    result[12:15] = flipped[15:18] # wbox_tl = old wbox_tr
    result[15:18] = flipped[12:15] # wbox_tr = old wbox_tl
    result[18:21] = flipped[21:24] # wbox_bl = old wbox_br
    result[21:24] = flipped[18:21] # wbox_br = old wbox_bl
    
    return result

def augment_all_images(dataset_dir, output_dir, multiplier=5):
    """Augment all training images and copy validation set."""
    # Source paths
    src_train_images = Path(dataset_dir) / "images" / "train"
    src_train_labels = Path(dataset_dir) / "labels" / "train"
    src_val_images = Path(dataset_dir) / "images" / "val"
    src_val_labels = Path(dataset_dir) / "labels" / "val"
    
    # Destination paths
    dst_val_images = Path(output_dir) / "images" / "val"
    dst_val_labels = Path(output_dir) / "labels" / "val"
    dst_val_images.mkdir(parents=True, exist_ok=True)
    dst_val_labels.mkdir(parents=True, exist_ok=True)
    
    # Augment training set
    image_files = sorted(src_train_images.glob("*.jpg")) + sorted(src_train_images.glob("*.png")) + sorted(src_train_images.glob("*.jpeg"))
    print(f"Augmenting {len(image_files)} training images with {multiplier}x multiplier...")
    
    augmented_count = 0
    for img_path in image_files:
        label_path = src_train_labels / (img_path.stem + ".txt")
        if label_path.exists():
            augment_image_and_keypoints(str(img_path), str(label_path), output_dir, multiplier)
            augmented_count += multiplier
            
    # Copy validation set as-is (validation data should not be augmented)
    import shutil
    val_image_files = sorted(src_val_images.glob("*.jpg")) + sorted(src_val_images.glob("*.png")) + sorted(src_val_images.glob("*.jpeg"))
    print(f"Copying {len(val_image_files)} validation images...")
    
    copied_val_count = 0
    for img_path in val_image_files:
        label_path = src_val_labels / (img_path.stem + ".txt")
        if label_path.exists():
            # Copy image
            shutil.copy(str(img_path), str(dst_val_images / img_path.name))
            # Copy label
            shutil.copy(str(label_path), str(dst_val_labels / label_path.name))
            copied_val_count += 1
            
    # Generate data.yaml for augmented dataset
    yaml_content = f"""path: {Path(output_dir).as_posix()}
train: images/train
val: images/val

names:
  0: smart_lock

# keypoints: [L_Top, L_Bot, R_Top, R_Bot, WBox_TL, WBox_TR, WBox_BL, WBox_BR]
kpt_shape: [8, 3]
"""
    with open(Path(output_dir) / "data.yaml", "w") as f:
        f.write(yaml_content)
        
    print(f"\nAugmentation complete! New dataset configured in: {output_dir}")
    print(f"Augmented Train Images: {augmented_count} (from {len(image_files)} originals)")
    print(f"Validation Images: {copied_val_count} (copied from {len(val_image_files)} originals)")

if __name__ == "__main__":
    dataset_dir = r"c:\Users\agraw\BarDetection\dataset"
    output_dir = r"c:\Users\agraw\BarDetection\dataset_augmented"
    
    augment_all_images(dataset_dir, output_dir, multiplier=5)
