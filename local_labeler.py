import os
import cv2
import glob
import random
import shutil
import numpy as np

# Define directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "raw_images")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# Labels structure
SPLITS = ["train", "val"]
for split in SPLITS:
    os.makedirs(os.path.join(DATASET_DIR, "images", split), exist_ok=True)
    os.makedirs(os.path.join(DATASET_DIR, "labels", split), exist_ok=True)

# State variables for mouse callback
clicks = []
current_img_display = None
img_w, img_h = 0, 0

KEYPOINT_LABELS = [
    "Left Bar Top (L_Top)",
    "Left Bar Bottom (L_Bot)",
    "Right Bar Top (R_Top)",
    "Right Bar Bottom (R_Bot)",
    "White Box Top-Left (WBox_TL)",
    "White Box Top-Right (WBox_TR)",
    "White Box Bottom-Left (WBox_BL)",
    "White Box Bottom-Right (WBox_BR)"
]

def mouse_callback(event, x, y, flags, param):
    global clicks, current_img_display
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(clicks) < 8:
            clicks.append((x, y))
            # Draw point
            idx = len(clicks) - 1
            color = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 0, 255),
                     (0, 255, 255), (255, 255, 0), (255, 128, 0), (128, 0, 255)][idx]
            cv2.circle(current_img_display, (x, y), 6, color, -1)
            cv2.putText(current_img_display, f"{idx+1}: {KEYPOINT_LABELS[idx].split(' ')[0]}", 
                        (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.imshow("Labeler", current_img_display)

def label_images():
    global clicks, current_img_display, img_w, img_h
    
    if not os.path.exists(RAW_DIR):
        os.makedirs(RAW_DIR)
        print(f"\n[INFO] Created directory: {RAW_DIR}")
        print("Please copy all your raw lock images (.jpg, .png, etc.) into this folder and run this script again.")
        return

    images = glob.glob(os.path.join(RAW_DIR, "*.jpg")) + \
             glob.glob(os.path.join(RAW_DIR, "*.png")) + \
             glob.glob(os.path.join(RAW_DIR, "*.jpeg"))
             
    if not images:
        print(f"\n[WARNING] No images found in {RAW_DIR}.")
        print("Please place your training images inside it (aim for 20 to 50 images) and run this script.")
        return

    print(f"\nFound {len(images)} raw images. Starting interactive labeler...")
    print("INSTRUCTIONS for each image:")
    print("1. CROP: First, draw a box around the lock area and press ENTER or SPACE to crop. Press 'c' to skip cropping.")
    print("2. MARK POINTS: Click 8 points in sequence:")
    print("   - Click 1: Top of Left Bar")
    print("   - Click 2: Bottom of Left Bar")
    print("   - Click 3: Top of Right Bar")
    print("   - Click 4: Bottom of Right Bar")
    print("   - Click 5: White Box Top-Left Corner")
    print("   - Click 6: White Box Top-Right Corner")
    print("   - Click 7: White Box Bottom-Left Corner")
    print("   - Click 8: White Box Bottom-Right Corner")
    print("3. Actions:")
    print("   - Press 'r' to RESET clicks if you made a mistake.")
    print("   - Press 's' to SKIP this image.")
    print("   - Press 'q' to SAVE and EXIT labeling.")
    print("   - Once 8 points are clicked, press ANY other key (e.g. Space or Enter) to save and go to the next image.\n")

    labeled_count = 0
    labeled_items = []

    for i, img_path in enumerate(images):
        orig_img = cv2.imread(img_path)
        if orig_img is None:
            continue
            
        # Resize image if it's too large to fit on screen
        max_dim = 1280
        h, w = orig_img.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            orig_img = cv2.resize(orig_img, (new_w, new_h))
            
        print(f"\n[{i+1}/{len(images)}] Cropping image: {os.path.basename(img_path)}")
        # CROP STEP
        crop_win = "Cropper - Press ENTER to confirm, 'c' to skip"
        cv2.namedWindow(crop_win, cv2.WINDOW_NORMAL)
        roi = cv2.selectROI(crop_win, orig_img, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(crop_win)
        
        if roi[2] > 0 and roi[3] > 0:
            x, y, w, h = roi
            img = orig_img[y:y+h, x:x+w]
        else:
            img = orig_img.copy()

        img_h, img_w = img.shape[:2]
        clicks = []
        
        # LABELING STEP
        cv2.namedWindow("Labeler", cv2.WINDOW_NORMAL)
        current_img_display = img.copy()
        cv2.imshow("Labeler", current_img_display)
        cv2.setMouseCallback("Labeler", mouse_callback)

        while True:
            # Set title with progress
            window_title = f"Labeler [{i+1}/{len(images)}] - Click: {KEYPOINT_LABELS[min(len(clicks), 7)] if len(clicks) < 8 else 'Ready (Press Key to Save)'}"
            cv2.setWindowTitle("Labeler", window_title)
            
            key = cv2.waitKey(100) & 0xFF
            
            if key == ord('r'): # Reset
                clicks = []
                current_img_display = img.copy()
                cv2.imshow("Labeler", current_img_display)
                print("Clicks reset for current image.")
            elif key == ord('s'): # Skip
                print(f"Skipping {os.path.basename(img_path)}...")
                break
            elif key == ord('q'): # Quit
                print("Exiting labeler...")
                cv2.destroyAllWindows()
                return
            elif len(clicks) == 8 and key not in [255, ord('r'), ord('s'), ord('q')]:
                # 8 points labeled, key pressed -> Save annotation!
                # Calculate bounding box enclosing all 8 points with padding
                xs = [pt[0] for pt in clicks]
                ys = [pt[1] for pt in clicks]
                
                xmin, xmax = min(xs), max(xs)
                ymin, ymax = min(ys), max(ys)
                
                # Bounding box width/height
                bw = xmax - xmin
                bh = ymax - ymin
                
                # Add 25% padding
                pad_x = max(bw * 0.25, 20)
                pad_y = max(bh * 0.25, 20)
                
                box_xmin = max(0, xmin - pad_x)
                box_xmax = min(img_w, xmax + pad_x)
                box_ymin = max(0, ymin - pad_y)
                box_ymax = min(img_h, ymax + pad_y)
                
                # Convert bounding box to YOLO format: normalized x_center, y_center, width, height
                bx_center = (box_xmin + box_xmax) / 2.0 / img_w
                by_center = (box_ymin + box_ymax) / 2.0 / img_h
                b_width = (box_xmax - box_xmin) / img_w
                b_height = (box_ymax - box_ymin) / img_h
                
                # Keypoints in YOLOv8 Pose format: normalized x, y, visibility (2 = visible)
                kpt_str = ""
                for px, py in clicks:
                    nx = px / img_w
                    ny = py / img_h
                    kpt_str += f" {nx:.6f} {ny:.6f} 2"
                
                # Complete annotation line: class_idx (0) + box_coords + keypoints
                yolo_line = f"0 {bx_center:.6f} {by_center:.6f} {b_width:.6f} {b_height:.6f}{kpt_str}\n"
                
                # Keep tracked in list for final splitting
                labeled_items.append((img_path, img, yolo_line))
                labeled_count += 1
                print(f"Labeled: {os.path.basename(img_path)} ({labeled_count} complete)")
                break

        cv2.destroyWindow("Labeler")

    if labeled_count > 0:
        # Guarantee splits are populated
        # Shuffle for randomness
        random.shuffle(labeled_items)
        
        if labeled_count == 1:
            # Duplicate the single image into both train and val so training can proceed
            splits_mapping = {"train": [labeled_items[0]], "val": [labeled_items[0]]}
        else:
            # Put at least 1 in validation, and the rest in train (up to 15% validation)
            val_size = max(1, int(labeled_count * 0.15))
            splits_mapping = {
                "val": labeled_items[:val_size],
                "train": labeled_items[val_size:]
            }
            
        for split, items in splits_mapping.items():
            for img_path, img_data, label_content in items:
                base_name = os.path.splitext(os.path.basename(img_path))[0]
                dest_img_path = os.path.join(DATASET_DIR, "images", split, f"{base_name}.jpg")
                dest_lbl_path = os.path.join(DATASET_DIR, "labels", split, f"{base_name}.txt")
                cv2.imwrite(dest_img_path, img_data)
                with open(dest_lbl_path, "w") as f:
                    f.write(label_content)
                print(f"Copied to {split}: {base_name}.jpg")
    
    # Write data.yaml file
    yaml_content = f"""path: {DATASET_DIR.replace(chr(92), '/')}
train: images/train
val: images/val

names:
  0: smart_lock

# keypoints: [L_Top, L_Bot, R_Top, R_Bot, WBox_TL, WBox_TR, WBox_BL, WBox_BR]
kpt_shape: [8, 3]
"""
    with open(os.path.join(DATASET_DIR, "data.yaml"), "w") as f:
        f.write(yaml_content)
        
    print(f"\n[SUCCESS] Labeling round finished! Labeled: {labeled_count} images.")
    print(f"Dataset configurations written to: {os.path.join(DATASET_DIR, 'data.yaml')}")
    print("\nNext, run the training script to start local YOLOv8 training:")
    print("  python train.py")

if __name__ == "__main__":
    label_images()
