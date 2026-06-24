import cv2
import os
import shutil
import glob
import numpy as np

# Setup directories
IMG_DIR = "raw_images"
TRAIN_IMG_DIR = "dataset/images/train"
TRAIN_LBL_DIR = "dataset/labels/train"

os.makedirs(TRAIN_IMG_DIR, exist_ok=True)
os.makedirs(TRAIN_LBL_DIR, exist_ok=True)

# Global variables for drawing
points = []
img_copy = None
current_class = 0 # 0 for Lock, 1 for Bar
classes = ["Lock", "Bar"]
colors = [(255, 0, 0), (0, 255, 0)] # Blue for Lock, Green for Bar
required_points = [4, 2] # Lock needs 4 pts, Bar needs 2 pts
bboxes = [] # stores (class_id, [pt1, pt2, ...])

def create_thick_line_polygon(pt1, pt2, thickness=2):
    # Create a 4-point polygon around a line segment
    dx = pt2[0] - pt1[0]
    dy = pt2[1] - pt1[1]
    length = np.sqrt(dx**2 + dy**2)
    if length == 0:
        return [pt1, pt1, pt1, pt1]
    
    # Unit normal vector
    nx = -dy / length
    ny = dx / length
    
    # Offset points
    offset_x = nx * thickness
    offset_y = ny * thickness
    
    p1 = (int(pt1[0] + offset_x), int(pt1[1] + offset_y))
    p2 = (int(pt1[0] - offset_x), int(pt1[1] - offset_y))
    p3 = (int(pt2[0] - offset_x), int(pt2[1] - offset_y))
    p4 = (int(pt2[0] + offset_x), int(pt2[1] + offset_y))
    
    return [p1, p2, p3, p4]

def draw_polygon(img, pts, color, is_closed, thickness=2):
    pts_arr = np.array(pts, np.int32)
    pts_arr = pts_arr.reshape((-1, 1, 2))
    cv2.polylines(img, [pts_arr], is_closed, color, thickness)

def click_event(event, x, y, flags, params):
    global points, img_copy, current_class, bboxes
    
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        cv2.circle(img_copy, (x, y), 3, colors[current_class], -1)
        
        # Draw lines between consecutive points
        if len(points) > 1:
            cv2.line(img_copy, points[-2], points[-1], colors[current_class], 2)
            
        if len(points) == required_points[current_class]:
            if current_class == 0:
                # Close the polygon for Lock
                cv2.line(img_copy, points[-1], points[0], colors[current_class], 2)
                cv2.putText(img_copy, classes[current_class], (points[0][0], points[0][1]-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[current_class], 2)
                bboxes.append((current_class, points))
            elif current_class == 1:
                # Bar is just a line
                cv2.putText(img_copy, classes[current_class], (points[0][0], points[0][1]-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[current_class], 2)
                bboxes.append((current_class, points))
                
            points = []
            
        cv2.imshow("Labeler", img_copy)

def convert_to_obb_yolo(cls_id, pts, img_width, img_height):
    if cls_id == 1:
        # Convert 2-point line to 4-point thin polygon
        polygon_pts = create_thick_line_polygon(pts[0], pts[1], thickness=2)
    else:
        # Lock already has 4 points
        polygon_pts = pts
        
    # Format: class x1 y1 x2 y2 x3 y3 x4 y4 (normalized)
    coords = []
    for p in polygon_pts:
        coords.append(f"{p[0]/img_width:.6f} {p[1]/img_height:.6f}")
        
    return f"{cls_id} " + " ".join(coords)

def redraw_image(img):
    global img_copy, bboxes, points
    img_copy = img.copy()
    
    # Draw completed boxes
    for box in bboxes:
        cls_id, pts = box
        if cls_id == 0:
            draw_polygon(img_copy, pts, colors[cls_id], True)
        elif cls_id == 1:
            cv2.line(img_copy, pts[0], pts[1], colors[cls_id], 2)
            
        cv2.putText(img_copy, classes[cls_id], (pts[0][0], pts[0][1]-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[cls_id], 2)
                    
    # Draw current points in progress
    for i, p in enumerate(points):
        cv2.circle(img_copy, p, 3, colors[current_class], -1)
        if i > 0:
            cv2.line(img_copy, points[i-1], p, colors[current_class], 2)
            
    cv2.imshow("Labeler", img_copy)

def main():
    global img_copy, points, current_class, bboxes
    
    # Get all images
    valid_ext = ('*.jpg', '*.jpeg', '*.png')
    image_paths = []
    for ext in valid_ext:
        image_paths.extend(glob.glob(os.path.join(IMG_DIR, ext)))
        
    if not image_paths:
        print(f"No images found in {IMG_DIR} folder!")
        return

    print(f"Found {len(image_paths)} images. Let's start labeling!")
    print("\n--- NEW INSTRUCTIONS (OBB MODE) ---")
    print("Press '1' on keyboard -> To draw LOCK (Click 4 corners, Blue)")
    print("Press '2' on keyboard -> To draw BAR (Click 2 endpoints, Green)")
    print("Press 's' on keyboard -> To SAVE and go to next image")
    print("Press 'n' on keyboard -> To SKIP image")
    print("Press 'c' on keyboard -> To CLEAR boxes if you make a mistake")
    print("Press 'q' on keyboard -> To QUIT\n")
    
    cv2.namedWindow("Labeler", cv2.WINDOW_NORMAL)
    
    for img_path in image_paths:
        filename = os.path.basename(img_path)
        name_only = os.path.splitext(filename)[0]
        
        lbl_path = os.path.join(TRAIN_LBL_DIR, f"{name_only}.txt")
        new_img_path = os.path.join(TRAIN_IMG_DIR, filename)
        
        if os.path.exists(lbl_path):
            print(f"Skipping {filename} (Already labeled)")
            continue
            
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        img_height, img_width = img.shape[:2]
        
        # Reset for new image
        bboxes = []
        points = []
        current_class = 0 # Default to Lock
        
        print(f"\n[Image: {filename}] Currently drawing: LOCK (Click 4 points)")
        redraw_image(img)
        cv2.setMouseCallback("Labeler", click_event)
        
        while True:
            key = cv2.waitKey(0) & 0xFF
            
            if key == ord('1'):
                current_class = 0
                points = [] # reset points when switching
                print("Switched to drawing: LOCK (Blue Polygon, needs 4 points)")
                redraw_image(img)
            elif key == ord('2'):
                current_class = 1
                points = [] # reset points when switching
                print("Switched to drawing: BAR (Green Line, needs 2 points)")
                redraw_image(img)
            elif key == ord('c'):
                bboxes = []
                points = []
                redraw_image(img)
                print("Cleared all boxes! Draw again.")
            elif key == ord('s'):
                if len(bboxes) > 0:
                    with open(lbl_path, 'w') as f:
                        for box in bboxes:
                            cls_id, pts = box
                            yolo_str = convert_to_obb_yolo(cls_id, pts, img_width, img_height)
                            f.write(yolo_str + "\n")
                    shutil.copy(img_path, new_img_path)
                    print(f"Saved {filename}!")
                    break
                else:
                    print("You haven't drawn anything! Draw or press 'q' to quit.")
            elif key == ord('n'):
                print(f"Skipped {filename}!")
                break
            elif key == ord('q'):
                print("Quitting labeler.")
                cv2.destroyAllWindows()
                return

    print("\nAll images have been labeled!")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
