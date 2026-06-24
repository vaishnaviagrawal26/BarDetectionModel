import cv2
import numpy as np
import math
import sys
import os

# Global variables
points = []
img_copy = None
original_img = None

def click_event(event, x, y, flags, params):
    global points, img_copy
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 6:
            points.append((x, y))
            # Draw the point on the image
            cv2.circle(img_copy, (x, y), 5, (0, 255, 255), -1)
            
            # Label the point
            if len(points) == 1:
                label = "Left Bar Top"
            elif len(points) == 2:
                label = "Left Bar Bottom"
            elif len(points) == 3:
                label = "Right Bar Top"
            elif len(points) == 4:
                label = "Right Bar Bottom"
            elif len(points) == 5:
                label = "Lock Pt 1"
            else:
                label = "Lock Pt 2"
                
            color = (0, 255, 0) if len(points) <= 4 else (255, 0, 0)
                
            cv2.putText(img_copy, label, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.imshow("Image", img_copy)
            
            if len(points) == 6:
                print("\nAll 6 points marked. Calculating...")
                calculate_measurements()

def calculate_measurements():
    global points, original_img
    
    final_img = original_img.copy()
    
    # Extract points
    l_top, l_bot = points[0], points[1]
    r_top, r_bot = points[2], points[3]
    lock_pt1, lock_pt2 = points[4], points[5]
    
    # 1. Draw Left Bar and Right Bar lines
    cv2.line(final_img, l_top, l_bot, (0, 255, 255), 3) # Yellow
    cv2.line(final_img, r_top, r_bot, (0, 255, 0), 3)   # Green
    
    # 2. Draw line for distance between bars
    mid_l = ((l_top[0] + l_bot[0]) // 2, (l_top[1] + l_bot[1]) // 2)
    mid_r = ((r_top[0] + r_bot[0]) // 2, (r_top[1] + r_bot[1]) // 2)
    cv2.line(final_img, mid_l, mid_r, (0, 0, 255), 3)   # Red line for Gap
    
    # 3. Draw line for the Lock width (12 cm)
    cv2.line(final_img, lock_pt1, lock_pt2, (255, 0, 0), 3) # Blue line for Lock
    
    # 4. Draw a big Blue Box that covers both Lock and Bar (Bounding box of all points)
    all_x = [p[0] for p in points]
    all_y = [p[1] for p in points]
    min_x, max_x = min(all_x) - 20, max(all_x) + 20
    min_y, max_y = min(all_y) - 20, max(all_y) + 20
    # Ensure coordinates are within image bounds
    min_x, min_y = max(0, min_x), max(0, min_y)
    cv2.rectangle(final_img, (min_x, min_y), (max_x, max_y), (255, 0, 0), 3)
    cv2.putText(final_img, "Lock & Bar Detected", (min_x, min_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    # Calculate Distances
    lock_pixels = math.sqrt((lock_pt1[0] - lock_pt2[0])**2 + (lock_pt1[1] - lock_pt2[1])**2)
    gap_pixels = math.sqrt((mid_l[0] - mid_r[0])**2 + (mid_l[1] - mid_r[1])**2)
    
    if lock_pixels == 0:
        print("Error: Lock points are identical.")
        return
        
    pixels_per_cm = lock_pixels / 12.0
    gap_cm = gap_pixels / pixels_per_cm
    
    # Put text near the lines
    cv2.putText(final_img, "12.0 cm", ((lock_pt1[0]+lock_pt2[0])//2, (lock_pt1[1]+lock_pt2[1])//2 - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.putText(final_img, f"Gap: {gap_cm:.2f} cm", ((mid_l[0]+mid_r[0])//2, (mid_l[1]+mid_r[1])//2 - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # Add results box at top-left
    text_lines = [
        f"Lock Width: 12.0 cm ({lock_pixels:.1f} px)",
        f"Bar Gap: {gap_cm:.2f} cm ({gap_pixels:.1f} px)",
        f"Ratio (Lock/Gap): 1 : {lock_pixels/gap_pixels if gap_pixels > 0 else 0:.2f}"
    ]
    
    y0, dy = 30, 30
    for i, line in enumerate(text_lines):
        y = y0 + i * dy
        cv2.putText(final_img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(final_img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    # Save the result
    out_name = "measured_result.jpg"
    cv2.imwrite(out_name, final_img)
    print(f"\n--- Results saved to {out_name} ---")
    
    # Show final image
    cv2.imshow("Result (Press any key to exit)", final_img)

def main(image_path):
    global img_copy, original_img
    
    # Load the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return
        
    original_img = img.copy()
    img_copy = img.copy()
    
    print("--- NEW INSTRUCTIONS ---")
    print("1. Click Left Bar Top")
    print("2. Click Left Bar Bottom")
    print("3. Click Right Bar Top")
    print("4. Click Right Bar Bottom")
    print("5. Click Lock Point 1 (Start of 12cm)")
    print("6. Click Lock Point 2 (End of 12cm)")
    print("Total 6 points need to be marked.")
    
    cv2.imshow("Image", img_copy)
    cv2.setMouseCallback("Image", click_event)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        print("Usage: python measure_points.py <path_to_image>")
        img_path = input("Enter the path to your image: ")
    
    main(img_path)
