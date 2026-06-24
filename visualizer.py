from PIL import Image, ImageDraw, ImageFont
import numpy as np

def draw_annotations(image: Image.Image, detection: dict, geometry: dict) -> Image.Image:
    """
    Renders high-quality visual overlays representing the detection and geometry analysis.
    Draws blue lines for both bars and the lock bounding box.
    """
    # Create a copy to avoid mutating the original image
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated, "RGBA")
    
    # Theme Palette
    COLOR_BLUE = (30, 144, 255, 255)      # Dodger Blue for everything (bars & lock)
    COLOR_LOCK_BG = (30, 144, 255, 35)    # Semi-transparent Blue fill for lock
    COLOR_KPT       = (255, 215, 0, 255)  # Gold for keypoints
    COLOR_DIST_LINE = (255, 69, 0, 220)   # Orange Red for perp distance
    
    # Helper to draw circles
    def draw_circle(center, radius, fill_color, outline_color=None, width=1):
        x, y = center
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=fill_color, outline=outline_color, width=width)
        
    # Helper to draw thick line
    def draw_line(p_start, p_end, color, width=4):
        draw.line([p_start[0], p_start[1], p_end[0], p_end[1]], fill=color, width=width)

    # 1. Draw Smart Lock Bounding Box (or Polygon) in BLUE
    # Check if we have 4 explicit lock points
    if "lock_points" in detection and len(detection["lock_points"]) == 4:
        lp1, lp2, lp3, lp4 = detection["lock_points"]
        # Assuming order: TL, TR, BR, BL or similar polygon order
        draw.polygon([tuple(lp1), tuple(lp2), tuple(lp4), tuple(lp3)], fill=COLOR_LOCK_BG, outline=COLOR_BLUE, width=4)
        
        # Label badge
        xmin = min(lp1[0], lp2[0], lp3[0], lp4[0])
        ymin = min(lp1[1], lp2[1], lp3[1], lp4[1])
        label_w = 110
        draw.rectangle([xmin, ymin - 22, xmin + label_w, ymin], fill=COLOR_BLUE)
        draw.text((xmin + 5, ymin - 19), "🔒 Lock Detected", fill=(255, 255, 255, 255))
        
    elif detection.get("smart_lock_bbox") is not None and sum(detection["smart_lock_bbox"]) > 0:
        xmin, ymin, xmax, ymax = detection["smart_lock_bbox"]
        # Filled semi-transparent blue rectangle
        draw.rectangle([xmin, ymin, xmax, ymax], fill=COLOR_LOCK_BG, outline=COLOR_BLUE, width=4)
        # Label badge
        label_w = 110
        draw.rectangle([xmin, ymin - 22, xmin + label_w, ymin], fill=COLOR_BLUE)
        draw.text((xmin + 5, ymin - 19), "🔒 Lock Detected", fill=(255, 255, 255, 255))

    # 2. Draw Hinge Bar Vectors in BLUE
    p1 = detection.get("left_bar_top")
    p2 = detection.get("left_bar_bottom")
    p3 = detection.get("right_bar_top")
    p4 = detection.get("right_bar_bottom")
    
    if p1 and p2:
        draw_line(p1, p2, COLOR_BLUE, width=6)
    if p3 and p4:
        draw_line(p3, p4, COLOR_BLUE, width=6)

    # 3. Draw Keypoints as glowing nodes
    kpts_info = []
    if p1: kpts_info.append((p1, "L_Top"))
    if p2: kpts_info.append((p2, "L_Bot"))
    if p3: kpts_info.append((p3, "R_Top"))
    if p4: kpts_info.append((p4, "R_Bot"))
    
    if "lock_points" in detection and len(detection["lock_points"]) == 4:
        kpts_info.extend([
            (detection["lock_points"][0], "W_TL"),
            (detection["lock_points"][1], "W_TR"),
            (detection["lock_points"][2], "W_BL"),
            (detection["lock_points"][3], "W_BR")
        ])

    for pt, label in kpts_info:
        draw_circle(pt, 10, (255, 215, 0, 80))
        draw_circle(pt, 5, COLOR_KPT)
        draw.text((pt[0] + 12, pt[1] - 8), label, fill=(255, 255, 255, 255))

    # 4. Draw Midpoints and Perpendicular Distance
    if geometry and "mid_left" in geometry and "proj_on_right" in geometry:
        mid_left = geometry["mid_left"]
        proj_on_right = geometry["proj_on_right"]
        mid_right = geometry["mid_right"]
        
        draw_circle(mid_left, 4, COLOR_BLUE)
        draw_circle(mid_right, 4, COLOR_BLUE)
        
        # Draw Perpendicular Distance projection line
        draw_line(mid_left, proj_on_right, COLOR_DIST_LINE, width=3)
        draw_circle(proj_on_right, 4, COLOR_DIST_LINE)
    
    return annotated
