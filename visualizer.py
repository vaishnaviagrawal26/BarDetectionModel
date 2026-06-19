from PIL import Image, ImageDraw, ImageFont
import numpy as np

def draw_annotations(image: Image.Image, detection: dict, geometry: dict) -> Image.Image:
    """
    Renders high-quality visual overlays representing the detection and geometry analysis.
    """
    # Create a copy to avoid mutating the original image
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated, "RGBA")
    
    # Extract coordinates
    bbox = detection["smart_lock_bbox"]
    p1 = detection["left_bar_top"]
    p2 = detection["left_bar_bottom"]
    p3 = detection["right_bar_top"]
    p4 = detection["right_bar_bottom"]
    
    # Extract geometry points
    mid_left = geometry["mid_left"]
    proj_on_right = geometry["proj_on_right"]
    
    # Theme Palette
    COLOR_LOCK    = (30, 144, 255, 220)   # Dodger Blue  ← lock bbox (as user requested)
    COLOR_LOCK_BG = (30, 144, 255, 35)    # Semi-transparent Blue fill
    COLOR_LEFT_BAR  = (0, 191, 255, 255)  # Deep Sky Blue
    COLOR_RIGHT_BAR = (50, 205, 50, 255)  # Lime Green
    COLOR_KPT       = (255, 215, 0, 255)  # Gold
    COLOR_DIST_LINE = (255, 69, 0, 220)   # Orange Red
    
    # Helper to draw circles
    def draw_circle(center, radius, fill_color, outline_color=None, width=1):
        x, y = center
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=fill_color, outline=outline_color, width=width)
        
    # Helper to draw thick line
    def draw_line(p_start, p_end, color, width=4):
        draw.line([p_start[0], p_start[1], p_end[0], p_end[1]], fill=color, width=width)

    # 1. Draw Smart Lock Bounding Box in BLUE — only if lock was detected
    if bbox is not None and sum(bbox) > 0:
        xmin, ymin, xmax, ymax = bbox
        # Filled semi-transparent blue rectangle
        draw.rectangle([xmin, ymin, xmax, ymax], fill=COLOR_LOCK_BG, outline=COLOR_LOCK, width=4)
        # Corner accent ticks (top-left and bottom-right) for precision look
        tick = 18
        draw.line([xmin, ymin, xmin + tick, ymin], fill=COLOR_LOCK, width=4)
        draw.line([xmin, ymin, xmin, ymin + tick], fill=COLOR_LOCK, width=4)
        draw.line([xmax, ymax, xmax - tick, ymax], fill=COLOR_LOCK, width=4)
        draw.line([xmax, ymax, xmax, ymax - tick], fill=COLOR_LOCK, width=4)
        # Label badge
        label_w = 110
        draw.rectangle([xmin, ymin - 22, xmin + label_w, ymin], fill=COLOR_LOCK)
        draw.text((xmin + 5, ymin - 19), "🔒 Lock Detected", fill=(255, 255, 255, 255))

    # 2. Draw Hinge Bar Vectors (Thick lines)
    draw_line(p1, p2, COLOR_LEFT_BAR, width=6)
    draw_line(p3, p4, COLOR_RIGHT_BAR, width=6)

    # 3. Draw Keypoints as glowing nodes
    kpts_info = [
        (p1, "L_Top"),
        (p2, "L_Bot"),
        (p3, "R_Top"),
        (p4, "R_Bot")
    ]
    for pt, label in kpts_info:
        # Outer glow ring
        draw_circle(pt, 10, (255, 215, 0, 80))
        # Inner solid point
        draw_circle(pt, 5, COLOR_KPT)
        # Text label near the point
        draw.text((pt[0] + 12, pt[1] - 8), label, fill=(255, 255, 255, 255))

    # 4. Draw Midpoints
    draw_circle(mid_left, 4, COLOR_LEFT_BAR)
    draw_circle(geometry["mid_right"], 4, COLOR_RIGHT_BAR)

    # 5. Draw Perpendicular Distance projection line
    draw_line(mid_left, proj_on_right, COLOR_DIST_LINE, width=3)
    draw_circle(proj_on_right, 4, COLOR_DIST_LINE)
    
    return annotated
