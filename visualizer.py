from PIL import Image, ImageDraw, ImageFont
import numpy as np


def draw_annotations(image: Image.Image, detection: dict, geometry: dict) -> Image.Image:
    """
    Renders high-quality visual overlays representing the 8-keypoint detection,
    white box outline, bar lines, perpendicular distance, and tamper status.

    Parameters:
    image     : Original full (uncropped) PIL Image.
    detection : Dict from DetectionEngine with 8 keypoints.
    geometry  : Dict from analyze_full_geometry() with tamper analysis.
    """
    # Create a copy to avoid mutating the original image
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated, "RGBA")

    # ── Extract coordinates ──────────────────────────────────────────
    bbox = detection.get("smart_lock_bbox")

    # Bar keypoints
    p1 = detection["left_bar_top"]
    p2 = detection["left_bar_bottom"]
    p3 = detection["right_bar_top"]
    p4 = detection["right_bar_bottom"]

    # White box corner keypoints
    wbox_tl = detection["wbox_tl"]
    wbox_tr = detection["wbox_tr"]
    wbox_bl = detection["wbox_bl"]
    wbox_br = detection["wbox_br"]

    # Geometry data
    bar_metrics = geometry["bar_metrics"]
    mid_left = bar_metrics["mid_left"]
    mid_right = bar_metrics["mid_right"]
    proj_on_right = bar_metrics["proj_on_right"]
    proj_on_left = bar_metrics["proj_on_left"]

    tamper_status = geometry["tamper_status"]
    tamper_ratio = geometry["tamper_ratio"]
    is_tampered = geometry["is_tampered"]
    bar_distance_cm = geometry["bar_distance_cm"]

    # ── Theme Palette ────────────────────────────────────────────────
    COLOR_LOCK       = (30, 144, 255, 220)    # Dodger Blue  ← lock bbox
    COLOR_LOCK_BG    = (30, 144, 255, 35)     # Semi-transparent Blue fill
    COLOR_LEFT_BAR   = (0, 191, 255, 255)     # Deep Sky Blue
    COLOR_RIGHT_BAR  = (50, 205, 50, 255)     # Lime Green
    COLOR_KPT_BAR    = (255, 215, 0, 255)     # Gold — bar keypoints
    COLOR_KPT_WBOX   = (255, 105, 180, 255)   # Hot Pink — white box keypoints
    COLOR_WBOX_LINE  = (255, 255, 255, 200)   # White — white box outline
    COLOR_DIST_LINE  = (255, 69, 0, 220)      # Orange Red — bar distance line
    COLOR_WIDTH_LINE = (0, 255, 255, 220)     # Cyan — white box width line
    COLOR_NORMAL     = (34, 197, 94, 255)     # Green — normal status
    COLOR_TAMPERED   = (239, 68, 68, 255)     # Red — tampered status

    # Scale-aware sizing
    img_w, img_h = image.size
    scale = max(img_w, img_h) / 1200.0
    kpt_radius_outer = max(int(10 * scale), 6)
    kpt_radius_inner = max(int(5 * scale), 3)
    line_width = max(int(4 * scale), 2)
    bar_line_width = max(int(6 * scale), 3)
    text_offset = max(int(12 * scale), 8)
    badge_height = max(int(50 * scale), 30)

    # ── Helper functions ─────────────────────────────────────────────
    def draw_circle(center, radius, fill_color, outline_color=None, width=1):
        x, y = center
        draw.ellipse(
            [x - radius, y - radius, x + radius, y + radius],
            fill=fill_color, outline=outline_color, width=width
        )

    def draw_line(p_start, p_end, color, width=4):
        draw.line(
            [p_start[0], p_start[1], p_end[0], p_end[1]],
            fill=color, width=width
        )

    def draw_dashed_line(p_start, p_end, color, width=3, dash_len=12, gap_len=6):
        """Draw a dashed line between two points."""
        sx, sy = p_start
        ex, ey = p_end
        dx = ex - sx
        dy = ey - sy
        length = (dx**2 + dy**2) ** 0.5
        if length == 0:
            return
        ux, uy = dx / length, dy / length
        drawn = 0
        while drawn < length:
            seg_end = min(drawn + dash_len, length)
            x1 = sx + ux * drawn
            y1 = sy + uy * drawn
            x2 = sx + ux * seg_end
            y2 = sy + uy * seg_end
            draw.line([x1, y1, x2, y2], fill=color, width=width)
            drawn = seg_end + gap_len

    # ── 1. Lock Bounding Box (blue) ──────────────────────────────────
    if bbox is not None and sum(bbox) > 0:
        xmin, ymin, xmax, ymax = bbox
        draw.rectangle([xmin, ymin, xmax, ymax], fill=COLOR_LOCK_BG, outline=COLOR_LOCK, width=max(int(4 * scale), 2))
        tick = int(18 * scale)
        draw.line([xmin, ymin, xmin + tick, ymin], fill=COLOR_LOCK, width=max(int(4 * scale), 2))
        draw.line([xmin, ymin, xmin, ymin + tick], fill=COLOR_LOCK, width=max(int(4 * scale), 2))
        draw.line([xmax, ymax, xmax - tick, ymax], fill=COLOR_LOCK, width=max(int(4 * scale), 2))
        draw.line([xmax, ymax, xmax, ymax - tick], fill=COLOR_LOCK, width=max(int(4 * scale), 2))

    # ── 2. White Box Outline (4 corners connected) ───────────────────
    draw_line(wbox_tl, wbox_tr, COLOR_WBOX_LINE, width=line_width)
    draw_line(wbox_tr, wbox_br, COLOR_WBOX_LINE, width=line_width)
    draw_line(wbox_br, wbox_bl, COLOR_WBOX_LINE, width=line_width)
    draw_line(wbox_bl, wbox_tl, COLOR_WBOX_LINE, width=line_width)

    # ── 3. Bar Lines (thick) ────────────────────────────────────────
    draw_line(p1, p2, COLOR_LEFT_BAR, width=bar_line_width)
    draw_line(p3, p4, COLOR_RIGHT_BAR, width=bar_line_width)

    # ── 4. White Box Width measurement line (cyan, dashed) ──────────
    # Draw along the top edge of the white box
    wbox_top_mid_left = wbox_tl
    wbox_top_mid_right = wbox_tr
    draw_dashed_line(wbox_top_mid_left, wbox_top_mid_right, COLOR_WIDTH_LINE, width=line_width)
    # Label
    mid_wbox_top = [(wbox_tl[0] + wbox_tr[0]) / 2, (wbox_tl[1] + wbox_tr[1]) / 2]
    draw.text(
        (mid_wbox_top[0] - 30 * scale, mid_wbox_top[1] - 20 * scale),
        f"W = 12 cm",
        fill=COLOR_WIDTH_LINE
    )

    # ── 5. Perpendicular Distance line between bars (orange-red) ────
    # Draw from left bar midpoint to its projection on right bar
    draw_dashed_line(mid_left, proj_on_right, COLOR_DIST_LINE, width=line_width)
    draw_circle(proj_on_right, kpt_radius_inner, COLOR_DIST_LINE)
    # Label the distance
    dist_label_x = (mid_left[0] + proj_on_right[0]) / 2
    dist_label_y = (mid_left[1] + proj_on_right[1]) / 2
    draw.text(
        (dist_label_x - 20 * scale, dist_label_y + 10 * scale),
        f"D = {bar_distance_cm:.2f} cm",
        fill=COLOR_DIST_LINE
    )

    # ── 6. All 8 Keypoints with labels ──────────────────────────────
    bar_kpts = [
        (p1, "L_Top"),
        (p2, "L_Bot"),
        (p3, "R_Top"),
        (p4, "R_Bot"),
    ]
    wbox_kpts = [
        (wbox_tl, "WB_TL"),
        (wbox_tr, "WB_TR"),
        (wbox_bl, "WB_BL"),
        (wbox_br, "WB_BR"),
    ]

    for pt, label in bar_kpts:
        draw_circle(pt, kpt_radius_outer, (255, 215, 0, 80))
        draw_circle(pt, kpt_radius_inner, COLOR_KPT_BAR)
        draw.text((pt[0] + text_offset, pt[1] - text_offset), label, fill=(255, 255, 255, 255))

    for pt, label in wbox_kpts:
        draw_circle(pt, kpt_radius_outer, (255, 105, 180, 80))
        draw_circle(pt, kpt_radius_inner, COLOR_KPT_WBOX)
        draw.text((pt[0] + text_offset, pt[1] - text_offset), label, fill=(255, 255, 255, 255))

    # ── 7. Bar Midpoints ────────────────────────────────────────────
    draw_circle(mid_left, kpt_radius_inner, COLOR_LEFT_BAR)
    draw_circle(mid_right, kpt_radius_inner, COLOR_RIGHT_BAR)

    # ── 8. Tamper Status Badge (top-right corner) ───────────────────
    status_color = COLOR_TAMPERED if is_tampered else COLOR_NORMAL
    badge_text = f"  {tamper_status}  |  Ratio: {tamper_ratio:.2f}"
    badge_w = int(len(badge_text) * 8 * scale)
    badge_x = img_w - badge_w - int(10 * scale)
    badge_y = int(10 * scale)

    # Badge background
    draw.rounded_rectangle(
        [badge_x, badge_y, badge_x + badge_w, badge_y + badge_height],
        radius=int(8 * scale),
        fill=(*status_color[:3], 200),
        outline=(*status_color[:3], 255),
        width=2
    )
    # Badge text
    draw.text(
        (badge_x + int(10 * scale), badge_y + int(badge_height * 0.25)),
        badge_text,
        fill=(255, 255, 255, 255)
    )

    return annotated
