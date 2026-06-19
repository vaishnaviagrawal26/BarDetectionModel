import numpy as np
import cv2

def snap_points_to_edges(points, image_np, search_window=25):
    """
    Refines approximate keypoint coordinates by snapping them to the nearest
    strong vertical edge (gradient peak) within a local horizontal search window.
    """
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    
    # Compute horizontal gradients (Sobel-X) to find vertical edges
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_mag = np.abs(sobelx)
    
    height, width = gray.shape
    refined_points = []
    
    for pt in points:
        x, y = int(round(pt[0])), int(round(pt[1]))
        
        # Ensure coordinates are within image bounds
        y = max(0, min(height - 1, y))
        
        # Search horizontally around the point
        x_start = max(0, x - search_window)
        x_end = min(width - 1, x + search_window)
        
        if x_start >= x_end:
            refined_points.append(pt)
            continue
            
        # Get gradient intensities in the horizontal slice at this height
        # To make it robust, we average the gradient over a tiny vertical slice (+/- 2 pixels)
        y_slice_start = max(0, y - 2)
        y_slice_end = min(height - 1, y + 2)
        
        slice_mag = grad_mag[y_slice_start:y_slice_end + 1, x_start:x_end + 1]
        mean_grad = np.mean(slice_mag, axis=0)
        
        # Find the pixel index with the strongest vertical edge
        best_offset = np.argmax(mean_grad)
        refined_x = x_start + best_offset
        
        refined_points.append([float(refined_x), float(y)])
        
    return refined_points

def calculate_distance_point_to_line(point, line_start, line_end):
    """
    Calculates the perpendicular distance from a point to a line segment.
    """
    p = np.array(point, dtype=np.float64)
    a = np.array(line_start, dtype=np.float64)
    b = np.array(line_end, dtype=np.float64)
    
    # Vector of the line
    ab = b - a
    ab_len = np.linalg.norm(ab)
    if ab_len == 0:
        return np.linalg.norm(p - a), a
        
    # Project point p onto the infinite line
    ap = p - a
    t = np.dot(ap, ab) / (ab_len ** 2)
    
    # Get the projection point on the line
    projection = a + t * ab
    
    # Perpendicular distance is the norm of the vector from point to projection
    perp_dist = np.linalg.norm(p - projection)
    
    return perp_dist, projection

def analyze_geometry(left_bar_top, left_bar_bottom, right_bar_top, right_bar_bottom):
    """
    Analyzes the geometric relationship between two hinge bars.
    
    Parameters:
    left_bar_top: (x, y) coordinates of the top end of the left bar
    left_bar_bottom: (x, y) coordinates of the bottom end of the left bar
    right_bar_top: (x, y) coordinates of the top end of the right bar
    right_bar_bottom: (x, y) coordinates of the bottom end of the right bar
    
    Returns:
    dict containing calculated geometric metrics.
    """
    p1 = np.array(left_bar_top, dtype=np.float64)
    p2 = np.array(left_bar_bottom, dtype=np.float64)
    p3 = np.array(right_bar_top, dtype=np.float64)
    p4 = np.array(right_bar_bottom, dtype=np.float64)
    
    # Compute individual heights (lengths)
    left_height = np.linalg.norm(p2 - p1)
    right_height = np.linalg.norm(p4 - p3)
    avg_height = (left_height + right_height) / 2.0
    
    # Midpoints of each bar
    mid_left = (p1 + p2) / 2.0
    mid_right = (p3 + p4) / 2.0
    
    # Perpendicular distance from Left Midpoint to the Right Bar line
    perp_dist_left_to_right, proj_on_right = calculate_distance_point_to_line(mid_left, p3, p4)
    
    # Perpendicular distance from Right Midpoint to the Left Bar line
    perp_dist_right_to_left, proj_on_left = calculate_distance_point_to_line(mid_right, p1, p2)
    
    # Use average perpendicular distance for high precision stability
    perp_distance = (perp_dist_left_to_right + perp_dist_right_to_left) / 2.0
    
    # Scale-invariant ratio
    ratio = perp_distance / avg_height if avg_height > 0 else 0.0
    
    # Simple direct distance between midpoints (for comparison)
    midpoint_distance = np.linalg.norm(mid_right - mid_left)
    
    # Angle of inclination of each bar relative to vertical (in degrees)
    def get_angle(v):
        # returns angle with vertical axis
        dy = v[1]
        dx = v[0]
        return np.degrees(np.arctan2(abs(dx), abs(dy)))
        
    left_angle = get_angle(p2 - p1)
    right_angle = get_angle(p4 - p3)
    avg_angle = (left_angle + right_angle) / 2.0
    
    return {
        "left_height": float(left_height),
        "right_height": float(right_height),
        "avg_height": float(avg_height),
        "mid_left": mid_left.tolist(),
        "mid_right": mid_right.tolist(),
        "proj_on_left": proj_on_left.tolist(),
        "proj_on_right": proj_on_right.tolist(),
        "perp_distance": float(perp_distance),
        "midpoint_distance": float(midpoint_distance),
        "ratio": float(ratio),
        "left_angle": float(left_angle),
        "right_angle": float(right_angle),
        "avg_angle": float(avg_angle)
    }
