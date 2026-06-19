import os
import cv2
import numpy as np
from pathlib import Path
from detector import DetectionEngine
from geometry import analyze_geometry

def debug_detection():
    """Test detection on a few sample images and report issues"""
    
    engine = DetectionEngine()
    model_path = "best.pt"
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return
    
    # Get all images from the dataset
    images_dir = Path("dataset/images/train")
    if not images_dir.exists():
        print(f"❌ Images directory not found: {images_dir}")
        return
    
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    print(f"📊 Found {len(image_files)} images to test")
    print("-" * 80)
    
    failed_detections = []
    successful_detections = []
    
    for idx, img_path in enumerate(image_files[:10]):  # Test first 10 images
        print(f"\n[{idx+1}/10] Testing: {img_path.name}")
        
        try:
            # Try two-stage detection
            result = engine.detect_with_crop_refinement(
                str(img_path),
                model_path,
                conf_threshold=0.25,
                kpt_conf_threshold=0.3
            )
            
            keypoints = [
                result["left_bar_top"],
                result["left_bar_bottom"],
                result["right_bar_top"],
                result["right_bar_bottom"]
            ]
            
            # Check for NaN or invalid values
            all_valid = all(
                all(not np.isnan(float(v)) for v in pt) 
                for pt in keypoints
            )
            
            if not all_valid:
                raise ValueError("NaN detected in keypoints")
            
            # Analyze geometry
            geom = analyze_geometry(*keypoints)
            
            # Validate geometry makes sense
            if geom["avg_height"] < 5:
                raise ValueError(f"Bar height too small: {geom['avg_height']:.2f}px")
            
            if geom["perp_distance"] < 1:
                raise ValueError(f"Distance between bars too small: {geom['perp_distance']:.2f}px")
            
            print(f"✅ SUCCESS")
            print(f"   - Bar height: {geom['avg_height']:.2f}px")
            print(f"   - Distance: {geom['perp_distance']:.2f}px")
            print(f"   - Ratio (D/H): {geom['ratio']:.4f}")
            print(f"   - Avg angle: {geom['avg_angle']:.2f}°")
            print(f"   - Keypoint confidences: {result['keypoint_confidences']}")
            
            successful_detections.append({
                'image': img_path.name,
                'geometry': geom,
                'keypoints': keypoints,
                'confidences': result['keypoint_confidences']
            })
            
        except Exception as e:
            print(f"❌ FAILED: {str(e)}")
            failed_detections.append({
                'image': img_path.name,
                'error': str(e)
            })
    
    print("\n" + "="*80)
    print(f"SUMMARY: {len(successful_detections)} successes, {len(failed_detections)} failures")
    
    if failed_detections:
        print("\n⚠️  FAILED DETECTIONS:")
        for fail in failed_detections:
            print(f"  - {fail['image']}: {fail['error']}")
    
    return successful_detections, failed_detections

if __name__ == "__main__":
    debug_detection()
