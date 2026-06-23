#!/usr/bin/env python3
"""
Test script to demonstrate the new 8-point calibration system.

Usage:
    python test_calibration.py

This script shows how to:
1. Load labeled data with 8 keypoints
2. Extract bar coordinates and white box corners
3. Calculate calibrated measurements using the white box as reference
"""

import os
import cv2
import numpy as np
from geometry import (
    analyze_geometry_with_calibration,
    calculate_white_box_width,
    analyze_geometry
)

def test_calibration():
    """Test the calibration system with dummy coordinates."""
    
    print("=" * 70)
    print("8-POINT CALIBRATION SYSTEM TEST")
    print("=" * 70)
    
    # Example coordinates (you'll replace these with actual marked points)
    # These are in pixel coordinates
    
    # Bar coordinates (left and right bars)
    left_bar_top = (100, 150)      # Point 1
    left_bar_bottom = (100, 350)   # Point 2
    right_bar_top = (250, 160)     # Point 3
    right_bar_bottom = (250, 360)  # Point 4
    
    # White box coordinates
    wbox_tl = (320, 140)           # Point 5: Top-Left
    wbox_tr = (450, 140)           # Point 6: Top-Right
    wbox_bl = (320, 360)           # Point 7: Bottom-Left
    wbox_br = (450, 360)           # Point 8: Bottom-Right
    
    print("\n1. MARKED POINT COORDINATES (in pixels):")
    print(f"   Left Bar Top:          {left_bar_top}")
    print(f"   Left Bar Bottom:       {left_bar_bottom}")
    print(f"   Right Bar Top:         {right_bar_top}")
    print(f"   Right Bar Bottom:      {right_bar_bottom}")
    print(f"   White Box Top-Left:    {wbox_tl}")
    print(f"   White Box Top-Right:   {wbox_tr}")
    print(f"   White Box Bottom-Left: {wbox_bl}")
    print(f"   White Box Bottom-Right:{wbox_br}")
    
    # Calculate white box dimensions
    print("\n2. WHITE BOX DIMENSIONS:")
    wbox_dims = calculate_white_box_width(wbox_tl, wbox_tr, wbox_bl, wbox_br)
    print(f"   Top Width:    {wbox_dims['width_top']:.2f} px")
    print(f"   Bottom Width: {wbox_dims['width_bottom']:.2f} px")
    print(f"   Avg Width:    {wbox_dims['avg_width']:.2f} px ← Use as calibration reference")
    print(f"   Left Height:  {wbox_dims['height_left']:.2f} px")
    print(f"   Right Height: {wbox_dims['height_right']:.2f} px")
    print(f"   Avg Height:   {wbox_dims['avg_height']:.2f} px")
    
    # Calculate basic bar geometry (without calibration)
    print("\n3. BAR GEOMETRY (WITHOUT CALIBRATION):")
    bar_metrics = analyze_geometry(left_bar_top, left_bar_bottom, right_bar_top, right_bar_bottom)
    print(f"   Left Bar Height:    {bar_metrics['left_height']:.2f} px")
    print(f"   Right Bar Height:   {bar_metrics['right_height']:.2f} px")
    print(f"   Avg Height:         {bar_metrics['avg_height']:.2f} px")
    print(f"   Perp Distance:      {bar_metrics['perp_distance']:.2f} px")
    print(f"   Left Angle:         {bar_metrics['left_angle']:.2f}°")
    print(f"   Right Angle:        {bar_metrics['right_angle']:.2f}°")
    
    # Calculate with calibration
    print("\n4. CALIBRATED MEASUREMENTS (using white box as reference):")
    calibrated = analyze_geometry_with_calibration(
        left_bar_top, left_bar_bottom, right_bar_top, right_bar_bottom,
        wbox_tl, wbox_tr, wbox_bl, wbox_br,
        reference_width_mm=100  # Assume white box is 100mm wide
    )
    
    print(f"\n   Distance Ratio (Bar Distance / White Box Width):")
    print(f"     {calibrated['distance_to_width_ratio']:.4f}")
    print(f"     (This is SCALE-INVARIANT - doesn't depend on camera distance!)")
    
    print(f"\n   If white box width = 100 mm:")
    if calibrated['actual_distance_mm'] is not None:
        print(f"     Estimated bar distance = {calibrated['actual_distance_mm']:.2f} mm")
    
    print("\n5. KEY ADVANTAGES OF THIS APPROACH:")
    print("   ✓ Normalized by known reference (white box width)")
    print("   ✓ Scale-invariant ratio works at any camera distance")
    print("   ✓ Eliminates perspective/zoom variations")
    print("   ✓ More accurate than pixel-only measurements")
    print("   ✓ Can be converted to physical units (mm, cm) if reference is known")
    
    print("\n" + "=" * 70)
    print("NEXT STEPS:")
    print("1. Run: python local_labeler.py")
    print("2. Mark 8 points per image (4 bars + 4 white box corners)")
    print("3. Train model: python train.py")
    print("4. Use calibrated measurements in detection pipeline")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    test_calibration()
