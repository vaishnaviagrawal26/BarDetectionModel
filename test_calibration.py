#!/usr/bin/env python3
"""
Test script to verify the 8-point tamper detection pipeline.

Usage:
    python test_calibration.py

Tests:
  1. Normal lock scenario (ratio ≈ 5, NORMAL)
  2. Tampered lock scenario (ratio < 5, TAMPERED)
  3. Edge case: bars very close together (ratio >> 5)
"""

from geometry import (
    analyze_full_geometry,
    calculate_white_box_width,
    analyze_geometry,
    WHITE_BOX_WIDTH_CM,
    NORMAL_RATIO_THRESHOLD,
)


def run_test(name, left_top, left_bot, right_top, right_bot,
             wbox_tl, wbox_tr, wbox_bl, wbox_br, expected_status):
    """Run a single test case and print results."""
    print(f"\n{'-' * 60}")
    print(f"TEST: {name}")
    print(f"{'-' * 60}")

    result = analyze_full_geometry(
        left_top, left_bot, right_top, right_bot,
        wbox_tl, wbox_tr, wbox_bl, wbox_br,
    )

    print(f"  White Box Width:  {result['wbox_width_px']:.2f} px  ({result['wbox_width_cm']} cm)")
    print(f"  Bar Distance:     {result['bar_distance_px']:.2f} px  ({result['bar_distance_cm']:.2f} cm)")
    print(f"  Tamper Ratio:     {result['tamper_ratio']:.3f}  (threshold = {NORMAL_RATIO_THRESHOLD})")
    print(f"  Status:           {result['tamper_status']}")

    passed = result["tamper_status"] == expected_status
    icon = "PASS" if passed else "FAIL"
    print(f"  Expected:         {expected_status} - {icon}")
    return passed


def main():
    print("=" * 60)
    print("  8-POINT TAMPER DETECTION PIPELINE - UNIT TESTS")
    print(f"  White box reference = {WHITE_BOX_WIDTH_CM} cm")
    print(f"  Tamper threshold    = ratio < {NORMAL_RATIO_THRESHOLD}")
    print("=" * 60)

    results = []

    # -- Test 1: Normal lock -----------------------------------------
    # White box width = 500 px, bar distance ~ 100 px -> ratio = 5.0
    results.append(run_test(
        name="Normal Lock (ratio ~ 5.0)",
        left_top=(200, 100),   left_bot=(200, 400),
        right_top=(300, 100),  right_bot=(300, 400),
        wbox_tl=(350, 100),    wbox_tr=(850, 100),
        wbox_bl=(350, 400),    wbox_br=(850, 400),
        expected_status="NORMAL",
    ))

    # -- Test 2: Tampered lock (bars pushed apart) -------------------
    # White box width = 500 px, bar distance ~ 200 px -> ratio = 2.5
    results.append(run_test(
        name="Tampered Lock - bars pushed apart (ratio ~ 2.5)",
        left_top=(100, 100),   left_bot=(100, 400),
        right_top=(300, 100),  right_bot=(300, 400),
        wbox_tl=(350, 100),    wbox_tr=(850, 100),
        wbox_bl=(350, 400),    wbox_br=(850, 400),
        expected_status="TAMPERED",
    ))

    # -- Test 3: Bars very close -> high ratio (NORMAL) --------------
    # White box width = 500 px, bar distance ~ 50 px -> ratio = 10.0
    results.append(run_test(
        name="Bars very close together (ratio ~ 10.0)",
        left_top=(200, 100),   left_bot=(200, 400),
        right_top=(250, 100),  right_bot=(250, 400),
        wbox_tl=(350, 100),    wbox_tr=(850, 100),
        wbox_bl=(350, 400),    wbox_br=(850, 400),
        expected_status="NORMAL",
    ))

    # -- Test 4: Borderline case (ratio exactly 5) ------------------
    # White box width = 250 px, bar distance = 50 px -> ratio = 5.0
    results.append(run_test(
        name="Borderline ratio = exactly 5.0",
        left_top=(100, 100),   left_bot=(100, 400),
        right_top=(150, 100),  right_bot=(150, 400),
        wbox_tl=(200, 100),    wbox_tr=(450, 100),
        wbox_bl=(200, 400),    wbox_br=(450, 400),
        expected_status="NORMAL",
    ))

    # -- Summary -----------------------------------------------------
    print(f"\n{'=' * 60}")
    passed = sum(results)
    total = len(results)
    print(f"  RESULTS: {passed}/{total} tests passed")
    if passed == total:
        print("  All tests passed!")
    else:
        print("  Some tests failed - review output above.")
    print("=" * 60)


if __name__ == "__main__":
    main()
