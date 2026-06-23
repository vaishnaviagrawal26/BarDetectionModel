import os
import logging
import numpy as np
import cv2

# Try importing ultralytics for local YOLOv8 pose model detection
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

logger = logging.getLogger(__name__)

# Number of keypoints the model is expected to produce
NUM_KEYPOINTS = 8
# Keypoint indices
KPT_LEFT_BAR_TOP = 0
KPT_LEFT_BAR_BOTTOM = 1
KPT_RIGHT_BAR_TOP = 2
KPT_RIGHT_BAR_BOTTOM = 3
KPT_WBOX_TL = 4
KPT_WBOX_TR = 5
KPT_WBOX_BL = 6
KPT_WBOX_BR = 7


class DetectionEngine:
    """
    Offline local YOLOv8-pose inference engine for detecting smart lock box
    and extracting 8 keypoints:
      - 4 bar endpoints (left_top, left_bottom, right_top, right_bottom)
      - 4 white box corners (top-left, top-right, bottom-left, bottom-right)

    Two-stage pipeline:
      Stage 1 — Run model on the full image to locate the lock (bounding box).
      Stage 2 — Crop + upscale that region and re-run the model for accurate
                 keypoints. Keypoints are then mapped back to original
                 image coordinates.

    This makes the system robust to both zoomed-in and far/wide-angle photos.
    """
    def __init__(self):
        pass

    @staticmethod
    def _build_result_dict(kpts, kpts_conf, lock_bbox=None, lock_found=False, crop_bbox=None):
        """Build a standardised result dictionary from keypoint arrays."""
        return {
            "smart_lock_bbox": lock_bbox,
            "lock_found": lock_found,
            "crop_bbox": crop_bbox,
            # Bar keypoints
            "left_bar_top":     kpts[KPT_LEFT_BAR_TOP].tolist(),
            "left_bar_bottom":  kpts[KPT_LEFT_BAR_BOTTOM].tolist(),
            "right_bar_top":    kpts[KPT_RIGHT_BAR_TOP].tolist(),
            "right_bar_bottom": kpts[KPT_RIGHT_BAR_BOTTOM].tolist(),
            # White box corner keypoints
            "wbox_tl":          kpts[KPT_WBOX_TL].tolist(),
            "wbox_tr":          kpts[KPT_WBOX_TR].tolist(),
            "wbox_bl":          kpts[KPT_WBOX_BL].tolist(),
            "wbox_br":          kpts[KPT_WBOX_BR].tolist(),
            # Confidences for all 8 keypoints
            "keypoint_confidences": kpts_conf.tolist(),
        }

    # ------------------------------------------------------------------
    # Original single-stage method (kept for backward compatibility)
    # ------------------------------------------------------------------
    def detect_via_yolo(self, image_path: str, model_path: str, conf_threshold: float = 0.5,
                        kpt_conf_threshold: float = 0.5):
        """Single-pass detection (works best on already-zoomed images)."""
        if not YOLO_AVAILABLE:
            raise ImportError("Ultralytics library is not installed. Please install it first.")

        model = YOLO(model_path)
        results = model.predict(source=image_path, conf=conf_threshold)

        if len(results) == 0:
            raise RuntimeError("No detection results returned by YOLO model.")

        result = results[0]

        if result.keypoints is None or len(result.keypoints.xy) == 0:
            raise RuntimeError("No keypoints detected in the image.")

        kpts = result.keypoints.xy[0].cpu().numpy()
        kpts_conf = result.keypoints.conf[0].cpu().numpy() if result.keypoints.conf is not None else np.ones(len(kpts))

        if len(kpts) < NUM_KEYPOINTS:
            raise RuntimeError(f"YOLO pose model detected only {len(kpts)} keypoints, but we need {NUM_KEYPOINTS}.")

        low_conf_kpts = np.where(kpts_conf < kpt_conf_threshold)[0]
        if len(low_conf_kpts) > 0:
            logger.warning(f"⚠️ Low confidence keypoints at indices {low_conf_kpts.tolist()} "
                           f"(conf < {kpt_conf_threshold}).")

        bbox = None
        if result.boxes is not None and len(result.boxes.xyxy) > 0:
            bbox = result.boxes.xyxy[0].cpu().numpy().tolist()

        return self._build_result_dict(kpts, kpts_conf, lock_bbox=bbox, lock_found=bbox is not None)

    # ------------------------------------------------------------------
    # NEW: Two-stage detection — handles wide/unzoomed images
    # ------------------------------------------------------------------
    def detect_with_crop_refinement(self, image_path: str, model_path: str,
                                    conf_threshold: float = 0.25,
                                    kpt_conf_threshold: float = 0.3,
                                    crop_padding: float = 0.25,
                                    crop_target_size: int = 640):
        """
        Two-stage detection pipeline:

        Stage 1 — Detect lock on the full image (may be small / far away).
                   Extracts the bounding box.
        Stage 2 — Crop image to the lock region (+ padding), resize to
                   crop_target_size for high-resolution re-inference, detect
                   keypoints, then map them back to original image coordinates.

        Args:
            image_path        : Path to input image.
            model_path        : Path to YOLOv8-pose weights (.pt).
            conf_threshold    : Detection confidence (lower = more sensitive).
            kpt_conf_threshold: Keypoint confidence warning threshold.
            crop_padding      : Fraction of bbox size added as padding on each side.
            crop_target_size  : Pixel size the crop is resized to before Stage 2.

        Returns:
            dict with smart_lock_bbox, crop_bbox, 8 keypoints, confidences.
        """
        if not YOLO_AVAILABLE:
            raise ImportError("Ultralytics library is not installed. Please install it first.")

        model = YOLO(model_path)

        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise RuntimeError(f"Could not read image from path: {image_path}")
        img_h, img_w = img_bgr.shape[:2]

        # ── Stage 1: Full-image pass → try to find the lock bbox ──────
        results = model.predict(source=image_path, conf=conf_threshold, verbose=False)

        lock_bbox = None
        cx0, cy0 = 0, 0
        scale_x, scale_y = 1.0, 1.0
        crop_path_to_use = image_path

        result1 = results[0] if results else None
        lock_found = (
            result1 is not None
            and result1.boxes is not None
            and len(result1.boxes.xyxy) > 0
        )

        if lock_found:
            best_idx = int(result1.boxes.conf.argmax().cpu().numpy())
            bbox = result1.boxes.xyxy[best_idx].cpu().numpy()
            lock_bbox = bbox.tolist()
            logger.info(f"Stage 1 → Lock bbox found: {lock_bbox} ✅")

            # Crop to lock region with padding for accurate Stage 2 inference
            xmin, ymin, xmax, ymax = bbox
            pad_x = (xmax - xmin) * crop_padding
            pad_y = (ymax - ymin) * crop_padding
            cx0 = max(0,     int(xmin - pad_x))
            cy0 = max(0,     int(ymin - pad_y))
            cx1 = min(img_w, int(xmax + pad_x))
            cy1 = min(img_h, int(ymax + pad_y))

            crop_bgr  = img_bgr[cy0:cy1, cx0:cx1]
            crop_h, crop_w = crop_bgr.shape[:2]
            scale_x = crop_w / crop_target_size
            scale_y = crop_h / crop_target_size

            temp_crop_path = "temp_stage2_crop.jpg"
            cv2.imwrite(temp_crop_path, cv2.resize(crop_bgr, (crop_target_size, crop_target_size)))
            crop_path_to_use = temp_crop_path
        else:
            # Lock not found → skip crop, run Stage 2 on the full image
            logger.warning("Stage 1 → Lock bbox NOT found. Running bar detection on full image.")
            cx0, cy0 = 0, 0
            scale_x  = img_w / crop_target_size
            scale_y  = img_h / crop_target_size
            full_resized = cv2.resize(img_bgr, (crop_target_size, crop_target_size))
            temp_crop_path = "temp_stage2_full.jpg"
            cv2.imwrite(temp_crop_path, full_resized)
            crop_path_to_use = temp_crop_path

        # ── Stage 2: Re-run on cropped/full region for all 8 keypoints ──
        try:
            crop_results = model.predict(source=crop_path_to_use, conf=conf_threshold, verbose=False)
        finally:
            if os.path.exists(crop_path_to_use) and crop_path_to_use != image_path:
                os.remove(crop_path_to_use)

        stage2_ok = (
            crop_results
            and crop_results[0].keypoints is not None
            and len(crop_results[0].keypoints.xy) > 0
            and len(crop_results[0].keypoints.xy[0]) >= NUM_KEYPOINTS
        )

        if stage2_ok:
            logger.info("Stage 2 → 8 keypoints detected ✅")
            best_crop_idx = (
                int(crop_results[0].boxes.conf.argmax().cpu().numpy())
                if crop_results[0].boxes is not None else 0
            )
            kpts_crop = crop_results[0].keypoints.xy[best_crop_idx].cpu().numpy()
            kpts_conf = (
                crop_results[0].keypoints.conf[best_crop_idx].cpu().numpy()
                if crop_results[0].keypoints.conf is not None
                else np.ones(len(kpts_crop))
            )
            # Map back to original image coordinates
            kpts_orig = kpts_crop.copy().astype(np.float64)
            kpts_orig[:, 0] = kpts_crop[:, 0] * scale_x + cx0
            kpts_orig[:, 1] = kpts_crop[:, 1] * scale_y + cy0

        elif lock_found and result1.keypoints is not None and len(result1.keypoints.xy) > 0:
            # Final fallback: use Stage 1 keypoints directly (full-image coords already)
            logger.warning("Stage 2 keypoints failed; using Stage 1 keypoints as fallback.")
            kpts_orig = result1.keypoints.xy[best_idx].cpu().numpy()
            kpts_conf = (
                result1.keypoints.conf[best_idx].cpu().numpy()
                if result1.keypoints.conf is not None
                else np.ones(len(kpts_orig))
            )
        else:
            raise RuntimeError(
                "Could not detect bar keypoints in this image. "
                "Try lowering the Confidence Threshold in the sidebar, or use a clearer/closer image."
            )

        if len(kpts_orig) < NUM_KEYPOINTS:
            raise RuntimeError(
                f"Model produced only {len(kpts_orig)} keypoints but {NUM_KEYPOINTS} are required. "
                "Make sure the model was trained with kpt_shape: [8, 3] in data.yaml."
            )

        # Warn on low-confidence keypoints
        low_conf = np.where(kpts_conf < kpt_conf_threshold)[0]
        if len(low_conf) > 0:
            logger.warning(f"⚠️ Low-confidence keypoints at indices {low_conf.tolist()} "
                           f"(conf < {kpt_conf_threshold}).")

        crop_bbox_out = None
        if lock_found:
            crop_bbox_out = [cx0, cy0,
                             cx0 + int(scale_x * crop_target_size),
                             cy0 + int(scale_y * crop_target_size)]

        return self._build_result_dict(
            kpts_orig, kpts_conf,
            lock_bbox=lock_bbox, lock_found=lock_found,
            crop_bbox=crop_bbox_out
        )
