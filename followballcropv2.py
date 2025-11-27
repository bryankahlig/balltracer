#!/usr/bin/env python3
"""
track_and_crop_4k.py

End-to-end single-file pipeline:
 - Read an input video
 - Detect the soccer ball per-frame (pluggable detector interface)
 - Track + smooth ball position with a simple 2D Kalman filter + low-pass
 - Compute a 4K crop (3840x2160) centered on the smoothed position,
   clamped inside source frame bounds; if source is smaller, pads to 4K.
 - Write output video.

Usage (example):
    python track_and_crop_4k.py --input input.mp4 --output out_4k.mp4 --detector opencv \
        --crop_w 3840 --crop_h 2160 --smooth_alpha 0.12

Dependencies:
 - Python 3.8+
 - numpy, opencv-python, tqdm
 - Optional (for model adapters): torch, detectron2, mmcv, etc.

Design:
 - Detector interface: subclass BaseDetector and implement detect(frame)->list[dict].
 - The default "opencv" detector uses HoughCircles (fast, dependency-light) and works
   reasonably well on clear balls; replace with a better detector for robust results.
"""

import argparse
import cv2
import numpy as np
from tqdm import tqdm
import math
import sys
import os
from typing import List, Dict, Tuple, Optional

# ----------------------------
# Detector interface & adapters
# ----------------------------
class BaseDetector:
    """
    Detector interface: implement detect(frame) to return a list of detections.
    Each detection is a dict with keys: cx, cy, w, h, score
    Coordinates are in pixels relative to the frame.
    """
    def detect(self, frame: np.ndarray) -> List[Dict]:
        raise NotImplementedError("detect() must be implemented by subclasses")


class OpenCVBallDetector(BaseDetector):
    """
    Simple detector using color conversion + HoughCircles.
    Good as a fallback / quick test. For best results replace with a modern detector.
    """
    def __init__(self,
                 dp=1.2,
                 min_dist=30,
                 param1=100,
                 param2=18,
                 min_radius=4,
                 max_radius=60,
                 use_blur=True):
        self.dp = dp
        self.min_dist = min_dist
        self.param1 = param1
        self.param2 = param2
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.use_blur = use_blur

    def detect(self, frame: np.ndarray) -> List[Dict]:
        # Convert to grayscale + blur
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.use_blur:
            gray = cv2.GaussianBlur(gray, (7, 7), 1.5)

        circles = cv2.HoughCircles(
            gray,
            method=cv2.HOUGH_GRADIENT,
            dp=self.dp,
            minDist=self.min_dist,
            param1=self.param1,
            param2=self.param2,
            minRadius=self.min_radius,
            maxRadius=self.max_radius
        )

        detections = []
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            for (x, y, r) in circles:
                detections.append({
                    "cx": float(x),
                    "cy": float(y),
                    "w": float(r * 2),
                    "h": float(r * 2),
                    "score": 0.8  # Hough doesn't give score; approximate
                })
        return detections


# Example stub for a model-based detector (YOLOv7, Detectron2, etc.)
# Replace the body with your model initialization and inference.
class TemplateModelDetector(BaseDetector):
    """
    Template/guide for implementing a detector that uses a deep model.
    Implement __init__ to load model and detect() to run inference.
    """
    def __init__(self, model_path: Optional[str] = None, device: str = "cuda"):
        # Example: load your model here (PyTorch, Detectron2, MMDetection...)
        self.model_path = model_path
        self.device = device
        # raise NotImplementedError("TemplateModelDetector is a template - implement your model loading")

    def detect(self, frame: np.ndarray) -> List[Dict]:
        # Example pseudocode:
        # outputs = self.model.forward(preprocess(frame))
        # parse outputs -> list of bboxes for class 'ball'
        # convert bboxes to normalized detection dicts
        # return list of dicts like {"cx":..., "cy":..., "w":..., "h":..., "score":...}
        raise NotImplementedError("TemplateModelDetector: replace with your model inference code")


# ----------------------------
# Simple 2D Kalman Filter for position + velocity
# ----------------------------
class Kalman2D:
    def __init__(self, init_x: float, init_y: float,
                 dt: float = 1.0,
                 process_var: float = 1.0,
                 meas_var: float = 50.0):
        # State vector: [x, y, vx, vy]
        self.dt = dt
        self.x = np.array([init_x, init_y, 0., 0.], dtype=float)

        # State covariance
        self.P = np.eye(4, dtype=float) * 500.

        # State transition
        self.F = np.array([
            [1., 0., dt, 0.],
            [0., 1., 0., dt],
            [0., 0., 1., 0.],
            [0., 0., 0., 1.],
        ], dtype=float)

        # Process noise
        q = process_var
        self.Q = np.eye(4, dtype=float) * q

        # Measurement matrix (we measure x and y)
        self.H = np.array([
            [1., 0., 0., 0.],
            [0., 1., 0., 0.]
        ], dtype=float)

        # Measurement noise
        r = meas_var
        self.R = np.eye(2, dtype=float) * r

    def predict(self):
        self.x = self.F.dot(self.x)
        self.P = self.F.dot(self.P).dot(self.F.T) + self.Q

    def update(self, meas_x: float, meas_y: float):
        z = np.array([meas_x, meas_y], dtype=float)
        y = z - self.H.dot(self.x)
        S = self.H.dot(self.P).dot(self.H.T) + self.R
        K = self.P.dot(self.H.T).dot(np.linalg.inv(S))
        self.x = self.x + K.dot(y)
        I = np.eye(self.P.shape[0])
        self.P = (I - K.dot(self.H)).dot(self.P)

    def get_position(self) -> Tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

# ----------------------------
# Helper functions: cropping + padding + smoothing
# ----------------------------
def clamp(v, a, b):
    return max(a, min(b, v))

def compute_crop_top_left(cx: float, cy: float, crop_w: int, crop_h: int,
                          frame_w: int, frame_h: int) -> Tuple[int, int]:
    """Compute top-left coordinate for crop centered at (cx, cy), clamped inside frame."""
    x1 = int(round(cx - crop_w / 2.0))
    y1 = int(round(cy - crop_h / 2.0))
    x1 = clamp(x1, 0, max(0, frame_w - crop_w))
    y1 = clamp(y1, 0, max(0, frame_h - crop_h))
    return x1, y1

def pad_to_size(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """If img is smaller than (out_w,out_h), pad equally (top/bottom,left/right) with black."""
    h, w = img.shape[:2]
    pad_left = max(0, (out_w - w) // 2)
    pad_right = max(0, out_w - w - pad_left)
    pad_top = max(0, (out_h - h) // 2)
    pad_bottom = max(0, out_h - h - pad_top)
    if any([pad_left, pad_right, pad_top, pad_bottom]):
        img = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right,
                                 borderType=cv2.BORDER_CONSTANT, value=[0,0,0])
    return img

# ----------------------------
# Main pipeline
# ----------------------------
def run_pipeline(args):
    # Choose detector
    if args.detector == "opencv":
        detector = OpenCVBallDetector(
            dp=args.hough_dp,
            min_dist=args.hough_min_dist,
            param1=args.hough_param1,
            param2=args.hough_param2,
            min_radius=args.hough_min_radius,
            max_radius=args.hough_max_radius,
            use_blur=not args.no_blur
        )
    elif args.detector == "template":
        detector = TemplateModelDetector(model_path=args.model_path, device=args.device)
    else:
        print(f"[!] Unknown detector '{args.detector}'", file=sys.stderr)
        sys.exit(1)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {args.input}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Output size
    crop_w = int(args.crop_w)
    crop_h = int(args.crop_h)

    # VideoWriter setup
    fourcc = cv2.VideoWriter_fourcc(*args.codec)
    out = cv2.VideoWriter(args.output, fourcc, fps, (crop_w, crop_h), True)
    if not out.isOpened():
        print(f"[!] Warning: could not open VideoWriter with codec {args.codec}. "
              f"Try different codec (e.g., 'mp4v') or re-encode with ffmpeg.", file=sys.stderr)

    # Kalman filter (initialized lazily when first detection appears, else center of frame)
    kf: Optional[Kalman2D] = None
    ema_x = None
    ema_y = None

    # Maximum allowed distance (pixels) between predicted and detection before resetting use
    max_dist_reset = args.max_dist_reset

    pbar = tqdm(total=frame_count or None, desc="Processing frames", unit="frames")

    frame_idx = 0
    last_detection = None  # store last {cx,cy,w,h,score}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)  # list of dicts: cx,cy,w,h,score

        # Choose best detection: highest score, or nearest to previous
        chosen = None
        if detections:
            # sort by score descending
            detections_sorted = sorted(detections, key=lambda d: d.get("score", 0.0), reverse=True)
            chosen = detections_sorted[0]
            # if previous exists, optionally choose detection closest to prev
            if last_detection is not None and args.prefer_nearest:
                ld_cx, ld_cy = last_detection["cx"], last_detection["cy"]
                # find detection with minimum euclidean distance to last
                detections_by_dist = sorted(detections, key=lambda d: (d["cx"]-ld_cx)**2 + (d["cy"]-ld_cy)**2)
                if detections_by_dist:
                    # but only take nearest if not too far from last (avoid switching to noise)
                    nearest = detections_by_dist[0]
                    dist = math.hypot(nearest["cx"]-ld_cx, nearest["cy"]-ld_cy)
                    if dist < args.nearest_max_dist:
                        chosen = nearest

        # Initialize Kalman if needed
        if kf is None:
            if chosen is not None:
                kf = Kalman2D(chosen["cx"], chosen["cy"], dt=1.0, process_var=args.process_var, meas_var=args.meas_var)
                ema_x, ema_y = chosen["cx"], chosen["cy"]
                last_detection = chosen
            else:
                # No detection yet: init to image center
                kf = Kalman2D(src_w / 2.0, src_h / 2.0, dt=1.0, process_var=args.process_var, meas_var=args.meas_var)
                ema_x, ema_y = src_w / 2.0, src_h / 2.0
        else:
            # predict step each frame
            kf.predict()
            if chosen is not None:
                # Check if detection is absurdly far from predicted pos
                pred_x, pred_y = kf.get_position()
                dist = math.hypot(chosen["cx"] - pred_x, chosen["cy"] - pred_y)
                if dist < max_dist_reset:
                    kf.update(chosen["cx"], chosen["cy"])
                else:
                    # If detection is too far, optionally ignore (keeps tracking stable)
                    # But we will still update last_detection for reference
                    pass
                last_detection = chosen
            else:
                # No detection this frame: just continue with prediction
                pass

        # Smoothed position (combine Kalman position and exponential moving average)
        kx, ky = kf.get_position()
        alpha = args.smooth_alpha
        ema_x = alpha * kx + (1.0 - alpha) * ema_x
        ema_y = alpha * ky + (1.0 - alpha) * ema_y

        # Optionally apply a vertical offset so ball isn't perfectly center (like broadcast)
        offset_x = 0
        offset_y = args.vertical_offset  # positive moves crop down so ball is higher in frame

        # Compute crop top-left
        center_x = ema_x + offset_x
        center_y = ema_y + offset_y
        x1, y1 = compute_crop_top_left(center_x, center_y, crop_w, crop_h, src_w, src_h)

        # Crop (if source smaller than crop, crop will clamp x1,y1=0 so we pad later)
        crop = None
        if src_w >= crop_w and src_h >= crop_h:
            crop = frame[y1:y1+crop_h, x1:x1+crop_w]
        else:
            # If any dimension is smaller than desired crop, we extract as much as possible and pad
            # Compute intersection region from clamped x1,y1
            x1 = clamp(int(round(center_x - crop_w/2.0)), 0, max(0, src_w - min(src_w, crop_w)))
            y1 = clamp(int(round(center_y - crop_h/2.0)), 0, max(0, src_h - min(src_h, crop_h)))
            # clip indices
            x2 = min(src_w, x1 + crop_w)
            y2 = min(src_h, y1 + crop_h)
            crop = frame[y1:y2, x1:x2]
            crop = pad_to_size(crop, crop_w, crop_h)

        # Optionally resize crop (if user wants different output size)
        if args.output_w != crop_w or args.output_h != crop_h:
            crop = cv2.resize(crop, (args.output_w, args.output_h), interpolation=cv2.INTER_LINEAR)

        # Optional overlay for debugging (ball pos, bbox)
        if args.debug_overlay:
            # draw chosen detection
            if last_detection is not None:
                # convert detection coords to crop-local coords
                det_cx = last_detection["cx"] - x1
                det_cy = last_detection["cy"] - y1
                det_r = int(max(last_detection.get("w", 10), last_detection.get("h", 10)) / 2.0)
                cv2.circle(crop, (int(round(det_cx)), int(round(det_cy))), det_r, (0,255,255), 2)
            # draw smoothed center
            cx_loc = int(round(center_x - x1))
            cy_loc = int(round(center_y - y1))
            cv2.circle(crop, (cx_loc, cy_loc), 6, (0, 0, 255), -1)
            # frame index
            cv2.putText(crop, f"frame:{frame_idx}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255,255,255), 2)

        # Write to output
        if out.isOpened():
            out.write(crop)
        else:
            # fallback: try to write using cv2.imwrite frames (slow) - but we'll just skip
            pass

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    if out.isOpened():
        out.release()


# ----------------------------
# CLI
# ----------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Detect, track, and crop a soccer ball to 4K.")
    ap.add_argument("--input", required=True, help="Input video file path")
    ap.add_argument("--output", required=True, help="Output video file path (4K recommended mp4)")
    ap.add_argument("--detector", choices=["opencv", "template"], default="opencv",
                    help="Which detector to use. 'opencv' = HoughCircles fallback. 'template' = replace with your model.")
    ap.add_argument("--model-path", default=None, help="Path for model weights (if using template detector)")
    ap.add_argument("--device", default="cuda", help="Device for model (if applicable)")
    ap.add_argument("--crop-w", type=int, default=3840, help="Crop width in px (4K width default)")
    ap.add_argument("--crop-h", type=int, default=2160, help="Crop height in px (4K height default)")
    ap.add_argument("--output-w", type=int, default=3840, help="Output width (after optional resize)")
    ap.add_argument("--output-h", type=int, default=2160, help="Output height (after optional resize)")
    ap.add_argument("--codec", default="mp4v", help="FourCC codec (default mp4v). Use 'avc1'/'mp4v'/'XVID' as needed.")
    ap.add_argument("--smooth-alpha", type=float, default=0.12, help="EMA smoothing alpha applied to Kalman pos")
    ap.add_argument("--process-var", type=float, default=1.0, help="Process variance for Kalman")
    ap.add_argument("--meas-var", type=float, default=60.0, help="Measurement variance for Kalman")
    ap.add_argument("--max-dist-reset", type=float, default=300.0, help="Max allowed detection->prediction distance")
    ap.add_argument("--prefer-nearest", action="store_true", help="Prefer detection nearest to previous over highest score")
    ap.add_argument("--nearest-max-dist", type=float, default=200.0, help="Max distance for prefer_nearest logic")
    ap.add_argument("--vertical-offset", type=float, default=-120.0,
                    help="Vertical offset for crop center (positive moves crop DOWN; negative moves it UP so ball sits higher)")
    ap.add_argument("--debug-overlay", action="store_true", help="Draw detection/tracking overlay on output")
    # Hough params for OpenCV detector
    ap.add_argument("--hough-dp", type=float, default=1.2)
    ap.add_argument("--hough-min-dist", type=float, default=30)
    ap.add_argument("--hough-param1", type=float, default=100)
    ap.add_argument("--hough-param2", type=float, default=18)
    ap.add_argument("--hough-min-radius", type=int, default=4)
    ap.add_argument("--hough-max-radius", type=int, default=60)
    ap.add_argument("--no-blur", action="store_true", help="Don't apply Gaussian blur before HoughCircles")

    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
