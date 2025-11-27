# follow_ball_crop.py
import cv2
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm
import subprocess
import os
from collections import deque
from filterpy.kalman import KalmanFilter
from roboflow import Roboflow

# PARAMETERS
INPUT = r"F:\Video\Michael Soccer\20251108 Celtic 13 vs Lightning\GX020003.MP4"
TEMP_VIDEO = "noaudio_output.mp4"
OUTPUT = "follow_ball_4k.mp4"
AUDIO = "audio.aac"    # extracted earlier
CROP_W, CROP_H = 3840, 2160
CONF_THRESH = 0.35
BALL_CLASS_NAME = "sports ball"   # YOLOv8 uses COCO names; if model differs, adjust.
SMOOTHING_WINDOW = 1  # moving-average window in frames (increase to smooth more)
USE_KALMAN = True     # set False to use simple smoothing
DOWNLOADED_MODEL = "yolo11m.pt"   # or yolov8n.pt for speed; ensure model supports COCO sports ball


# ---- Helper funcs ----
def clamp(val, a, b):
    return max(a, min(b, val))

# Simple moving average smoothing
def smooth_positions(positions, window=6):
    smoothed = []
    qx = deque()
    qy = deque()
    sx = sy = 0.0
    for x,y in positions:
        if x is None:
            smoothed.append((None, None))
            continue
        qx.append(x); qy.append(y)
        sx += x; sy += y
        if len(qx) > window:
            sx -= qx.popleft(); sy -= qy.popleft()
        smoothed.append((sx/len(qx), sy/len(qy)))
    return smoothed

# Kalman smoother (2D pos + vel)
def kalman_smooth(positions):
    # setup kalman
    kf = KalmanFilter(dim_x=4, dim_z=2)
    dt = 1.0
    kf.F = np.array([[1,0,dt,0],
                     [0,1,0,dt],
                     [0,0,1,0],
                     [0,0,0,1]])
    kf.H = np.array([[1,0,0,0],
                     [0,1,0,0]])
    kf.P *= 1000.
    kf.R *= 5.
    kf.Q = np.eye(4)*0.01

    smoothed = []
    # initialize with first available position
    for x,y in positions:
        if x is not None:
            kf.x = np.array([x,y,0,0])
            smoothed.append((x,y))
            break
        smoothed.append((None,None))
    started = True
    for i,(x,y) in enumerate(positions[len(smoothed):], start=len(smoothed)):
        kf.predict()
        if x is not None:
            kf.update(np.array([x,y]))
        sx,sy = float(kf.x[0]), float(kf.x[1])
        smoothed.append((sx,sy))
    return smoothed

# ---- Detection pass: get ball center per frame ----
print("Loading model...")
model = YOLO(DOWNLOADED_MODEL)
cap = cv2.VideoCapture(INPUT)
fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Input resolution: {width}x{height}, frames: {total}, fps: {fps}")

positions = []  # (x_center, y_center) per frame; None if no detection

print("Detecting ball per frame (this may take a while)...")
for i in tqdm(range(total)):
    ret, frame = cap.read()
    if not ret:
        positions.append((None,None))
        continue
    # run detection (single-frame)
    results = model.predict(frame, imgsz=1920, conf=CONF_THRESH, max_det=10, verbose=False)  # imgsz can be adjusted
    # results is a list; take first
    r = results[0]
    best = None
    # loop detections and find sports ball (or class id 32)
    if r.boxes is not None and len(r.boxes) > 0:
        for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
            cls_name = model.model.names[int(cls)]
            if cls_name == BALL_CLASS_NAME or int(cls) == 32:
                x1,y1,x2,y2 = map(float, box)
                cx = (x1+x2)/2.0
                cy = (y1+y2)/2.0
                best = (cx, cy, float(conf))
                break
    if best:
        positions.append((best[0], best[1]))
    else:
        positions.append((None,None))
cap.release()

# Optionally save raw positions for debugging
import csv
with open("raw_positions.csv","w",newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame","x","y"])
    for i,(x,y) in enumerate(positions):
        w.writerow([i,x,y])

# ---- Smoothing / interpolation ----
# Fill short gaps with last known pos (simple forward-fill) before smoothing
filled = []
last = None
for x,y in positions:
    if x is None:
        filled.append((None,None))
    else:
        last = (x,y)
        filled.append((x,y))

# Optionally perform more robust gap handling: forward/backward fill
# simple forward/backfill:
for i,(x,y) in enumerate(filled):
    if x is None:
        # look ahead for next known
        j = i+1
        while j < len(filled) and filled[j][0] is None:
            j += 1
        if j < len(filled) and last is not None:
            # interpolate linearly between last and filled[j]
            x0,y0 = last
            x1,y1 = filled[j]
            gap = j - i + 1
            for k in range(i, j):
                t = (k - i + 1) / gap
                filled[k] = (x0*(1-t)+x1*t, y0*(1-t)+y1*t)
        else:
            # keep last known
            filled[i] = last if last is not None else (None,None)
    else:
        last = (x,y)

# Smooth
if USE_KALMAN:
    smoothed = kalman_smooth(filled)
else:
    smoothed = smooth_positions(filled, window=SMOOTHING_WINDOW)

# ---- Cropping and write output ----
# reopen video
cap = cv2.VideoCapture(INPUT)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(TEMP_VIDEO, fourcc, fps, (CROP_W, CROP_H))
frame_idx = 0

print("Writing cropped video...")
for i in tqdm(range(total)):
    ret, frame = cap.read()
    if not ret:
        break
    sx, sy = smoothed[i]
    if sx is None:
        # fallback center of frame
        sx, sy = width/2, height/2
    # compute crop top-left
    cx = int(round(sx))
    cy = int(round(sy))
    x0 = cx - CROP_W//2
    y0 = cy - CROP_H//2
    # clamp to bounds
    x0 = clamp(x0, 0, width - CROP_W)
    y0 = clamp(y0, 0, height - CROP_H)
    crop = frame[y0:y0+CROP_H, x0:x0+CROP_W]
    if crop.shape[1] != CROP_W or crop.shape[0] != CROP_H:
        # pad if needed (shouldn't happen if clamped)
        crop = cv2.resize(crop, (CROP_W, CROP_H))
    # optional: draw circle where ball was (debug)
    # note positions relative to crop:
    rel_x = int(cx - x0); rel_y = int(cy - y0)
    cv2.circle(crop, (rel_x, rel_y), 24, (0,255,255), 4)
    out.write(crop)
    frame_idx += 1

cap.release()
out.release()

# ---- reattach audio (if present) ----
if os.path.exists(AUDIO):
    cmd = ["ffmpeg","-y","-i", TEMP_VIDEO, "-i", AUDIO, "-c:v","copy","-c:a","aac","map","0:v:0","-map","1:a:0", OUTPUT]
    subprocess.run(cmd, check=True)
    os.remove(TEMP_VIDEO)
    print("Finished. Output with audio:", OUTPUT)
else:
    os.rename(TEMP_VIDEO, OUTPUT)
    print("Finished. Output without audio:", OUTPUT)
