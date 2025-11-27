# hf_local_follow_ball.py
import cv2, csv, os, math
import torch
import numpy as np
from tqdm import tqdm
from filterpy.kalman import KalmanFilter
from transformers import DetrImageProcessor, DetrForObjectDetection

# --------- CONFIG ----------
MODEL_ID = "facebook/detr-resnet-50"   # Replace with any HF object-detection model id you have locally
VIDEO_IN = r"F:\Video\Michael Soccer\20251108 Celtic 13 vs Lightning\GX020003.MP4"
VIDEO_OUT = r".\follow_ball_4k.mp4"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_MAX = 1280            # resizing short/long side for model; tweak 1280..1600 for accuracy/speed
CONF_THRESH = 0.35
CROP_W, CROP_H = 3840, 2160  # output 4K
WRITE_DEBUG = True         # draw debug circle on output (set False to remove)
# ---------------------------

print("Device:", DEVICE)
print("Loading model:", MODEL_ID)
processor = DetrImageProcessor.from_pretrained(MODEL_ID)
model = DetrForObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)
model.eval()

# find label index for 'sports ball' (COCO)
id2label = model.config.id2label  # dict like {0:'person', ...}
ball_label_ids = [k for k,v in id2label.items() if 'ball' in v.lower() or 'sports' in v.lower()]
print("id2label sample:", {k:id2label[k] for k in list(id2label)[:10]})
print("Candidate ball label ids:", ball_label_ids)
# prefer exact 'sports ball' if present
ball_label_id = None
for k,v in id2label.items():
    if v.lower() in ("sports ball", "soccer ball", "ball", "sportsball"):
        ball_label_id = k
        break
if ball_label_id is None and ball_label_ids:
    ball_label_id = ball_label_ids[0]   # fallback choose first candidate
print("Using ball_label_id:", ball_label_id, "->", id2label.get(ball_label_id))

# Open video
cap = cv2.VideoCapture(VIDEO_IN)
if not cap.isOpened():
    raise SystemExit("Cannot open input video: " + VIDEO_IN)

fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Input resolution: {W}x{H}, frames: {total}, fps: {fps}")

# Prepare writer (temporary without audio)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (CROP_W, CROP_H))

# Kalman filter for smoothing
kf = KalmanFilter(dim_x=4, dim_z=2)
dt = 1.0
kf.F = np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]], dtype=float)
kf.H = np.array([[1,0,0,0],[0,1,0,0]], dtype=float)
kf.P *= 500.
kf.R *= 5.
kf.Q = np.eye(4) * 0.01
kalman_initialized = False

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

print("Processing frames...")
for i in tqdm(range(total)):
    ret, frame = cap.read()
    if not ret:
        break

    # resize for model inference while preserving aspect ratio
    h0, w0 = frame.shape[:2]
    scale = IMG_MAX / max(h0, w0)
    if scale < 1.0:
        small = cv2.resize(frame, (int(w0*scale), int(h0*scale)))
    else:
        small = frame.copy()
    small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    # HF processor + model
    inputs = processor(images=small_rgb, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs)

    # postprocess: returns list of dicts with 'scores','labels','boxes'
    target_sizes = torch.tensor([small_rgb.shape[:2]]).to(DEVICE)
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=CONF_THRESH)[0]

    # find highest-confidence ball detection (if any)
    chosen = None
    best_score = 0.0
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        lbl = int(label.item())
        if ball_label_id is not None and lbl != ball_label_id:
            continue
        s = float(score.item())
        if s < CONF_THRESH:
            continue
        x0, y0, x1, y1 = box.tolist()
        # convert box center back to original big frame coords
        cx = ((x0 + x1) / 2.0) / scale
        cy = ((y0 + y1) / 2.0) / scale
        chosen = (cx, cy, s)
        best_score = s
        break

    # If not found and results include any 'ball-like' candidate fallback
    if chosen is None and ball_label_id is None:
        # check candidate labels (ball_label_ids)
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            lbl = int(label.item())
            if lbl in ball_label_ids:
                s = float(score.item())
                x0,y0,x1,y1 = box.tolist()
                cx = ((x0 + x1) / 2.0) / scale
                cy = ((y0 + y1) / 2.0) / scale
                chosen = (cx, cy, s)
                best_score = s
                break

    # Kalman predict/update
    if chosen is not None:
        cx, cy, s = chosen
        if not kalman_initialized:
            kf.x = np.array([cx, cy, 0., 0.])
            kalman_initialized = True
        else:
            kf.predict()
            kf.update(np.array([cx, cy]))
    else:
        # no detection this frame — predict only
        if kalman_initialized:
            kf.predict()
        else:
            # fallback center if no track yet
            kf.x = np.array([W/2.0, H/2.0, 0., 0.])
            kalman_initialized = True

    sx, sy = float(kf.x[0]), float(kf.x[1])

    # compute crop top-left and clamp to bounds
    cx_i = int(round(sx)); cy_i = int(round(sy))
    x0 = cx_i - CROP_W//2
    y0 = cy_i - CROP_H//2
    x0 = clamp(x0, 0, W - CROP_W)
    y0 = clamp(y0, 0, H - CROP_H)

    crop = frame[y0:y0+CROP_H, x0:x0+CROP_W]

    if WRITE_DEBUG:
        # draw circle where ball is predicted within crop
        rel_x = cx_i - x0
        rel_y = cy_i - y0
        cv2.circle(crop, (int(rel_x), int(rel_y)), 20, (0,255,255), 4)

    # if crop size mismatches (safety), resize to exactly 4K
    if crop.shape[1] != CROP_W or crop.shape[0] != CROP_H:
        crop = cv2.resize(crop, (CROP_W, CROP_H))

    out.write(crop)

cap.release()
out.release()
print("Done. Output:", VIDEO_OUT)
