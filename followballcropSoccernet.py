import cv2
import torch
from tqdm import tqdm
from transformers import AutoImageProcessor, DetrForObjectDetection
from PIL import Image
import numpy as np
import os
from inference import RFDETRSoccerNet

# Load model and processor
model_name = "julianzu9612/RFDETR-Soccernet"
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoImageProcessor.from_pretrained(model_name)
#model = DetrForObjectDetection.from_pretrained(model_name).to(device)
model = RFDETRSoccerNet()

# Input video
input_video = r"F:\Video\Michael Soccer\20251108 Celtic 13 vs Lightning\GX020003.MP4"
output_video = "output_4k_tracked.mp4"
os.makedirs("frames", exist_ok=True)

# Video properties
cap = cv2.VideoCapture(input_video)
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Target crop size (4K resolution)
target_w, target_h = 3840, 2160

# Video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_video, fourcc, fps, (target_w, target_h))

print(f"Processing {frame_count} frames...")

# Initialize ball position
last_ball_x, last_ball_y = width // 2, height // 2

for _ in tqdm(range(frame_count)):
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to PIL for processing
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inputs = processor(images=pil_img, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([pil_img.size[::-1]]).to(device)
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.5)[0]

    # Find the soccer ball
    ball_x, ball_y = last_ball_x, last_ball_y
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        if model.config.id2label[label.item()].lower() == "ball":
            x1, y1, x2, y2 = box
            ball_x = int((x1 + x2) / 2)
            ball_y = int((y1 + y2) / 2)
            last_ball_x, last_ball_y = ball_x, ball_y
            break

    # Define crop area centered on ball
    left = max(0, min(width - target_w, ball_x - target_w // 2))
    top = max(0, min(height - target_h, ball_y - target_h // 2))
    right = left + target_w
    bottom = top + target_h

    cropped = frame[top:bottom, left:right]
    out.write(cropped)

cap.release()
out.release()
print("✅ Cropped video saved:", output_video)
