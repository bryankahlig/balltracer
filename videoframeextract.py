import cv2
import os
from tqdm import tqdm

# === CONFIGURATION ===
video_path = r"F:\Video\Michael Soccer\20251108 Celtic 13 vs Lightning\GX020003.MP4"  # Full path to your video
output_dir = r".\training\lightning"   # Folder to save frames
image_format = "jpg"  # "jpg" or "png"
frame_interval = 15   # Extract every 15th frame

# === CREATE OUTPUT DIRECTORY ===
os.makedirs(output_dir, exist_ok=True)

# === OPEN VIDEO ===
video = cv2.VideoCapture(video_path)
if not video.isOpened():
    raise IOError(f"Cannot open video: {video_path}")

frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
fps = video.get(cv2.CAP_PROP_FPS)
print(f"Total frames: {frame_count}, FPS: {fps:.2f}")

# === LOOP THROUGH FRAMES WITH PROGRESS BAR ===
with tqdm(total=frame_count, desc="Extracting frames", unit="frame") as pbar:
    frame_num = 0
    saved_count = 0

    while True:
        ret, frame = video.read()
        if not ret:
            break

        # Only save every Nth frame
        if frame_num % frame_interval == 0:
            filename = os.path.join(output_dir, f"frame_{frame_num:06d}.{image_format}")
            cv2.imwrite(filename, frame)
            saved_count += 1

        frame_num += 1
        pbar.update(1)

video.release()
print(f"✅ Done! Saved {saved_count} frames to {output_dir}")
