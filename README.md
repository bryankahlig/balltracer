Create Python virtual environment
Activate Python virtual environment
.\balltracer\Scripts\activate

Deactivate Python virtual environment
deactivate


Using RoboFlow/YOLO
pip install inference OR pip install inference-gpu
pip install ultralytics opencv-python-headless numpy tqdm filterpy supervision roboflow
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install transformers timm pillow opencv-python-headless filterpy tqdm


Data Models
https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt
https://github.com/ultralytics/ultralytics?tab=readme-ov-file

Using DETR
python -m venv balltracerDETR
.\balltracerDETR\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers timm pillow opencv-python-headless filterpy tqdm


Training data model
Use open source tool named CVAT or COCO Annotator (https://github.com/jsbroks/coco-annotator/wiki/Getting-Started)

COCO Annotator
To Start Run: nerdctl compose up
To Stop: nerdctl compose down

NEXT STEP: Create a COCO definition for training using COCO Annotator
Create export of frames from video that i can then use as training.
C:\Users\bryan\Documents\projects\trainerTools\coco-annotator

Using RFDETR-Soccernet
.\balltracerSoccernet\Script\activate
https://huggingface.co/julianzu9612/RFDETR-Soccernet


# This appears to work well. Going to try this with a longer video
followballcropv2.py
pip install opencv-python
pip install numpy
pip install supervision
pip install mmdet
pip install mmcv
pip install ultralytics   # only if you want YOLO models; optional
pip install onnxruntime   # for ONNX-based detectors; optional
pip install scipy         # for smoothing/filters if needed

python followballcropv2.py --input "F:\Video\Michael Soccer\20251114 Celtic vs NTX United\GX020005.MP4" --output ".\out.mp4"