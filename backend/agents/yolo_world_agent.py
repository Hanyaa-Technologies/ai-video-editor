import torch
import numpy as np
import os
import sys
import requests
from tqdm import tqdm
from pathlib import Path
from ultralytics import YOLO 
from PIL import Image
import cv2

# --- PATH SETUP ---
current_file_path = Path(__file__).resolve()
backend_dir = current_file_path.parent.parent
weights_dir = backend_dir / "weights"
weights_dir.mkdir(parents=True, exist_ok=True)

class YoloWorldAgent:
    def __init__(self, model_size='m'):
        """
        model_size: 's' (small/fast), 'm' (medium/balanced), 'l' (large/slow)
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # We use the v2 version
        self.model_name = f"yolov8{model_size}-worldv2.pt"
        self.model_path = weights_dir / self.model_name
        
        # Official Download URL (Ultralytics Assets)
        self.download_url = f"https://github.com/ultralytics/assets/releases/download/v8.2.0/{self.model_name}"

        print(f"[YOLO-World] Initializing ({self.model_name}) on {self.device}...")

        # 1. Ensure weights exist
        if not self.model_path.exists():
            self.download_weights()
        
        # 2. Load model from specific path
        try:
            self.model = YOLO(str(self.model_path))
            # Optimization
            if self.device == 'cuda':
                self.model.to('cuda')
            print("[YOLO-World] Model Loaded Successfully.")
        except Exception as e:
            print(f"[YOLO-World] FATAL ERROR loading model: {e}")
            raise e

    def download_weights(self):
        print(f"[YOLO-World] Weights not found. Downloading from {self.download_url}...")
        try:
            response = requests.get(self.download_url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            block_size = 1024
            
            with open(self.model_path, 'wb') as f, tqdm(total=total_size, unit='iB', unit_scale=True) as bar:
                for chunk in response.iter_content(chunk_size=block_size):
                    bar.update(len(chunk))
                    f.write(chunk)
            
            print(f"[YOLO-World] Download complete: {self.model_path}")
            
        except Exception as e:
            print(f"[YOLO-World] Download failed: {e}")
            # Clean up partial file
            if self.model_path.exists():
                self.model_path.unlink()
            raise RuntimeError(f"Could not download YOLO-World weights.")

    def detect(self, image, text_prompts: list, conf_threshold=0.10):
        """
        image: CV2 BGR image or Path
        text_prompts: List of strings e.g., ["girl", "broomstick"]
        """
        # 1. Set the classes dynamically
        self.model.set_classes(text_prompts)

        # 2. Run Prediction
        # conf=0.10 is low to ensure we catch objects (we filter later if needed)
        results = self.model.predict(image, conf=conf_threshold, verbose=False)
        
        boxes_out = []
        scores_out = []
        labels_out = []

        # 3. Parse Results
        for r in results:
            if r.boxes:
                # Iterate through detections
                for box in r.boxes:
                    # Get coordinates [x1, y1, x2, y2]
                    coords = box.xyxy[0].cpu().numpy().tolist()
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    
                    # Map ID back to text label
                    if cls_id < len(text_prompts):
                        label_name = text_prompts[cls_id]
                    else:
                        label_name = "unknown"

                    boxes_out.append(coords)
                    scores_out.append(conf)
                    labels_out.append(label_name)

        if len(boxes_out) > 0:
            unique_labels = list(set(labels_out))
            print(f"[YOLO-World] Found {len(boxes_out)} objects: {unique_labels}")
        else:
            print(f"[YOLO-World] No objects found for: {text_prompts}")
        
        return boxes_out, scores_out

# Singleton Instance
try:
    yolo_world = YoloWorldAgent(model_size='m') 
except Exception as e:
    print(f"FATAL: Failed to init YOLO World: {e}")
    yolo_world = None