import os
import torch
import cv2
import json
import numpy as np
from pathlib import Path
from PIL import Image
import inflect
import re

# Import from the local GroundingDINO library
from groundingdino.util.inference import load_model, predict, annotate
import groundingdino.datasets.transforms as T

# --- CONFIGURATION ---
# These paths must match where you cloned the repo and downloaded the weights
CONFIG_PATH = "backend/config/GroundingDINO_SwinT_OGC.py"
CHECKPOINT_PATH = "backend/weights/groundingdino_swint_ogc.pth"

OUTPUT_DIR = Path("assets/analysis_data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def create_enhanced_prompt(user_prompt: str) -> str:
    """Cleans and pluralizes the prompt for better detection results."""
    try:
        p = inflect.engine()
        stop_words = ["detect", "the", "a", "an", "from", "in", "video", "image", "box", "find", "track", "count", "and"]
        clean_prompt = user_prompt.lower()
        for word in stop_words:
            clean_prompt = re.sub(r'\b' + re.escape(word) + r'\b', '', clean_prompt)
        
        keywords = clean_prompt.strip().split()
        target_object = keywords[-1] if keywords else "object"
        
        singular_check = p.singular_noun(target_object)
        singular = singular_check if singular_check else target_object
        plural = p.plural(singular)
        
        return f"{singular} . {plural}"
    except Exception:
        # Fallback if inflect fails or prompt is empty
        return user_prompt

class DetectionAgent:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[AI] Initializing GroundingDINO on: {self.device}")

        # Validation checks
        if not os.path.exists(CONFIG_PATH):
            raise FileNotFoundError(f"Config file not found at: {CONFIG_PATH}")
        if not os.path.exists(CHECKPOINT_PATH):
            raise FileNotFoundError(f"Weights file not found at: {CHECKPOINT_PATH}")

        try:
            # Correctly load the model using local paths
            self.model = load_model(
                model_config_path=CONFIG_PATH, 
                model_checkpoint_path=CHECKPOINT_PATH, 
                device=self.device
            )
            print(f"[AI] Grounding DINO Model Loaded Successfully.")
        except Exception as e:
            print(f"❌ DINO Initialization Error: {e}")
            raise e

        self.BOX_THRESHOLD = 0.35
        self.TEXT_THRESHOLD = 0.25

    def execute(self, video_path: Path, prompt: str = "person") -> Path:
        """
        Analyzes video and returns a JSON file path with detection data.
        """
        enhanced_prompt = create_enhanced_prompt(prompt)
        print(f"[AI] Detecting '{enhanced_prompt}' in {video_path.name}...")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened(): 
            raise ValueError(f"Could not open: {video_path}")

        frame_rate = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # We will process 1 frame every 1 second to save time
        process_interval = int(frame_rate) 
        if process_interval < 1: process_interval = 1

        detections_data = []
        frame_count = 0
        
        # Transform for image preprocessing
        transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        while True:
            ret, frame = cap.read()
            if not ret: break

            # Only process specific frames (e.g., every 1 second)
            if frame_count % process_interval == 0:
                # Prepare image
                image_source = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                image_tensor, _ = transform(image_source, None)

                # Run Inference
                with torch.no_grad():
                    boxes, logits, phrases = predict(
                        model=self.model,
                        image=image_tensor,
                        caption=enhanced_prompt,
                        box_threshold=self.BOX_THRESHOLD,
                        text_threshold=self.TEXT_THRESHOLD,
                        device=self.device
                    )

                # Process results for this frame
                frame_objects = []
                for box, phrase, score in zip(boxes, phrases, logits):
                    # Convert normalized box to pixel coordinates if needed, 
                    # but for timeline we mostly need the timestamp and label.
                    frame_objects.append({
                        "class_name": phrase,
                        "confidence": float(score),
                        # "box": box.tolist() # Uncomment if you need coordinates
                    })

                # Only add to data if objects were found
                if frame_objects:
                    detections_data.append({
                        "frame": frame_count,
                        "timestamp": round(frame_count / frame_rate, 2),
                        "objects": frame_objects
                    })
                
                print(f"  Processed {frame_count}/{total_frames} (found {len(frame_objects)} objects)")

            frame_count += 1

        cap.release()

        # Save to JSON
        output_filename = f"{video_path.stem}_object_detections.json"
        output_path = OUTPUT_DIR / output_filename
        
        with open(output_path, 'w') as f:
            json.dump(detections_data, f, indent=2)

        print(f"[AI] Analysis complete. Saved to {output_path}")
        return output_path

# Singleton instance
detection_agent = DetectionAgent()