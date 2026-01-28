# backend/agents/object_detection_agent.py
import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from pathlib import Path
import json
import cv2
from PIL import Image

# --- 1. USE A POWERFUL GROUNDING MODEL ---
MODEL_ID = "IDEA-Research/grounding-dino-base"
# ----------------------------------------

dino_processor = None
dino_model = None
device = "cuda" if torch.cuda.is_available() else "cpu"

def load_dino_model():
    """Loads the Grounding DINO model and processor into global variables."""
    global dino_processor, dino_model
    print(f"Loading Grounding DINO model ('{MODEL_ID}')... (This will download on first run)")
    try:
        dino_processor = AutoProcessor.from_pretrained(MODEL_ID)
        dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(device)
        print("Grounding DINO model loaded successfully.")
    except Exception as e:
        print(f"!!! CRITICAL ERROR: Could not load Grounding DINO model. Object detection will be disabled. Error: {e}")

def execute(video_path: Path) -> Path:
    """Processes a video with Grounding DINO to detect objects based on text prompts."""
    global dino_processor, dino_model
    if dino_model is None:
        load_dino_model()
    
    if dino_model is None:
        raise RuntimeError("Grounding DINO model is not available.")

    print(f"Starting Grounding DINO object detection for {video_path.name}...")
    
    # --- 2. DEFINE THE OBJECTS WE WANT TO FIND ---
    # This is the key change. We tell the model what to look for.
    # You can customize this list based on your videos.
    text_queries = ["person", "dog", "hut", "broom", "pot", "tree"]
    # ---------------------------------------------

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")

    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    all_frame_detections = []
    frame_number = 0

    while True:
        ret, frame = cap.read()
        if not ret: break

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # Join the queries into a single string for the model
        texts = [text_queries]

        # Prepare inputs
        inputs = dino_processor(images=image, text=texts, return_tensors="pt").to(device)
        
        # Run inference
        with torch.no_grad():
            outputs = dino_model(**inputs)
        
        # Process results
        results = dino_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=0.4,
            target_sizes=[image.size[::-1]]
        )

        frame_detections = {"frame": frame_number, "timestamp": frame_number / frame_rate, "objects": []}
        
        # Extract the detections for our single image
        result = results[0]
        for score, label, box in zip(result["scores"], result["labels"], result["boxes"]):
            detected_object = {
                "class_name": label,
                "confidence": round(score.item(), 4),
                "box": {"x1": round(box[0].item()), "y1": round(box[1].item()), "x2": round(box[2].item()), "y2": round(box[3].item())}
            }
            frame_detections["objects"].append(detected_object)
            
        all_frame_detections.append(frame_detections)
        frame_number += 1
        if frame_number % 10 == 0: print(f"  Processed frame {frame_number}...")

    cap.release()
    
    output_filename = f"{video_path.stem}_object_detections.json"
    output_path = Path("assets/analysis_data") / output_filename
    
    with open(output_path, 'w') as f:
        json.dump(all_frame_detections, f, indent=2)
        
    print(f"Object detection complete. Data saved to {output_path.name}")
    return output_path