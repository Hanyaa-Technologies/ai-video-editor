# backend/agents/gfpgan_agent.py

import sys
from pathlib import Path
import cv2
import torch
import shutil
import uuid
import subprocess
import numpy as np

# --- 1. IMPORT THE GFPGAN CLASS ---
try:
    from gfpgan import GFPGANer
except ImportError:
    raise ImportError("The 'gfpgan' package is not installed correctly. Please run 'pip install gfpgan'.")
# ------------------------------------

# --- 2. MODEL LOADING (runs once at startup) ---
print("Initializing AI Face Restoration Engine (GFPGAN)...")
enhancer = None
if torch.cuda.is_available():
    try:
        # Initialize the GFPGAN model.
        # It will automatically download the required model weights on first run.
        # 'GFPGANv1.4' is the latest high-quality model.
        enhancer = GFPGANer(
            model_path='https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth',
            upscale=2,
            arch='clean',
            channel_multiplier=2,
            bg_upsampler=None # We'll handle background upscaling separately if needed
        )
        print("GFPGAN model loaded successfully.")
    except Exception as e:
        print(f"CRITICAL ERROR: Could not load the GFPGAN model. Face restoration will fail. Error: {e}")
        enhancer = None
else:
    print("WARNING: No GPU found. AI Face Restoration will be disabled.")
# -----------------------------------------------

TEMP_DIR = Path("assets/temp")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# --- 3. THE EXECUTION FUNCTION ---
def execute(input_path: Path, output_path: Path):
    """
    Enhances and restores faces in a video frame by frame using the GFPGAN model.
    """
    if enhancer is None:
        raise RuntimeError("GFPGAN model is not available. Check server logs for loading errors.")

    print(f"Starting AI Face Restoration with GFPGAN for {input_path.name}...")

    job_id = str(uuid.uuid4())
    job_temp_dir = TEMP_DIR / job_id
    temp_video_path = job_temp_dir / "restored_silent.mp4"
    audio_path = job_temp_dir / "original_audio.aac"
    job_temp_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Step 1: Extract original audio
        print("Step 1/3: Extracting audio...")
        cmd_audio = ["ffmpeg", "-i", str(input_path), "-vn", "-acodec", "copy", str(audio_path), "-y"]
        subprocess.run(cmd_audio, capture_output=True, text=True)

        # Step 2: Process the video frame by frame
        cap = cv2.VideoCapture(str(input_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # GFPGAN can upscale, so we calculate the output size
        out_width, out_height = width * enhancer.upscale, height * enhancer.upscale
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(temp_video_path), fourcc, fps, (out_width, out_height))

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Step 2/3: Enhancing {frame_count} frames with GFPGAN...")
        
        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            frame_num += 1
            if frame_num % 50 == 0: print(f"  - Processing frame {frame_num}/{frame_count}")
            
            # The enhancer's `enhance` method finds and restores faces in the frame
            _, _, restored_frame = enhancer.enhance(
                frame, has_aligned=False, only_center_face=False, paste_back=True)
            
            out.write(restored_frame)

        cap.release()
        out.release()
        print("Face enhancement successful.")

        # Step 3: Add audio back
        print("Step 3/3: Adding audio back...")
        if audio_path.exists() and audio_path.stat().st_size > 0:
            cmd_merge = ["ffmpeg", "-i", str(temp_video_path), "-i", str(audio_path), "-c", "copy", "-map", "0:v:0", "-map", "1:a:0", str(output_path), "-y"]
            subprocess.run(cmd_merge, check=True, capture_output=True, text=True)
        else:
            shutil.move(temp_video_path, output_path)

        print(f"Face restoration complete. Final video saved to {output_path.name}")
        return output_path

    finally:
        print("Cleaning up temporary files...")
        shutil.rmtree(job_temp_dir, ignore_errors=True)