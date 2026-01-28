# backend/agents/style_transfer_agent.py

import torch
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import uuid
import subprocess
import shutil

# Import components from the diffusers library
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from controlnet_aux import CannyDetector

# --- MODEL LOADING (runs once at startup) ---
print("Initializing AI Style Transfer Engine (ControlNet)...")
pipe = None
canny_detector = CannyDetector()

if torch.cuda.is_available():
    try:
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/sd-controlnet-canny", 
            torch_dtype=torch.float16
        )
        
        # --- IMPROVEMENT 1: Use a specialized Anime model as the base ---
        # This provides a much better starting point for the desired style.
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            "Meina/MeinaMix_V11", # A top-tier, community-vetted anime-style model
            controlnet=controlnet,
            torch_dtype=torch.float16,
            safety_checker=None # Recommended for anime models to prevent false positives
        )
        # -----------------------------------------------------------------

        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.to("cuda") # Move the main pipeline to the GPU
        
        print("ControlNet Style Transfer Engine loaded successfully.")

    except Exception as e:
        print(f"CRITICAL ERROR: Could not load the ControlNet pipeline. Style Transfer will fail. Error: {e}")
        pipe = None
else:
    print("WARNING: No GPU found. AI Style Transfer will be disabled.")
# -------------------------------------------------------------

TEMP_DIR = Path("assets/temp")

def execute(input_path: Path, output_path: Path, style_prompt: str):
    """
    Redraws a video in a new artistic style using ControlNet, with robust
    frame-by-frame processing and FFmpeg for video creation.
    """
    if pipe is None or canny_detector is None:
        raise RuntimeError("ControlNet model is not available. Check server logs for loading errors.")

    print(f"Starting AI Style Transfer for {input_path.name} with style: '{style_prompt}'...")

    # Setup temporary directories for this job
    job_id = str(uuid.uuid4())
    job_temp_dir = TEMP_DIR / job_id
    output_frames_dir = job_temp_dir / "output_frames"
    output_frames_dir.mkdir(parents=True, exist_ok=True)
    
    temp_video_path = job_temp_dir / "stylized_silent.mp4"
    audio_path = job_temp_dir / "original_audio.aac"

    cap = cv2.VideoCapture(str(input_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Processing {frame_count} frames...")
    
    try:
        # Process each frame of the input video
        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret: break

            frame_num += 1
            print(f"  - Stylizing frame {frame_num}/{frame_count}")
            
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # Create the Canny edge map to guide the AI
            control_image = canny_detector(pil_frame, low_threshold=100, high_threshold=200)
            
            # --- IMPROVEMENT 2: Better prompt and locked seed for consistency ---
            # Define a high-quality prompt structure for anime.
            full_prompt = f"masterpiece, best quality, beautiful anime style, {style_prompt}"
            negative_prompt = "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, artist name"
            
            # Lock the seed to a fixed number. This is the key to reducing flickering.
            generator = torch.manual_seed(42)
            
            output_image = pipe(
                prompt=full_prompt,
                negative_prompt=negative_prompt,
                image=control_image,
                num_inference_steps=25, # Increased steps for better quality
                generator=generator,
                controlnet_conditioning_scale=0.75 # Give ControlNet strong guidance
            ).images[0]
            # --------------------------------------------------------------------
            
            # Save the stylized frame to the temporary directory
            output_frame_path = output_frames_dir / f"frame_{frame_num:06d}.png"
            output_image.save(output_frame_path)

        cap.release()

        # --- Use FFmpeg to stitch frames (robust method) ---
        print("Stitching stylized frames into a silent video...")
        cmd_stitch = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", str(output_frames_dir / "frame_%06d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            str(temp_video_path)
        ]
        subprocess.run(cmd_stitch, check=True, capture_output=True, text=True)
        
        # --- Extract and Add Original Audio Back ---
        print("Extracting and adding original audio...")
        cmd_audio = ["ffmpeg", "-y", "-i", str(input_path), "-vn", "-acodec", "copy", str(audio_path)]
        subprocess.run(cmd_audio, capture_output=True, text=True)

        if audio_path.exists() and audio_path.stat().st_size > 0:
            cmd_merge = [
                "ffmpeg", "-y",
                "-i", str(temp_video_path),
                "-i", str(audio_path),
                "-c", "copy",
                "-map", "0:v:0",
                "-map", "1:a:0",
                str(output_path)
            ]
            subprocess.run(cmd_merge, check=True, capture_output=True, text=True)
        else:
            shutil.move(temp_video_path, output_path)
            
        print("AI style transfer successful.")
        return output_path

    finally:
        # --- Clean Up All Temporary Files ---
        shutil.rmtree(job_temp_dir, ignore_errors=True)
        print("Cleaned up temporary frame directory.")