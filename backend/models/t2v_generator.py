# backend/models/t2v_generator.py
import torch
from diffusers import MotionAdapter, AnimateDiffPipeline
from diffusers.utils import export_to_video
from pathlib import Path
import uuid
import numpy as np

project_root = Path(__file__).parent.parent 
BASE_IMAGE_MODEL = "runwayml/stable-diffusion-v1-5"
# Make sure this path matches the one from the download script
MOTION_MODULE_ID = "guoyww/animatediff-motion-adapter-v1-5-2"
# ----------------------------------------

# --- MODEL LOADING (runs only ONCE at application startup) ---
print("Initializing Stylized Text-to-Video Engine...")
pipe = None
if torch.cuda.is_available():
    try:
        # --- Step 1: Load the Motion Adapter ---
        print(f"Loading motion module: {MOTION_MODULE_ID}...")
        adapter = MotionAdapter.from_pretrained(MOTION_MODULE_ID, torch_dtype=torch.float16)
        
        # --- Step 2: Load the base pipeline with the motion adapter ---
        print(f"Loading base image model: {BASE_IMAGE_MODEL}...")
        pipe = AnimateDiffPipeline.from_pretrained(
            BASE_IMAGE_MODEL,
            motion_adapter=adapter,
            torch_dtype=torch.float16
        )
        
        # --- Step 3: Use a better scheduler for high-quality results ---
        from diffusers import DPMSolverMultistepScheduler
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

        # --- Step 4: Move to GPU and enable memory-saving optimizations ---
        pipe.to("cuda")
        pipe.enable_model_cpu_offload()
        pipe.enable_vae_slicing()

        print("Stylized T2V Engine loaded successfully.")

    except Exception as e:
        print(f"CRITICAL ERROR: Could not load the stylized T2V model. The /generate endpoint will fail. Error: {e}")
        pipe = None
else:
    print("WARNING: No GPU found. The T2V /generate endpoint will be disabled.")
# -------------------------------------------------------------

OUTPUT_DIR = Path("assets/generated_videos")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def generate_video_from_prompt(prompt: str) -> Path:
    if pipe is None:
        raise RuntimeError("Text-to-Video model is not available. Check server logs for loading errors.")

    # We add style keywords to the prompt to get the best results from this model
    full_prompt = f"3d disney pixar style, ({prompt}), best quality, masterpiece"
    negative_prompt = "bad quality, worse quality, low resolution, blurry"

    print(f"Generating stylized video for prompt: '{prompt}'...")
    
    # Run the AnimateDiff pipeline
    output = pipe(
        prompt=full_prompt,
        negative_prompt=negative_prompt,
        num_frames=16, # AnimateDiff works best with 16 frames
        guidance_scale=7.5,
        num_inference_steps=25,
    )
    
    # The output from this pipeline is a dictionary with a `frames` key
    # containing a list of PIL Images.
    video_frames = output.frames[0]
    
    output_filename = f"{uuid.uuid4()}.mp4"
    output_path = OUTPUT_DIR / output_filename
    
    print(f"Saving generated video to {output_path}...")
    
    # Use the built-in diffusers function to save the PIL Images as a video
    export_to_video(video_frames, str(output_path), fps=8)
    
    print("Stylized video saved successfully.")
    return output_path