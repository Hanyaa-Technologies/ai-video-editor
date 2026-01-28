import torch
import cv2
import numpy as np
import shutil
import uuid
import subprocess
import json
import tempfile
import os
from pathlib import Path
from typing import List, Dict, Sequence, Optional, Deque
from collections import deque

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

from backend.agents import segmentation_agent
from backend.services.rvm_matting_agent import RVMMattingAgent

# -------------------------
# Utilities / Globals
# -------------------------
def run_ffmpeg_command(command: List[str], timeout: int = 600, tool_name: str = "FFmpeg"):
    try:
        process = subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
        return process
    except subprocess.CalledProcessError as e:
        print(f"---!!! {tool_name} Command Failed !!!---")
        print(f"Stderr:\n{e.stderr}")
        raise
    except Exception as e:
        print(f"Unexpected Error in {tool_name}: {e}")
        raise

TEMP_DIR = Path("assets/temp")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------
# 1. UPSCALER (Fixed Name for Router)
# -------------------------
# -------------------------
# 1. UPSCALER (Fixed: Architecture + Safety Fallback)
# -------------------------
# -------------------------
# 1. UPSCALER (SMART RETRY MODE)
# -------------------------
import torch
import cv2
import numpy as np
import shutil
import uuid
import subprocess
import gc  # <--- Added for memory cleanup
import os
from pathlib import Path

# ... (Keep run_ffmpeg_command and TEMP_DIR as they are) ...

# -------------------------
# 1. UPSCALER (Smart Memory Management)
# -------------------------
upscaler = None

def load_upscaler_model(scale: int = 4):
    global upscaler
    if upscaler is not None: return
    
    print(f"[AI] Initializing Official Real-ESRGAN x{scale} model...")
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        
        # 1. Define Architecture (Standard RRDBNet)
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=scale)
        
        # 2. Use Official Weights (Auto-Download)
        # This is the "General Purpose" high-quality model
        model_path = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
        
        # 3. Initialize
        # tile=512 is safe for 24GB VRAM and fast.
        # pre_pad=0 avoids boundary artifacts.
        upscaler = RealESRGANer(
            scale=scale, 
            model_path=model_path, 
            model=model,
            tile=512,       
            tile_pad=10, 
            pre_pad=0, 
            half=True if torch.cuda.is_available() else False, 
            gpu_id=0 if torch.cuda.is_available() else None
        )
        print("[AI] Real-ESRGAN Upscaler Loaded Successfully.")
    except Exception as e:
        print(f"Upscaler Load Error: {e}")
        upscaler = None

def sharpen_image(image):
    """
    Applies a 'Smart Sharpen' (Unsharp Mask) to pop details.
    This fixes the 'softness' sometimes caused by Real-ESRGAN.
    """
    # 1. Create a blurred version
    gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
    # 2. Subtract blur from original to get edges, then add back
    # Weights: 1.5 (Original) - 0.5 (Blur) = 1.0 (Result with boosted edges)
    sharpened = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)
    return sharpened

def upscale_video(input_path: Path, output_path: Path, scale_factor: int = 4):
    # 1. Clear VRAM
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()

    load_upscaler_model(scale_factor)
    
    # Fallback
    if upscaler is None:
        print("Fallback to Lanczos scaling.")
        run_ffmpeg_command(["ffmpeg", "-y", "-i", str(input_path), "-vf", f"scale=iw*{scale_factor}:ih*{scale_factor}:flags=lanczos", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output_path)])
        return output_path

    job_id = uuid.uuid4().hex
    job_dir = TEMP_DIR / job_id
    frames_dir = job_dir / "f"; out_dir = job_dir / "o"
    frames_dir.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # 2. Extract Frames
        run_ffmpeg_command(["ffmpeg", "-y", "-i", str(input_path), str(frames_dir / "f_%06d.png")])
        frame_files = sorted(frames_dir.glob("*.png"))
        total = len(frame_files)
        
        print(f"[UPSCALE] Processing {total} frames (Real-ESRGAN + Sharpening)...")
        
        for idx, f in enumerate(frame_files):
            img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            
            try:
                # 3. AI Inference
                out, _ = upscaler.enhance(img, outscale=scale_factor)
                
                # 4. Post-Process Clarity Boost
                # This makes the 4K output look significantly crisper
                out = sharpen_image(out)
                
                cv2.imwrite(str(out_dir / f.name), out)
                
            except RuntimeError as e:
                # OOM Fallback
                print(f"[WARN] Frame {idx+1} OOM. Retrying with smaller tiles.")
                torch.cuda.empty_cache()
                try:
                    # Retry with smaller tile
                    out, _ = upscaler.enhance(img, outscale=scale_factor, tile=256)
                    out = sharpen_image(out)
                    cv2.imwrite(str(out_dir / f.name), out)
                except:
                    # Last resort resize
                    out = cv2.resize(img, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
                    cv2.imwrite(str(out_dir / f.name), out)

            print(f"[UPSCALE] Frame {idx+1}/{total} ({(idx+1)/total*100:.1f}%)", end='\r')

        print(f"\n[UPSCALE] Encoding High-Bitrate Video...")
        
        # 5. Compile Video
        # -crf 17: Visually lossless quality (Standard is 23)
        # -preset slow: Better compression efficiency
        cap = cv2.VideoCapture(str(input_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        tmp_v = job_dir / "v.mp4"
        
        run_ffmpeg_command([
            "ffmpeg", "-framerate", str(fps), 
            "-i", str(out_dir / "f_%06d.png"), 
            "-c:v", "libx264", "-crf", "17", "-preset", "slow", 
            "-pix_fmt", "yuv420p", str(tmp_v)
        ])
        
        # 6. Merge Audio
        run_ffmpeg_command(["ffmpeg", "-y", "-i", str(tmp_v), "-i", str(input_path), "-c", "copy", "-map", "0:v", "-map", "1:a?", str(output_path)])
        
        return output_path
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)
        if torch.cuda.is_available(): torch.cuda.empty_cache()

def generative_replace(input_path: Path, mask_path: Path, prompt: str, output_path: Path):
    """
    Wrapper for GenerativeAgent to perform SDXL Inpainting/Replacement.
    """
    print(f"[FFMPEG UTILS] Calling Generative Replace: '{prompt}'")
    
    # 1. Clean Memory first
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()

    try:
        agent = GenerativeAgent()
        # The agent handles loading models, processing, and saving
        result_path = agent.replace_object(input_path, mask_path, prompt, output_path)
        
        if not result_path or not result_path.exists():
            raise RuntimeError("Generative Agent failed to produce output file.")
            
        return result_path
    except Exception as e:
        print(f"[GENERATIVE ERROR] {e}")
        # Fallback: Copy original if AI fails
        shutil.copy(input_path, output_path)
        return output_path
# -------------------------
# 2. MASK LOGIC (Enhanced for Clarity)
# -------------------------
# Place this inside backend/ffmpeg_utils.py

def generate_segmentation_mask_video(input_path: Path, object_description: str, for_inpainting: bool = True, negative_description: str = None) -> Path:
    """
    Generates a STABILIZED, CLUSTERED binary mask.
    - Extraction: Uses 'Magnetic Clustering' to keep all parts of the subject (even detached legs/arms) 
      while rejecting background noise. Uses 'Temporal Smoothing' to stop flickering.
    - Inpainting: Dilates edges to ensure clean removal.
    """
    mode_str = 'Inpainting (Expand)' if for_inpainting else 'Extraction (Magnetic Cluster)'
    print(f"[SAM2] Masking: '{object_description}' | Mode: {mode_str}")
    
    prompt = object_description.strip()
    output_mask = input_path.with_name(input_path.stem + ".mask.mp4")
    
    job_dir = TEMP_DIR / f"mask_{uuid.uuid4().hex}"
    f_dir, m_dir = job_dir / "f", job_dir / "m"
    f_dir.mkdir(parents=True, exist_ok=True); m_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # 1. Extract Frames
        run_ffmpeg_command(["ffmpeg", "-y", "-i", str(input_path), str(f_dir / "f_%06d.png")])
        frame_files = sorted(f_dir.glob("f_*.png"))
        
        # Initialize Tracking State
        # We start expecting the object in the center of the frame
        first_img = cv2.imread(str(frame_files[0]))
        if first_img is not None:
            img_h, img_w = first_img.shape[:2]
            center_x, center_y = img_w // 2, img_h // 2
        else:
            img_h, img_w = 1080, 1920
            center_x, center_y = 960, 540

        prev_mask = None

        for fpath in frame_files:
            # 2. Get Raw Mask
            m_path = segmentation_agent.execute(fpath, prompt)
            mask = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
            
            if mask is None: mask = np.zeros((img_h, img_w), dtype=np.uint8)

            # 3. Processing Logic
            if for_inpainting:
                # INPAINTING: Expand to grab background
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                mask = cv2.dilate(mask, kernel, iterations=2)
                mask = cv2.GaussianBlur(mask, (5, 5), 0)
            else:
                # --- MAGNETIC CLUSTER EXTRACTION ---
                
                # A. Initial Clean
                _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

                # B. DISTANCE FILTERING (The "Sand Blob" Killer)
                # Instead of keeping just the LARGEST contour, we keep contours CLOSE to the subject.
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                clean_mask = np.zeros_like(mask)
                valid_contours = []

                if contours:
                    for cnt in contours:
                        # Filter tiny noise (< 100 pixels)
                        if cv2.contourArea(cnt) < 100: continue
                        
                        # Get centroid of this blob
                        M = cv2.moments(cnt)
                        if M['m00'] != 0:
                            cX = int(M['m10'] / M['m00'])
                            cY = int(M['m01'] / M['m00'])
                            
                            # Calculate distance from the tracked center
                            dist = np.sqrt((cX - center_x)**2 + (cY - center_y)**2)
                            
                            # Keep everything within 400px of the main action.
                            # This keeps detached arms/legs but rejects far-away sand.
                            if dist < 400: 
                                cv2.drawContours(clean_mask, [cnt], -1, 255, -1)
                                valid_contours.append(cnt)
                
                mask = clean_mask

                # C. UPDATE TRACKING CENTER
                # Move the "Magnetic Center" to follow the object for the next frame
                if valid_contours:
                    all_points = np.vstack(valid_contours)
                    M = cv2.moments(all_points)
                    if M['m00'] != 0:
                        center_x = int(M['m10'] / M['m00'])
                        center_y = int(M['m01'] / M['m00'])

                # D. BRIDGE GAPS (Reconnect separate parts)
                # 15x15 kernel to glue the arm back to the hand visually
                close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)

                # E. TEMPORAL SMOOTHING (Stop Flickering)
                # 60% Current + 40% Previous
                if prev_mask is not None:
                    # If lost tracking completely, use previous mask
                    if cv2.countNonZero(mask) < 100:
                        mask = prev_mask
                    else:
                        mask = cv2.addWeighted(mask, 0.6, prev_mask, 0.4, 0)
                        _, mask = cv2.threshold(mask, 100, 255, cv2.THRESH_BINARY)
                
                prev_mask = mask.copy()

                # F. Final Polish
                mask = cv2.GaussianBlur(mask, (3, 3), 0)
                _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

            cv2.imwrite(str(m_dir / fpath.name), mask)

        # 4. Compile Mask Video
        fps = cv2.VideoCapture(str(input_path)).get(cv2.CAP_PROP_FPS) or 25.0
        run_ffmpeg_command([
            "ffmpeg", "-y", "-framerate", str(fps), 
            "-i", str(m_dir / "f_%06d.png"), 
            "-c:v", "libx264", "-pix_fmt", "gray", 
            str(output_mask)
        ])
        return output_mask
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)

def export_foreground_transparent(input_video: Path, mask_video: Path, output_path: Path, invert_mask: bool = False, codec: str = "libvpx-vp9"):
    """
    Exports the masked region.
    If .mp4 is requested, creates a SOLID WHITE BACKGROUND.
    """
    print(f"[EXTRACT] Exporting to {output_path.name}")
    mask_prep = "[1:v]format=gray,negate[alpha]" if invert_mask else "[1:v]format=gray[alpha]"
    is_mp4 = str(output_path).endswith(".mp4")

    if is_mp4:
        # --- FIXED WHITE BACKGROUND LOGIC ---
        filter_complex = (
            f"[0:v]format=rgba[base];"
            f"{mask_prep};"
            f"[base][alpha]alphamerge[fg];"
            f"[0:v]drawbox=t=fill:c=white[bg];" # <--- WHITE
            f"[bg][fg]overlay=format=auto,format=yuv420p[out]"
        )
        c_flag = "libx264"
        args = ["-pix_fmt", "yuv420p", "-preset", "ultrafast"] 
    
    elif codec == "qtrle":
        filter_complex = f"[0:v]format=rgba[vid];{mask_prep};[vid][alpha]alphamerge[out]"
        c_flag = "qtrle"
        args = []
    else:
        # WebM
        filter_complex = f"[0:v]format=rgba[vid];{mask_prep};[vid][alpha]alphamerge,format=yuva420p[out]"
        c_flag = "libvpx-vp9"
        args = ["-b:v", "0", "-crf", "30", "-auto-alt-ref", "0", "-cpu-used", "5", "-deadline", "realtime"]
    
    cmd = [
        "ffmpeg", "-y", "-i", str(input_video), "-i", str(mask_video),
        "-filter_complex", filter_complex, "-map", "[out]",
        "-c:v", c_flag
    ] + args + [str(output_path)]

    run_ffmpeg_command(cmd, tool_name=f"FFmpeg Extract ({c_flag})")

# -------------------------
# Insertion
# -------------------------
def insert_object_to_video(base_video_path: Path, object_video_path: Path, x: int, y: int, output_path: Path, scale_factor: float = 1.0):
    print(f"[INSERT] Inserting object at ({x}, {y}) scale={scale_factor}...")
    if abs(scale_factor - 1.0) < 0.01:
         filter_graph = f"[1]format=rgba[o];[0][o]overlay=x={x}:y={y}"
    else:
         filter_graph = f"[1]format=rgba,scale=iw*{scale_factor}:-1[o];[0][o]overlay=x={x}:y={y}"
    run_ffmpeg_command([
        "ffmpeg", "-y", "-i", str(base_video_path), "-i", str(object_video_path),
        "-filter_complex", filter_graph, "-c:a", "copy", str(output_path)
    ], tool_name="FFmpeg Insert Object")

# -------------------------
# Other Helpers

def remove_foreground_inpaint(input_video: Path, mask_video: Path, output_path: Path, invert_mask: bool = False):
    neg = ",negate" if invert_mask else ""
    cmd = ["ffmpeg", "-y", "-i", str(input_video), "-i", str(mask_video), "-filter_complex", f"[0:v]boxblur=20:2[bg];[1:v]format=gray{neg}[m];[0:v][m]alphamerge[fg];[bg][fg]overlay", str(output_path)]
    run_ffmpeg_command(cmd)

def composite_person_sharp_background_blur(original_video: Path, blurred_video: Path, person_mask_video: Path, output_path: Path):
    cmd = ["ffmpeg", "-y", "-i", str(original_video), "-i", str(blurred_video), "-i", str(person_mask_video),
           "-filter_complex", "[2]format=gray,negate[bgmask];[1][bgmask]alphamerge[blur_bg];[0][blur_bg]overlay", "-c:a", "copy", str(output_path)]
    run_ffmpeg_command(cmd)

def change_speed(input_path: Path, output_path: Path, speed_factor: float):
    pts = 1.0 / speed_factor
    run_ffmpeg_command(["ffmpeg", "-y", "-i", str(input_path), "-filter:v", f"setpts={pts}*PTS", "-an", str(output_path)])

def resize_video(input_path: Path, output_path: Path, width: int, height: int):
    run_ffmpeg_command(["ffmpeg", "-y", "-i", str(input_path), "-vf", f"scale={width}:{height}", "-c:a", "copy", str(output_path)])

def change_aspect_ratio(input_path: Path, output_path: Path, ratio: str):
    run_ffmpeg_command(["ffmpeg", "-y", "-i", str(input_path), "-aspect", ratio, "-c:a", "copy", str(output_path)])

def stabilize_video(input_path: Path, output_path: Path):
    trf = TEMP_DIR / f"trf_{uuid.uuid4()}"
    run_ffmpeg_command(["ffmpeg", "-y", "-i", str(input_path), "-vf", f"vidstabdetect=stepsize=32:shakiness=10:accuracy=15:result={trf}", "-f", "null", "-"])
    run_ffmpeg_command(["ffmpeg", "-y", "-i", str(input_path), "-vf", f"vidstabtransform=input={trf}:zoom=0:smoothing=10", "-c:a", "copy", str(output_path)])
    trf.unlink(missing_ok=True)

def combine_video_and_audio(video_path: Path, audio_path: Path, output_path: Path):
    run_ffmpeg_command(["ffmpeg", "-y", "-i", str(video_path), "-i", str(audio_path), "-c:v", "copy", "-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0", "-shortest", str(output_path)])