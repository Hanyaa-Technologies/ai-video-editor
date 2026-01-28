import cv2
import numpy as np
import shutil
import uuid
import subprocess
import os
from pathlib import Path

class OpenCVInpaintAgent:
    def __init__(self):
        # TELEA is robust for natural scenes like sand/fog
        self.method = cv2.INPAINT_TELEA 
        self.radius = 5 # Radius of 5 blends surrounding pixels smoothly

    def execute(self, video_path: Path, mask_video_path: Path, output_path: Path):
        print(f"[OPENCV] Inpainting: {video_path.name} (CPU Mode)")
        
        job_id = uuid.uuid4().hex
        temp_dir = output_path.parent / f"cv_inp_{job_id}"
        f_dir = temp_dir / "f"
        m_dir = temp_dir / "m"
        o_dir = temp_dir / "o"
        
        for d in [f_dir, m_dir, o_dir]:
            d.mkdir(parents=True, exist_ok=True)

        try:
            # 1. Extract Video Frames
            subprocess.run([
                "ffmpeg", "-y", "-i", str(video_path), 
                str(f_dir / "%06d.png")
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # 2. Extract Mask Frames
            subprocess.run([
                "ffmpeg", "-y", "-i", str(mask_video_path), 
                str(m_dir / "%06d.png")
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            frame_files = sorted(f_dir.glob("*.png"))
            total_frames = len(frame_files)
            print(f"[OPENCV] Processing {total_frames} frames...")

            for i, f_path in enumerate(frame_files):
                # Load Frame
                img = cv2.imread(str(f_path))
                
                # Load corresponding mask
                m_path = m_dir / f_path.name
                if not m_path.exists():
                    cv2.imwrite(str(o_dir / f_path.name), img)
                    continue

                mask = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
                
                # --- OPTIMIZATION: Dilation ---
                # We expand the mask slightly to ensure we eat the "shadows"
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                mask = cv2.dilate(mask, kernel, iterations=3)

                # --- INPAINTING ---
                # This runs on CPU. No VRAM required.
                result = cv2.inpaint(img, mask, self.radius, self.method)
                
                cv2.imwrite(str(o_dir / f_path.name), result)
                
                # Progress Bar
                if i % 10 == 0:
                    print(f"[OPENCV] Frame {i+1}/{total_frames}", end='\r')

            print(f"\n[OPENCV] Compiling video...")

            # 3. Compile Result
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            cap.release()

            subprocess.run([
                "ffmpeg", "-y", "-framerate", str(fps), 
                "-i", str(o_dir / "%06d.png"),
                "-i", str(video_path), # Map Audio from original
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-map", "0:v", "-map", "1:a?", "-c:a", "copy",
                str(output_path)
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            return output_path

        except Exception as e:
            print(f"[OPENCV ERROR] {e}")
            return None
        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)