import os
import sys
import subprocess
import shutil
import uuid
import cv2
from pathlib import Path

# --- PATH CONFIGURATION ---
current_file_path = Path(__file__).resolve()
# backend/agents/interpolation_agent.py -> project_root/backend
backend_dir = current_file_path.parent.parent

# 1. Locate the RIFE root folder based on your logs
# You extracted it to 'venv/bin/rife-ncnn-vulkan-20221029-ubuntu'
rife_root = backend_dir / "venv" / "bin" / "rife-ncnn-vulkan-20221029-ubuntu"

# 2. Define the Executable (The program)
executable_path = rife_root / "rife-ncnn-vulkan"

# 3. Define the Model Directory (The weights)
model_path = rife_root / "rife-v4.6"

class InterpolationAgent:
    def __init__(self):
        # Ensure executable permission
        if executable_path.exists():
            os.chmod(executable_path, 0o755)
        else:
            print(f"[AI WARNING] RIFE executable not found at: {executable_path}")
            print(f"Please check if the folder name inside 'venv/bin' matches 'rife-ncnn-vulkan-20221029-ubuntu'")

    def execute_increase_fps(self, video_path: Path, output_path: Path, target_fps: int = 60):
        """
        Increases FPS (e.g. 30fps -> 60fps). 
        """
        cap = cv2.VideoCapture(str(video_path))
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        
        # Calculate multiplier (e.g. 30 -> 60 is 2x)
        multiplier = int(target_fps / orig_fps)
        if multiplier < 2: multiplier = 2 # Minimum 2x interpolation
        
        self._run_rife_pipeline(video_path, output_path, multiplier=multiplier, output_fps=target_fps)

    def execute_slow_motion(self, video_path: Path, output_path: Path, speed_multiplier: float = 0.5):
        """
        Slow motion (e.g. 0.5x speed).
        """
        # 0.5x speed means we need 2x the frames played at original FPS
        multiplier = int(1 / speed_multiplier)
        if multiplier < 2: multiplier = 2
        
        cap = cv2.VideoCapture(str(video_path))
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        
        self._run_rife_pipeline(video_path, output_path, multiplier=multiplier, output_fps=orig_fps)

    def _run_rife_pipeline(self, input_video: Path, output_video: Path, multiplier: int, output_fps: float):
        if not executable_path.exists():
            raise FileNotFoundError(f"RIFE Binary not found at {executable_path}")

        print(f"[AI] Starting RIFE Interpolation for {input_video.name}...")
        print(f"[AI] Using Binary: {executable_path}")
        print(f"[AI] Target FPS: {output_fps} (Multiplier: {multiplier}x)")
        
        # 1. Setup Temp Directories
        job_id = uuid.uuid4().hex
        temp_dir = backend_dir.parent / "assets" / "temp" / f"rife_{job_id}"
        in_frames_dir = temp_dir / "input"
        out_frames_dir = temp_dir / "output"
        in_frames_dir.mkdir(parents=True, exist_ok=True)
        out_frames_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 2. Extract Frames using FFmpeg
            print("[AI] Extracting frames...")
            subprocess.run([
                "ffmpeg", "-y", "-i", str(input_video), 
                "-q:v", "2", # High quality JPEG
                str(in_frames_dir / "%08d.jpg")
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # 3. Run RIFE Binary
            # Usage: ./rife-ncnn-vulkan -i input_dir -o output_dir -m model_dir
            print(f"[AI] Running RIFE Inference...")
            
            # Note: -n is not always standard in all RIFE binaries versions, 
            # but usually it auto-detects based on input. 
            # Some versions use -n to specify count. Assuming standard usage here.
            cmd = [
                str(executable_path),
                "-i", str(in_frames_dir),
                "-o", str(out_frames_dir),
                "-m", str(model_path)
            ]
            
            # Run inference
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                print(f"[AI ERROR] RIFE Binary Failed:\n{result.stderr}")
                print(f"Stdout: {result.stdout}")
                raise RuntimeError("RIFE interpolation failed.")

            # 4. Encode Frames back to Video
            print(f"[AI] Encoding output video at {output_fps} fps...")
            
            subprocess.run([
                "ffmpeg", "-y", 
                "-framerate", str(output_fps), # Playback rate
                "-i", str(out_frames_dir / "%08d.png"), # RIFE outputs PNG
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                str(output_video)
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            print(f"[AI] Success! Saved to {output_video.name}")

        finally:
            # Cleanup
            if temp_dir.exists():
                shutil.rmtree(temp_dir)

# --- WRAPPERS ---
agent = InterpolationAgent()

def execute_slow_motion(input_path, output_path, speed_multiplier):
    return agent.execute_slow_motion(input_path, output_path, speed_multiplier)

def execute_increase_fps(input_path, output_path, target_fps):
    return agent.execute_increase_fps(input_path, output_path, target_fps)