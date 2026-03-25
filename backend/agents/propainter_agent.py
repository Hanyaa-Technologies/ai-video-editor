import os
import subprocess
import sys
import shutil
import uuid
import glob
from pathlib import Path

class ProPainterAgent:
    def __init__(self):
        self.agent_dir = Path(__file__).resolve().parent
        self.backend_dir = self.agent_dir.parent
        self.propainter_dir = self.backend_dir / "ProPainter"
        self.weights_dir = self.backend_dir / "weights"
        self.script_path = self.propainter_dir / "inference_propainter.py"
        self.temp_root = self.backend_dir.parent / "assets" / "temp"

    def execute(self, video_path: Path, mask_video_path: Path, output_path: Path):
        print(f"[AI] ProPainter: Starting high-fidelity removal...")
        
        # 1. Setup Folders
        job_id = uuid.uuid4().hex[:8]
        mask_frames_dir = self.temp_root / f"pp_mask_{job_id}"
        mask_frames_dir.mkdir(parents=True, exist_ok=True)
        pp_out_dir = self.temp_root / f"pp_out_{job_id}"

        try:
            # 2. Extract mask frames
            subprocess.run([
                "ffmpeg", "-y", "-i", str(mask_video_path),
                "-start_number", "0", "-pix_fmt", "gray",
                str(mask_frames_dir / "%05d.png")
            ], check=True, capture_output=True)

            # 3. Link Weights
            pp_weights = self.propainter_dir / "weights"
            pp_weights.mkdir(exist_ok=True)
            models = ["ProPainter.pth", "recurrent_flow_completion.pth", "raft-things.pth"]
            for m in models:
                src, dst = self.weights_dir / m, pp_weights / m
                if src.exists() and not dst.exists(): 
                    os.symlink(src, dst)

            # 4. Run Engine
            cmd = [
                sys.executable, str(self.script_path),
                "--video", str(video_path),
                "--mask", str(mask_frames_dir), 
                "--output", str(pp_out_dir),
                "--resize_ratio", "1.0"
            ]

            print(f"[AI] Running ProPainter Engine...")
            subprocess.run(cmd, check=True)

            # 5. FIND THE RESULT (The Fix)
            # Your screenshot shows the file is named 'inpaint_out.mp4'
            # We look recursively for that specific file.
            found_files = list(pp_out_dir.rglob("inpaint_out.mp4"))

            if found_files:
                generated_file = found_files[0]
                print(f"[AI] Success! Found result at: {generated_file}")
                shutil.move(str(generated_file), str(output_path))
                return output_path
            
            # Fallback search if name changes
            backup_search = list(pp_out_dir.rglob("*.mp4"))
            if backup_search:
                # Filter out the input video if it got copied there
                for f in backup_search:
                    if "masked_in" not in f.name:
                        print(f"[AI] Success! Found result (backup search): {f}")
                        shutil.move(str(f), str(output_path))
                        return output_path

            print("!!! ProPainter Error: Finished but no output file found.")
            return None

        except Exception as e:
            print(f"❌ ProPainter Agent Error: {e}")
            return None
        finally:
            # Cleanup
            if mask_frames_dir.exists(): shutil.rmtree(mask_frames_dir, ignore_errors=True)
            # Optional: Keep output dir for debugging if needed, or uncomment below to delete
            # if pp_out_dir.exists(): shutil.rmtree(pp_out_dir, ignore_errors=True)