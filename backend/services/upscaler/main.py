from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import cv2
import shutil
import uuid
import subprocess
import gc
from pathlib import Path
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

app = FastAPI()
upscaler = None

class UpscaleRequest(BaseModel):
    input_path: str
    output_path: str
    scale_factor: int = 4

def run_ffmpeg(command: list):
    """Runs FFmpeg and actually prints the error if it fails!"""
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"--- FFMPEG CRITICAL ERROR ---\n{e.stderr}\n-----------------------------")
        raise Exception(f"FFmpeg failed. Check logs.")

def sharpen_image(image):
    gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
    return cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)

def load_model():
    global upscaler
    if upscaler is not None: return
    
    print("[UPSCALER] Loading RealESRGAN into VRAM...")
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    model_path = "/app/weights/RealESRGAN_x4plus.pth"
    upscaler = RealESRGANer(
        scale=4, 
        model_path=model_path, 
        model=model,
        tile=512, tile_pad=10, pre_pad=0,
        half=True if torch.cuda.is_available() else False,
        gpu_id=0 if torch.cuda.is_available() else None
    )

@app.post("/process")
async def process_upscale(req: UpscaleRequest):
    global upscaler
    in_p = Path(req.input_path)
    out_p = Path(req.output_path)
    temp_dir = Path("/app/assets/temp") / uuid.uuid4().hex
    
    if not in_p.exists():
        raise HTTPException(status_code=404, detail="Input file not found")

    try:
        load_model()
        f_dir = temp_dir / "f"; o_dir = temp_dir / "o"
        f_dir.mkdir(parents=True, exist_ok=True)
        o_dir.mkdir(parents=True, exist_ok=True)

        print(f"[UPSCALER] 1/4 Extracting frames from {in_p.name}...")
        run_ffmpeg(["/usr/bin/ffmpeg", "-y", "-i", str(in_p), str(f_dir / "f_%06d.png")])
        frame_files = sorted(f_dir.glob("*.png"))
        total = len(frame_files)
        
        if total == 0:
            raise Exception("FFmpeg extracted 0 frames!")

        print(f"[UPSCALER] 2/4 Enhancing {total} frames by {req.scale_factor}x...")
        for idx, f in enumerate(frame_files):
            img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            
            try:
                res, _ = upscaler.enhance(img, outscale=req.scale_factor)
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    print(f"[WARN] VRAM hit max on frame {idx+1}. Downshifting tile size to save memory...")
                    torch.cuda.empty_cache()
                    # Emergency fallback tile size
                    old_tile = upscaler.tile_size
                    upscaler.tile_size = 256 
                    res, _ = upscaler.enhance(img, outscale=req.scale_factor)
                    upscaler.tile_size = old_tile # restore
                else:
                    raise e
                    
            res = sharpen_image(res)
            cv2.imwrite(str(o_dir / f.name), res)
            
            # Print a clean progress line
            print(f"   -> Processed frame {idx+1}/{total}", end='\r')

        print(f"\n[UPSCALER] 3/4 Compiling video...")
        cap = cv2.VideoCapture(str(in_p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        tmp_v = temp_dir / "v.mp4"
        
        run_ffmpeg([
            "/usr/bin/ffmpeg", "-y", "-framerate", str(fps), "-start_number", "1",
            "-i", str(o_dir / "f_%06d.png"), 
            "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p", str(tmp_v)
        ])
        
        print(f"[UPSCALER] 4/4 Merging audio...")
        # Added ? to audio map so it doesn't crash if the video is silent
        run_ffmpeg([
            "/usr/bin/ffmpeg", "-y", "-i", str(tmp_v), "-i", str(in_p), 
            "-c:v", "copy", "-c:a", "aac", 
            "-map", "0:v:0", "-map", "1:a:0?", "-shortest", str(out_p)
        ])
        
        print("[UPSCALER] DONE! Video saved.")
        return {"status": "success", "output": str(out_p)}

    except Exception as e:
        print(f"\n[CRITICAL ERROR] {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Cleanup guarantees VRAM is emptied
        shutil.rmtree(temp_dir, ignore_errors=True)
        torch.cuda.empty_cache()
        gc.collect()