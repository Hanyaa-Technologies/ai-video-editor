from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import cv2
import numpy as np
import shutil
import uuid
import subprocess
import gc
from pathlib import Path
import model_logic

app = FastAPI(title="AI Segmentation Worker")

class SegRequest(BaseModel):
    input_path: str
    output_mask_path: str
    prompt: str
    for_inpainting: bool = True

def run_ffmpeg(command: list):
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"--- FFMPEG ERROR ---\n{e.stderr}\n--------------------")
        raise Exception("FFmpeg failed")

@app.post("/process")
async def process_segmentation(req: SegRequest):
    in_p = Path(req.input_path)
    out_mask_p = Path(req.output_mask_path)
    temp_dir = Path("/app/assets/temp") / f"mask_{uuid.uuid4().hex}"
    
    if not in_p.exists():
        raise HTTPException(status_code=404, detail="Input file not found")
    
    try:
        print(f"[SEGMENTATION] Processing '{req.prompt}'. Mode: {'Inpaint' if req.for_inpainting else 'Extract'}")
        model_logic.load_models()
        
        f_dir = temp_dir / "f"; m_dir = temp_dir / "m"
        f_dir.mkdir(parents=True, exist_ok=True); m_dir.mkdir(parents=True, exist_ok=True)
        
        print("[SEGMENTATION] 1/3 Extracting frames...")
        run_ffmpeg(["/usr/bin/ffmpeg", "-y", "-i", str(in_p), str(f_dir / "f_%06d.png")])
        frame_files = sorted(f_dir.glob("f_*.png"))
        total = len(frame_files)
        
        # Tracking state initialization
        first_img = cv2.imread(str(frame_files[0]))
        img_h, img_w = first_img.shape[:2] if first_img is not None else (1080, 1920)
        center_x, center_y = img_w // 2, img_h // 2
        prev_mask = None

        print(f"[SEGMENTATION] 2/3 Processing {total} frames via SAM+DINO...")
        for idx, fpath in enumerate(frame_files):
            # 1. AI Inference
            m_path = model_logic.execute_frame(fpath, req.prompt)
            mask = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
            if mask is None: mask = np.zeros((img_h, img_w), dtype=np.uint8)

            # 2. Logic (Temporal / Clustering)
            if req.for_inpainting:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                mask = cv2.dilate(mask, kernel, iterations=2)
                mask = cv2.GaussianBlur(mask, (5, 5), 0)
            else:
                _, mask = cv2.threshold(mask, 155, 255, cv2.THRESH_BINARY)
                bridge_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, bridge_k)
 
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                clean_mask = np.zeros_like(mask)
                valid_contours = []
 
                if contours:
                    for cnt in contours:
                        if cv2.contourArea(cnt) < 200: continue
                        M = cv2.moments(cnt)
                        if M['m00'] != 0:
                            cX, cY = int(M['m10'] / M['m00']), int(M['m01'] / M['m00'])
                            if np.sqrt((cX - center_x)**2 + (cY - center_y)**2) < 600:
                                cv2.drawContours(clean_mask, [cnt], -1, 255, -1)
                                valid_contours.append(cnt)
                mask = clean_mask
 
                if valid_contours:
                    all_pts = np.vstack(valid_contours)
                    M = cv2.moments(all_pts)
                    if M['m00'] != 0:
                        center_x, center_y = int(M['m10']/M['m00']), int(M['m01']/M['m00'])
 
                if prev_mask is not None:
                    if cv2.countNonZero(mask) < 100:
                        mask = prev_mask
                    else:
                        mask = cv2.addWeighted(mask, 0.7, prev_mask, 0.3, 0)
                        _, mask = cv2.threshold(mask, 128, 255, cv2.THRESH_BINARY)
                
                prev_mask = mask.copy()
                mask = cv2.GaussianBlur(mask, (3, 3), 0)
                _, mask = cv2.threshold(mask, 155, 255, cv2.THRESH_BINARY)

            cv2.imwrite(str(m_dir / fpath.name), mask)
            print(f"   -> Masked frame {idx+1}/{total}", end='\r')

        print("\n[SEGMENTATION] 3/3 Compiling Mask Video...")
        fps = cv2.VideoCapture(str(in_p)).get(cv2.CAP_PROP_FPS) or 25.0
        run_ffmpeg([
            "/usr/bin/ffmpeg", "-y", "-framerate", str(fps), "-start_number", "1",
            "-i", str(m_dir / "f_%06d.png"),
            "-c:v", "libx264", "-pix_fmt", "gray", "-preset", "fast",
            str(out_mask_p)
        ])
        
        print("[SEGMENTATION] Done!")
        return {"status": "success", "output": str(out_mask_p)}

    except Exception as e:
        print(f"\n[CRITICAL ERROR] {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        torch.cuda.empty_cache()
        gc.collect()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)