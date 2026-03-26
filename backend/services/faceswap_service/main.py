from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import shutil
import uuid
import os
import sys
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from pathlib import Path

current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path: sys.path.append(str(current_dir))

from engine import run_faceswap, BASE_DIR

app = FastAPI(title="AI FaceSwap Microservice")

JOB_STATUS = {}
INPUTS_DIR = BASE_DIR / "inputs"
INPUTS_DIR.mkdir(parents=True, exist_ok=True)

class JobResponse(BaseModel):
    job_id: str
    status: str

def process_background_task(job_id: str, video_path: str, image_path: str):
    try:
        JOB_STATUS[job_id]["status"] = "processing"
        final_video_path = run_faceswap(video_path, image_path, job_id)
        JOB_STATUS[job_id]["status"] = "completed"
        JOB_STATUS[job_id]["output_path"] = final_video_path
    except Exception as e:
        print(f"\n[API ERROR] {e}")
        JOB_STATUS[job_id]["status"] = "failed"
        JOB_STATUS[job_id]["error"] = str(e)
    finally:
        if os.path.exists(video_path): os.remove(video_path)
        if os.path.exists(image_path): os.remove(image_path)

@app.post("/faceswap", response_model=JobResponse)
async def upload_and_swap(
    background_tasks: BackgroundTasks, 
    target_video: UploadFile = File(...), 
    source_face: UploadFile = File(...)
):
    job_id = uuid.uuid4().hex
    JOB_STATUS[job_id] = {"status": "queued"}
    
    vid_path = INPUTS_DIR / f"{job_id}_{target_video.filename}"
    with open(vid_path, "wb") as buffer: shutil.copyfileobj(target_video.file, buffer)
        
    img_path = INPUTS_DIR / f"{job_id}_{source_face.filename}"
    with open(img_path, "wb") as buffer: shutil.copyfileobj(source_face.file, buffer)
        
    background_tasks.add_task(process_background_task, job_id, str(vid_path), str(img_path))
    return {"job_id": job_id, "status": "queued"}

@app.get("/status/{job_id}")
async def get_status(job_id: str):
    if job_id not in JOB_STATUS: raise HTTPException(status_code=404)
    return JOB_STATUS[job_id]

@app.get("/download/{job_id}")
async def download_video(job_id: str):
    if job_id not in JOB_STATUS: raise HTTPException(status_code=404)
    job = JOB_STATUS[job_id]
    if job["status"] != "completed": raise HTTPException(status_code=400)
    return FileResponse(job["output_path"], media_type="video/mp4", filename=f"faceswap_{job_id}.mp4")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)