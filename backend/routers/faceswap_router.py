import uuid
import shutil
import time
import requests
from pathlib import Path
from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Request
from backend.config import INPUT_DIR

# Keep existing job status dict
from backend.routers.process_router import job_status

router = APIRouter()

def call_faceswap_microservice(job_id: str, target_video_path: Path, source_face_path: Path):
    job_status[job_id]["status"] = "processing"
    
    url = "http://127.0.0.1:8005/faceswap"
    print(f"[ROUTER] Sending files to FaceSwap Microservice (Port 8005)...")
    
    try:
        # 1. Send the Request
        with open(target_video_path, 'rb') as f_vid, open(source_face_path, 'rb') as f_img:
            files = {
                'target_video': (target_video_path.name, f_vid, 'video/mp4'),
                'source_face': (source_face_path.name, f_img, 'image/jpeg')
            }
            response = requests.post(url, files=files)
            
        if response.status_code != 200:
            raise Exception(f"Microservice Error {response.status_code}: {response.text}")
            
        ms_job_id = response.json()["job_id"]

        # 2. Poll for Completion
        status_url = f"http://127.0.0.1:8002/status/{ms_job_id}"
        out_path = INPUT_DIR.parent / "output_videos" / f"swapped_{uuid.uuid4().hex[:6]}.mp4"
        
        while True:
            time.sleep(3)
            status_res = requests.get(status_url).json()
            
            if status_res["status"] == "completed":
                print("[ROUTER] Swap complete! Downloading from microservice...")
                download_url = f"http://127.0.0.1:8005/download/{ms_job_id}"
                
                with requests.get(download_url, stream=True) as r:
                    r.raise_for_status()
                    with open(out_path, 'wb') as out_file:
                        shutil.copyfileobj(r.raw, out_file)
                
                # Success!
                job_status[job_id] = {
                    "status": "complete",
                    "output_url": f"static/output_videos/{out_path.name}", 
                    "output_filename": out_path.name
                }
                
                # Copy to static for the frontend to play
                static_dest = INPUT_DIR.parent.parent / "static" / "output_videos" / out_path.name
                static_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(str(out_path), str(static_dest))
                
                return
                
            elif status_res["status"] == "failed":
                raise Exception(f"Microservice failed internally: {status_res.get('error')}")

    except Exception as e:
        print(f"[ROUTER ERROR] {e}")
        job_status[job_id] = {"status": "failed", "error": str(e)}

async def faceswap_wrapper(job_id, target, source):
    await run_in_threadpool(call_faceswap_microservice, job_id, target, source)

@router.post("/faceswap", tags=["AI Generative Actions"], status_code=202)
async def create_faceswap_task(
    background_tasks: BackgroundTasks,
    target_video: UploadFile = File(...),
    source_face: UploadFile = File(...)
):
    try:
        target_path = INPUT_DIR / f"{uuid.uuid4()}_{target_video.filename}"
        with target_path.open("wb") as buffer: shutil.copyfileobj(target_video.file, buffer)

        source_path = INPUT_DIR / f"{uuid.uuid4()}_{source_face.filename}"
        with source_path.open("wb") as buffer: shutil.copyfileobj(source_face.file, buffer)
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File upload failed: {e}")
    
    job_id = str(uuid.uuid4())
    job_status[job_id] = {"status": "queued"}
    
    background_tasks.add_task(faceswap_wrapper, job_id, target_path, source_path)
    
    return {"message": "Face swap task started", "job_id": job_id}

@router.get("/faceswap/status/{job_id}", tags=["AI Generative Actions"])
async def get_faceswap_status(job_id: str, request: Request):
    status = job_status.get(job_id)
    if not status:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if status.get("status") == "complete":
        base_url = str(request.base_url)
        status["full_output_url"] = f"{base_url}{status['output_url']}"
        
    return status