import uuid
from pathlib import Path
from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Request

# Import the agent and shared config
from backend.agents import faceswap_agent
from backend.config import INPUT_DIR

# We also need a place to store job status. 
# Ideally this is in a separate file, but for now we reuse the one from process_router or define it here.
# Let's import it to ensure state is shared if you have it in a common place, 
# otherwise define a local one (note: local one won't work if you check status elsewhere).
# Assuming you have a shared job_status in process_router for now:
from backend.routers.process_router import job_status

router = APIRouter()

def run_faceswap_task(job_id: str, target_video_path: Path, source_face_path: Path):
    job_status[job_id]["status"] = "processing"
    try:
        # Execute the agent
        output_path = faceswap_agent.execute(target_video_path, source_face_path)
        
        # Construct the URL
        # Since main.py mounts /static to ASSETS_DIR, and the file is in ASSETS_DIR/output_videos
        # The URL is: /static/output_videos/filename.mp4
        static_url = f"static/output_videos/{output_path.name}"
        
        job_status[job_id] = {
            "status": "complete",
            "output_url": static_url, 
            "output_filename": output_path.name
        }
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        job_status[job_id] = {"status": "failed", "error": str(e)}

async def faceswap_wrapper(job_id, target, source):
    await run_in_threadpool(run_faceswap_task, job_id, target, source)

@router.post("/faceswap", tags=["AI Generative Actions"], status_code=202)
async def create_faceswap_task(
    background_tasks: BackgroundTasks,
    target_video: UploadFile = File(...),
    source_face: UploadFile = File(...)
):
    try:
        # Save inputs using the shared INPUT_DIR
        target_path = INPUT_DIR / f"{uuid.uuid4()}_{target_video.filename}"
        with target_path.open("wb") as buffer:
            shutil.copyfileobj(target_video.file, buffer)

        source_path = INPUT_DIR / f"{uuid.uuid4()}_{source_face.filename}"
        with source_path.open("wb") as buffer:
            shutil.copyfileobj(source_face.file, buffer)
            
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
        # Return full URL
        base_url = str(request.base_url)
        status["full_output_url"] = f"{base_url}{status['output_url']}"
        
    return status

import shutil # Needed for file saving above