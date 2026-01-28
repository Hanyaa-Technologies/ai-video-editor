# backend/routers/generate_router.py

from fastapi import APIRouter, Form, BackgroundTasks, HTTPException, Request
from backend.services import generation_service # Import our service
from backend.models.model_registry import MODELS
import uuid

router = APIRouter()

# In-memory dictionary to track job status
job_status = {}

def run_generation_task(job_id: str, model_id: str, prompt: str):
    """The background task that runs the heavy generation logic."""
    job_status[job_id] = {"status": "processing"}
    try:
        # --- THIS IS THE CORRECTED LINE ---
        output_path = generation_service.generate_video(model_id, prompt)
        # --------------------------------
        
        static_path = f"static/generated_videos/{output_path.name}"
        job_status[job_id] = {
            "status": "complete",
            "output_url": static_path,
            "output_filename": output_path.name
        }
    except Exception as e:
        job_status[job_id] = {"status": "failed", "error": str(e)}


@router.post("/generate", tags=["AI Generation"], status_code=202)
def start_generation(
    background_tasks: BackgroundTasks,
    model_id: str = Form(...),
    prompt: str = Form(...)
):
    if model_id not in MODELS:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
    
    job_id = str(uuid.uuid4())
    job_status[job_id] = {"status": "queued"}
    
    background_tasks.add_task(run_generation_task, job_id, model_id, prompt)
    
    return {"message": "Video generation started.", "job_id": job_id}


@router.get("/generate/status/{job_id}", tags=["AI Generation"])
def get_status(job_id: str, request: Request):
    status = job_status.get(job_id)
    if not status:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if status.get("status") == "complete":
        status["full_output_url"] = f"{str(request.base_url)}{status['output_url']}"
        
    return status


@router.get("/models", tags=["AI Generation"])
def get_available_models():
    """An endpoint to tell the frontend which models are available."""
    available_models = {
        model_id: {
            "name": model_info["name"],
            "description": model_info["description"]
        } for model_id, model_info in MODELS.items()
    }
    return available_models