# backend/routers/inpaint_router.py
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request
from pathlib import Path
from PIL import Image
import base64
import io
import traceback

from backend.agents import inpainting_agent
# Reuse the file saving helper from the process_router
from .process_router import save_upload_files 

router = APIRouter()

@router.post("/inpaint", tags=["AI Inpainting"])
def inpaint_video_frame(
    request: Request,
    file: UploadFile = File(...),
    mask: str = Form(...),
    prompt: str = Form(...),
    timestamp: float = Form(...)
):
    try:
        input_path = save_upload_files([file])[0]

        try:
            header, encoded = mask.split(",", 1)
            mask_data = base64.b64decode(encoded)
            mask_image = Image.open(io.BytesIO(mask_data))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid mask format: {e}")

        # Note: For long-running tasks, this should be a background task
        # For simplicity, we run it synchronously here.
        output_path = inpainting_agent.execute(input_path, mask_image, prompt, timestamp)
        
        base_url = str(request.base_url)
        final_url = f"{base_url}static/output_videos/{output_path.name}"
        
        return {
            "status": "success",
            "message": "Inpainting complete.",
            "final_video_url": final_url,
            "output_filename": output_path.name
        }
    except Exception as e:
        error_traceback = traceback.format_exc()
        print(f"---!!! A CRITICAL ERROR OCCURRED DURING INPAINTING !!!---\n{error_traceback}")
        raise HTTPException(status_code=500, detail=str(e))