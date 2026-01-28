# backend/routers/resize_router.py
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pathlib import Path
import re
from utils.file_utils import make_safe_filename, save_upload_file, UPLOAD_DIR, OUTPUT_DIR

router = APIRouter(prefix="/resize", tags=["Resize"])

RESOLUTION_PATTERN = re.compile(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$")  # matches "1920x1080" or "1280 x 720"

@router.post("/")
async def resize_video(file: UploadFile = File(...), resolution: str = Form(...)):
    match = RESOLUTION_PATTERN.match(resolution)
    if not match:
        raise HTTPException(status_code=400, detail="Resolution must be in WIDTHxHEIGHT format, e.g., 1280x720")

    width, height = match.groups()

    # Save file
    safe_name = make_safe_filename(file.filename)
    input_path = UPLOAD_DIR / safe_name
    await save_upload_file(file, input_path)

    output_name = f"resized_{width}x{height}_{safe_name}"
    output_path = OUTPUT_DIR / output_name

    return {
        "status": "success",
        "message": "File uploaded and queued for resize",
        "input_path": str(input_path),
        "output_path": str(output_path),
        "width": int(width),
        "height": int(height)
    }
