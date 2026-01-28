# backend/routers/trim_router.py
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pathlib import Path
from utils.file_utils import make_safe_filename, save_upload_file, UPLOAD_DIR, OUTPUT_DIR

router = APIRouter(prefix="/trim", tags=["Trim"])

@router.post("/")
async def trim_video(
    file: UploadFile = File(...),
    start: str = Form(...),
    end: str = Form(...)
):
    # Basic validation
    try:
        start_f = float(start)
        end_f = float(end)
    except ValueError:
        raise HTTPException(status_code=400, detail="start and end must be numeric (seconds)")

    if end_f <= start_f:
        raise HTTPException(status_code=400, detail="end must be greater than start")

    # Save uploaded file
    safe_name = make_safe_filename(file.filename)
    input_path = UPLOAD_DIR / safe_name
    await save_upload_file(file, input_path)

    # Prepare output path placeholder (actual processing to be added later)
    output_name = f"trimmed_{safe_name}"
    output_path = OUTPUT_DIR / output_name

    return {
        "status": "success",
        "message": "File uploaded and queued for trimming",
        "input_path": str(input_path),
        "output_path": str(output_path),
        "start": start_f,
        "end": end_f
    }