# backend/routers/merge_router.py
from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path
from typing import List
from utils.file_utils import make_safe_filename, save_upload_file, UPLOAD_DIR, OUTPUT_DIR

router = APIRouter(prefix="/merge", tags=["Merge"])

@router.post("/")
async def merge_videos(files: List[UploadFile] = File(...)):
    if not files or len(files) < 2:
        raise HTTPException(status_code=400, detail="Please upload at least two files to merge.")

    saved_paths = []
    for f in files:
        safe_name = make_safe_filename(f.filename)
        path = UPLOAD_DIR / safe_name
        await save_upload_file(f, path)
        saved_paths.append(str(path))

    # placeholder output path (you'll build actual merge logic using FFmpeg later)
    output_name = f"merged_{saved_paths[0].split('/')[-1]}"
    output_path = OUTPUT_DIR / output_name

    return {
        "status": "success",
        "message": f"{len(saved_paths)} files uploaded for merge",
        "input_files": saved_paths,
        "output_path": str(output_path)
    }
