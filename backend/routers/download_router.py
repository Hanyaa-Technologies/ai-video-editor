from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pathlib import Path
import os

router = APIRouter()

# Define the directory where your final files are stored
# Based on your process_router.py, this is "static/output_videos"
STATIC_DIR = Path("static")

@router.get("/download/{folder}/{filename}", tags=["Download"])
async def download_file(folder: str, filename: str):
    """
    Downloads a file from the static directory.
    Usage: /download/output_videos/my_video.mp4
    """
    # Security: Prevent directory traversal (e.g. ../../)
    safe_filename = os.path.basename(filename)
    safe_folder = os.path.basename(folder)
    
    # Construct the full path: static/output_videos/filename.mp4
    file_path = STATIC_DIR / safe_folder / safe_filename

    if not file_path.exists():
        # Debugging: Print where we looked vs what exists
        print(f"[DOWNLOAD ERROR] File not found at: {file_path.absolute()}")
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")

    # Return as an attachment so the browser downloads it instead of playing it
    return FileResponse(
        path=file_path, 
        filename=safe_filename, 
        media_type='application/octet-stream'
    )