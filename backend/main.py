from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import os
import mimetypes

# Import paths from our new config file
from backend.config import ASSETS_DIR

# Import routers
from backend.routers import process_router, generate_router, faceswap_router

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

app = FastAPI(title="AI Video Editor")

# Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- MOUNT STATIC FILES ---
# This serves files at http://localhost:8000/static/...
# It uses the exact same ASSETS_DIR variable as the agents.
app.mount("/static", StaticFiles(directory=str(ASSETS_DIR)), name="static")
# --------------------------

# --- DOWNLOAD/STREAM ENDPOINT ---
@app.get("/download/{folder}/{filename}", tags=["Download"])
async def download_video(folder: str, filename: str):
    """
    Forces a file download by setting the correct headers.
    """
    safe_folder = os.path.basename(folder)
    safe_filename = os.path.basename(filename)
    
    # Construct the absolute path
    file_path = ASSETS_DIR / safe_folder / safe_filename
    
    print(f"[DOWNLOAD REQUEST] Serving: {file_path}")

    if not file_path.exists():
        print(f"❌ ERROR: File not found at {file_path}")
        raise HTTPException(status_code=404, detail="File not found")

    # --- THE FIX ---
    # 1. Force the type to 'application/octet-stream'. 
    #    This tells the browser "this is binary data, do not try to play it".
    # 2. Add 'Content-Disposition: attachment'.
    #    This forces the "Save As" dialog to appear.
    return FileResponse(
        path=file_path, 
        media_type='application/octet-stream', 
        filename=safe_filename,
        headers={"Content-Disposition": f"attachment; filename={safe_filename}"}
    )

app.include_router(process_router.router)
app.include_router(generate_router.router)
app.include_router(faceswap_router.router)

@app.get("/", tags=["Default"])
def read_root():
    return {"message": "AI Video Editor Backend is running successfully!"}