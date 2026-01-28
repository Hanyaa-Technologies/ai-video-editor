# backend/utils/file_utils.py
import aiofiles
import uuid
from pathlib import Path

UPLOAD_DIR = Path("assets/input_videos")
OUTPUT_DIR = Path("assets/output_videos")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def make_safe_filename(original_name: str) -> str:
    """Return a filename using a UUID + original extension to avoid collisions and path issues."""
    suffix = Path(original_name).suffix
    return f"{uuid.uuid4().hex}{suffix}"

async def save_upload_file(upload_file, destination: Path) -> None:
    """Save UploadFile to destination asynchronously."""
    async with aiofiles.open(destination, "wb") as out_file:
        while True:
            chunk = await upload_file.read(1024 * 1024)  # 1MB chunk
            if not chunk:
                break
            await out_file.write(chunk)
    await upload_file.close()
