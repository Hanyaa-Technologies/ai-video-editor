# download_models.py
import os
from huggingface_hub import snapshot_download
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

# --- CORRECTED MODEL IDs ---
BASE_MODEL_ID = "runwayml/stable-diffusion-v1-5"
# This is the stable, community-accepted location for the v1.5 AnimateDiff motion adapter
MOTION_MODULE_ID = "guoyww/animatediff-motion-adapter-v1-5-2"
# -----------------------------

output_dir = Path("backend/pretrained_models")
output_dir.mkdir(parents=True, exist_ok=True)

print("--- Starting Hugging Face Model Download (High-Speed Transfer Mode) ---")

# --- Download 1: The Base Image Model ---
# This part already worked, but we keep it for completeness.
# The library is smart and will see the files are already there, so it will be very fast.
print(f"Verifying base model: {BASE_MODEL_ID}...")
try:
    snapshot_download(
        repo_id=BASE_MODEL_ID,
        local_dir=output_dir / "stable-diffusion-v1-5",
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    print(f"SUCCESS: Base model is present.\n")
except Exception as e:
    print(f"!!! FAILURE: Could not download/verify base model.")
    print(f"Error: {e}\n")
    exit()

# --- Download 2: The Motion Module ---
print(f"Downloading motion module: {MOTION_MODULE_ID}...")
try:
    snapshot_download(
        repo_id=MOTION_MODULE_ID,
        local_dir=output_dir / "animatediff-motion-adapter-v1-5-2", # Use a matching folder name
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    print(f"SUCCESS: Motion module downloaded.\n")
except Exception as e:
    print(f"!!! FAILURE: Could not download motion module.")
    print(f"Error: {e}\n")
    exit()

print("✅✅✅ ALL MODELS DOWNLOADED SUCCESSFULLY! ✅✅✅")