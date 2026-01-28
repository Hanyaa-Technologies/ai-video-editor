import os
from pathlib import Path

# --- SINGLE SOURCE OF TRUTH FOR PATHS ---

# Calculate the absolute path to the 'ai-video-editor' root folder
# We start at this file (config.py), go up one level to 'backend', then up one to 'ai-video-editor'
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

# Define the Assets directory
ASSETS_DIR = PROJECT_ROOT / "assets"

# Define sub-directories
INPUT_DIR = ASSETS_DIR / "input_videos"
OUTPUT_DIR = ASSETS_DIR / "output_videos"
GENERATED_DIR = ASSETS_DIR / "generated_videos"
AUDIO_DIR = ASSETS_DIR / "generated_audio"
ANALYSIS_DIR = ASSETS_DIR / "analysis_data"

# Define Models directory
MODELS_DIR = BACKEND_DIR / "pretrained_models"

# Automatically create these directories if they don't exist
for folder in [ASSETS_DIR, INPUT_DIR, OUTPUT_DIR, GENERATED_DIR, AUDIO_DIR, ANALYSIS_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Print paths on startup for verification
print(f"--- CONFIG LOADED ---")
print(f"Project Root: {PROJECT_ROOT}")
print(f"Assets Dir:   {ASSETS_DIR}")
print(f"Output Dir:   {OUTPUT_DIR}")
print(f"---------------------")