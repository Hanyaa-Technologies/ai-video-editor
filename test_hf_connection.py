# test_hf_connection.py
import os
from huggingface_hub import snapshot_download

# --- Configuration ---
# To bypass any caching issues, we'll force a fresh check.
os.environ["HUGGING_FACE_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

BASE_MODEL_ID = "runwayml/stable-diffusion-v1-5"
MOTION_MODULE_ID = "Byte-Dance/AnimateDiff-V3"

print("--- Hugging Face Connection Test ---")
print("This script will attempt to download metadata for the required models.")
print("It will NOT download the large model files themselves, just the small configs.")
print("If this script succeeds, your connection is working.")
print("-" * 30)

success = True

# --- Test 1: Base Image Model ---
try:
    print(f"Checking for model: {BASE_MODEL_ID}...")
    # `snapshot_download` is the core function for downloading from the hub.
    # `local_files_only=False` forces it to check online.
    # `allow_patterns` limits the download to only the small config file, not the huge model.
    snapshot_download(
        repo_id=BASE_MODEL_ID,
        allow_patterns=["model_index.json"],
        local_files_only=False,
        force_download=True, # Force it to ignore the cache and check the network
    )
    print(f"SUCCESS: Found and accessed '{BASE_MODEL_ID}'.\n")
except Exception as e:
    print(f"!!! FAILURE: Could not access '{BASE_MODEL_ID}'.")
    print(f"Error: {e}\n")
    success = False

# --- Test 2: Motion Module ---
try:
    print(f"Checking for model: {MOTION_MODULE_ID}...")
    snapshot_download(
        repo_id=MOTION_MODULE_ID,
        allow_patterns=["config.json"],
        local_files_only=False,
        force_download=True,
    )
    print(f"SUCCESS: Found and accessed '{MOTION_MODULE_ID}'.\n")
except Exception as e:
    print(f"!!! FAILURE: Could not access '{MOTION_MODULE_ID}'.")
    print(f"Error: {e}\n")
    success = False

# --- Final Result ---
print("-" * 30)
if success:
    print("✅✅✅ FINAL RESULT: SUCCESS! Your environment can connect to the Hugging Face Hub.")
    print("You can now restart your main application.")
else:
    print("❌❌❌ FINAL RESULT: FAILURE. There is a network or DNS issue between your machine and huggingface.co.")
    print("Please check your internet connection, firewall, and DNS settings.")