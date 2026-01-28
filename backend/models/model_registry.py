# backend/models/model_registry.py
from pathlib import Path

PRETRAINED_MODELS_DIR = Path("backend/pretrained_models")

# This is our central registry of all available AI models.
MODELS = {
    "animate-diff-v3": {
        "name": "AnimateDiff V3",
        "type": "ANIMATE_DIFF",
        "base_model_path": PRETRAINED_MODELS_DIR / "runwayml_stable-diffusion-v1-5",
        "motion_module_path": PRETRAINED_MODELS_DIR / "guoyww_animatediff-motion-adapter-v1-5-2",
        "description": "Generates short, animated GIFs from a text prompt. Good for dynamic, flowing motion."
    },
    # --- THIS IS THE NEW ENTRY FOR YOUR MODEL ---
    "wan-t2v-14b": {
        "name": "WAN 2.1 T2V (14B)",
        "type": "TEXT_TO_VIDEO", # We define a new type for this model
        "model_path": PRETRAINED_MODELS_DIR / "wan2.1_t2v_14B_fp16.safetensors", # The path to the model's folder
        "description": "A powerful 14-billion-parameter Text-to-Video model for high-quality video generation."
    }
    # ---------------------------------------------
}