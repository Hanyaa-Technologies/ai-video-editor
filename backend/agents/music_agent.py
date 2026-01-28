# backend/agents/music_agent.py
import torch
from transformers import pipeline
import soundfile as sf
from pathlib import Path
import uuid
import numpy as np

# --- 1. INITIALIZE THE MODEL AS NONE ---
# The model will be loaded on the first call to execute()
music_generator = None
# ------------------------------------

OUTPUT_DIR = Path("assets/generated_audio")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_music_model():
    """Loads the MusicGen model into the global variable."""
    global music_generator
    print("Loading MusicGen model for the first time... (This may take a few minutes)")
    try:
        music_generator = pipeline("text-to-audio", "facebook/musicgen-small", device="cuda")
        print("MusicGen model loaded successfully.")
    except Exception as e:
        print(f"!!! CRITICAL ERROR: Could not load MusicGen model. Music generation will be disabled. Error: {e}")

def execute(description: str, duration_seconds: int) -> Path:
    """Generates a music track based on a description."""
    global music_generator
    # --- 2. LAZY LOADING CHECK ---
    # If the model isn't loaded yet, load it now.
    if music_generator is None:
        load_music_model()
    
    if music_generator is None:
        raise RuntimeError("MusicGen model is not available. Check server logs for loading errors.")
    # ---------------------------

    print(f"Generating {duration_seconds}s of music for prompt: '{description}'")
    
    sampling_rate = music_generator.model.config.audio_encoder.sampling_rate
    music = music_generator(description, forward_params={"max_new_tokens": int(duration_seconds * 256 / 5)})
    
    waveform_float = music["audio"]
    waveform_squeezed = waveform_float.squeeze()
    
    output_filename = f"{uuid.uuid4()}.wav"
    output_path = OUTPUT_DIR / output_filename
    
    sf.write(output_path, waveform_squeezed, sampling_rate)
    
    print(f"Music saved successfully to: {output_path}")
    return output_path