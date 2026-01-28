# backend/agents/voice_agent.py
import torch
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
import soundfile as sf
from pathlib import Path
import uuid
import numpy as np
# --- 1. WE NOW USE THE DIRECT DOWNLOADER ---
from huggingface_hub import hf_hub_download
# -------------------------------------------

processor, model, vocoder, speaker_embeddings = None, None, None, None
device = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = Path("assets/generated_audio")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_tts_model():
    """Loads the SpeechT5 model and its components using the direct download method."""
    global processor, model, vocoder, speaker_embeddings
    print("Loading SpeechT5 model and components...")
    try:
        processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
        model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts").to(device)
        vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(device)

        # --- 2. THIS IS THE MODERN, CORRECT WAY TO GET SPEAKER EMBEDDINGS ---
        # We download the specific numpy file directly, avoiding the deprecated dataset script.
        print("Downloading speaker embeddings...")
        embedding_path = hf_hub_download(
            repo_id="Matthijs/cmu-arctic-xvectors",
            filename="spk_embeds/cmu_us_slt_arctic-wav-arctic_a0001.npy", # Corrected file path
            repo_type="dataset"
        )
        # Load the downloaded file and prepare it for the model
        speaker_embeddings = torch.tensor(np.load(embedding_path)).unsqueeze(0).to(device)
        # --------------------------------------------------------------------
        
        print("SpeechT5 model and components loaded successfully.")
    except Exception as e:
        import traceback
        print(f"!!! CRITICAL ERROR: Could not load SpeechT5 model. Error: {e}")
        traceback.print_exc()

def execute(text_to_speak: str, speaker_wav_path: str = None) -> Path:
    """Generates speech from text using SpeechT5."""
    if model is None:
        load_tts_model()
    if model is None:
        raise RuntimeError("SpeechT5 model is not available.")
            
    print(f"Generating speech for text: '{text_to_speak[:40]}...'")
    inputs = processor(text=text_to_speak, return_tensors="pt").to(device)

    # Note: Voice cloning with a custom WAV is not implemented in this version.
    if speaker_wav_path:
        print("Warning: Custom voice cloning not implemented. Using default voice.")

    speech = model.generate_speech(inputs["input_ids"], speaker_embeddings, vocoder=vocoder)
    output_path = OUTPUT_DIR / f"{uuid.uuid4()}.wav"
    sf.write(str(output_path), speech.cpu().numpy(), samplerate=16000)
    print(f"Speech audio saved successfully to: {output_path}")
    return output_path