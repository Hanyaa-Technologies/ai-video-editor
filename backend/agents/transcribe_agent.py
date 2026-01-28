# backend/agents/transcribe_agent.py
import whisper
import subprocess
from pathlib import Path
import json

# --- This is the lazy-loading part (unchanged) ---
whisper_model = None

def load_whisper_model():
    global whisper_model
    print("Loading Whisper model for the first time...")
    try:
        whisper_model = whisper.load_model("base")
        print("Whisper model loaded successfully.")
    except Exception as e:
        print(f"!!! CRITICAL ERROR: Could not load Whisper model. Transcription will be disabled. Error: {e}")

# --- This is the corrected 'execute' function ---
def execute(video_path: Path) -> Path:
    """
    Extracts audio if it exists, transcribes it with timestamps, and saves the transcript.
    If no audio exists, it does nothing.
    Returns the path to the transcript file if created.
    """
    global whisper_model
    if whisper_model is None:
        load_whisper_model()
        
    if whisper_model is None:
        raise RuntimeError("Whisper model is not available. Check server logs for loading errors.")

    print(f"Starting transcription analysis for {video_path.name}...")
    
    # --- 1. PROBE FOR AN AUDIO STREAM ---
    has_audio = False
    try:
        probe_command = [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_type", "-of", "json", str(video_path)
        ]
        result = subprocess.run(probe_command, check=True, capture_output=True, text=True)
        probe_output = json.loads(result.stdout)
        if probe_output.get("streams"):
            has_audio = True
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        has_audio = False
    
    # --- 2. ONLY PROCEED IF AUDIO EXISTS ---
    if not has_audio:
        print("No audio stream found in the video. Skipping transcription.")
        return None # Return None to indicate no transcript was created
    
    # ----------------------------------------
    
    audio_path = video_path.with_suffix(".mp3")
    transcript_path = video_path.with_suffix(".json")

    # This code will now only run if the video has audio
    command = ["ffmpeg", "-i", str(video_path), "-q:a", "0", "-map", "a", str(audio_path), "-y"]
    subprocess.run(command, check=True, capture_output=True)

    result = whisper_model.transcribe(str(audio_path), word_timestamps=True)
    
    with open(transcript_path, 'w') as f:
        json.dump(result, f, indent=2)

    audio_path.unlink()
    
    print(f"Transcription complete. Data saved to {transcript_path.name}")
    return transcript_path