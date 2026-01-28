# backend/agents/film_runner.py

import sys
from pathlib import Path
import argparse
import traceback
import os
import cv2

# This script is designed to be run with the 'film_env' Python environment.

# --- 1. SETUP PATHS ---
try:
    FILM_PATH = Path(__file__).resolve().parent.parent / "pretrained_models" / "film_official"
    if not FILM_PATH.exists():
        raise FileNotFoundError(f"Could not find the FILM repository at {FILM_PATH}")
    sys.path.append(str(FILM_PATH))
    
    from eval import interpolator as film_interpolator # type: ignore
    from eval import util as film_util # type: ignore
except Exception as e:
    print(f"---!!! FILM Runner Import Error !!!---\n{traceback.format_exc()}", file=sys.stderr)
    sys.exit(1)

# --- 2. THE CORE EXECUTION LOGIC ---
def main(input_path_str: str, output_path_str: str, multiplier: int):
    print("FILM Runner: Initializing...")
    import tensorflow as tf
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
    
    # We do not need to change the working directory with this new fix.
    
    print("FILM Runner: Loading model...")
    
    # --- THIS IS THE FINAL, CRITICAL FIX ---
    # Construct the ABSOLUTE path to the SavedModel directory.
    # This is unambiguous and will not fail.
    model_path = str(FILM_PATH / "pretrained_models" / "film_net" / "Style")
    # ----------------------------------------
    
    print(f"Attempting to load model from absolute path: {model_path}")
    interpolator = film_interpolator.Interpolator(model_path, None)
    print("FILM Runner: Model loaded successfully.")

    # Convert our input/output paths to be absolute, which is good practice.
    abs_input_path = Path(input_path_str).resolve()
    abs_output_path = Path(output_path_str).resolve()

    input_frames = film_util.read_video(str(abs_input_path))
    
    # The 'times_to_interpolate' parameter is how many times to run the 2x interpolation.
    times_to_interpolate = int(multiplier / 2) # Simplified for 2x, 4x, 8x multipliers

    interpolated_frames = film_interpolator.interpolate(
        interpolator,
        input_frames,
        times_to_interpolate=times_to_interpolate
    )
    
    cap = cv2.VideoCapture(str(abs_input_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    print(f"FILM Runner: Saving video...")
    film_util.write_video(str(abs_output_path), interpolated_frames, fps=fps * multiplier)
    print("FILM Runner: Interpolation successful.")

# --- 3. COMMAND-LINE INTERFACE ---
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run FILM Frame Interpolation")
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--multiplier', type=int, required=True)
    args = parser.parse_args()
    
    try:
        main(args.input, args.output, args.multiplier)
    except Exception as e:
        print(f"---!!! FILM Runner Script CRASHED !!!---\n{traceback.format_exc()}", file=sys.stderr)
        sys.exit(1)