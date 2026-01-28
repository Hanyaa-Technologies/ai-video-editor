# backend/agents/rife_runner.py

import sys
from pathlib import Path
import cv2
import torch
import numpy as np
import argparse
import traceback

# --- 1. SETUP PATHS ---
try:
    RIFE_MODEL_SRC_PATH = Path(__file__).resolve().parent.parent / "pretrained_models" / "ECCV2022-RIFE" / "oldmodel"
    if RIFE_MODEL_SRC_PATH.exists() and str(RIFE_MODEL_SRC_PATH) not in sys.path:
        sys.path.append(str(RIFE_MODEL_SRC_PATH))
    else:
        raise FileNotFoundError(f"Could not find RIFE 'oldmodel' source directory at {RIFE_MODEL_SRC_PATH}")
except Exception as e:
    print(f"FATAL PATH ERROR: {e}", file=sys.stderr)
    sys.exit(1)

# --- 2. IMPORT RIFE COMPONENTS ---
try:
    from IFNet import IFNet
except ImportError as e:
    print(f"FATAL IMPORT ERROR: Could not import IFNet. Check path and file existence. Error: {e}", file=sys.stderr)
    sys.exit(1)

# --- 3. CORE LOGIC ---
def main(input_path_str: str, output_path_str: str, multiplier: int):
    if not torch.cuda.is_available(): raise RuntimeError("No GPU found.")
    
    print("RIFE Runner: Loading model...")
    model = IFNet()
    weights_path = RIFE_MODEL_SRC_PATH.parent / "checkpoints" / "RIFE_v4_Distill.pth"
    model.load_state_dict(torch.load(str(weights_path)))
    model.eval()
    model.to(torch.device('cuda'))
    print("RIFE Runner: Model loaded.")

    cap = cv2.VideoCapture(input_path_str)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = fps * multiplier
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path_str, fourcc, out_fps, (width, height))
    
    last_frame = None
    while True:
        ret, frame = cap.read()
        if not ret: break
        if last_frame is not None:
            with torch.no_grad():
                img0_t = torch.from_numpy(last_frame.transpose(2, 0, 1)).unsqueeze(0).to('cuda').float() / 255.
                img1_t = torch.from_numpy(frame.transpose(2, 0, 1)).unsqueeze(0).to('cuda').float() / 255.
                interpolated_frame_tensor = model(img0_t, img1_t)[0]
                frame_numpy = (interpolated_frame_tensor.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                out.write(frame_numpy)
        out.write(frame)
        last_frame = frame
        
    cap.release()
    out.release()
    print("RIFE Runner: Interpolation successful.")

# --- 4. COMMAND-LINE ENTRY POINT ---
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="RIFE Frame Interpolation Runner")
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--multiplier', type=int, required=True)
    args = parser.parse_args()
    try:
        main(args.input, args.output, args.multiplier)
    except Exception as e:
        print(f"---!!! RIFE Runner Script CRASHED !!!---\n{traceback.format_exc()}", file=sys.stderr)
        sys.exit(1)