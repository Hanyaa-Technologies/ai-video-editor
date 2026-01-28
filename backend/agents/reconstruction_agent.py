# backend/agents/reconstruction_agent.py

import cv2
import numpy as np
from pathlib import Path

class ReconstructionAgent:
    """
    A non-AI agent for high-fidelity video inpainting using a classic VFX technique.
    It reconstructs the background from clean pixels in other frames. This method is
    robust against complex, dynamic backgrounds where generative AI might fail.
    """
    def warp_frame(self, prev_img_np, prev_gray, curr_gray):
        if prev_img_np is None or prev_gray is None:
            return None
        flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        h, w = flow.shape[:2]
        flow = -flow
        flow[:, :, 0] += np.arange(w)
        flow[:, :, 1] += np.arange(h)[:, np.newaxis]
        return cv2.remap(prev_img_np, flow, None, cv2.INTER_LANCZOS4)

    def execute(self, video_path: Path, mask_path: Path, output_path: Path):
        print("[AI] Starting Advanced Background Reconstruction...")

        cap = cv2.VideoCapture(str(video_path))
        mask_cap = cv2.VideoCapture(str(mask_path))
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        
        # --- First Pass: Build the Background Model ---
        print("[AI] Pass 1/2: Analyzing video to build background model...")
        background_sum = np.zeros((height, width, 3), dtype=np.float32)
        background_count = np.zeros((height, width, 1), dtype=np.float32)

        while True:
            ret, frame = cap.read()
            ret_m, mask_frame = mask_cap.read()
            if not ret or not ret_m: break

            mask_gray = cv2.cvtColor(mask_frame, cv2.COLOR_BGR2GRAY)
            _, mask_inv = cv2.threshold(mask_gray, 1, 1, cv2.THRESH_BINARY_INV)
            
            mask_inv_3c = np.repeat(mask_inv[:, :, np.newaxis], 3, axis=2)
            
            background_sum += frame.astype(np.float32) * mask_inv_3c
            background_count += mask_inv_3c[:,:,:1]

        background_count[background_count == 0] = 1
        background_model = (background_sum / background_count).astype(np.uint8)
        print("[AI] Background model built successfully.")

        # --- Second Pass: Warp and Composite ---
        print("[AI] Pass 2/2: Warping background and compositing final video...")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        mask_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        prev_gray_frame = None
        moving_background = background_model.copy()
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            ret_m, mask_frame = mask_cap.read()
            if not ret or not ret_m: break

            mask_gray = cv2.cvtColor(mask_frame, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(mask_gray, 1, 255, cv2.THRESH_BINARY)
            mask_3c = np.repeat(mask[:, :, np.newaxis], 3, axis=2).astype(np.float32) / 255.0

            current_gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prev_gray_frame is not None:
                warped_background = self.warp_frame(moving_background, prev_gray_frame, current_gray_frame)
                if warped_background is not None:
                    moving_background = warped_background

            final_frame = (frame * (1 - mask_3c)) + (moving_background * mask_3c)
            out.write(final_frame.astype(np.uint8))
            
            prev_gray_frame = current_gray_frame
            frame_idx += 1
            print(f"\r[AI] Frame {frame_idx} composited.", end="")

        cap.release()
        mask_cap.release()
        out.release()
        print(f"\n[AI] Background reconstruction complete. Video saved to {output_path}")
        return output_path