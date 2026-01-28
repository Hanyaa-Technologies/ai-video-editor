# backend/services/rvm_matting_agent.py

from pathlib import Path
import cv2
import numpy as np


class RVMMattingAgent:
    """
    Placeholder Matting Agent:
    - Currently uses a high-quality trimap refinement based on distance transforms.
    - This is NOT the real RVM neural net, but it produces MUCH smoother borders than binary SAM.
    - Later you can replace internals with actual Robust Video Matting model.
    """

    def __init__(self):
        pass

    @staticmethod
    def _binarize(mask: np.ndarray, thr=127) -> np.ndarray:
        _, m = cv2.threshold(mask.astype(np.uint8), thr, 255, cv2.THRESH_BINARY)
        return m

    @staticmethod
    def _soft_alpha_from_trimap(trimap: np.ndarray, feather_px: int = 8) -> np.ndarray:
        """
        Converts trimap to alpha matte using distance-based blending.
        trimap values:
          0   => BG
          128 => unknown
          255 => FG
        """
        fg = (trimap >= 200).astype(np.uint8)
        bg = (trimap <= 50).astype(np.uint8)

        # dist to FG and BG
        dist_fg = cv2.distanceTransform(1 - fg, cv2.DIST_L2, 3)
        dist_bg = cv2.distanceTransform(1 - bg, cv2.DIST_L2, 3)

        alpha = dist_bg / (dist_fg + dist_bg + 1e-6)
        alpha = np.clip(alpha, 0.0, 1.0)

        # stronger feather control
        alpha = np.clip(alpha ** 0.85, 0.0, 1.0)

        alpha = (alpha * 255).astype(np.uint8)

        # force sure fg/bg
        alpha[fg == 1] = 255
        alpha[bg == 1] = 0

        # soften only around unknown region
        if feather_px > 0:
            alpha = cv2.GaussianBlur(alpha, (feather_px | 1, feather_px | 1), 0)

        return alpha

    def refine_video(self, frames_dir: Path, trimap_dir: Path, output_alpha_dir: Path):
        """
        Produces a refined alpha matte sequence.

        Output: output_alpha_dir/a_%06d.png
        """
        output_alpha_dir.mkdir(parents=True, exist_ok=True)

        frames = sorted(frames_dir.glob("f_*.png"))
        trimaps = sorted(trimap_dir.glob("t_*.png"))

        if not frames or not trimaps:
            raise RuntimeError("No frames/trimaps found for matting refinement.")

        if len(frames) != len(trimaps):
            raise RuntimeError("Mismatch frames vs trimaps count.")

        # ---- generate alpha mattes ----
        alpha_seq = []
        for fpath, tpath in zip(frames, trimaps):
            trimap = cv2.imread(str(tpath), cv2.IMREAD_GRAYSCALE)
            if trimap is None:
                raise RuntimeError(f"Failed to read trimap: {tpath}")

            alpha = self._soft_alpha_from_trimap(trimap, feather_px=9)
            alpha_seq.append(alpha)

        # ---- temporal smoothing to remove flicker ----
        # simple temporal average; can be upgraded to RVM later
        win = 5
        r = win // 2
        smoothed = []

        for i in range(len(alpha_seq)):
            s = max(0, i - r)
            e = min(len(alpha_seq), i + r + 1)
            stack = np.stack(alpha_seq[s:e], axis=0).astype(np.float32)
            avg = np.mean(stack, axis=0)
            smoothed.append(np.clip(avg, 0, 255).astype(np.uint8))

        # write
        for i, alpha in enumerate(smoothed):
            out = output_alpha_dir / f"a_{i+1:06d}.png"
            cv2.imwrite(str(out), alpha)
