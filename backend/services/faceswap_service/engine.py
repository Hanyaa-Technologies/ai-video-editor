import cv2
import numpy as np
import insightface
from pathlib import Path
import torch
import onnxruntime
import uuid
import subprocess
import os
import gc
from PIL import Image

# Setup Workspace for the microservice
BASE_DIR = Path(__file__).resolve().parent / "workspace"
TEMP_DIR = BASE_DIR / "temp"
OUTPUT_DIR = BASE_DIR / "outputs"
for d in [TEMP_DIR, OUTPUT_DIR]: d.mkdir(parents=True, exist_ok=True)

class FaceSwapAgent:
    def __init__(self):
        self.face_analyser = None
        self.face_swapper = None
        self.face_enhancer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.providers =['CUDAExecutionProvider'] if self.device == 'cuda' else ['CPUExecutionProvider']

    def load_models(self):
        if self.face_swapper: return
        print("[ENGINE] Loading FaceSwap Models...")
        
        self.face_analyser = insightface.app.FaceAnalysis(name='buffalo_l', providers=self.providers)
        self.face_analyser.prepare(ctx_id=0, det_size=(640, 640))

        # Check Docker mapped paths first, then fallbacks
        model_path = "/app/pretrained_models/inswapper_128.onnx"
        if not os.path.exists(model_path): model_path = "/app/weights/inswapper_128.onnx"
        if not os.path.exists(model_path): model_path = "weights/inswapper_128.onnx" # Local test fallback
        
        self.face_swapper = insightface.model_zoo.get_model(model_path, providers=self.providers)

        try:
            from gfpgan import GFPGANer
            gfpgan_path = '/app/pretrained_models/GFPGANv1.4.pth'
            if not os.path.exists(gfpgan_path): gfpgan_path = '/app/weights/GFPGANv1.4.pth'
            if not os.path.exists(gfpgan_path): gfpgan_path = 'weights/GFPGANv1.4.pth' # Local test fallback
            self.face_enhancer = GFPGANer(model_path=gfpgan_path, upscale=1, arch='clean', channel_multiplier=2, bg_upsampler=None)
        except Exception as e:
            print(f"[ENGINE] GFPGAN skipped: {e}")

    def get_face(self, img):
        if img is None: return None
        faces = self.face_analyser.get(img)
        return max(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1])) if faces else None

    def sharpen_image(self, image):
        gaussian = cv2.GaussianBlur(image, (0, 0), 1.5)
        return cv2.addWeighted(image, 1.3, gaussian, -0.3, 0)

    def structural_paste(self, target_img, source_face_128, target_kps):
        h, w, _ = target_img.shape
        std_kps = np.array([[38.2946, 51.6963],[73.5318, 51.5014],[56.0252, 71.7366], [41.5493, 92.3655],[70.7299, 92.2041]], dtype=np.float32)
        tform = cv2.estimateAffinePartial2D(std_kps, target_kps, method=cv2.LMEDS)[0]
        if tform is None: return None 
        
        scale_boost = 1.08
        tform[0, 0] *= scale_boost; tform[0, 1] *= scale_boost
        tform[1, 0] *= scale_boost; tform[1, 1] *= scale_boost
        
        src_nose = np.array([std_kps[2][0], std_kps[2][1], 1])
        new_nose = tform @ src_nose
        tform[0, 2] += (target_kps[2][0] - new_nose[0])
        tform[1, 2] += (target_kps[2][1] - new_nose[1])

        face_warped = cv2.warpAffine(source_face_128, tform, (w, h), borderMode=cv2.BORDER_TRANSPARENT)
        mask = np.zeros((128, 128), dtype=np.float32)
        cv2.ellipse(mask, (64, 64), (55, 70), 0, 0, 360, (1, 1, 1), -1, cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (25, 25), 0)
        mask_warped = cv2.warpAffine(mask, tform, (w, h), borderMode=cv2.BORDER_CONSTANT)
        mask_warped = np.expand_dims(mask_warped, axis=-1)

        return (target_img * (1 - mask_warped) + face_warped * mask_warped).astype(np.uint8)

    def load_image(self, path):
        img = cv2.imread(str(path))
        if img is None:
            pil_img = Image.open(str(path)).convert("RGB")
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return img

    def execute(self, video_path: str, image_path: str, job_id: str):
        # 1. Clear VRAM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        gc.collect()

        self.load_models()
        output_path = OUTPUT_DIR / f"swapped_{job_id}.mp4"
 
        source_img = self.load_image(image_path)
        source_face = self.get_face(source_img)
        if not source_face: raise ValueError("No face detected in source image.")
 
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        temp_video_path = TEMP_DIR / f"temp_{job_id}.mp4"
        out = cv2.VideoWriter(str(temp_video_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        
        swap_count = 0

        try:
            for i in range(total_frames):
                ret, frame = cap.read()
                if not ret: break

                target_faces = self.face_analyser.get(frame)
                if target_faces:
                    target_face = max(target_faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]))
                    try:
                        raw_swap = self.face_swapper.get(frame, target_face, source_face, paste_back=False)
                        if self.face_enhancer:
                            _, _, raw_swap = self.face_enhancer.enhance(raw_swap, paste_back=False, weight=1.0)
                        
                        structural_result = self.structural_paste(frame, raw_swap, target_face.kps)
                        frame = structural_result if structural_result is not None else self.face_swapper.get(frame, target_face, source_face, paste_back=True)
                        swap_count += 1
                    except Exception:
                        try:
                            frame = self.face_swapper.get(frame, target_face, source_face, paste_back=True)
                        except: pass 
 
                frame = self.sharpen_image(frame)
                out.write(frame)
                print(f"[ENGINE] Frame {i+1}/{total_frames} (Swaps: {swap_count})", end='\r', flush=True)
 
        finally:
            cap.release()
            out.release()
            
        print("\n[ENGINE] Merging Audio...")
        subprocess.run([
            "ffmpeg", "-y", "-i", str(temp_video_path), "-i", video_path,
            "-c:v", "libx264", "-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p",
            "-map", "0:v", "-map", "1:a?", "-shortest", str(output_path)
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        if temp_video_path.exists(): temp_video_path.unlink()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return str(output_path)

# Microservice Hook
agent = FaceSwapAgent()
def run_faceswap(video_path, image_path, job_id):
    return agent.execute(video_path, image_path, job_id)