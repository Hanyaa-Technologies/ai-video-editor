import cv2
import numpy as np
import insightface
from pathlib import Path
import torch
import onnxruntime
import uuid
import subprocess
import os
 
class FaceSwapAgent:
    def __init__(self):
        self.face_analyser = None
        self.face_swapper = None
        self.face_enhancer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.providers = ['CUDAExecutionProvider'] if self.device == 'cuda' else ['CPUExecutionProvider']
 
    def load_models(self):
        if self.face_swapper: return
 
        print("[FACESWAP] Loading High-Fidelity InsightFace Models...")
        try:
            # 1. Face Analysis
            self.face_analyser = insightface.app.FaceAnalysis(name='buffalo_l', providers=self.providers)
            self.face_analyser.prepare(ctx_id=0, det_size=(640, 640))
 
            # 2. Swapper
            model_path = "backend/pretrained_models/inswapper_128.onnx"
            if not os.path.exists(model_path): model_path = "weights/inswapper_128.onnx"
            
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found at {model_path}")
            
            self.face_swapper = insightface.model_zoo.get_model(model_path, providers=self.providers)
 
            # 3. Enhancer (GFPGAN)
            try:
                from gfpgan import GFPGANer
                gfpgan_path = 'backend/pretrained_models/GFPGANv1.4.pth'
                if not os.path.exists(gfpgan_path): gfpgan_path = 'weights/GFPGANv1.4.pth'
                
                self.face_enhancer = GFPGANer(
                    model_path=gfpgan_path,
                    upscale=1,
                    arch='clean',
                    channel_multiplier=2,
                    bg_upsampler=None
                )
            except Exception as e:
                print(f"[FACESWAP] GFPGAN not loaded: {e}")
                self.face_enhancer = None
                
            print("[FACESWAP] Models Loaded.")
        except Exception as e:
            print(f"[FACESWAP] Critical Load Error: {e}")
            raise
 
    def get_face(self, img):
        faces = self.face_analyser.get(img)
        return max(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1])) if faces else None

    def sharpen_image(self, image):
        """
        Final polish. 
        """
        gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
        sharpened = cv2.addWeighted(image, 1.4, gaussian, -0.4, 0)
        return sharpened
 
    def execute(self, video_path: Path, source_image_path: Path, output_path: Path):
        self.load_models()
        print(f"[FACESWAP] Processing: {video_path.name}")
 
        source_img = cv2.imread(str(source_image_path))
        source_face = self.get_face(source_img)
        if not source_face: raise ValueError("No face detected in the source image.")
 
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        temp_video_path = output_path.with_name(f"temp_swap_{output_path.name}")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(temp_video_path), fourcc, fps, (width, height))
        
        try:
            for i in range(total_frames):
                ret, frame = cap.read()
                if not ret: break

                target_faces = self.face_analyser.get(frame)
                
                if target_faces:
                    # Pick largest face
                    target_face = max(target_faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]))
                    
                    bbox = target_face.bbox
                    face_h = bbox[3] - bbox[1]
                    face_w = bbox[2] - bbox[0]
                    face_ratio = (face_h * face_w) / (width * height)
                    
                    # 1. SAFETY CHECK (Forehead Cutoff)
                    # If eyes are too close to top edge, SKIP to prevent melting glitch (Frame 09)
                    eye_y = (target_face.kps[0][1] + target_face.kps[1][1]) / 2
                    if eye_y < height * 0.10: 
                        out.write(frame)
                        continue

                    try:
                        # 2. STABLE SWAP
                        # We reverted to standard paste_back=True for perfect alignment
                        res = self.face_swapper.get(frame, target_face, source_face, paste_back=True)
                        
                        # 3. HIGH-FIDELITY RESTORATION
                        if self.face_enhancer:
                            if face_ratio > 0.15:
                                # CLOSE-UP (The "Blur" Fix)
                                # Weight 0.6: Enough to sharpen the skin/eyes, but low enough to avoid "Demon Eyes"
                                _, _, res = self.face_enhancer.enhance(res, paste_back=True, weight=0.6)
                            else:
                                # LONG-SHOT
                                # Weight 1.0: Full sharpness for distant faces
                                _, _, res = self.face_enhancer.enhance(res, paste_back=True, weight=1.0)
                            
                        frame = res
                    except Exception:
                        pass 
 
                # 4. Global Sharpening
                frame = self.sharpen_image(frame)
                out.write(frame)
                
                if i % 10 == 0: print(f"[FACESWAP] Frame {i+1}/{total_frames}", end='\r')
 
        finally:
            cap.release()
            out.release()
            
        print("\n[FACESWAP] Merging Audio...")
        subprocess.run([
            "ffmpeg", "-y", "-i", str(temp_video_path), "-i", str(video_path),
            "-c:v", "libx264", "-crf", "17", "-preset", "slow", 
            "-pix_fmt", "yuv420p",
            "-map", "0:v", "-map", "1:a?", "-shortest",
            str(output_path)
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        if temp_video_path.exists():
            temp_video_path.unlink()
        
        return output_path
 
# --- MODULE WRAPPER ---
def execute(video_path: Path, source_image_path: Path, output_path: Path = None):
    if output_path is None:
        output_dir = video_path.parent.parent / "output_videos"
        output_dir.mkdir(parents=True, exist_ok=True)
        unique_name = f"faceswap_{uuid.uuid4().hex[:6]}_{video_path.name}"
        output_path = output_dir / unique_name
 
    agent = FaceSwapAgent()
    return agent.execute(video_path, source_image_path, output_path)