import torch
import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
import re
import gc

# Ensure you have these installed:
# pip install diffusers transformers accelerate opencv-python controlnet_aux peft
from diffusers import (
    StableDiffusionXLControlNetInpaintPipeline,
    ControlNetModel,
    AutoencoderKL,
    DPMSolverMultistepScheduler
)
from controlnet_aux import MidasDetector

class GenerativeAgent:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.pipe = None
        self.depth_detector = None

    def load_model(self):
        if self.pipe is not None: return
        
        print(f"[AI] Loading Generative Pipeline (SDXL + ControlNet + IP-Adapter)...")
        try:
            # 1. Load ControlNet (Depth) - Gives the AI "structure" awareness
            controlnet = ControlNetModel.from_pretrained(
                "diffusers/controlnet-depth-sdxl-1.0",
                torch_dtype=torch.float16,
                use_safetensors=True
            )
            
            # 2. Load VAE (Fixed FP16) - Prevents black nan pixels
            vae = AutoencoderKL.from_pretrained(
                "madebyollin/sdxl-vae-fp16-fix",
                torch_dtype=torch.float16,
                use_safetensors=True
            )
            
            # 3. Load Main Pipeline
            self.pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
                "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
                controlnet=controlnet,
                vae=vae,
                torch_dtype=torch.float16,
                use_safetensors=True,
                variant="fp16"
            ).to(self.device)
            
            # 4. Load IP-Adapter - This is the secret to CONSISTENCY
            self.pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter_sdxl.bin")
            
            # 5. Optimize
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipe.scheduler.config,
                use_karras_sigmas=True,
                algorithm_type="dpmsolver++"
            )
            self.pipe.enable_model_cpu_offload() # Saves VRAM
            
            # 6. Load Depth Detector
            self.depth_detector = MidasDetector.from_pretrained("lllyasviel/Annotators")
            
            print("[AI] Generative Models Loaded Successfully.")
        except Exception as e:
            print(f"[AI CRITICAL] Failed to load models: {e}")
            raise e

    def _parse_prompt(self, prompt: str):
        """
        Determines if we are Removing (Inpaint) or Replacing (Generative Fill).
        """
        p_lower = prompt.lower()
        
        # Keywords that indicate removal
        inpaint_keywords = ['remove', 'delete', 'erase', 'clean', 'clear']
        task_type = "replace"
        
        if any(keyword in p_lower for keyword in inpaint_keywords):
            task_type = "inpaint"
            subject = None
        else:
            # Extraction logic for replacement
            # "Replace X with Y" -> We want Y
            if "with" in p_lower:
                parts = p_lower.split("with")
                subject = parts[-1].strip() # Take everything after 'with'
            else:
                subject = p_lower # Fallback
                
        return task_type, subject

    def enhance_prompt(self, subject):
        return f"a photorealistic {subject}, cinematic lighting, 8k, highly detailed, sharp focus, award winning photography"

    def warp_frame(self, prev_img_np, prev_gray, curr_gray):
        """
        Optical Flow: Warps the previous generated result to match the current frame's motion.
        This prevents the 'flickering' effect.
        """
        if prev_img_np is None or prev_gray is None: return None
        
        # Calculate movement (flow)
        flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        
        # Apply the movement to the previous image
        h, w = flow.shape[:2]
        flow = -flow
        flow[:,:,0] += np.arange(w)
        flow[:,:,1] += np.arange(h)[:,np.newaxis]
        
        warped = cv2.remap(prev_img_np, flow, None, cv2.INTER_LANCZOS4)
        return warped

    def replace_object(self, video_path: Path, mask_path: Path, prompt: str, output_path: Path):
        self.load_model()

        task_type, target_subject = self._parse_prompt(prompt)
        print(f"[AI] Logic: {task_type.upper()} | Subject: '{target_subject}'")

        # --- A. SETUP PROMPTS & ANCHORS ---
        if task_type == 'inpaint':
            # Removal Mode: Prompt describes background
            video_prompt = "background texture, seamless fill, high quality"
            negative_prompt = "object, foreground, artifact, blur, distortion"
            anchor_image = None
        else:
            # Replacement Mode: Prompt describes new object
            video_prompt = self.enhance_prompt(target_subject)
            negative_prompt = "cartoon, drawing, painting, ugly, distorted, blur"
            
            # GENERATE ANCHOR IMAGE
            # We generate 1 static image of the "brown ball" first.
            # We will tell the AI to make every frame look like this anchor.
            print("[AI] Generating Anchor Identity Image (Consistency Lock)...")
            try:
                dummy = Image.new("RGB", (1024, 1024), "black")
                anchor_image = self.pipe(
                    prompt=video_prompt, 
                    negative_prompt=negative_prompt,
                    image=dummy, 
                    mask_image=dummy, 
                    control_image=dummy, 
                    ip_adapter_image=dummy, # Self-ref
                    strength=1.0, 
                    controlnet_conditioning_scale=0.0,
                    num_inference_steps=30,
                    guidance_scale=7.5
                ).images[0]
                print("[AI] Anchor Generated.")
            except Exception as e:
                print(f"[AI] Anchor failed: {e}. Proceeding without lock.")
                anchor_image = None

        # --- B. VIDEO SETUP ---
        cap = cv2.VideoCapture(str(video_path))
        mask_cap = cv2.VideoCapture(str(mask_path))
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # SDXL works best at 1024x1024
        proc_size = 1024
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        prev_gen_frame = None
        prev_gray = None
        frame_idx = 0

        # --- C. PROCESSING LOOP ---
        try:
            print(f"[AI] Processing {total_frames} frames...")
            while True:
                ret, frame = cap.read()
                ret_m, mask_frame = mask_cap.read()
                if not ret or not ret_m: break

                # 1. Preprocess Input
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Resize to SDXL resolution
                pil_source = Image.fromarray(frame_rgb).resize((proc_size, proc_size), Image.LANCZOS)
                
                # Grayscale for Optical Flow
                curr_gray = cv2.cvtColor(np.array(pil_source), cv2.COLOR_RGB2GRAY)

                # 2. Preprocess Mask (Strict Binary)
                mask_gray = cv2.cvtColor(mask_frame, cv2.COLOR_BGR2GRAY)
                _, mask_bin = cv2.threshold(mask_gray, 127, 255, cv2.THRESH_BINARY)
                
                # Dilate slightly so we replace the edge of the object too
                kernel = np.ones((10,10), np.uint8)
                mask_dilated = cv2.dilate(mask_bin, kernel, iterations=1)
                
                pil_mask = Image.fromarray(mask_dilated).resize((proc_size, proc_size), Image.NEAREST)

                # 3. Generate Control Signals
                # Depth map helps the AI understand "Is this a ball? A box?"
                depth_map = self.depth_detector(pil_source, detect_resolution=512, image_resolution=proc_size)

                # 4. Prepare Temporal Inputs
                if task_type == 'inpaint':
                    # Pure Removal
                    input_image = pil_source
                    strength = 1.0
                    control_scale = 0.5
                    ip_scale = 0.0
                else:
                    # Object Replacement
                    if prev_gen_frame is None:
                        # First frame: Pure generation
                        input_image = pil_source
                        strength = 0.99
                        control_scale = 0.5 
                        ip_scale = 0.8
                    else:
                        # Subsequent frames: Warp previous frame + Blend
                        warped = self.warp_frame(prev_gen_frame, prev_gray, curr_gray)
                        if warped is None: warped = prev_gen_frame
                        
                        # Blend: 60% Warped History (Stability) + 40% Original (Structure)
                        warped_pil = Image.fromarray(warped)
                        input_image = Image.blend(warped_pil, pil_source, alpha=0.4)
                        
                        # Lower strength ensures we don't hallucinate new things, just refine the warp
                        strength = 0.65 
                        control_scale = 0.6
                        ip_scale = 0.7

                # 5. RUN SDXL INFERENCE
                with torch.no_grad():
                    self.pipe.set_ip_adapter_scale(ip_scale)
                    result = self.pipe(
                        prompt=video_prompt,
                        negative_prompt=negative_prompt,
                        image=input_image,
                        mask_image=pil_mask,
                        control_image=depth_map,
                        ip_adapter_image=anchor_image, # Forces consistency
                        strength=strength,
                        controlnet_conditioning_scale=control_scale,
                        num_inference_steps=20, # 20 is fast & good enough for video
                        guidance_scale=7.5
                    ).images[0]

                # 6. Post-Process & Save
                prev_gen_frame = np.array(result)
                prev_gray = curr_gray

                # Resize result back to original video size
                res_full = np.array(result.resize((width, height), Image.LANCZOS))
                
                # Composite: Paste generated object onto original background
                # Smooth mask for blending
                mask_final_bin = cv2.resize(mask_bin, (width, height), interpolation=cv2.INTER_NEAREST)
                mask_final = cv2.GaussianBlur(mask_final_bin, (5, 5), 0).astype(float) / 255.0
                mask_final = np.repeat(mask_final[:, :, np.newaxis], 3, axis=2)
                
                # Format: [AI_Result * Mask] + [Original_Video * (1-Mask)]
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR) # Original
                res_bgr = cv2.cvtColor(res_full, cv2.COLOR_RGB2BGR)    # AI
                
                final_out = (res_bgr * mask_final + frame_bgr * (1 - mask_final)).astype(np.uint8)
                
                out.write(final_out)
                
                # Cleanup VRAM periodically
                if frame_idx % 10 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()
                
                frame_idx += 1
                print(f"\r[SDXL] Processed Frame {frame_idx}/{total_frames}", end="")

        except Exception as e:
            print(f"\n[AI CRITICAL ERROR] Processing loop failed: {e}")
            # If it fails, save whatever we have so far
        finally:
            cap.release()
            mask_cap.release()
            out.release()
            print(f"\n[AI] Finished. Saved to {output_path}")
            return output_path