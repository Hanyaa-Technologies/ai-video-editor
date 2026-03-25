import sys
import os
import cv2
import numpy as np

# --- FORCE PATH DIAGNOSTICS ---
try:
    import torch
    print(f"[DEBUG] PyTorch path: {torch.__file__}")
    print(f"[DEBUG] PyTorch version: {torch.__version__}")
    print(f"[DEBUG] CUDA available: {torch.cuda.is_available()}")
except ImportError:
    print("[CRITICAL] Python CANNOT find Torch. The environment is BROKEN.")
    sys.exit(1)

import cv2
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from segment_anything import sam_model_registry, SamPredictor
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAM_TYPE = "vit_h" 
# Weights are mounted here via docker-compose
SAM_CHECKPOINT = "/app/weights/sam_vit_h_4b8939.pth"
DINO_ID = "IDEA-Research/grounding-dino-base"

predictor = None
dino_processor = None
dino_model = None

def load_models():
    global predictor, dino_processor, dino_model
    if predictor and dino_model: return

    if not predictor:
        print("[AI] Loading SAM (Vit-H)...")
        sam = sam_model_registry[SAM_TYPE](checkpoint=SAM_CHECKPOINT)
        sam.to(device=DEVICE)
        predictor = SamPredictor(sam)

    if not dino_model:
        print("[AI] Loading Grounding DINO with fallback...")
        dino_processor = AutoProcessor.from_pretrained(DINO_ID, use_fast=False)
        dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(DEVICE)
        print("[AI] Grounding DINO Loaded.")

    try:
        import transformers
        print(f"[DEBUG] Transformers version: {transformers.__version__}")
        dino_processor = AutoProcessor.from_pretrained(DINO_ID, use_fast=False)
    except Exception as e:
        print(f"[DEBUG] Full Error: {e}")
        # Print the list of available modules
        import pkg_resources
        installed_packages = [d.project_name for d in pkg_resources.working_set]
        print(f"[DEBUG] Installed: {installed_packages}")
        raise

def _solidify_and_refine(image_rgb, mask_u8):
    if mask_u8 is None or np.sum(mask_u8) == 0: return mask_u8
 
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, clean_kernel, iterations=1)
 
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask_closed = cv2.morphologyEx(mask_cleaned, cv2.MORPH_CLOSE, close_kernel)
 
    contours, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid_mask = np.zeros_like(mask_u8)
    for cnt in contours:
        if cv2.contourArea(cnt) > 300:
            cv2.drawContours(solid_mask, [cnt], -1, 255, -1)
 
    if hasattr(cv2, 'ximgproc'):
        try:
            guide = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            mask_float = solid_mask.astype(np.float32)
            refined = cv2.ximgproc.guidedFilter(guide=guide, src=mask_float, radius=4, eps=0.01)
            refined = np.nan_to_num(refined)
            refined = np.clip(refined, 0, 255).astype(np.uint8)
            _, final_mask = cv2.threshold(refined, 170, 255, cv2.THRESH_BINARY)
            return final_mask
        except Exception as e:
            return solid_mask
    return solid_mask

def _get_boxes(image_pil, text, threshold=0.25):
    inputs = dino_processor(images=image_pil, text=text + ".", return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = dino_model(**inputs)
    target_sizes = torch.tensor([image_pil.size[::-1]], device=DEVICE)
    results = dino_processor.image_processor.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=target_sizes
    )[0]
    return results["boxes"]

def execute_frame(image_path: Path, object_description: str) -> Path:
    load_models()
    img = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    boxes = _get_boxes(Image.fromarray(img_rgb), object_description)
    
    if len(boxes) > 0:
        predictor.set_image(img_rgb)
        transformed_boxes = predictor.transform.apply_boxes_torch(boxes, img_rgb.shape[:2])
        masks, _, _ = predictor.predict_torch(
            point_coords=None, point_labels=None,
            boxes=transformed_boxes, multimask_output=False
        )
        combined_mask = torch.any(masks, dim=0).squeeze().cpu().numpy()
        mask_u8 = (combined_mask.astype(np.uint8) * 255)
    else:
        mask_u8 = np.zeros(img_rgb.shape[:2], dtype=np.uint8)

    final_mask = _solidify_and_refine(img_rgb, mask_u8)
    out_path = image_path.with_suffix(".mask.png")
    cv2.imwrite(str(out_path), final_mask)
    return out_path