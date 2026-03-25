import sys
import os
import cv2
import numpy as np
import torch
from pathlib import Path
from PIL import Image

# --- PATH SETUP ---
current_file_path = Path(__file__).resolve()
backend_dir = current_file_path.parent.parent
project_root = backend_dir.parent
if str(project_root) not in sys.path: sys.path.append(str(project_root))

# --- IMPORTS ---
try:
    from segment_anything import sam_model_registry, SamPredictor
except ImportError:
    sam_model_registry = None
try:
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
except ImportError:
    AutoProcessor = None

# --- CONFIGURATION ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAM_TYPE = "vit_h" 
WEIGHTS_DIR = backend_dir / "weights"
SAM_CHECKPOINT = WEIGHTS_DIR / "sam_vit_h_4b8939.pth"
DINO_ID = "IDEA-Research/grounding-dino-base"

predictor = None
dino_processor = None
dino_model = None

# --- LOAD MODELS ---
def load_models():
    global predictor, dino_processor, dino_model
    if predictor and dino_model: return

    if sam_model_registry:
        sam = sam_model_registry[SAM_TYPE](checkpoint=str(SAM_CHECKPOINT))
        sam.to(device=DEVICE)
        predictor = SamPredictor(sam)
        print("[AI] SAM (Vit-H) Loaded.")

    if not dino_model:
        dino_processor = AutoProcessor.from_pretrained(DINO_ID)
        dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(DEVICE)
        print("[AI] Grounding DINO Loaded.")

# --- THE "PERFECT EXTRACT" REFINEMENT LOGIC ---
def _solidify_and_refine(image_rgb, mask_u8):
    if mask_u8 is None or np.sum(mask_u8) == 0: return mask_u8
 
    # 1. REMOVE WHITE DOTS (NOISE CLEANUP)
    # Morphological OPEN removes small floating white pixels/dust
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, clean_kernel, iterations=1)
 
    # 2. CONNECT GAPS (CLOSE)
    # Morphological CLOSE connects small gaps in the subject (e.g., reins, limbs)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask_closed = cv2.morphologyEx(mask_cleaned, cv2.MORPH_CLOSE, close_kernel)
 
    # 3. FILL INTERNAL HOLES (SOLIDIFY)
    # Finds external contours and fills them to ensure the subject is 100% solid
    contours, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid_mask = np.zeros_like(mask_u8)
    for cnt in contours:
        if cv2.contourArea(cnt) > 300: # Filter remaining tiny noise
            cv2.drawContours(solid_mask, [cnt], -1, 255, -1)
 
    # 4. STRICT EDGE SNAPPING (SHARPNESS)
    # 4. STRICT EDGE SNAPPING (SHARPNESS)
    if hasattr(cv2, 'ximgproc'):
        try:
            guide = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            mask_float = solid_mask.astype(np.float32)
            
            # This is the 'Sharpener'
            refined = cv2.ximgproc.guidedFilter(guide=guide, src=mask_float, radius=4, eps=0.01)
            
            # --- THE ROOT FIX: This prevents the Sand Halo ---
            refined = np.nan_to_num(refined)
            refined = np.clip(refined, 0, 255).astype(np.uint8)
            
            # We use a HIGH threshold (170) to cut off the faint sand border
            _, final_mask = cv2.threshold(refined, 170, 255, cv2.THRESH_BINARY)
            
            return final_mask # <--- Returns the Sharp version
        except Exception as e:
            print(f"[Warning] Sharpener failed, using blob: {e}")
            return solid_mask # <--- Fallback if math fails
    
    print("[Warning] 'opencv-contrib-python' missing! Using fuzzy blob.")
    return solid_mask # <--- Fallback if library missing

def _get_boxes(image_pil, text, threshold=0.25):
    inputs = dino_processor(images=image_pil, text=text + ".", return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = dino_model(**inputs)
    target_sizes = torch.tensor([image_pil.size[::-1]], device=DEVICE)
    results = dino_processor.image_processor.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=target_sizes
    )[0]
    return results["boxes"]

def execute(image_path: Path, object_description: str) -> Path:
    load_models()
    img = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 1. Detect Frame
    boxes = _get_boxes(Image.fromarray(img_rgb), object_description)
    
    if len(boxes) > 0:
        predictor.set_image(img_rgb)
        transformed_boxes = predictor.transform.apply_boxes_torch(boxes, img_rgb.shape[:2])
        
        # 2. Segment Frame
        masks, _, _ = predictor.predict_torch(
            point_coords=None, point_labels=None,
            boxes=transformed_boxes, multimask_output=False
        )
        
        # 3. Combine Detections (Fixes missing limbs)
        combined_mask = torch.any(masks, dim=0).squeeze().cpu().numpy()
        mask_u8 = (combined_mask.astype(np.uint8) * 255)
    else:
        mask_u8 = np.zeros(img_rgb.shape[:2], dtype=np.uint8)

    # 4. Refine Frame (Cleanup -> Solidify -> Sharpen)
    final_mask = _solidify_and_refine(img_rgb, mask_u8)
    
    out_path = image_path.with_suffix(".mask.png")
    cv2.imwrite(str(out_path), final_mask)
    return out_path