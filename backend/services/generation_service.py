import torch
from diffusers import AnimateDiffPipeline, DDIMScheduler, MotionAdapter, DiffusionPipeline
from diffusers.utils import export_to_gif, export_to_video
from pathlib import Path
import uuid

# Import the model registry that defines our available models
from backend.models.model_registry import MODELS

# This dictionary will act as a cache for loaded models to avoid reloading on every request.
LOADED_MODELS = {}

# Define the output directory for generated videos
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "assets" / "generated_videos"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# -------------------------------

def load_model(model_id: str):
    """
    Loads a model from the registry into the 'LOADED_MODELS' cache if it's not already loaded.
    This function contains the specific loading logic for each model type.
    """
    if model_id in LOADED_MODELS:
        print(f"Model '{model_id}' is already loaded.")
        return

    if model_id not in MODELS:
        raise ValueError(f"Model '{model_id}' not found in the model registry.")

    model_info = MODELS[model_id]
    print(f"Loading model: {model_info['name']}...")
    
    # --- Dispatcher Logic: Load based on model type ---
    
    if model_info["type"] == "ANIMATE_DIFF":
        # This is the specific logic for loading the AnimateDiff model
        base_model_abs_path = model_info["base_model_path"].resolve()
        motion_module_abs_path = model_info["motion_module_path"].resolve()

        # 1. Load the base pipeline (e.g., Stable Diffusion 1.5)
        pipe = AnimateDiffPipeline.from_pretrained(
            str(base_model_abs_path),
            torch_dtype=torch.float16
        )
        pipe.scheduler = DDIMScheduler.from_pretrained(str(base_model_abs_path), subfolder="scheduler")
        
        # 2. Load the motion adapter's weights from its specific file
        print("Loading Motion Adapter weights for AnimateDiff...")
        motion_adapter_weights_path = motion_module_abs_path / "motion_adapter.bin"
        motion_adapter_state_dict = torch.load(motion_adapter_weights_path, map_location="cpu")
        
        # 3. Inject the weights into the pipeline's motion adapter
        pipe.motion_adapter.load_state_dict(motion_adapter_state_dict)
    
    elif model_info["type"] == "TEXT_TO_VIDEO":
        # This is the specific logic for loading your 'wan' Text-to-Video model
        model_abs_path = model_info["model_path"].resolve()
        pipe = DiffusionPipeline.from_pretrained(
            str(model_abs_path),
            torch_dtype=torch.float16,
            variant="fp16" # Use fp16 for memory efficiency with large models
        )
        
    else:
        # If we add more model types in the future, we need to implement their loading logic
        raise NotImplementedError(f"Loading for model type '{model_info['type']}' is not implemented.")

    # --- Common steps for all models after loading ---
    print("Moving pipeline to GPU and enabling optimizations...")
    pipe.to("cuda")
    pipe.enable_model_cpu_offload() # Crucial for managing memory with large models
    
    # Add the loaded and configured pipeline to our cache
    LOADED_MODELS[model_id] = pipe
    print(f"'{model_info['name']}' loaded and cached successfully.")


def generate_video(model_id: str, prompt: str) -> Path:
    """
    The main generation function. It ensures the correct model is loaded and then
    runs the generation process based on the model's type.
    """
    # Ensure the requested model is loaded into memory (uses the cache if already loaded)
    if model_id not in LOADED_MODELS:
        load_model(model_id)

    pipe = LOADED_MODELS[model_id]
    model_info = MODELS[model_id]
    
    print(f"Generating with model '{model_id}' for prompt: '{prompt}'...")
    
    # --- Dispatcher Logic: Run generation based on model type ---
    
    if model_info["type"] == "ANIMATE_DIFF":
        output = pipe(prompt=prompt, num_frames=16, guidance_scale=7.5, num_inference_steps=25)
        frames = output.frames[0]
        output_filename = f"{uuid.uuid4()}.gif" # AnimateDiff is often saved as a GIF
        output_path = OUTPUT_DIR / output_filename
        export_to_gif(frames, str(output_path))
        
    elif model_info["type"] == "TEXT_TO_VIDEO":
        # Standard T2V pipelines usually return a 'frames' attribute directly
        frames = pipe(prompt=prompt, num_inference_steps=25, num_frames=24).frames
        output_filename = f"{uuid.uuid4()}.mp4"
        output_path = OUTPUT_DIR / output_filename
        export_to_video(frames, str(output_path)) # Use export_to_video for MP4
        
    else:
        raise NotImplementedError(f"Generation for model type '{model_info['type']}' is not implemented.")
    
    print(f"Video saved to {output_path}")
    return output_path