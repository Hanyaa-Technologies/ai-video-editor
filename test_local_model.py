# test_local_model.py
import torch
from diffusers import DiffusionPipeline
from safetensors.torch import load_file as load_safetensors
import imageio
from pathlib import Path
from huggingface_hub import hf_hub_download # We use this to manually download

# --- HUGGING FACE MODEL DETAILS ---
MODEL_REPO_ID = "Comfy-Org/Wan_2.1_ComfyUI_repackaged"
MODEL_FILENAME = "wan2.1_t2v_1.3B_fp16.safetensors"
BASE_PIPELINE_ID = "cerspense/zeroscope_v2_576w"
# ------------------------------------------------

print("Checking for GPU...")
if not torch.cuda.is_available():
    raise SystemError("CUDA is not available. A powerful GPU is required to run this model.")
print("GPU found!")

print(f"Attempting to load base Text-to-Video pipeline '{BASE_PIPELINE_ID}'...")

try:
    # 1. Load the base Text-to-Video pipeline.
    pipe = DiffusionPipeline.from_pretrained(
        BASE_PIPELINE_ID,
        torch_dtype=torch.float16
    )
    pipe.to("cuda")
    print("Base T2V pipeline loaded successfully.")

    # 2. MANUALLY download the .safetensors file from the hub.
    print(f"Manually downloading custom UNet weights from '{MODEL_FILENAME}'...")
    local_checkpoint_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME
    )
    print(f"Custom weights downloaded to: {local_checkpoint_path}")
    
    # 3. Load the weights from the downloaded file into a state dictionary.
    state_dict = load_safetensors(local_checkpoint_path)

    # 4. Manually inject the custom weights into the pipeline's UNet.
    print("Performing the 'engine swap'...")
    pipe.unet.load_state_dict(state_dict, strict=False)

    print("Custom 'wan' model weights loaded into the pipeline successfully!")

except Exception as e:
    print(f"--- ERROR LOADING MODEL ---")
    print(f"An error occurred: {e}")
    print("This could be due to a VRAM issue or a model incompatibility.")
    exit()

# --- If loading succeeds, let's generate a video ---

prompt = "An astronaut riding a majestic white horse on the surface of Mars, cinematic lighting"
output_dir = Path("./generated_output")
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "test_t2v_generation_with_wan_model.mp4"

print(f"Generating video for prompt: '{prompt}'...")
video_frames = pipe(prompt=prompt, num_inference_steps=25, num_frames=30).frames

print(f"Saving video to {output_path}...")
writer = imageio.get_writer(output_path, fps=10)
for frame in video_frames:
    writer.append_data(frame)
writer.close()

print(f"--- SUCCESS! ---")
print(f"Video generated and saved to: {output_path}")