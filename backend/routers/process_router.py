import json
import shutil
import uuid
import traceback
import time
import torch
import os
import gc  # <--- Required for memory cleanup
from pathlib import Path
from typing import List, Dict
import httpx

from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Request, UploadFile, Path as FastAPIPath

from backend import ffmpeg_utils, prompt_parser_local
# Import agents to access their global model variables
from backend.agents import music_agent, object_detection_agent, transcribe_agent, interpolation_agent, segmentation_agent
from backend.agents.inpainting_agent import OpenCVInpaintAgent
from backend.agents.generative_agent import GenerativeAgent

router = APIRouter()
job_status: Dict[str, Dict] = {}

# --- PATHS ---
BASE_DIR = Path(__file__).resolve().parent.parent.parent
ASSETS_DIR = BASE_DIR / "assets"
INPUT_DIR = ASSETS_DIR / "input_videos"
OUTPUT_DIR = ASSETS_DIR / "output_videos"
ANALYSIS_DIR = ASSETS_DIR / "analysis_data"
STATIC_DIR = BASE_DIR / "static" / "output_videos"

for folder in [INPUT_DIR, OUTPUT_DIR, ANALYSIS_DIR, STATIC_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

def save_upload_files(upload_files: List[UploadFile]) -> List[Path]:
    saved_paths = []
    for f in upload_files:
        uid = uuid.uuid4()
        clean_name = "".join(c for c in f.filename if c.isalnum() or c in (".", "_")).rstrip()
        p = INPUT_DIR / f"{uid}_{clean_name}"
        with p.open("wb") as buffer: shutil.copyfileobj(f.file, buffer)
        saved_paths.append(p)
    return saved_paths

async def process_video_task_wrapper(job_id, initial_input_paths, prompt, history_list):
    await run_in_threadpool(run_processing_task, job_id, initial_input_paths, prompt, history_list)

def cleanup_gpu_memory():
    """Helper to force-release VRAM from all agents"""
    print("[SYSTEM] Force Cleaning VRAM...")
    
    # 1. Destroy SAM2 & DINO globals
    # We must access them directly from the imported module namespace
    if hasattr(segmentation_agent, 'predictor'):
        segmentation_agent.predictor = None
    if hasattr(segmentation_agent, 'dino_model'):
        segmentation_agent.dino_model = None
    if hasattr(segmentation_agent, 'dino_processor'):
        segmentation_agent.dino_processor = None
        
    # 2. Destroy Object Detection globals
    if hasattr(object_detection_agent, 'model'):
        object_detection_agent.model = None
        
    # 3. Force Python Garbage Collection
    import gc
    gc.collect()
    
    # 4. Clear CUDA Cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        
    # 5. Print status
    if torch.cuda.is_available():
        free_mem = torch.cuda.mem_get_info()[0] / 1024**3
        print(f"[SYSTEM] VRAM Cleared. Free Memory: {free_mem:.2f} GB")

def run_processing_task(job_id: str, initial_input_paths: List[Path], prompt: str, history_list: List[dict]):
    job_status[job_id] = {"status": "processing"}
    cleanup_paths = []
    
    try:
        context_prompt = f"User request: \"{prompt}\""
        commands = prompt_parser_local.parse_prompt_with_ollama(context_prompt, history=history_list)
        
        current_video = initial_input_paths[0]
        active_mask = None
        forced_final_output = None

        for step_i, command in enumerate(commands, start=1):
            if forced_final_output: break
            
            tool = command.get("tool_name")
            params = command.get("parameters", {}) or {}
            print(f"Step {step_i}: Executing '{tool}'")

            out_path = OUTPUT_DIR / f"{uuid.uuid4()}_{current_video.stem}.mp4"

            # --- MASKING ---
            if tool in ("target_region", "extract_object"):
                obj_desc = params.get("object_description") or "object"
                is_inpainting = (tool != "extract_object")
                
                print(f"[GATEWAY] Dispatching Segmentation task for '{obj_desc}'...")
                mask_video_path = current_video.with_name(current_video.stem + f"_mask_{uuid.uuid4().hex[:4]}.mp4")
                
                try:
                    import httpx
                    # Timeout is long because SAM is slow
                    with httpx.Client(timeout=900.0) as client:
                        response = client.post(
                            "http://segmentation-worker:8002/process",
                            json={
                                "input_path": str(current_video),
                                "output_mask_path": str(mask_video_path),
                                "prompt": obj_desc,
                                "for_inpainting": is_inpainting
                            }
                        )
                        
                    if response.status_code == 200:
                        active_mask = mask_video_path
                        cleanup_paths.append(active_mask)
                        print("[GATEWAY] Segmentation worker finished successfully.")
                    else:
                        print(f"[GATEWAY] Segmentation worker failed: {response.text}")
                        continue # Skip to next command
                except Exception as e:
                    print(f"[GATEWAY] Connection error to Seg Worker: {e}")
                    continue

                if tool == "extract_object":
                    ffmpeg_utils.export_foreground_transparent(current_video, active_mask, out_path)
                    current_video = out_path
                continue

            #REMOVAL
            elif tool in ("remove_object_in_range", "inpaint_video"):
                if not active_mask:
                    obj = params.get("object_description") or "object"
                    active_mask = ffmpeg_utils.generate_segmentation_mask_video(current_video, obj, for_inpainting=True)
                
                print("[ROUTER] Upgrading to ProPainter for High-Fidelity Removal...")
                cleanup_gpu_memory() # Clear VRAM for the new model
                
                from backend.agents.propainter_agent import ProPainterAgent
                result = ProPainterAgent().execute(current_video, active_mask, out_path)
                
                if result:
                    current_video = result
                else:
                    # Fallback to OpenCV if ProPainter is not ready
                    from backend.agents.inpainting_agent import OpenCVInpaintAgent
                    current_video = OpenCVInpaintAgent().execute(current_video, active_mask, out_path)

            # --- GENERATIVE REPLACE ---
            elif tool == "generative_replace":
                if not active_mask:
                     obj = params.get("object_to_replace") or "object"
                     active_mask = ffmpeg_utils.generate_segmentation_mask_video(current_video, obj, for_inpainting=True)
                     cleanup_paths.append(active_mask)
                
                # Unload SAM before SDXL
                cleanup_gpu_memory()
                
                replace_prompt = params.get("replacement_prompt", "object")
                try:
                    gen_agent = GenerativeAgent()
                    gen_agent.replace_object(current_video, active_mask, replace_prompt, out_path)
                    current_video = out_path
                    active_mask = None
                except Exception as e:
                    print(f"GenReplace Failed: {e}")
                    shutil.copy(current_video, out_path)

            # --- OTHER TOOLS ---
            elif tool == "upscale_video":
                print(f"[GATEWAY] Dispatching upscale task to worker...")
                try:
                    # Use the synchronous httpx.Client instead of AsyncClient
                    import httpx
                    with httpx.Client(timeout=600.0) as client:
                        response = client.post(
                            "http://upscaler-worker:8001/process",
                            json={
                                "input_path": str(current_video),
                                "output_path": str(out_path),
                                "scale_factor": int(params.get("scale_factor", 4))
                            }
                        )
                    
                    if response.status_code == 200:
                        current_video = out_path
                        print("[GATEWAY] Upscale worker finished successfully.")
                    else:
                        print(f"[GATEWAY] Upscale worker failed: {response.text}")
                        shutil.copy(current_video, out_path)
                except Exception as e:
                    print(f"[GATEWAY] Connection error to Upscale Worker: {e}")
                    shutil.copy(current_video, out_path)
            elif tool == "apply_effect":
                ffmpeg_utils.apply_effect(current_video, out_path, params.get("effect_name", ""))
            elif tool == "change_speed":
                ffmpeg_utils.change_speed(current_video, out_path, **params)
            else:
                shutil.copy(current_video, out_path)

            if out_path.exists():
                if current_video not in initial_input_paths:
                    cleanup_paths.append(current_video)
                current_video = out_path

        # --- FINALIZATION ---
        final_video = forced_final_output if forced_final_output else current_video
        
        ts = int(time.time())
        unique_name = f"result_{ts}_{uuid.uuid4().hex[:6]}.mp4"
        shutil.copy(str(final_video), str(STATIC_DIR / unique_name))
        shutil.copy(str(final_video), str(OUTPUT_DIR / unique_name))

        job_status[job_id] = {
            "status": "complete",
            "output_url": f"static/output_videos/{unique_name}",
            "output_filename": unique_name
        }
        print(f"✅ Success: {unique_name}")

    except Exception as e:
        traceback.print_exc()
        job_status[job_id] = {"status": "failed", "error": str(e)}
    finally:
        for p in cleanup_paths:
            if p and p.exists() and "static" not in str(p) and "output_videos" not in str(p.parent):
                p.unlink(missing_ok=True)
        cleanup_gpu_memory()

# --- Endpoints (Keep same) ---
@router.post("/process", tags=["AI Processing"], status_code=202)
async def process_video_with_prompt(request: Request, background_tasks: BackgroundTasks, files: List[UploadFile] = File(...), prompt: str = Form(...), history: str = Form(...)):
    paths = save_upload_files(files)
    # Don't run detection immediately to save VRAM
    # if len(paths) == 1: background_tasks.add_task(run_in_threadpool, object_detection_agent.execute, paths[0])
    
    try: h_list = json.loads(history) if history else []
    except: h_list = []
    jid = uuid.uuid4().hex
    job_status[jid] = {"status": "queued"}
    background_tasks.add_task(process_video_task_wrapper, jid, paths, prompt, h_list)
    return {"message": "Started", "job_id": jid}

@router.get("/process/status/{job_id}")
async def get_status(job_id: str, request: Request):
    d = job_status.get(job_id)
    if not d: raise HTTPException(404, "Job not found")
    if d.get("status") == "complete": d["full_output_url"] = str(request.base_url) + d["output_url"]
    return d

@router.get("/analysis/{filename}")
async def get_analysis(filename: str = FastAPIPath(...)):
    try:
        base_search = "".join(c for c in filename if c.isalnum() or c == "_").rstrip()
        for f in ANALYSIS_DIR.glob("*.json"):
            if base_search in f.name.replace("_", "").replace("-", ""):
                with f.open("r") as fp: return json.load(fp)
        raise FileNotFoundError
    except: raise HTTPException(404, "Analysis not found")