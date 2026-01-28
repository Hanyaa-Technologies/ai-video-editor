# backend/comfy_client.py

import websocket
import uuid
import json
import urllib.request
import urllib.parse
from pathlib import Path

# --- Configuration ---
# The default address for the ComfyUI server.
# If your ComfyUI is running on a different machine, change this.
COMFYUI_ADDRESS = "127.0.0.1:8188"
# A unique ID for this client.
CLIENT_ID = str(uuid.uuid4())

# --- API Interaction Functions ---

def get_images(ws, server_address, prompt_id):
    """
    Fetches the final output images/videos from the ComfyUI server
    after the prompt has finished executing.
    
    This version is updated to be compatible with nodes that output "filenames"
    (like Video Combine) in addition to the standard "images".
    """
    output_files = {}
    
    # Listen to the WebSocket for execution status
    while True:
        out = ws.recv()
        if isinstance(out, str):
            message = json.loads(out)
            if message['type'] == 'executing':
                data = message['data']
                if data['node'] is None and data['prompt_id'] == prompt_id:
                    print("Execution finished on server.")
                    break # Execution is done

    # After execution, fetch the history to find the output files
    history = get_history(prompt_id, server_address).get(prompt_id, {})
    
    # --- NEW, MORE ROBUST LOGIC ---
    for node_id, node_output in history.get('outputs', {}).items():
        # Case 1: Standard output (e.g., Save Image)
        if 'images' in node_output:
            for image in node_output['images']:
                # We only care about the final saved file, not previews
                if image['type'] == 'output':
                    image_data = get_image(image['filename'], image['subfolder'], image['type'], server_address)
                    output_files[node_id] = [image_data] # Store as a list for consistency
        
        # Case 2: Video Combine node output
        if 'filenames' in node_output:
            for file_info in node_output['filenames']:
                # The 'filename' here is the video file
                video_data = get_image(file_info['filename'], file_info['subfolder'], file_info['type'], server_address)
                output_files[node_id] = [video_data] # Store as a list
    # -----------------------------

    return output_files


def queue_prompt(prompt_workflow, server_address):
    """
    Queues a prompt (workflow) to be executed by the ComfyUI server.
    """
    p = {"prompt": prompt_workflow, "client_id": CLIENT_ID}
    data = json.dumps(p).encode('utf-8')
    req = urllib.request.Request(f"http://{server_address}/prompt", data=data)
    return json.loads(urllib.request.urlopen(req).read())


def get_image(filename, subfolder, folder_type, server_address):
    """
    Retrieves a specific image/video file from the ComfyUI server.
    """
    data = {"filename": filename, "subfolder": subfolder, "type": folder_type}
    url_values = urllib.parse.urlencode(data)
    with urllib.request.urlopen(f"http://{server_address}/view?{url_values}") as response:
        return response.read()


def get_history(prompt_id, server_address):
    """
    Gets the execution history for a specific prompt ID.
    """
    with urllib.request.urlopen(f"http://{server_address}/history/{prompt_id}") as response:
        return json.loads(response.read())

# --- Main Orchestration Function ---

def run_comfy_workflow(prompt: str) -> Path:
    """
    The main function that orchestrates the entire process:
    1. Loads the workflow template.
    2. Modifies the prompt.
    3. Queues the workflow for execution.
    4. Waits for the result and returns the path to the output file.
    """
    
    # --- Step 1: Load the API Workflow from the JSON file ---
    try:
        workflow_path = Path("backend/text_to_video.json")
        with open(workflow_path, 'r') as f:
            prompt_workflow = json.load(f)
    except FileNotFoundError:
        raise RuntimeError("The workflow_api.json file was not found in the 'backend' directory.")
        
    # --- Step 2: Modify the prompt in the workflow ---
    # This is a critical step. You MUST find the ID of your text input node.
    # Open your workflow_api.json and find the node with class_type "CLIPTextEncode".
    # The ID is the key of that object (e.g., "6").
    PROMPT_NODE_ID = "6" # <-- IMPORTANT: CHANGE THIS TO YOUR NODE'S ID
    
    try:
        prompt_workflow[PROMPT_NODE_ID]["inputs"]["text"] = prompt
    except KeyError:
        raise KeyError(f"Could not find node with ID '{PROMPT_NODE_ID}' in the workflow. Please check your workflow_api.json and update the PROMPT_NODE_ID.")

    # --- Step 3: Connect to the server and queue the prompt ---
    ws = websocket.WebSocket()
    try:
        ws.connect(f"ws://{COMFYUI_ADDRESS}/ws?clientId={CLIENT_ID}")
        print("Connected to ComfyUI WebSocket.")
    except ConnectionRefusedError:
        raise ConnectionError("Could not connect to the ComfyUI server. Is it running with the '--listen' flag?")

    print("Queuing prompt...")
    queued_prompt = queue_prompt(prompt_workflow, COMFYUI_ADDRESS)
    prompt_id = queued_prompt['prompt_id']
    print(f"Prompt queued successfully with ID: {prompt_id}")

    # --- Step 4: Wait for and retrieve the final video ---
    print("Waiting for generation to complete...")
    output_files = get_images(ws, COMFYUI_ADDRESS, prompt_id) # The function call
    ws.close()
    
    # --- Step 5: Save the output video to our assets folder ---
    video_data = None
    # This loop now correctly finds the first piece of video data from any output node
    for node_id in output_files:
        if output_files[node_id]:
            video_data = output_files[node_id][0]
            break

    if not video_data:
        raise RuntimeError("Execution finished, but no video output was found in the results. Check the ComfyUI graph's final 'Save' or 'Combine' node.")

    # Save the video data to a file in our own application's assets
    output_dir = Path("assets/generated_videos")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_filename = f"{prompt_id}.mp4" # Use the prompt ID for a unique filename
    output_path = output_dir / output_filename

    with open(output_path, "wb") as f:
        f.write(video_data)
        
    print(f"Video saved successfully to: {output_path}")
    return output_path

# --- Example Usage (for testing this script directly) ---
if __name__ == '__main__':
    test_prompt = "an astronaut riding a horse on mars, cinematic"
    try:
        run_comfy_workflow(test_prompt)
    except Exception as e:
        print(f"\n--- An error occurred ---")
        print(e)