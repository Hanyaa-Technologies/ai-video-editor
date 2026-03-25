import ollama
import json
import os
import re

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama-llm:11434")
client = ollama.Client(host=OLLAMA_HOST, timeout=300)

SYSTEM_PROMPT = """
You are a video editing AI. Output ONLY JSON.
Format: { "commands": [ { "tool_name": "...", "parameters": { ... } } ] }

TOOLS:
- target_region(object_description: str)
- remove_object_in_range(object_name: str, start_time: str, end_time: str)
- extract_object(object_description: str)
- insert_object(x: int, y: int, scale: float)
- generative_replace(object_description: str, replacement_prompt: str)  <-- NEW TOOL
- apply_effect(effect_name: str)
- trim_video(start_time: str, end_time: str)
- upscale_video(scale_factor: int)
- generate_music(prompt: str)
- inpaint_video()
- resize_video(width: int, height: int)
- change_speed(speed_factor: float)
- change_aspect_ratio(ratio: str)
- stabilize_video()
- smooth_slow_motion(speed_multiplier: float)
- increase_frame_rate(target_fps: int)

RULES:
1. "commands" is an array.
2. REPLACE: If user says "Replace X with Y", use TWO steps:
   Step 1: "target_region" (to find X)
   Step 2: "generative_replace" (to paint Y)
   
3. EXTRACT: "Extract girl" -> { "tool_name": "extract_object", "parameters": { "object_description": "girl" } }
4. REMOVE: "Remove girl" -> { "tool_name": "target_region", "parameters": { "object_description": "girl" } }, { "tool_name": "inpaint_video" }

EXAMPLES:
"Replace the girl with a robot" -> 
{ "commands": [ 
    { "tool_name": "target_region", "parameters": { "object_description": "girl" } }, 
    { "tool_name": "generative_replace", "parameters": { "replacement_prompt": "a robot, high quality, 4k" } } 
  ] 
}
"""

def parse_prompt_with_ollama(user_prompt: str, history: list = None) -> list:
    print(f"[PROMPT] {user_prompt}")
    try:
        response = client.chat(
            model="llama3:latest",
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
            format="json",
            options={"temperature": 0.0}
        )
        raw = response["message"]["content"].strip()
        raw = re.sub(r",\s*}", "}", raw)
        raw = re.sub(r",\s*]", "]", raw)
        return json.loads(raw).get("commands", [])
    except Exception as e:
        print(f"LLM Error: {e}")
        return []