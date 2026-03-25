FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    tzdata ffmpeg libgl1-mesa-glx libglib2.0-0 git \
    && rm -rf /var/lib/apt/lists/*

# Install AI packages (We don't need to lock PyTorch anymore since the base image is 2.4)
# We add torchvision explicitly to ensure SAM has what it needs.
RUN pip install --no-cache-dir fastapi uvicorn pydantic httpx "numpy<2.0.0" opencv-python-headless \
    torchvision transformers accelerate timm safetensors \
    "git+https://github.com/facebookresearch/segment-anything.git"

COPY . .

ENV PYTHONPATH=/app

EXPOSE 8002

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002"]