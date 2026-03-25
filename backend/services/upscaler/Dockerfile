FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install AI dependencies
RUN pip install fastapi uvicorn realesrgan basicsr opencv-python-headless pydantic httpx "numpy<2.0.0"

# CRITICAL: Copy the files from the service folder into /app
# Since the build context in docker-compose is ./backend/services/upscaler
COPY . .

EXPOSE 8001

# Run uvicorn - ensure it points to the main.py we just copied
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]