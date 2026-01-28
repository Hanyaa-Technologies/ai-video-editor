# syntax=docker/dockerfile:1
FROM python:3.12-slim

# Fix for timezone/interactive prompts
ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV GROUNDING_DINO_BUILD_WITH_CUDA=0

WORKDIR /app

# 1. Install System Dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    libgl1 \
    git \
    libsndfile1 \
    wget \
    unzip \
    build-essential \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# 2. Install Build Tools
RUN pip install --no-cache-dir --upgrade pip setuptools wheel ninja

# 3. Install Python Dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# 4. FIX BASICSR
# We check if directory exists before running sed to prevent build errors
RUN if [ -d "/usr/local/lib/python3.12/site-packages/basicsr" ]; then \
    sed -i 's/from torchvision.transforms.functional_tensor import rgb_to_grayscale/from torchvision.transforms.functional import rgb_to_grayscale/g' /usr/local/lib/python3.12/site-packages/basicsr/data/degradations.py; \
    fi

# 5. Copy Application Code
COPY . .

# 6. Expose Port
EXPOSE 5000

# 7. Start Command
CMD ["python", "-m", "gunicorn", "--chdir", "backend", "--bind", "0.0.0.0:5000", "--workers", "3", "--timeout", "120", "main:app"]