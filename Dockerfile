FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime
 
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
 
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libx264-dev \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libvulkan1 \
    vulkan-tools \ 
    git \
    curl \
    cmake \
    build-essential \
    && rm -rf /var/lib/apt/lists/*
 
# 🚀 VERY IMPORTANT: Force system bin BEFORE conda
ENV PATH="/usr/bin:${PATH}"
 
WORKDIR /app
 
COPY requirements.txt .
 
RUN pip install --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r requirements.txt
 
COPY . .
 
EXPOSE 8000
 
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]