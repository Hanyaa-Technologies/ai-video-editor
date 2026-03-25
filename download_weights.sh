#!/bin/bash
 
set -e
 
echo " Model Weight Downloader"
echo "----------------------------------"
 
WEIGHT_DIR="backend/weights"
mkdir -p "$WEIGHT_DIR"
 
download() {
    FILE_NAME=$1
    URL=$2
 
    if [ -f "$WEIGHT_DIR/$FILE_NAME" ]; then
        echo "$FILE_NAME already exists. Skipping."
    else
        echo " Downloading $FILE_NAME ..."
        curl -L --fail "$URL" -o "$WEIGHT_DIR/$FILE_NAME"
        echo " Finished $FILE_NAME"
    fi
}
 
########################################
# PASTE YOUR MODEL URLS BELOW
########################################
 
download "sam_vit_h_4b8939.pth" "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
download "GFPGANv1.4.pth" "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
download "inswapper_128.onnx" "https://huggingface.co/xingren23/comfyflow-models/resolve/976de8449674de379b02c144d0b3cfa2b61482f2/insightface/inswapper_128.onnx"
download "RealESRGAN_x4plus.pth" "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
download "rife.pth" "https://huggingface.co/wavespeed/misc/blob/main/rife/rife47.pth"
download "ProPainter.pth" "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth"
download "raft-things.pth" "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/raft-things.pth"
download "recurrent_flow_completion.pth" "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/recurrent_flow_completion.pth"
download "groundingdino_swint_ogc.pth" "https://huggingface.co/pengxian/grounding-dino/resolve/main/groundingdino_swint_ogc.pth"
 
########################################
 
echo ""
echo "All downloads completed."
echo "You can now run:"
echo "./start.sh"