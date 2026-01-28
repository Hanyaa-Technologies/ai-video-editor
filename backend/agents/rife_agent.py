import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import os
from pathlib import Path
from torch.hub import load_state_dict_from_url

# --- RIFE MODEL ARCHITECTURE ---
# Simplified definition for inference
def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                  padding=padding, dilation=dilation, bias=True),
        nn.PReLU(out_planes)
    )

class IFBlock(nn.Module):
    def __init__(self, in_planes, c=64):
        super(IFBlock, self).__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, c//2, 3, 2, 1),
            conv(c//2, c, 3, 2, 1),
            )
        self.convblock = nn.Sequential(
            conv(c, c),
            conv(c, c),
            conv(c, c),
            conv(c, c),
            conv(c, c),
            conv(c, c),
            conv(c, c),
            conv(c, c),
        )
        self.lastconv = nn.Conv2d(c, 5, 3, 1, 1)

    def forward(self, x, flow, scale=1):
        x = F.interpolate(x, scale_factor= 1. / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor= 1. / scale, mode="bilinear", align_corners=False) * 1. / scale
            x = torch.cat((x, flow), 1)
        feat = self.conv0(x)
        feat = self.convblock(feat) + feat
        tmp = self.lastconv(feat)
        tmp = F.interpolate(tmp, scale_factor=scale*2, mode="bilinear", align_corners=False)
        flow = tmp[:, :4] * scale * 2
        mask = tmp[:, 4:5]
        return flow, mask

class RIFEModel(nn.Module):
    def __init__(self):
        super(RIFEModel, self).__init__()
        self.block0 = IFBlock(7, c=192)
        self.block1 = IFBlock(8+4, c=128)
        self.block2 = IFBlock(8+4, c=96)
        self.block3 = IFBlock(8+4, c=64)
        # We don't train, so contextnet is optional/simplified usually, 
        # but here we implement the core flow estimation.

    def forward(self, x, scale_list=[8, 4, 2, 1]):
        flow_list = []
        merged = []
        mask_list = []
        warped_img0 = x[:, :3]
        warped_img1 = x[:, 3:]
        flow = None
        loss_distill = 0
        stu = [self.block0, self.block1, self.block2, self.block3]
        for i in range(4):
            if flow is None:
                flow, mask = stu[i](x, None, scale=scale_list[i])
                ensemble = flow
            else:
                f0, m0 = stu[i](torch.cat((warped_img0, warped_img1, mask), 1), flow, scale=scale_list[i])
                flow = flow + f0
                mask = mask + m0
                ensemble = ensemble + flow
            mask_list.append(mask)
            flow_list.append(flow)
            
            # Warping logic would go here for training, but for inference we use the final flow
        
        # Warp images using predicted flow
        # Simple flow warping implementation needed here or use grid_sample
        return flow, mask_list[3]

# --- INFERENCE AGENT ---

class RIFEAgent:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = RIFEModel()
        # You would typically load weights here. 
        # For this example, we assume weights are downloaded to 'backend/weights/rife.pth'
        # self.load_weights() 
        self.model.to(self.device)
        self.model.eval()

    def load_weights(self):
        # URL for RIFE v4.6 or similar checkpoint
        # For simplicity, we assume the user puts 'rife.pth' in backend/weights/
        path = "backend/weights/rife.pth"
        if os.path.exists(path):
            self.model.load_state_dict(torch.load(path, map_location=self.device), strict=False)
            print("[AI] RIFE weights loaded.")
        else:
            print(f"[AI WARNING] RIFE weights not found at {path}. Results will be garbage.")

    def warp(self, x, flow):
        B, C, H, W = x.size()
        # meshgrid
        xx = torch.arange(0, W).view(1, -1).repeat(H, 1)
        yy = torch.arange(0, H).view(-1, 1).repeat(1, W)
        grid = torch.stack((xx, yy), 2).float().to(x.device)
        vgrid = grid + flow.permute(0, 2, 3, 1)
        # scale to -1, 1
        vgrid[:, :, :, 0] = 2.0 * vgrid[:, :, :, 0] / max(W - 1, 1) - 1.0
        vgrid[:, :, :, 1] = 2.0 * vgrid[:, :, :, 1] / max(H - 1, 1) - 1.0
        return F.grid_sample(x, vgrid, align_corners=True)

    def inference(self, img0, img1):
        """Generates the intermediate frame between img0 and img1"""
        imgs = torch.cat((img0, img1), 1)
        scale_list = [8, 4, 2, 1]
        
        # Run model (simplified forward pass)
        flow, mask = self.model(imgs, scale_list)
        
        # Calculate intermediate frame (t=0.5)
        # RIFE uses a U-Net to predict flows and a mask to blend warped images
        # This is a simplified reconstruction for demonstration
        flow_v, mask_v = flow, mask
        
        # Warp 0 -> 0.5
        warped_img0 = self.warp(img0, flow_v[:, :2])
        # Warp 1 -> 0.5
        warped_img1 = self.warp(img1, flow_v[:, 2:4])
        
        # Blend
        mask = torch.sigmoid(mask_v)
        merged = warped_img0 * mask + warped_img1 * (1 - mask)
        
        return merged

    def execute_slow_motion(self, video_path: Path, output_path: Path, speed_factor: float = 0.5):
        """
        speed_factor 0.5 = 2x Slow Motion (Doubles the frames)
        """
        print(f"[AI] Generating Slow Motion {speed_factor}x for {video_path.name}...")
        
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # New FPS remains same, but video duration doubles
        # OR we increase FPS. Let's increase FPS for smoother playback.
        new_fps = fps / speed_factor # e.g. 30 / 0.5 = 60fps
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, new_fps, (width, height))
        
        ret, prev_frame = cap.read()
        if not ret: return
        
        # Process video
        while True:
            ret, curr_frame = cap.read()
            if not ret: 
                # Write last frame and exit
                out.write(prev_frame)
                break
                
            # Convert to Tensor
            I0 = torch.from_numpy(prev_frame.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device) / 255.0
            I1 = torch.from_numpy(curr_frame.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device) / 255.0
            
            # Generate Middle Frame (0.5)
            # To go slower (e.g. 0.25x), we would recurse this logic
            with torch.no_grad():
                mid_frame_tensor = self.inference(I0, I1)
            
            # Convert Tensor back to numpy
            mid_frame = (mid_frame_tensor[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            
            # Write Sequence: Original -> Interpolated -> (Next Original in next loop)
            out.write(prev_frame)
            out.write(mid_frame)
            
            prev_frame = curr_frame
            
        cap.release()
        out.release()
        print(f"[AI] Slow Motion complete. Saved to {output_path}")
        return output_path