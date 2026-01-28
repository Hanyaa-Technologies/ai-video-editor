import torch
import torch.nn as nn
import torch.nn.functional as F

# --- RIFE v3.6 (HDv3) Architecture ---

def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                  padding=padding, dilation=dilation, bias=True),
        nn.PReLU(out_planes)
    )

class ResConv(nn.Module):
    def __init__(self, c, dilation=1):
        super(ResConv, self).__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1, bias=True)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.PReLU(c)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)

class IFBlock(nn.Module):
    def __init__(self, in_planes, c=64):
        super(IFBlock, self).__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, c//2, 3, 2, 1),
            conv(c//2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
        )
        self.lastconv = nn.Conv2d(c, 5, 3, 1, 1)

    def forward(self, x, flow, scale):
        if scale != 1:
            x = F.interpolate(x, scale_factor=1. / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1. / scale, mode="bilinear", align_corners=False) * 1. / scale
            x = torch.cat((x, flow), 1)
        
        feat = self.conv0(x)
        feat = self.convblock(feat) + feat
        tmp = self.lastconv(feat)
        
        if scale != 1:
            tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
            
        flow = tmp[:, :4] * scale
        mask = tmp[:, 4:5]
        return flow, mask

class IFNet(nn.Module):
    def __init__(self):
        super(IFNet, self).__init__()
        self.block0 = IFBlock(6, c=192) # 3+3 (img0, img1)
        self.block1 = IFBlock(10, c=128) # 6 + 4 (flow)
        self.block2 = IFBlock(10, c=96)
        self.block3 = IFBlock(10, c=64)

    def forward(self, x, scale_list=[8, 4, 2, 1]):
        # x: [B, 6, H, W] -> (img0, img1)
        if scale_list is None:
            scale_list = [8, 4, 2, 1]
            
        flow_list = []
        merged = []
        mask_list = []
        warped_img0 = x[:, :3]
        warped_img1 = x[:, 3:]
        flow = None
        
        stu = [self.block0, self.block1, self.block2, self.block3]
        
        for i in range(4):
            if flow is None:
                # Block 0 takes raw images [B, 6, H, W]
                flow, mask = stu[i](x, None, scale=scale_list[i])
                ensemble = flow
            else:
                # Subsequent blocks take warped images [6] + flow [4] = 10 channels
                f0, m0 = stu[i](torch.cat((warped_img0, warped_img1, mask), 1), flow, scale=scale_list[i])
                flow = flow + f0
                mask = mask + m0
                ensemble = ensemble + flow
            
            mask_list.append(mask)
            flow_list.append(flow)
            
            # Warping logic
            flow0 = flow[:, :2]
            flow1 = flow[:, 2:]
            
            # v3.6 warping
            warped_img0 = self.warp(x[:, :3], flow0)
            warped_img1 = self.warp(x[:, 3:], flow1)
        
        mask = torch.sigmoid(mask)
        merged = warped_img0 * mask + warped_img1 * (1 - mask)
        return merged

    def warp(self, x, flow):
        B, C, H, W = x.size()
        # meshgrid
        xx = torch.arange(0, W).view(1, -1).repeat(H, 1)
        yy = torch.arange(0, H).view(-1, 1).repeat(1, W)
        grid = torch.stack((xx, yy), 2).float().to(x.device)
        
        vgrid = grid + flow.permute(0, 2, 3, 1)
        
        # Scale to [-1, 1]
        vgrid[:, :, :, 0] = 2.0 * vgrid[:, :, :, 0] / max(W - 1, 1) - 1.0
        vgrid[:, :, :, 1] = 2.0 * vgrid[:, :, :, 1] / max(H - 1, 1) - 1.0
        
        return F.grid_sample(x, vgrid, align_corners=True)