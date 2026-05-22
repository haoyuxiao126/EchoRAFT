


import torch
import torch.nn as nn
import torch.nn.functional as F

def warp(x, flow):
    B, C, H, W = x.size()
    xx = torch.arange(0, W, device=x.device).view(1, -1).repeat(H, 1)
    yy = torch.arange(0, H, device=x.device).view(-1, 1).repeat(1, W)
    grid = torch.stack((xx, yy), 2).float().unsqueeze(0).repeat(B, 1, 1, 1)
    vgrid = grid + flow.permute(0, 2, 3, 1)
    vgrid[:, :, :, 0] = 2.0 * vgrid[:, :, :, 0] / max(W - 1, 1) - 1.0
    vgrid[:, :, :, 1] = 2.0 * vgrid[:, :, :, 1] / max(H - 1, 1) - 1.0
    return F.grid_sample(x, vgrid, mode='bilinear', padding_mode='border', align_corners=True)


def compute_dice_score(pred, target, smooth=1e-5, ignore_bg=True):
    """计算 Dice 相似系数（范围 0~1，越高越好）"""
    if ignore_bg:
        pred = pred[:, 1:, ...]
        target = target[:, 1:, ...]
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.mean()


def dice_loss(pred, target, smooth=1e-5, ignore_bg=True):
    """Dice 损失 (越小越好)"""
    return 1.0 - compute_dice_score(pred, target, smooth, ignore_bg)

def compute_negative_jacobian(flow):
    """计算光流折叠率（|J|<=0 的比例，越低越好）"""
    # flow 形状为 [B, 2, H, W]
    # 取出 U (dim=0) 和 V (dim=1)，计算相邻像素的差分
    du_dx = flow[:, 0, :-1, 1:] - flow[:, 0, :-1, :-1]
    du_dy = flow[:, 0, 1:, :-1] - flow[:, 0, :-1, :-1]

    dv_dx = flow[:, 1, :-1, 1:] - flow[:, 1, :-1, :-1]
    dv_dy = flow[:, 1, 1:, :-1] - flow[:, 1, :-1, :-1]

    # 雅可比矩阵 J = [[1 + du/dx, du/dy], [dv/dx, 1 + dv/dy]]
    J_det = (1.0 + du_dx) * (1.0 + dv_dy) - du_dy * dv_dx

    # 统计行列式 <= 0 的像素比例 (发生物理折叠)
    neg_J_ratio = (J_det <= 0.0).float().sum() / J_det.numel()

    return neg_J_ratio

class SSIM(nn.Module):
    def __init__(self, window_size=11):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.channel = 3
        self.window = self.create_window(window_size, self.channel)

    def gaussian(self, window_size, sigma):
        gauss = torch.Tensor(
            [torch.exp(torch.tensor(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))) for x in range(window_size)])
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        return _2D_window.expand(channel, 1, window_size, window_size).contiguous()

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()
        window = self.window.to(img1.device)
        mu1 = F.conv2d(img1, window, padding=self.window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2, groups=channel)
        mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
        sigma1_sq = F.conv2d(img1 * img1, window, padding=self.window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=self.window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=self.window_size // 2, groups=channel) - mu1_mu2

        C1, C2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return ssim_map

class RAFTLosses(nn.Module):
    def __init__(self, alpha=0.85):
        super().__init__()
        self.alpha = alpha
        self.ssim = SSIM()

    def PM(self, I_target, I_warped, mask_out=None):
        ssim_map = self.ssim(I_target, I_warped)
        ssim_loss = (1 - ssim_map) / 2.0
        l1_loss = torch.abs(I_target - I_warped)
        pixel_loss = self.alpha * ssim_loss + (1 - self.alpha) * l1_loss

        sector_mask = (I_target.mean(dim=1, keepdim=True) > -0.95).float()
        valid_mask = sector_mask * (1.0 - mask_out) if mask_out is not None else sector_mask

        loss = (pixel_loss * valid_mask).sum() / (valid_mask.sum() * pixel_loss.shape[1] + 1e-8)
        return loss