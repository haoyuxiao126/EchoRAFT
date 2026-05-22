import torch
import torch.nn.functional as F
import torch.optim as optim
from torchvision.utils import flow_to_image, make_grid, save_image
from tqdm import tqdm
import os
import math

from config import get_default_config
from model.raft import raft_large, Raft_Large_Weights
from echo_datasets import create_raft_dataloaders
from raft_losses import RAFTLosses, warp


def save_flow_vis(img1, img2, flow, epoch, save_path):
    img1_show = (img1.detach().cpu() + 1.0) / 2.0
    img2_show = (img2.detach().cpu() + 1.0) / 2.0

    # 剔除纯黑背景对最大归一化可视化的影响
    sector_mask = (img1_show.mean(dim=0, keepdim=True) > 0.05).float()
    flow_masked = flow.detach().cpu() * sector_mask

    flow_color = flow_to_image(flow_masked).float() / 255.0
    grid = make_grid([img1_show, img2_show, flow_color], nrow=3, padding=4, normalize=False)
    save_image(grid, save_path)



def edge_aware_smoothness(flow, img):

    # 计算图像沿x和y方向的梯度 (绝对值)
    img_dx = torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:])
    img_dy = torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :])

    # 计算光流沿x和y方向的梯度 (绝对值)
    flow_dx = torch.abs(flow[:, :, :, :-1] - flow[:, :, :, 1:])
    flow_dy = torch.abs(flow[:, :, :-1, :] - flow[:, :, 1:, :])

    # 根据图像梯度计算平滑权重: 图像梯度越大的地方(边缘)，权重越趋近于0，不惩罚平滑性
    weight_x = torch.exp(-10.0 * img_dx).mean(dim=1, keepdim=True)
    weight_y = torch.exp(-10.0 * img_dy).mean(dim=1, keepdim=True)

    # 计算加权后的光流平滑损失
    loss_x = (flow_dx * weight_x).mean()
    loss_y = (flow_dy * weight_y).mean()

    return (loss_x + loss_y) / 2.0


def main():
    config = get_default_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, val_loader = create_raft_dataloaders(config)
    weights = Raft_Large_Weights.DEFAULT
    raft_model = raft_large(weights=weights, progress=True).to(device)

    # 初始优化器
    optimizer = optim.Adam(raft_model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    # 线性热身 (Linear Warmup) + 余弦退火 (Cosine Annealing)
    warmup_epochs = 5
    min_lr_ratio = 1e-6 / config.lr

    def lr_lambda(current_epoch):
        if current_epoch < warmup_epochs:
            return 0.01 + 0.99 * (current_epoch / warmup_epochs)
        else:
            progress = (current_epoch - warmup_epochs) / max(1, config.num_epochs - warmup_epochs)
            return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = RAFTLosses(alpha=config.alpha).to(device)

    best_val_loss = float('inf')
    vis_dir = os.path.join(config.save_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    num_classes = 4

    lambda_smooth = getattr(config, 'lambda_smooth', 2.0)  # 控制光流平滑程度的权重

    print("Starting RAFT Fine-tuning with Smoothness & Shielding...")

    for epoch in range(config.num_epochs):
        # =======================
        #      1. 训练阶段
        # =======================
        raft_model.train()
        train_loss = 0
        pbar_train = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.num_epochs} [Train]")

        for batch in pbar_train:
            optimizer.zero_grad()
            video = batch['video'].to(device)
            G_1 = batch['G_1'].to(device).long()
            G_T = batch['G_T'].to(device).long()

            B, T, C, H, W = video.shape
            video_norm = video * 2.0 - 1.0
            I_1, I_T = video_norm[:, 0], video_norm[:, -1]

            G_1_onehot = F.one_hot(G_1, num_classes=num_classes).permute(0, 3, 1, 2).float()
            G_T_onehot = F.one_hot(G_T, num_classes=num_classes).permute(0, 3, 1, 2).float()


            G_1_shield = ((G_1 == 1) | (G_1 == 3)).float().unsqueeze(1)
            G_T_shield = ((G_T == 1) | (G_T == 3)).float().unsqueeze(1)

            flow_1_T = raft_model(I_1, I_T, num_flow_updates=config.num_flow_updates)[-1]
            flow_T_1 = raft_model(I_T, I_1, num_flow_updates=config.num_flow_updates)[-1]

            batch_mse_loss = (F.mse_loss(G_1_onehot, warp(G_T_onehot, flow_1_T)) +
                              F.mse_loss(G_T_onehot, warp(G_1_onehot, flow_T_1))) / 2.0


            batch_pm_loss = criterion.PM(I_1, warp(I_T, flow_1_T), mask_out=G_1_shield) + \
                            criterion.PM(I_T, warp(I_1, flow_T_1), mask_out=G_T_shield)


            batch_mask_cycle_loss = 0.0

            for t in range(1, T - 1):
                I_t = video_norm[:, t]
                flow_1_t = raft_model(I_1, I_t, num_flow_updates=config.num_flow_updates)[-1]
                flow_T_t = raft_model(I_T, I_t, num_flow_updates=config.num_flow_updates)[-1]

                flow_t_1 = raft_model(I_t, I_1, num_flow_updates=config.num_flow_updates)[-1]
                flow_t_T = raft_model(I_t, I_T, num_flow_updates=config.num_flow_updates)[-1]

                # 原有的图像循环损失 (也加上了 mask_out 屏蔽血液内部)
                I_1_recon = warp(warp(I_t, flow_T_t), flow_1_T)
                batch_pm_loss += criterion.PM(I_1, I_1_recon, mask_out=G_1_shield)

                I_T_recon = warp(warp(I_t, flow_1_t), flow_T_1)
                batch_pm_loss += criterion.PM(I_T, I_T_recon, mask_out=G_T_shield)

                # Mask 循环一致性损失
                G_1_to_t = warp(G_1_onehot, flow_t_1)
                G_1_to_t_to_T = warp(G_1_to_t, flow_T_t)
                loss_mask_cycle_T = F.mse_loss(G_T_onehot, G_1_to_t_to_T)

                G_T_to_t = warp(G_T_onehot, flow_t_T)
                G_T_to_t_to_1 = warp(G_T_to_t, flow_1_t)
                loss_mask_cycle_1 = F.mse_loss(G_1_onehot, G_T_to_t_to_1)

                batch_mask_cycle_loss += (loss_mask_cycle_T + loss_mask_cycle_1) / 2.0

            batch_pm_loss = batch_pm_loss / (2 * (T - 1))

            if T > 2:
                batch_mask_cycle_loss = batch_mask_cycle_loss / (T - 2)

            batch_loss = batch_pm_loss + \
                         config.lambda_mse * (batch_mse_loss + batch_mask_cycle_loss)
            batch_loss.backward()
            optimizer.step()

            train_loss += batch_loss.item()

            current_lr = scheduler.get_last_lr()[0]
            pbar_train.set_postfix({'Loss': f"{batch_loss.item():.4f}", 'LR': f"{current_lr:.7f}"})

        # =======================
        #      学习率更新
        # =======================
        scheduler.step()
        avg_train_loss = train_loss / len(train_loader)

        # =======================
        #      2. 验证阶段
        # =======================
        raft_model.eval()
        val_loss = 0
        pbar_val = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{config.num_epochs} [Val]")
        vis_I_1, vis_I_T, vis_flow_1_T = None, None, None

        with torch.no_grad():
            for i, batch in enumerate(pbar_val):
                video = batch['video'].to(device)
                G_1 = batch['G_1'].to(device).long()
                G_T = batch['G_T'].to(device).long()

                G_1_onehot = F.one_hot(G_1, num_classes=num_classes).permute(0, 3, 1, 2).float()
                G_T_onehot = F.one_hot(G_T, num_classes=num_classes).permute(0, 3, 1, 2).float()

                G_1_shield = ((G_1 == 1) | (G_1 == 3)).float().unsqueeze(1)
                G_T_shield = ((G_T == 1) | (G_T == 3)).float().unsqueeze(1)

                B, T, C, H, W = video.shape
                video_norm = video * 2.0 - 1.0
                I_1, I_T = video_norm[:, 0], video_norm[:, -1]

                flow_1_T = raft_model(I_1, I_T, num_flow_updates=config.num_flow_updates)[-1]
                flow_T_1 = raft_model(I_T, I_1, num_flow_updates=config.num_flow_updates)[-1]

                batch_mse_loss = (F.mse_loss(G_1_onehot, warp(G_T_onehot, flow_1_T)) +
                                  F.mse_loss(G_T_onehot, warp(G_1_onehot, flow_T_1))) / 2.0

                batch_pm_loss = criterion.PM(I_1, warp(I_T, flow_1_T), mask_out=G_1_shield) + \
                                criterion.PM(I_T, warp(I_1, flow_T_1), mask_out=G_T_shield)

                # batch_smooth_loss = edge_aware_smoothness(flow_1_T, I_1) + \
                #                     edge_aware_smoothness(flow_T_1, I_T)

                batch_mask_cycle_loss = 0.0

                for t in range(1, T - 1):
                    I_t = video_norm[:, t]
                    flow_1_t = raft_model(I_1, I_t, num_flow_updates=config.num_flow_updates)[-1]
                    flow_T_t = raft_model(I_T, I_t, num_flow_updates=config.num_flow_updates)[-1]

                    flow_t_1 = raft_model(I_t, I_1, num_flow_updates=config.num_flow_updates)[-1]
                    flow_t_T = raft_model(I_t, I_T, num_flow_updates=config.num_flow_updates)[-1]

                    batch_pm_loss += criterion.PM(I_1, warp(warp(I_t, flow_T_t), flow_1_T), mask_out=G_1_shield)
                    batch_pm_loss += criterion.PM(I_T, warp(warp(I_t, flow_1_t), flow_T_1), mask_out=G_T_shield)

                    # 验证阶段的 Mask 循环损失
                    G_1_to_t = warp(G_1_onehot, flow_t_1)
                    G_1_to_t_to_T = warp(G_1_to_t, flow_T_t)
                    loss_mask_cycle_T = F.mse_loss(G_T_onehot, G_1_to_t_to_T)

                    G_T_to_t = warp(G_T_onehot, flow_t_T)
                    G_T_to_t_to_1 = warp(G_T_to_t, flow_1_t)
                    loss_mask_cycle_1 = F.mse_loss(G_1_onehot, G_T_to_t_to_1)

                    batch_mask_cycle_loss += (loss_mask_cycle_T + loss_mask_cycle_1) / 2.0

                batch_pm_loss = batch_pm_loss / (2 * (T - 1))

                if T > 2:
                    batch_mask_cycle_loss = batch_mask_cycle_loss / (T - 2)

                # batch_loss = batch_pm_loss + \
                #              config.lambda_mse * (batch_mse_loss + batch_mask_cycle_loss) + \
                #              lambda_smooth * batch_smooth_loss
                batch_loss = batch_pm_loss + \
                             config.lambda_mse * (batch_mse_loss + batch_mask_cycle_loss)

                val_loss += batch_loss.item()
                pbar_val.set_postfix({'Loss': f"{batch_loss.item():.4f}"})

                # 保存最后一个 batch 的第一帧结果用于可视化
                if i == len(pbar_val) - 1:
                    vis_I_1, vis_I_T, vis_flow_1_T = I_1[0], I_T[0], flow_1_T[0]

        avg_val_loss = val_loss / len(val_loader)
        vis_save_path = os.path.join(vis_dir, f'flow_epoch_{epoch + 1:03d}.png')
        save_flow_vis(vis_I_1, vis_I_T, vis_flow_1_T, epoch, vis_save_path)

        print(f"Epoch[{epoch + 1}/{config.num_epochs}] Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(config.save_dir, 'worse_raft_finetuned_best.pth')
            torch.save(raft_model.state_dict(), save_path)
            print(f"🌟 [New Best] Model saved to {save_path} (Val Loss: {best_val_loss:.4f})")


if __name__ == '__main__':
    main()
