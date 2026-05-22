
import torch
import torch.nn.functional as F
import os
import matplotlib.pyplot as plt
import numpy as np
import imageio
from tqdm import tqdm

from model.raft import raft_large
from config import get_default_config
# 注意这里引入了我们新写的 get_test_dataloader
from echo_datasets import get_test_dataloader


def generate_dynamic_background_videos(config, output_dir="test_video_outputs"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(output_dir, exist_ok=True)

    print("Loading test data...")
    # 这里直接调用测试集专用的 DataLoader
    test_loader = get_test_dataloader(config)

    print("Loading Trained RAFT model...")
    model = raft_large(weights=None).to(device)
    weight_path = os.path.join(config.save_dir, 'raft_finetuned_best.pth')

    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"找不到权重文件: {weight_path}，请先完成训练！")

    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()

    num_updates = getattr(config, 'num_flow_updates', 3)

    print(f"🚀 开始生成动态背景+静态箭头视频...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Processing Videos")):
            video = batch['video'].to(device)
            names = batch['name']  # 获取 DataLoader 传出来的真实名字列表

            B, T, C, H, W = video.shape
            video_norm = video * 2.0 - 1.0

            first_frame_show = (video_norm[:, 0] + 1.0) / 2.0
            sector_mask = (first_frame_show.mean(dim=1, keepdim=True) > 0.05).float()

            y_grid, x_grid = torch.meshgrid(torch.arange(H, device=device),
                                            torch.arange(W, device=device), indexing='ij')
            initial_coords = torch.stack([x_grid, y_grid], dim=0).float().unsqueeze(0).repeat(B, 1, 1, 1)
            current_coords = initial_coords.clone()

            for t in range(T - 1):
                frame1 = video_norm[:, t]
                frame2 = video_norm[:, t + 1]
                flow = model(frame1, frame2, num_flow_updates=num_updates)[-1]

                coords_norm_x = 2.0 * current_coords[:, 0, :, :] / (W - 1) - 1.0
                coords_norm_y = 2.0 * current_coords[:, 1, :, :] / (H - 1) - 1.0
                coords_norm = torch.stack([coords_norm_x, coords_norm_y], dim=-1)

                sampled_flow = F.grid_sample(flow, coords_norm, mode='bilinear', align_corners=True)
                current_coords = current_coords + sampled_flow

            total_displacement = current_coords - initial_coords
            total_displacement = total_displacement * sector_mask

            # 对 Batch 中的每个视频单独生成 mp4
            for b in range(B):
                video_name = names[b]  # 例如 "2CH_patient0027"

                mask_np = sector_mask[b, 0].cpu().numpy()
                flow_uv_np = total_displacement[b].cpu().numpy()

                u_full = flow_uv_np[0]
                v_full = flow_uv_np[1]

                step = 12
                Y_pts, X_pts = np.mgrid[0:H:step, 0:W:step]

                u_sampled = u_full[Y_pts, X_pts].copy()
                v_sampled = v_full[Y_pts, X_pts].copy()

                sub_mask = mask_np[Y_pts, X_pts]
                u_sampled[sub_mask == 0] = np.nan
                v_sampled[sub_mask == 0] = np.nan

                video_frames_buffer = []

                for t in range(T):
                    img_t_np = (video_norm[b, t].permute(1, 2, 0).cpu().numpy() + 1.0) / 2.0

                    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
                    fig.patch.set_facecolor('black')
                    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

                    ax.imshow(img_t_np)
                    ax.axis('off')

                    ax.quiver(X_pts, Y_pts, u_sampled, v_sampled,
                              color='cyan', angles='xy', scale_units='xy', scale=1,
                              width=0.004, headwidth=4, headlength=5)

                    fig.canvas.draw()
                    rgba_buffer = fig.canvas.buffer_rgba()
                    image_from_plot = np.asarray(rgba_buffer)[..., :3]

                    video_frames_buffer.append(image_from_plot)
                    plt.close(fig)

                # 使用数据本身的真实名称进行保存
                save_path = os.path.join(output_dir, f"{video_name}.mp4")
                imageio.mimsave(save_path, video_frames_buffer, fps=10, codec='libx264')

    print(f"\n✅ 成功！所有视频已生成并保存在: {os.path.abspath(output_dir)}")
    print(f"📁 视频命名示例: 2CH_patient0027.mp4")


if __name__ == '__main__':
    config = get_default_config()
    generate_dynamic_background_videos(config)