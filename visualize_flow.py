

import torch
import torch.nn.functional as F
import os
import matplotlib.pyplot as plt
import matplotlib.collections as mcoll
import matplotlib.colors as mcolors
import numpy as np
# from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
from model.raft import raft_large, Raft_Large_Weights
from PIL import Image
from tqdm import tqdm

from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import make_interp_spline

from config import get_default_config
from echo_datasets import create_raft_dataloaders



def flow_to_dark_color(flow_uv):
    u = flow_uv[0]
    v = flow_uv[1]

    # 1. 计算运动幅值 (Magnitude) 和 方向角 (Angle)
    mag = np.sqrt(u ** 2 + v ** 2)
    angle = np.arctan2(v, u)

    # 2. 将角度归一化到[0, 1] 作为色相 (Hue)
    H = (angle + np.pi) / (2 * np.pi)

    # 3. 饱和度 (Saturation) 固定为 1.0
    S = np.ones_like(H)

    # 4. 幅值归一化作为明度 (Value/Brightness)
    max_mag = np.percentile(mag, 98)
    if max_mag == 0:
        max_mag = 1e-6

    V = np.clip(mag / max_mag, 0, 1.0)

    # 5. 合成 HSV 图像并转换为 RGB
    hsv = np.stack([H, S, V], axis=-1)
    rgb = mcolors.hsv_to_rgb(hsv)

    return rgb


def visualize_test_set_flows(config, output_dir="test_flow_visualizations"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 创建三种保存目录
    os.makedirs(output_dir, exist_ok=True)
    color_dir = os.path.join(output_dir, "2little_accumulated_color_dark")
    trajectory_dir = os.path.join(output_dir, "2little_trajectories")
    arrow_dir = os.path.join(output_dir, "2little_accumulated_arrow")  # 【新增】箭头图目录

    os.makedirs(color_dir, exist_ok=True)
    os.makedirs(trajectory_dir, exist_ok=True)
    os.makedirs(arrow_dir, exist_ok=True)

    print("Loading test data...")
    _, test_loader = create_raft_dataloaders(config)

    print("Loading Trained RAFT model...")
    model = raft_large(weights=None).to(device)
    weight_path = os.path.join(config.save_dir, 'worse_raft_finetuned_best.pth')

    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"找不到权重文件: {weight_path}，请先完成训练！")

    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()

    num_updates = getattr(config, 'num_flow_updates', 1)
    video_count = 0

    print(f"Start visualizing sequential smoothed trajectories, Dark flows, and Direct arrows...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Visualizing Test Set")):
            video = batch['video'].to(device)
            B, T, C, H, W = video.shape

            video_norm = video * 2.0 - 1.0

            # 背景扇形遮蔽 (静止掩膜)
            first_frame_show = (video_norm[:, 0] + 1.0) / 2.0
            sector_mask = (first_frame_show.mean(dim=1, keepdim=True) > 0.05).float()

            y_grid, x_grid = torch.meshgrid(torch.arange(H, device=device),
                                            torch.arange(W, device=device), indexing='ij')
            initial_coords = torch.stack([x_grid, y_grid], dim=0).float().unsqueeze(0).repeat(B, 1, 1, 1)
            current_coords = initial_coords.clone()

            trajectory_history = [current_coords.clone().cpu().numpy()]

            # 逐帧推断与坐标追踪
            for t in range(T - 1):
                frame1 = video_norm[:, t]
                frame2 = video_norm[:, t + 1]

                flow = model(frame1, frame2, num_flow_updates=num_updates)[-1]

                coords_norm_x = 2.0 * current_coords[:, 0, :, :] / (W - 1) - 1.0
                coords_norm_y = 2.0 * current_coords[:, 1, :, :] / (H - 1) - 1.0
                coords_norm = torch.stack([coords_norm_x, coords_norm_y], dim=-1)

                sampled_flow = F.grid_sample(flow, coords_norm, mode='bilinear', align_corners=True)
                current_coords = current_coords + sampled_flow

                trajectory_history.append(current_coords.clone().cpu().numpy())

            # 计算总位移 (从第0帧到最后一帧的直接向量)
            total_displacement = current_coords - initial_coords
            # 将非组织的纯黑背景位移强制设为0
            total_displacement = total_displacement * sector_mask

            for b in range(B):
                video_count += 1
                img1_np = first_frame_show[b].permute(1, 2, 0).cpu().numpy()
                mask_np = sector_mask[b, 0].cpu().numpy()

                # 将向量转移到 numpy 以备画图
                flow_uv_np = total_displacement[b].cpu().numpy()

                # ==========================================================
                # 保存格式 1：暗色HSV图 (Color Map)
                # ==========================================================
                flow_color_np = flow_to_dark_color(flow_uv_np)

                fig_color, ax_color = plt.subplots(1, 2, figsize=(10, 5))
                fig_color.patch.set_facecolor('black')
                ax_color[0].imshow(img1_np)
                ax_color[0].set_title("First Frame", color='white')
                ax_color[0].axis('off')

                ax_color[1].imshow(flow_color_np)
                ax_color[1].set_title("Accumulated Dark Flow", color='white')
                ax_color[1].axis('off')

                plt.tight_layout()
                plt.savefig(os.path.join(color_dir, f"video_{video_count:04d}_dark_color.png"),
                            dpi=300, bbox_inches='tight', facecolor=fig_color.get_facecolor())
                plt.close(fig_color)

                # ==========================================================
                # 保存格式 2：运动轨迹图 (Trajectories)
                # ==========================================================
                fig_traj, ax_traj = plt.subplots(1, 2, figsize=(10, 5))
                fig_traj.patch.set_facecolor('black')
                ax_traj[0].imshow(img1_np)
                ax_traj[0].set_title("First Frame", color='white')
                ax_traj[0].axis('off')

                ax_traj[1].imshow(img1_np)
                ax_traj[1].set_title("Smoothed Trajectories", color='white')
                ax_traj[1].axis('off')

                step = 12  # 抽样步长
                Y_pts, X_pts = np.mgrid[0:H:step, 0:W:step]
                valid_mask = mask_np[Y_pts, X_pts] > 0
                valid_Y = Y_pts[valid_mask]
                valid_X = X_pts[valid_mask]

                lines = []
                last_pts_x = []
                last_pts_y = []

                t_orig = np.arange(T)
                t_new = np.linspace(0, T - 1, max(T * 3, 30))

                for vy, vx in zip(valid_Y, valid_X):
                    x_line = []
                    y_line = []
                    for t in range(T):
                        x_line.append(trajectory_history[t][b, 0, vy, vx])
                        y_line.append(trajectory_history[t][b, 1, vy, vx])

                    smooth_x = gaussian_filter1d(x_line, sigma=1.2)
                    smooth_y = gaussian_filter1d(y_line, sigma=1.2)
                    k_spline = min(3, T - 1)

                    if T > 2:
                        spline_x = make_interp_spline(t_orig, smooth_x, k=k_spline)
                        spline_y = make_interp_spline(t_orig, smooth_y, k=k_spline)
                        final_x = spline_x(t_new)
                        final_y = spline_y(t_new)
                    else:
                        final_x = smooth_x
                        final_y = smooth_y

                    lines.append(list(zip(final_x, final_y)))
                    last_pts_x.append(final_x[-1])
                    last_pts_y.append(final_y[-1])

                lc = mcoll.LineCollection(lines, colors='yellow', linewidths=1.2, alpha=0.8)
                ax_traj[1].add_collection(lc)
                ax_traj[1].scatter(last_pts_x, last_pts_y, s=8, color='red', zorder=3)

                plt.tight_layout()
                plt.savefig(os.path.join(trajectory_dir, f"video_{video_count:04d}_trajectory.png"),
                            dpi=300, bbox_inches='tight', facecolor=fig_traj.get_facecolor())
                plt.close(fig_traj)

                # ==========================================================
                # 【新增】保存格式 3：首尾直箭头 (Direct Quiver)
                # ==========================================================
                fig_arrow, ax_arrow = plt.subplots(1, 2, figsize=(10, 5))
                fig_arrow.patch.set_facecolor('black')

                ax_arrow[0].imshow(img1_np)
                ax_arrow[0].set_title("First Frame", color='white')
                ax_arrow[0].axis('off')

                # 在暗化处理的第一帧上画箭头，对比更明显
                ax_arrow[1].imshow(img1_np)
                ax_arrow[1].set_title("Total Displacement Vector", color='white')
                ax_arrow[1].axis('off')

                # 提取位移分量 (U, V)
                u_full = flow_uv_np[0]
                v_full = flow_uv_np[1]

                # 获取降采样后的 U, V
                u_sampled = u_full[Y_pts, X_pts]
                v_sampled = v_full[Y_pts, X_pts]

                # 把不在扇形区域内的箭头剔除（置为 NaN 就画不出来了）
                sub_mask = mask_np[Y_pts, X_pts]
                u_sampled[sub_mask == 0] = np.nan
                v_sampled[sub_mask == 0] = np.nan

                # 使用 Cyan（青色）画箭头，在超声和黑底上非常科幻且清晰
                # angles='xy', scale_units='xy', scale=1 意味着箭头的长度就是物理上移动的真实像素数
                ax_arrow[1].quiver(X_pts, Y_pts, u_sampled, v_sampled,
                                   color='cyan', angles='xy', scale_units='xy', scale=1,
                                   width=0.004, headwidth=4, headlength=5)

                plt.tight_layout()
                plt.savefig(os.path.join(arrow_dir, f"video_{video_count:04d}_arrow.png"),
                            dpi=300, bbox_inches='tight', facecolor=fig_arrow.get_facecolor())
                plt.close(fig_arrow)

    print(f"\n✅ 成功！所有可视化格式均已输出。")
    print(f"🌌 暗黑伪彩图: {color_dir}")
    print(f"🛤️ 平滑运动轨迹: {trajectory_dir}")
    print(f"➡️  首尾直达箭头: {arrow_dir}")


if __name__ == '__main__':
    config = get_default_config()
    visualize_test_set_flows(config)


