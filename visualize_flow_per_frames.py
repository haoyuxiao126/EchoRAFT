import torch
import torch.nn.functional as F
import os
import cv2
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from model.raft import raft_large
from tqdm import tqdm
from config import get_default_config
from echo_datasets import create_raft_dataloaders
from scipy.ndimage import median_filter


# ==========================================================
# 核心渲染函数
# ==========================================================
def refine_flow_field(flow_np):
    flow_np = np.nan_to_num(flow_np)
    u = flow_np[0]
    v = flow_np[1]
    u_refined = median_filter(u, size=5)
    v_refined = median_filter(v, size=5)
    return np.stack([u_refined, v_refined], axis=0)


def flow_to_refined_color(refined_flow, global_max_mag):
    mag = np.sqrt(refined_flow[0] ** 2 + refined_flow[1] ** 2)
    angle = np.arctan2(refined_flow[1], refined_flow[0])
    H = (angle + np.pi) / (2 * np.pi)
    S = np.ones_like(H)
    V = np.clip(mag / global_max_mag, 0, 1.0)
    hsv = np.stack([H, S, V], axis=-1)
    return mcolors.hsv_to_rgb(hsv)


# ==========================================================
# 修改后的核心函数
# ==========================================================
def visualize_motion_evolution(config, output_folder="output_evolution"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 【关键修改】：获取当前脚本所在目录的绝对路径，并在其下创建保存文件夹
    base_path = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_path, output_folder)

    color_dir = os.path.join(output_dir, "color_refined")
    arrow_dir = os.path.join(output_dir, "vector_refined")
    os.makedirs(color_dir, exist_ok=True)
    os.makedirs(arrow_dir, exist_ok=True)

    # 打印绝对路径，让你一眼看到在哪
    print(f"\n🚀 图片将保存至绝对路径: {os.path.abspath(output_dir)}")

    print("Loading model and data...")
    _, test_loader = create_raft_dataloaders(config)
    model = raft_large(weights=None).to(device)
    weight_path = os.path.join(config.save_dir, 'o_raft_finetuned_best.pth')

    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"找不到权重文件: {weight_path}")

    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Videos"):
            video = batch['video'].to(device)
            patient_names = batch['name']
            B, T, C, H, W = video.shape
            video_norm = video * 2.0 - 1.0

            for b in range(B):
                patient_id = os.path.splitext(patient_names[b])[0]

                y_grid, x_grid = torch.meshgrid(torch.arange(H, device=device),
                                                torch.arange(W, device=device), indexing='ij')
                init_coords = torch.stack([x_grid, y_grid], dim=0).float().unsqueeze(0)
                cur_coords = init_coords.clone()

                img_start = ((video_norm[b, 0] + 1.0) / 2.0).permute(1, 2, 0).cpu().numpy()
                mask = (img_start.mean(axis=-1) > 0.05)

                displacements_list = []

                for t in range(T - 1):
                    f1, f2 = video_norm[b:b + 1, t], video_norm[b:b + 1, t + 1]
                    flow = model(f1, f2, num_flow_updates=config.num_flow_updates)[-1]
                    grid_x = 2.0 * cur_coords[:, 0] / (W - 1) - 1.0
                    grid_y = 2.0 * cur_coords[:, 1] / (H - 1) - 1.0
                    grid = torch.stack([grid_x, grid_y], dim=-1)
                    sampled_flow = F.grid_sample(flow, grid, mode='bilinear', padding_mode='border', align_corners=True)
                    cur_coords += sampled_flow
                    current_disp_np = (cur_coords - init_coords)[0].detach().cpu().numpy()
                    displacements_list.append(current_disp_np)

                all_mags = [np.sqrt(d[0] ** 2 + d[1] ** 2) for d in displacements_list]
                global_max_mag = np.percentile(np.concatenate([m.flatten() for m in all_mags]), 98)
                if global_max_mag == 0: global_max_mag = 1e-6

                for t_idx, disp_raw in enumerate(displacements_list):
                    frame_idx = t_idx + 2
                    refined_disp = refine_flow_field(disp_raw)
                    refined_disp[:, ~mask] = 0

                    # 保存彩色图
                    color_img = flow_to_refined_color(refined_disp, global_max_mag)
                    fig, ax = plt.subplots(figsize=(6, 6), facecolor='black')
                    ax.imshow(color_img, interpolation='nearest')
                    ax.axis('off')
                    plt.savefig(os.path.join(color_dir, f"{patient_id}_f01_to_f{frame_idx:02d}_flow.png"),
                                dpi=300, bbox_inches='tight', pad_inches=0, facecolor='black')
                    plt.close(fig)

                    # 保存矢量图
                    fig, ax = plt.subplots(figsize=(6, 6), facecolor='black')
                    ax.imshow(img_start)
                    step = 10
                    Y, X = np.mgrid[0:H:step, 0:W:step]
                    u_s, v_s = refined_disp[0, Y, X], refined_disp[1, Y, X]
                    u_s[~mask[Y, X]] = np.nan
                    ax.quiver(X, Y, u_s, v_s, color='cyan', angles='xy', scale_units='xy', scale=1,
                              width=0.005, headwidth=4, headlength=5)
                    ax.axis('off')
                    plt.savefig(os.path.join(arrow_dir, f"{patient_id}_f01_to_f{frame_idx:02d}_vector.png"),
                                dpi=300, bbox_inches='tight', pad_inches=0, facecolor='black')
                    plt.close(fig)

    print(f"\n✅ 完成！所有图片已保存至: {os.path.abspath(output_dir)}")


if __name__ == '__main__':
    config = get_default_config()
    visualize_motion_evolution(config)