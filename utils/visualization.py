

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import os
from typing import Optional, List


def visualize_optical_flow(flow: np.ndarray, max_magnitude: Optional[float] = None) -> np.ndarray:

    if flow.shape[0] == 2:
        flow = flow.transpose(1, 2, 0)  # [H, W, 2]

    u = flow[..., 0]
    v = flow[..., 1]

    # Compute magnitude and angle
    magnitude = np.sqrt(u**2 + v**2)
    angle = np.arctan2(v, u)

    # Normalize magnitude
    if max_magnitude is None:
        max_magnitude = magnitude.max()

    if max_magnitude > 0:
        magnitude = magnitude / max_magnitude

    # Create HSV image
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = ((angle + np.pi) / (2 * np.pi) * 179).astype(np.uint8)  # Hue
    hsv[..., 1] = 255  # Saturation
    hsv[..., 2] = (np.clip(magnitude, 0, 1) * 255).astype(np.uint8)  # Value

    # Convert to RGB
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    return rgb


def visualize_segmentation(segmentation: np.ndarray, num_classes: int = 4) -> np.ndarray:

    # Color map for cardiac structures
    colors = np.array([
        [0, 0, 0],       # Background: black
        [255, 0, 0],     # LV cavity: red
        [0, 255, 0],     # LV myocardium: green
        [0, 0, 255]      # LA: blue
    ], dtype=np.uint8)

    # Create colored image
    colored = colors[segmentation]

    return colored


def overlay_segmentation(image: np.ndarray, segmentation: np.ndarray,
                         alpha: float = 0.5) -> np.ndarray:

    seg_colored = visualize_segmentation(segmentation)

    # Blend
    overlayed = cv2.addWeighted(image.astype(np.uint8), 1 - alpha,
                                seg_colored, alpha, 0)

    return overlayed


def visualize_video_segmentation(video: np.ndarray, predictions: np.ndarray,
                                 targets: Optional[np.ndarray] = None,
                                 flow: Optional[np.ndarray] = None,
                                 save_path: Optional[str] = None,
                                 fps: int = 10):

    T, H, W, _ = video.shape

    # Determine grid layout
    if targets is not None and flow is not None:
        grid_cols = 4  # Original, Prediction, GT, Flow
    elif targets is not None:
        grid_cols = 3  # Original, Prediction, GT
    elif flow is not None:
        grid_cols = 3  # Original, Prediction, Flow
    else:
        grid_cols = 2  # Original, Prediction

    # Create figure
    fig, axes = plt.subplots(1, grid_cols, figsize=(5 * grid_cols, 5))
    if grid_cols == 1:
        axes = [axes]

    # Setup video writer if save path provided
    if save_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(save_path, fourcc, fps, (W * grid_cols, H))

    for t in range(T):
        # Original frame
        axes[0].clear()
        axes[0].imshow(video[t].astype(np.uint8))
        axes[0].set_title(f'Frame {t}')
        axes[0].axis('off')

        # Prediction
        axes[1].clear()
        pred_overlay = overlay_segmentation(video[t], predictions[t])
        axes[1].imshow(pred_overlay)
        axes[1].set_title('Prediction')
        axes[1].axis('off')

        col_idx = 2

        # Ground truth
        if targets is not None:
            axes[col_idx].clear()
            gt_overlay = overlay_segmentation(video[t], targets[t])
            axes[col_idx].imshow(gt_overlay)
            axes[col_idx].set_title('Ground Truth')
            axes[col_idx].axis('off')
            col_idx += 1

        # Optical flow
        if flow is not None and t < T - 1:
            axes[col_idx].clear()
            flow_vis = visualize_optical_flow(flow[t].transpose(1, 2, 0))
            axes[col_idx].imshow(flow_vis)
            axes[col_idx].set_title('Optical Flow')
            axes[col_idx].axis('off')

        plt.tight_layout()

        # Save frame
        if save_path:
            fig.canvas.draw()
            frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            frame = cv2.resize(frame, (W * grid_cols, H))
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame)

        plt.pause(0.01)

    if save_path:
        out.release()
        print(f"Video saved to {save_path}")

    plt.close()


def visualize_attention_weights(attention_weights: torch.Tensor,
                                image: np.ndarray,
                                save_path: Optional[str] = None):

    if attention_weights.dim() == 3:
        # Average over heads
        attention_weights = attention_weights.mean(dim=0)

    attention_weights = attention_weights.cpu().numpy()

    # Normalize
    attention_weights = (attention_weights - attention_weights.min()) / \
                       (attention_weights.max() - attention_weights.min() + 1e-8)

    # Resize to match image
    H, W = image.shape[:2]
    attention_weights = cv2.resize(attention_weights, (W, H))

    # Create heatmap
    heatmap = cv2.applyColorMap((attention_weights * 255).astype(np.uint8),
                                cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Overlay on image
    overlayed = cv2.addWeighted(image.astype(np.uint8), 0.6, heatmap, 0.4, 0)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image.astype(np.uint8))
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    axes[1].imshow(attention_weights, cmap='jet')
    axes[1].set_title('Attention Weights')
    axes[1].axis('off')

    axes[2].imshow(overlayed)
    axes[2].set_title('Attention Overlay')
    axes[2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Attention visualization saved to {save_path}")

    plt.show()


def create_comparison_grid(images: List[np.ndarray], titles: List[str],
                           save_path: Optional[str] = None):

    n = len(images)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))

    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]

    for idx, (img, title) in enumerate(zip(images, titles)):
        row = idx // cols
        col = idx % cols

        axes[row][col].imshow(img.astype(np.uint8))
        axes[row][col].set_title(title)
        axes[row][col].axis('off')

    # Hide unused subplots
    for idx in range(len(images), rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row][col].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Comparison grid saved to {save_path}")

    plt.show()


def visualize_temporal_consistency(predictions: np.ndarray,
                                   save_path: Optional[str] = None):

    T = predictions.shape[0]

    # Compute frame-to-frame differences
    diffs = []
    for t in range(T - 1):
        diff = (predictions[t + 1] != predictions[t]).astype(np.float32)
        diffs.append(diff)

    diffs = np.array(diffs)

    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(15, 8))

    # Show differences over time
    axes[0].imshow(diffs, aspect='auto', cmap='hot')
    axes[0].set_title('Frame-to-Frame Changes (white = changed pixels)')
    axes[0].set_xlabel('Width')
    axes[0].set_ylabel('Frame')

    # Plot average change per frame
    avg_change = diffs.mean(axis=(1, 2)) * 100
    axes[1].plot(avg_change, marker='o')
    axes[1].set_title('Average Pixel Change per Frame (%)')
    axes[1].set_xlabel('Frame')
    axes[1].set_ylabel('Change (%)')
    axes[1].grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Temporal consistency visualization saved to {save_path}")

    plt.show()


def save_prediction_comparison(video: np.ndarray, predictions: np.ndarray,
                               targets: np.ndarray, frame_indices: List[int],
                               save_dir: str):

    os.makedirs(save_dir, exist_ok=True)

    for idx in frame_indices:
        images = [
            video[idx],
            overlay_segmentation(video[idx], predictions[idx]),
            overlay_segmentation(video[idx], targets[idx]),
            visualize_segmentation(predictions[idx]),
            visualize_segmentation(targets[idx])
        ]

        titles = [
            'Original',
            'Prediction Overlay',
            'Ground Truth Overlay',
            'Prediction Mask',
            'Ground Truth Mask'
        ]

        save_path = os.path.join(save_dir, f'frame_{idx:03d}_comparison.png')
        create_comparison_grid(images, titles, save_path)
