
import torch

import numpy as np
import cv2
import os
import argparse
from tqdm import tqdm
from pathlib import Path
import json

from config import get_default_config
from models import DSANetMultiScale, OpticalFlowExtractor, normalize_flow
from datasets import EchoNetDynamicDataset, CAMUSDataset


class Evaluator:


    def __init__(self, config, checkpoint_path: str):
        """
        Args:
            config: Configuration object
            checkpoint_path: Path to model checkpoint
        """
        self.config = config
        self.device = torch.device(config.training.device)

        # Load model
        self.model = DSANetMultiScale(
            num_classes=config.model.num_classes,
            pretrained=False,
            hidden_dim=config.model.hidden_dim,
            num_heads=config.model.dsa_num_heads,
            num_points=config.model.dsa_num_points,
            use_multiscale=config.model.use_multiscale
        ).to(self.device)

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"Loaded checkpoint from {checkpoint_path}")
        print(f"Epoch: {checkpoint['epoch']}, Best Dice: {checkpoint.get('best_val_dice', 'N/A')}")

        # Create optical flow extractor (using torchvision official RAFT)
        if config.data.use_optical_flow:
            self.flow_extractor = OpticalFlowExtractor(device=self.device)
        else:
            self.flow_extractor = None

    @torch.no_grad()
    def predict_video(self, video: torch.Tensor) -> torch.Tensor:

        B, T, C, H, W = video.shape

        # Extract optical flow
        if self.flow_extractor is not None:
            video_255 = (video * 255.0).clamp(0, 255)
            flow = self.flow_extractor.extract_video_flow(video_255)
            flow = normalize_flow(flow)
        else:
            flow = torch.zeros(B, T - 1, 2, H, W, device=self.device)

        # Forward pass
        predictions = []
        self.model.reset_temporal_state()

        for t in range(T):
            app_frame = video[:, t]

            if t == 0:
                motion_frame = torch.zeros(B, 2, H, W, device=self.device)
                use_temporal = False
            else:
                motion_frame = flow[:, t - 1]
                use_temporal = True

            logits = self.model(app_frame, motion_frame, use_temporal=use_temporal)
            pred = logits.argmax(dim=1)  # [B, H, W]
            predictions.append(pred)

        predictions = torch.stack(predictions, dim=1)  # [B, T, H, W]

        return predictions

    def compute_metrics(self, pred: torch.Tensor, target: torch.Tensor,
                       num_classes: int) -> dict:

        metrics = {}

        # Dice score per class
        dice_scores = []
        for c in range(1, num_classes):  # Skip background
            pred_c = (pred == c).float()
            target_c = (target == c).float()

            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()

            if union > 0:
                dice = (2.0 * intersection) / union
                dice_scores.append(dice.item())
            else:
                # Class not present in prediction or target
                dice_scores.append(np.nan)

        metrics['dice_per_class'] = dice_scores
        # Use nanmean to ignore NaN values
        metrics['mean_dice'] = np.nanmean(dice_scores)

        # IoU per class
        iou_scores = []
        for c in range(1, num_classes):
            pred_c = (pred == c).float()
            target_c = (target == c).float()

            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum() - intersection

            if union > 0:
                iou = intersection / union
                iou_scores.append(iou.item())
            else:
                # Class not present in prediction or target
                iou_scores.append(np.nan)

        metrics['iou_per_class'] = iou_scores
        # Use nanmean to ignore NaN values
        metrics['mean_iou'] = np.nanmean(iou_scores)

        return metrics

    def evaluate_dataset(self, dataset, save_dir: str = None):

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        all_metrics = []

        pbar = tqdm(dataset, desc='Evaluating')

        for idx in pbar:
            batch = dataset[idx]

            # Get data
            video = batch['video'].unsqueeze(0).to(self.device)  # [1, T, 3, H, W]
            segmentation = batch['segmentation']  # [T, H, W]
            frame_mask = batch['frame_mask']  # [T]

            # Predict
            predictions = self.predict_video(video)  # [1, T, H, W]
            predictions = predictions.squeeze(0).cpu()  # [T, H, W]

            # Compute metrics on supervised frames
            for t in range(len(frame_mask)):
                if frame_mask[t] > 0:
                    pred_t = predictions[t]
                    target_t = segmentation[t]

                    metrics = self.compute_metrics(
                        pred_t, target_t, self.config.model.num_classes
                    )
                    all_metrics.append(metrics)

            # Save predictions
            if save_dir:
                filename = batch.get('filename', f'sample_{idx}')
                self._save_predictions(predictions, segmentation, save_dir, filename)

            # Update progress
            if all_metrics:
                avg_dice = np.mean([m['mean_dice'] for m in all_metrics])
                pbar.set_postfix({'dice': f'{avg_dice:.4f}'})

        # Aggregate metrics
        final_metrics = self._aggregate_metrics(all_metrics)

        # Print results
        print("\n" + "=" * 50)
        print("Evaluation Results")
        print("=" * 50)
        print(f"Mean Dice: {final_metrics['mean_dice']:.4f} ± {final_metrics['std_dice']:.4f}")
        print(f"Mean IoU: {final_metrics['mean_iou']:.4f} ± {final_metrics['std_iou']:.4f}")

        for c in range(len(final_metrics['dice_per_class'])):
            print(f"Class {c + 1} Dice: {final_metrics['dice_per_class'][c]:.4f}")

        # Save metrics
        if save_dir:
            metrics_path = os.path.join(save_dir, 'metrics.json')
            with open(metrics_path, 'w') as f:
                json.dump(final_metrics, f, indent=2)
            print(f"\nMetrics saved to {metrics_path}")

        return final_metrics

    def _aggregate_metrics(self, metrics_list: list) -> dict:
        """Aggregate metrics from multiple samples."""
        if not metrics_list:
            return {}

        # Aggregate Dice scores
        dice_scores = [m['mean_dice'] for m in metrics_list]
        iou_scores = [m['mean_iou'] for m in metrics_list]

        # Per-class metrics
        num_classes = len(metrics_list[0]['dice_per_class'])
        dice_per_class = []
        iou_per_class = []

        for c in range(num_classes):
            dice_c = [m['dice_per_class'][c] for m in metrics_list]
            iou_c = [m['iou_per_class'][c] for m in metrics_list]

            dice_per_class.append(np.mean(dice_c))
            iou_per_class.append(np.mean(iou_c))

        return {
            'mean_dice': np.mean(dice_scores),
            'std_dice': np.std(dice_scores),
            'mean_iou': np.mean(iou_scores),
            'std_iou': np.std(iou_scores),
            'dice_per_class': dice_per_class,
            'iou_per_class': iou_per_class
        }

    def _save_predictions(self, predictions: torch.Tensor, targets: torch.Tensor,
                         save_dir: str, filename: str):
        """Save prediction visualizations."""
        pred_dir = os.path.join(save_dir, 'predictions', filename)
        os.makedirs(pred_dir, exist_ok=True)

        # Color map for visualization
        colors = [
            [0, 0, 0],       # Background: black
            [255, 0, 0],     # LV cavity: red
            [0, 255, 0],     # LV myocardium: green
            [0, 0, 255]      # LA: blue
        ]

        for t in range(predictions.shape[0]):
            pred_t = predictions[t].numpy().astype(np.uint8)
            target_t = targets[t].numpy().astype(np.uint8)

            # Create colored masks
            pred_colored = np.zeros((*pred_t.shape, 3), dtype=np.uint8)
            target_colored = np.zeros((*target_t.shape, 3), dtype=np.uint8)

            for c in range(len(colors)):
                pred_colored[pred_t == c] = colors[c]
                target_colored[target_t == c] = colors[c]

            # Save
            cv2.imwrite(
                os.path.join(pred_dir, f'frame_{t:03d}_pred.png'),
                cv2.cvtColor(pred_colored, cv2.COLOR_RGB2BGR)
            )
            cv2.imwrite(
                os.path.join(pred_dir, f'frame_{t:03d}_gt.png'),
                cv2.cvtColor(target_colored, cv2.COLOR_RGB2BGR)
            )


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate DSA-Net')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='echonet',
                       choices=['echonet', 'camus'], help='Dataset to use')
    parser.add_argument('--split', type=str, default='test',
                       choices=['train', 'val', 'test'], help='Dataset split')
    parser.add_argument('--save_dir', type=str, default='./results',
                       help='Directory to save results')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')

    args = parser.parse_args()

    # Load config
    config = get_default_config()
    config.training.device = args.device

    # Create evaluator
    evaluator = Evaluator(config, args.checkpoint)

    # Load dataset
    if args.dataset == 'echonet':
        dataset = EchoNetDynamicDataset(
            config.data.echonet_path,
            split=args.split,
            image_size=config.data.image_size,
            num_frames=config.data.num_frames,
            transform=None,
            supervised_frames=config.training.supervised_frames
        )
    else:
        dataset = CAMUSDataset(
            config.data.camus_path,
            split='test' if args.split == 'test' else 'train',
            image_size=config.data.image_size,
            transform=None,
            supervised_frames=config.training.supervised_frames
        )

    # Evaluate
    evaluator.evaluate_dataset(dataset, save_dir=args.save_dir)


if __name__ == '__main__':
    main()
