import torch
from torch.utils.data import Dataset, DataLoader
import os
import glob
import numpy as np
from PIL import Image
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode

class RAFTFinetuneDataset(Dataset):
    def __init__(self, root_dirs, img_size=(256, 256), max_frames=20):
        self.max_frames = max_frames
        self.transform_img = T.Compose([
            T.Resize(img_size, antialias=True, interpolation=InterpolationMode.BILINEAR),
            T.ToTensor()
        ])
        # Mask必须用 NEAREST 插值，防止多分类的整数标签被插值成小数
        self.transform_mask = T.Compose([
            T.Resize(img_size, antialias=True, interpolation=InterpolationMode.NEAREST),
        ])
        self.samples = []

        for r_dir in root_dirs:
            frames_base = os.path.join(r_dir, 'frames')
            masks_base = os.path.join(r_dir, 'masks')

            # 提取切片名称，例如从 "data/2CH/test" 中提取出 "2CH"
            path_parts = os.path.normpath(r_dir).split(os.sep)
            view_name = path_parts[-2] if len(path_parts) >= 2 else "Unknown"

            if os.path.exists(frames_base):
                for patient_id in sorted(os.listdir(frames_base)):
                    self.samples.append({
                        'frames_dir': os.path.join(frames_base, patient_id),
                        'masks_dir': os.path.join(masks_base, patient_id),
                        # 组合成独立的名字，例如：2CH_patient0027
                        'name': f"{view_name}_{patient_id}"
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frames_dir = self.samples[idx]['frames_dir']
        masks_dir = self.samples[idx]['masks_dir']
        video_name = self.samples[idx]['name']

        frame_paths = sorted(glob.glob(os.path.join(frames_dir, '*.jpg')))

        if len(frame_paths) > self.max_frames:
            indices = np.linspace(0, len(frame_paths) - 1, self.max_frames, dtype=int)
            frame_paths = [frame_paths[i] for i in indices]

        frames = []
        masks = []

        for p in frame_paths:
            img = Image.open(p).convert('RGB')
            frames.append(self.transform_img(img))

            mask_filename = os.path.basename(p).replace('.jpg', '.png')
            mask_path = os.path.join(masks_dir, mask_filename)

            if os.path.exists(mask_path):
                mask = Image.open(mask_path).convert('P')
                mask = self.transform_mask(mask)
                mask = torch.from_numpy(np.array(mask, dtype=np.int64))
            else:
                mask = torch.zeros(frames[-1].shape[1:], dtype=torch.int64)
            masks.append(mask)

        video = torch.stack(frames, dim=0)  # [T, 3, H, W]
        G_1 = masks[0]  # [H, W] int64
        G_T = masks[-1]  # [H, W] int64

        return {
            'video': video,
            'G_1': G_1,
            'G_T': G_T,
            'name': video_name  # 返回提取的文件名
        }

def create_raft_dataloaders(config):

    train_dirs = [os.path.join(root, 'train') for root in config.data_roots]
    val_dirs = [os.path.join(root, 'val') for root in config.data_roots]

    train_dataset = RAFTFinetuneDataset(train_dirs, config.image_size, config.max_frames_length)
    val_dataset = RAFTFinetuneDataset(val_dirs, config.image_size, config.max_frames_length)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4)
    return train_loader, val_loader

def get_test_dataloader(config):

    test_dirs = [os.path.join(root, 'test') for root in config.data_roots]
    test_dataset = RAFTFinetuneDataset(test_dirs, config.image_size, config.max_frames_length)

    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4)
    return test_loader