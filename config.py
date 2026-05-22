import os
from dataclasses import dataclass, field
from typing import List

@dataclass
class Config:
    data_roots: List[str] = field(default_factory=lambda: ['data/2CH', 'data/4CH'])

    image_size: tuple = (256, 256)
    max_frames_length: int = 10

    # 训练超参数 (完全对齐论文细节)
    batch_size: int =2
    num_epochs: int = 6
    lr: float = 1e-4
    gamma: float = 0.95
    weight_decay: float = 1e-6
    num_flow_updates: int = 1

    alpha: float = 0.85
    lambda_mse: float = 5.0

    save_dir: str = './checkpoints'

    def __post_init__(self):
        os.makedirs(self.save_dir, exist_ok=True)
        # 为可视化预测图专门创建一个文件夹
        os.makedirs(os.path.join(self.save_dir, 'visualizations'), exist_ok=True)

def get_default_config():
    return Config()