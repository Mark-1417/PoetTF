from dataclasses import dataclass
from typing import Optional

import torch

from config import ModelConfig, TrainConfig


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Trainer:
    def __init__(self, model, train_loader, valid_loader, config: TrainConfig, device):
        self.model = model
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.config = config
        self.device = device
