from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class ModelConfig:
    vocab_size: int
    pad_id: int
    max_seq_len: int = 128
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 512
    dropout: float = 0.1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainConfig:
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    seed: int = 123
    num_workers: int = 0
    log_every: int = 50
    patience: int = 3
    min_delta: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
