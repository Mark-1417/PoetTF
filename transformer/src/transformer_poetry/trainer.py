import json
import math
import random
from pathlib import Path
from typing import Dict, Iterable, Optional, Set

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from .config import ModelConfig, TrainConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def language_model_loss(
    logits: torch.Tensor, targets: torch.Tensor, ignored_target_ids: Set[int]
) -> torch.Tensor:
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    active = torch.ones_like(flat_targets, dtype=torch.bool)
    for token_id in ignored_target_ids:
        active &= flat_targets.ne(token_id)
    if not torch.any(active):
        return flat_logits.sum() * 0.0
    return F.cross_entropy(flat_logits[active], flat_targets[active])


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        model_config: ModelConfig,
        train_config: TrainConfig,
        device: torch.device,
        output_dir: str,
        ignored_target_ids: Set[int],
    ):
        self.model = model.to(device)
        self.model_config = model_config
        self.train_config = train_config
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ignored_target_ids = ignored_target_ids
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=train_config.learning_rate,
            weight_decay=train_config.weight_decay,
        )

    def _step(self, batch: torch.Tensor, training: bool) -> torch.Tensor:
        batch = batch.to(self.device)
        input_ids, targets = batch[:, :-1], batch[:, 1:]
        logits = self.model(input_ids, input_ids.eq(self.model_config.pad_id))
        loss = language_model_loss(logits, targets, self.ignored_target_ids)
        if training:
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(self.model.parameters(), self.train_config.grad_clip)
            self.optimizer.step()
        return loss.detach()

    def evaluate(self, loader: Iterable[torch.Tensor]) -> float:
        self.model.eval()
        losses = []
        with torch.no_grad():
            for batch in loader:
                losses.append(float(self._step(batch, training=False)))
        return sum(losses) / max(1, len(losses))

    def save_checkpoint(self, name: str, epoch: int, metrics: Dict[str, float]) -> None:
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "model_config": self.model_config.to_dict(),
                "train_config": self.train_config.to_dict(),
                "epoch": epoch,
                "metrics": metrics,
            },
            self.output_dir / name,
        )

    def train(self, train_loader, valid_loader=None) -> Dict[str, object]:
        best_valid = math.inf
        bad_epochs = 0
        history = []
        for epoch in range(1, self.train_config.epochs + 1):
            self.model.train()
            losses = []
            for step, batch in enumerate(train_loader, 1):
                loss = float(self._step(batch, training=True))
                losses.append(loss)
                if step % self.train_config.log_every == 0:
                    print(f"epoch={epoch} step={step} train_loss={loss:.4f}")
            train_loss = sum(losses) / max(1, len(losses))
            valid_loss = (
                self.evaluate(valid_loader) if valid_loader is not None else train_loss
            )
            metrics = {"train_loss": train_loss, "valid_loss": valid_loss}
            history.append({"epoch": epoch, **metrics})
            print(
                f"epoch={epoch} train_loss={train_loss:.4f} "
                f"valid_loss={valid_loss:.4f}"
            )
            self.save_checkpoint("latest.pt", epoch, metrics)
            improved = valid_loss < (best_valid - self.train_config.min_delta)
            if improved:
                best_valid = valid_loss
                bad_epochs = 0
                self.save_checkpoint("best.pt", epoch, metrics)
            else:
                bad_epochs += 1
                if bad_epochs >= self.train_config.patience:
                    print(f"early stopping: no improvement for {self.train_config.patience} epochs")
                    break
        result = {"best_valid_loss": best_valid, "history": history}
        with (self.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        return result
