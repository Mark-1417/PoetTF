import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

from .config import ModelConfig
from .data import PoetryDataset, PoetryRecord, Vocabulary, make_collate_fn
from .generation import generate_poem
from .model import CausalPoetryTransformer
from .trainer import language_model_loss


def main() -> None:
    records = [
        PoetryRecord("白日依山尽，黄河入海流。欲穷千里目，更上一层楼。", "WUJUE", ["登楼"]),
        PoetryRecord("床前明月光，疑是地上霜。举头望明月，低头思故乡。", "WUJUE", ["明月", "故乡"]),
        PoetryRecord(
            "松下[PLACEHOLDER]童子，言师采药去。只在此山中，云深[UNK]知处。",
            "WUJUE",
            ["山中"],
            quality_flag="has_placeholder",
        ),
    ]
    vocab = Vocabulary.build(records)
    dataset = PoetryDataset(records, vocab, 128)
    batch = make_collate_fn(vocab.pad_id)([dataset[0], dataset[1], dataset[2]])
    assert int(batch.eq(vocab.placeholder_id).sum()) == 1
    assert int(batch.eq(vocab.unk_id).sum()) == 1
    config = ModelConfig(len(vocab), vocab.pad_id, d_model=32, nhead=4, num_layers=1, dim_feedforward=64)
    model = CausalPoetryTransformer(config)
    logits = model(batch[:, :-1])
    loss = language_model_loss(
        logits, batch[:, 1:], {vocab.pad_id, vocab.placeholder_id}
    )
    loss.backward()
    assert logits.shape[:2] == batch[:, :-1].shape
    model.eval()
    left = batch[:1, :-1].clone()
    changed_future = left.clone()
    changed_future[:, -1] = vocab.unk_id
    with torch.no_grad():
        original_logits = model(left)
        changed_logits = model(changed_future)
    assert torch.allclose(
        original_logits[:, :-1], changed_logits[:, :-1], atol=1e-6
    ), "causal mask leaked a future token"
    poem = generate_poem(model, vocab, "WUJUE", ["明月"])
    assert poem.count("，") == 2 and poem.count("。") == 2
    acrostic = generate_poem(model, vocab, "WUJUE", acrostic="白黄欲更")
    lines = [line for line in __import__("re").split("[，。]", acrostic) if line]
    assert "".join(line[0] for line in lines) == "白黄欲更"
    print(f"smoke test passed: loss={float(loss.detach()):.4f}")
    print(poem)
    print(acrostic)


if __name__ == "__main__":
    main()
