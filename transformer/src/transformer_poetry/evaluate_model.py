import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import ModelConfig
from .data import PoetryDataset, Vocabulary, filter_records, load_records, make_collate_fn
from .model import CausalPoetryTransformer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate test loss and perplexity")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--test-data", required=True)
    parser.add_argument("--output", default="test_metrics.json")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--genres", nargs="+", default=["WUJUE", "QIJUE", "WULV", "QILV"]
    )
    parser.add_argument(
        "--quality-flags", nargs="+", default=["clean", "has_placeholder"]
    )
    parser.add_argument("--include-low-confidence", action="store_true")
    parser.add_argument("--ignore-unk-target", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_config = ModelConfig(**checkpoint["model_config"])
    vocab = Vocabulary.load(args.vocab)
    model = CausalPoetryTransformer(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    records = filter_records(
        load_records(args.test_data, split="test"),
        genres=args.genres,
        quality_flags=args.quality_flags,
        high_confidence_only=not args.include_low_confidence,
    )
    dataset = PoetryDataset(records, vocab, model_config.max_seq_len)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(vocab.pad_id),
    )
    ignored = {vocab.pad_id, vocab.placeholder_id}
    if args.ignore_unk_target:
        ignored.add(vocab.unk_id)
    negative_log_likelihood = 0.0
    active_token_count = 0
    batch_count = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            input_ids, targets = batch[:, :-1], batch[:, 1:]
            logits = model(input_ids, input_ids.eq(vocab.pad_id))
            flat_logits = logits.reshape(-1, logits.size(-1))
            flat_targets = targets.reshape(-1)
            active = torch.ones_like(flat_targets, dtype=torch.bool)
            for token_id in ignored:
                active &= flat_targets.ne(token_id)
            if torch.any(active):
                negative_log_likelihood += float(
                    F.cross_entropy(
                        flat_logits[active], flat_targets[active], reduction="sum"
                    )
                )
                active_token_count += int(active.sum())
            batch_count += 1
    test_loss = negative_log_likelihood / max(1, active_token_count)
    metrics = {
        "test_loss": test_loss,
        "perplexity": math.exp(min(test_loss, 50.0)),
        "records_loaded": len(records),
        "records_evaluated": len(dataset),
        "batches": batch_count,
        "active_tokens": active_token_count,
        "device": str(device),
        "checkpoint": args.checkpoint,
        "genres": args.genres,
        "quality_flags": args.quality_flags,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
