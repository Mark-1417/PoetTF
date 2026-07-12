import argparse
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import torch
from torch.utils.data import DataLoader

from .config import ModelConfig, TrainConfig
from .data import (
    PoetryDataset,
    Vocabulary,
    deterministic_split,
    filter_records,
    load_records,
    make_collate_fn,
)
from .model import CausalPoetryTransformer
from .trainer import Trainer, set_seed

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = ROOT_DIR / 'runs' / 'transformer'
DEFAULT_DATA_DIR = ROOT_DIR / 'data' / 'processed'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train causal Transformer poetry model')
    parser.add_argument('--train-data', default=str(DEFAULT_DATA_DIR / 'train.jsonl'))
    parser.add_argument('--valid-data', default=str(DEFAULT_DATA_DIR / 'valid.jsonl'))
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--run-name', default=None)
    parser.add_argument('--max-seq-len', type=int, default=128)
    parser.add_argument('--min-frequency', type=int, default=1)
    parser.add_argument('--genres', nargs='+', default=['WUJUE', 'QIJUE', 'WULV', 'QILV'])
    parser.add_argument('--quality-flags', nargs='+', default=['clean', 'has_placeholder'])
    parser.add_argument('--include-low-confidence', action='store_true')
    parser.add_argument('--d-model', type=int, default=128)
    parser.add_argument('--nhead', type=int, default=4)
    parser.add_argument('--num-layers', type=int, default=2)
    parser.add_argument('--ffn-dim', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--min-delta', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--ignore-unk-target', action='store_true')
    return parser.parse_args()


def resolve_output_dir(args) -> Path:
    if args.output_dir:
        return Path(args.output_dir)
    run_name = args.run_name or datetime.now().strftime('%Y%m%d_%H%M%S')
    return DEFAULT_RUNS_DIR / run_name


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    (output_dir / 'logs').mkdir(parents=True, exist_ok=True)
    (output_dir / 'samples').mkdir(parents=True, exist_ok=True)

    train_records = load_records(args.train_data, split='train')
    train_records = filter_records(
        train_records,
        genres=args.genres,
        quality_flags=args.quality_flags,
        high_confidence_only=not args.include_low_confidence,
    )
    if args.valid_data and Path(args.valid_data).exists():
        valid_records = load_records(args.valid_data, split='valid')
        valid_records = filter_records(
            valid_records,
            genres=args.genres,
            quality_flags=args.quality_flags,
            high_confidence_only=not args.include_low_confidence,
        )
    else:
        train_records, valid_records, _ = deterministic_split(train_records, args.seed)
    vocab = Vocabulary.build(train_records, args.min_frequency)
    vocab.save(str(output_dir / 'vocab.json'))
    train_dataset = PoetryDataset(train_records, vocab, args.max_seq_len)
    valid_dataset = PoetryDataset(valid_records, vocab, args.max_seq_len)
    collate_fn = make_collate_fn(vocab.pad_id)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    model_config = ModelConfig(
        vocab_size=len(vocab),
        pad_id=vocab.pad_id,
        max_seq_len=args.max_seq_len,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.ffn_dim,
        dropout=args.dropout,
    )
    train_config = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        min_delta=args.min_delta,
        seed=args.seed,
    )
    with (output_dir / 'model_config.json').open('w', encoding='utf-8') as handle:
        json.dump(model_config.to_dict(), handle, ensure_ascii=False, indent=2)
    with (output_dir / 'train_config.json').open('w', encoding='utf-8') as handle:
        json.dump(train_config.to_dict(), handle, ensure_ascii=False, indent=2)
    with (output_dir / 'run_config.json').open('w', encoding='utf-8') as handle:
        json.dump(vars(args), handle, ensure_ascii=False, indent=2)
    model = CausalPoetryTransformer(model_config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ignored = {vocab.pad_id, vocab.placeholder_id}
    if args.ignore_unk_target:
        ignored.add(vocab.unk_id)
    print(f'train={len(train_dataset)} valid={len(valid_dataset)} vocab={len(vocab)} device={device}')
    trainer = Trainer(model, model_config, train_config, device, str(output_dir), ignored)
    trainer.train(train_loader, valid_loader)


if __name__ == '__main__':
    main()
