import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = ROOT_DIR / 'reports' / 'samples'


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open('r', encoding='utf-8-sig') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def classify_row(row: pd.Series, thresholds: Dict[str, float]) -> str:
    format_score = float(row.get('format_score', 0.0) or 0.0)
    repeat_score = max(float(row.get('char_repeat', 0.0) or 0.0), float(row.get('bigram_repeat', 0.0) or 0.0))
    keyword_coverage = float(row.get('keyword_coverage', 0.0) or 0.0)
    train_exact_copy = int(row.get('train_exact_copy', 0) or 0)
    cangtou_acc = float(row.get('cangtou_acc', 0.0) or 0.0)
    rhyme_ok = int(row.get('rhyme_ok', 0) or 0)

    if train_exact_copy == 1:
        return 'failure'
    if format_score < thresholds['format_min']:
        return 'failure'
    if repeat_score > thresholds['repeat_max']:
        return 'failure'
    if row.get('mode') == 'cangtou' and cangtou_acc < thresholds['cangtou_min']:
        return 'failure'
    if row.get('mode') == 'normal' and keyword_coverage < thresholds['keyword_min']:
        return 'normal'
    if rhyme_ok == 0 and row.get('genre', '').endswith('lvshi'):
        return 'normal'
    if format_score >= thresholds['success_format_min'] and repeat_score <= thresholds['success_repeat_max']:
        return 'success'
    return 'normal'


def split_samples(records: List[Dict[str, Any]], labels: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    buckets = {'success': [], 'normal': [], 'failure': []}
    for record, label in zip(records, labels):
        buckets[label].append(record)
    return buckets


def main() -> None:
    parser = argparse.ArgumentParser(description='Classify generated poems into success/normal/failure buckets')
    parser.add_argument('--batch-eval', required=True, help='Path to batch_eval.csv')
    parser.add_argument('--generated-jsonl', required=True, help='Path to generated_samples.jsonl')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--format-min', type=float, default=0.8)
    parser.add_argument('--repeat-max', type=float, default=0.2)
    parser.add_argument('--keyword-min', type=float, default=0.3)
    parser.add_argument('--cangtou-min', type=float, default=1.0)
    parser.add_argument('--success-format-min', type=float, default=0.95)
    parser.add_argument('--success-repeat-max', type=float, default=0.1)
    args = parser.parse_args()

    batch_eval_path = Path(args.batch_eval)
    generated_path = Path(args.generated_jsonl)
    if not batch_eval_path.exists():
        raise FileNotFoundError(batch_eval_path)
    if not generated_path.exists():
        raise FileNotFoundError(generated_path)

    output_dir = Path(args.output_dir) if args.output_dir else batch_eval_path.parent / 'sample_buckets'
    ensure_dir(output_dir)

    df = load_csv(batch_eval_path)
    records = load_jsonl(generated_path)
    if len(df) != len(records):
        raise ValueError(f'batch_eval rows ({len(df)}) and generated samples ({len(records)}) do not match')

    thresholds = {
        'format_min': args.format_min,
        'repeat_max': args.repeat_max,
        'keyword_min': args.keyword_min,
        'cangtou_min': args.cangtou_min,
        'success_format_min': args.success_format_min,
        'success_repeat_max': args.success_repeat_max,
    }

    labels: List[str] = []
    for _, row in df.iterrows():
        labels.append(classify_row(row, thresholds))

    buckets = split_samples(records, labels)
    for bucket_name, bucket_records in buckets.items():
        bucket_path = output_dir / f'{bucket_name}.jsonl'
        with bucket_path.open('w', encoding='utf-8') as handle:
            for record in bucket_records:
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')

    summary = {
        'source_batch_eval': str(batch_eval_path),
        'source_generated_jsonl': str(generated_path),
        'thresholds': thresholds,
        'counts': {name: len(items) for name, items in buckets.items()},
        'labels': labels,
    }
    with (output_dir / 'sample_classification.json').open('w', encoding='utf-8') as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    preview_lines = ['# 样本分档预览', '']
    for bucket_name in ['success', 'normal', 'failure']:
        preview_lines.append(f'## {bucket_name}')
        for record in buckets[bucket_name][:3]:
            preview_lines.append(f"- {record.get('id')} | {record.get('genre')} | {record.get('prompt')} | {record.get('poem')}")
        preview_lines.append('')
    (output_dir / 'sample_preview.md').write_text('\n'.join(preview_lines) + '\n', encoding='utf-8')

    print(f'saved classified samples to {output_dir}')


if __name__ == '__main__':
    main()
