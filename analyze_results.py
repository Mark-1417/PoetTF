import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd

try:
    import matplotlib.pyplot as plt
except Exception as exc:
    plt = None
    _matplotlib_error = exc
else:
    _matplotlib_error = None

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_SWEEP_ROOT = ROOT_DIR / 'runs' / 'transformer'
DEFAULT_COMPARE_ROOT = ROOT_DIR / 'runs'
DEFAULT_REPORT_ROOT = ROOT_DIR / 'analysis_reports'
DEFAULT_COMPARE_OUTPUT = DEFAULT_REPORT_ROOT / 'compare'
DEFAULT_SWEEP_OUTPUT = DEFAULT_REPORT_ROOT / 'sweep'
DEFAULT_CLASSIFY_OUTPUT = DEFAULT_REPORT_ROOT / 'classify'
DEFAULT_METRIC_COLUMNS = [
    'total_score',
    'format_score',
    'bigram_repeat',
    'char_repeat',
    'unique_word_rate',
    'rhyme_ok',
    'cangtou_acc',
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path):
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def write_json(path: Path, data) -> None:
    ensure_dir(path.parent)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_jsonl(path: Path) -> List[Dict]:
    with path.open('r', encoding='utf-8-sig') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def require_matplotlib() -> None:
    if plt is None:
        raise RuntimeError(f'matplotlib is required for plotting: {_matplotlib_error}')


def flatten_decode_config(config: Dict) -> Dict:
    flat = {}
    for key, value in config.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                flat[f'{key}_{sub_key}'] = sub_value
        else:
            flat[key] = value
    return flat


def load_sweep_records(sweep_dir: Path) -> pd.DataFrame:
    records = []
    for case_dir in sorted(sweep_dir.glob('case_*')):
        decode_path = case_dir / 'decode_config.json'
        eval_paths = list((ROOT_DIR / 'evaluation' / 'reports' / 'transformer').glob(f'{sweep_dir.parent.name}_sweep/{case_dir.name}/batch_eval.csv'))
        batch_eval_path = eval_paths[0] if eval_paths else None
        if not decode_path.exists() or batch_eval_path is None or not batch_eval_path.exists():
            continue
        decode_config = read_json(decode_path)
        df = load_csv(batch_eval_path)
        if df.empty:
            continue
        metrics = df.mean(numeric_only=True).to_dict()
        record = {
            'case_id': case_dir.name,
            'decode_config': json.dumps(decode_config, ensure_ascii=False),
        }
        record.update({key: metrics.get(key) for key in DEFAULT_METRIC_COLUMNS if key in metrics})
        record.update(flatten_decode_config(decode_config))
        records.append(record)
    return pd.DataFrame(records)


def plot_bar(df: pd.DataFrame, x: str, y: str, output: Path, title: str, rotate: int = 45) -> None:
    require_matplotlib()
    ensure_dir(output.parent)
    ordered = df.sort_values(by=y, ascending=True)
    use_horizontal = len(ordered) > 8 or ordered[x].astype(str).str.len().max() > 10
    if use_horizontal:
        plt.figure(figsize=(max(10, len(ordered) * 0.45), max(6, len(ordered) * 0.32)))
        plt.barh(ordered[x].astype(str), ordered[y], color='#4C72B0')
        plt.title(title)
        plt.xlabel(y)
        plt.ylabel(x)
        plt.tight_layout()
        plt.savefig(output, dpi=220)
        plt.close()
        return

    plt.figure(figsize=(max(10, len(ordered) * 0.4), 6))
    plt.bar(ordered[x].astype(str), ordered[y], color='#4C72B0')
    plt.title(title)
    plt.ylabel(y)
    plt.xticks(rotation=rotate, ha='right')
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def plot_multi_metric_bar(df: pd.DataFrame, metric_columns: List[str], output: Path, title: str) -> None:
    require_matplotlib()
    ensure_dir(output.parent)
    plt.figure(figsize=(max(10, len(df) * 0.45), 6))
    x = range(len(df))
    width = 0.8 / max(1, len(metric_columns))
    for index, metric in enumerate(metric_columns):
        plt.bar([position + index * width for position in x], df[metric], width=width, label=metric)
    plt.xticks([position + width * (len(metric_columns) - 1) / 2 for position in x], df['case_id'].astype(str), rotation=45, ha='right')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def plot_scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    output: Path,
    title: str,
    label_top_n: int = 10,
) -> None:
    require_matplotlib()
    ensure_dir(output.parent)
    plot_df = df.copy()
    if plot_df[x].nunique() <= 6:
        offsets = [(-0.0015, 0.0), (-0.001, 0.0006), (-0.0005, -0.0006), (0.0005, 0.0008), (0.001, -0.0008)]
        for idx, (row_index, row) in enumerate(plot_df.iterrows()):
            dx, _ = offsets[idx % len(offsets)]
            plot_df.at[row_index, x] = float(row[x]) + dx
    plt.figure(figsize=(9, 7))
    plt.scatter(plot_df[x], plot_df[y], s=55, alpha=0.82, color='#4C72B0')
    if 'total_score' in plot_df.columns:
        label_source = plot_df.sort_values(by='total_score', ascending=False).head(label_top_n)
    else:
        label_source = plot_df.head(label_top_n)
    for idx, (_, row) in enumerate(label_source.iterrows()):
        dx = 0.0006 if idx % 2 == 0 else -0.0006
        dy = 0.0003 if idx % 3 == 0 else -0.0003
        plt.annotate(str(row['case_id']), (row[x] + dx, row[y] + dy), fontsize=7, alpha=0.9)
    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.grid(True, linestyle='--', alpha=0.25)
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def plot_heatmap(df: pd.DataFrame, x: str, y: str, value: str, output: Path, title: str) -> None:
    require_matplotlib()
    ensure_dir(output.parent)
    pivot = df.pivot_table(index=y, columns=x, values=value, aggfunc='mean')
    plt.figure(figsize=(8.5, 6.5))
    plt.imshow(pivot.values, aspect='auto')
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha='right')
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.colorbar(label=value)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def plot_main_effects(df: pd.DataFrame, param: str, metric: str, output: Path, title: str) -> None:
    require_matplotlib()
    ensure_dir(output.parent)
    grouped = df.groupby(param)[metric].agg(['mean', 'std', 'count']).reset_index().sort_values(by=param)
    plt.figure(figsize=(8.5, 5.8))
    plt.errorbar(grouped[param].astype(str), grouped['mean'], yerr=grouped['std'].fillna(0), fmt='-o', capsize=4, linewidth=2, color='#4C72B0')
    plt.title(title)
    plt.xlabel(param)
    plt.ylabel(metric)
    plt.grid(True, linestyle='--', alpha=0.25)
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def plot_box_by_param(df: pd.DataFrame, param: str, metric: str, output: Path, title: str) -> None:
    require_matplotlib()
    ensure_dir(output.parent)
    grouped = [group[metric].dropna().values for _, group in df.groupby(param)]
    labels = [str(name) for name, _ in df.groupby(param)]
    if not grouped:
        return
    plt.figure(figsize=(max(8, len(grouped) * 0.8), 6))
    plt.boxplot(grouped, labels=labels, showmeans=True)
    plt.title(title)
    plt.xlabel(param)
    plt.ylabel(metric)
    plt.grid(True, axis='y', linestyle='--', alpha=0.25)
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def plot_pareto_tradeoff(df: pd.DataFrame, x: str, y: str, output: Path, title: str, label_top_n: int = 12) -> None:
    require_matplotlib()
    ensure_dir(output.parent)
    plt.figure(figsize=(8.5, 6.5))
    plt.scatter(df[x], df[y], s=55, alpha=0.78, color='#55A868')
    if {'case_id', 'total_score'}.issubset(df.columns):
        label_source = df.sort_values(by='total_score', ascending=False).head(label_top_n)
        for idx, (_, row) in enumerate(label_source.iterrows()):
            dx = 0.0004 if idx % 2 == 0 else -0.0004
            dy = 0.00025 if idx % 3 == 0 else -0.00025
            plt.annotate(str(row['case_id']), (row[x] + dx, row[y] + dy), fontsize=7, alpha=0.9)
    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.grid(True, linestyle='--', alpha=0.25)
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def plot_grouped_bar(df: pd.DataFrame, category: str, group: str, value: str, output: Path, title: str) -> None:
    require_matplotlib()
    ensure_dir(output.parent)
    pivot = df.pivot_table(index=category, columns=group, values=value, aggfunc='mean')
    if pivot.empty:
        return
    plt.figure(figsize=(max(10, len(pivot) * 1.2), 6))
    categories = list(pivot.index.astype(str))
    groups = list(pivot.columns.astype(str))
    x = range(len(categories))
    width = 0.8 / max(1, len(groups))
    for idx, grp in enumerate(groups):
        values = pivot[grp].values
        plt.bar([pos + idx * width for pos in x], values, width=width, label=grp)
    plt.xticks([pos + width * (len(groups) - 1) / 2 for pos in x], categories, rotation=45, ha='right')
    plt.title(title)
    plt.ylabel(value)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def plot_grouped_line(df: pd.DataFrame, category: str, group: str, value: str, output: Path, title: str) -> None:
    require_matplotlib()
    ensure_dir(output.parent)
    pivot = df.pivot_table(index=category, columns=group, values=value, aggfunc='mean')
    if pivot.empty:
        return
    plt.figure(figsize=(max(10, len(pivot) * 1.2), 6))
    for column in pivot.columns:
        plt.plot(pivot.index.astype(str), pivot[column], marker='o', linewidth=2, label=str(column))
    plt.title(title)
    plt.xlabel(category)
    plt.ylabel(value)
    plt.grid(True, linestyle='--', alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def plot_failure_types(df: pd.DataFrame, model_col: str, output: Path, title: str) -> None:
    require_matplotlib()
    ensure_dir(output.parent)
    failure_cols = [col for col in ['train_exact_copy', 'format_score', 'bigram_repeat', 'char_repeat', 'rhyme_ok', 'cangtou_acc'] if col in df.columns]
    if not failure_cols:
        return
    stats = []
    for model, group in df.groupby(model_col):
        row = {'model': model}
        row['copy_fail'] = float((group.get('train_exact_copy', 0) == 1).mean()) if 'train_exact_copy' in group.columns else 0.0
        row['format_fail'] = float((group['format_score'] < 0.8).mean()) if 'format_score' in group.columns else 0.0
        row['repeat_fail'] = float((group[['char_repeat', 'bigram_repeat']].max(axis=1) > 0.2).mean()) if {'char_repeat', 'bigram_repeat'}.issubset(group.columns) else 0.0
        row['rhyme_fail'] = float((group['rhyme_ok'] == 0).mean()) if 'rhyme_ok' in group.columns else 0.0
        row['cangtou_fail'] = float((group['cangtou_acc'] < 1.0).mean()) if 'cangtou_acc' in group.columns else 0.0
        stats.append(row)
    plot_df = pd.DataFrame(stats)
    if plot_df.empty:
        return
    plt.figure(figsize=(max(10, len(plot_df) * 1.2), 6))
    x = range(len(plot_df))
    cols = [col for col in ['copy_fail', 'format_fail', 'repeat_fail', 'rhyme_fail', 'cangtou_fail'] if col in plot_df.columns]
    width = 0.8 / max(1, len(cols))
    for idx, col in enumerate(cols):
        plt.bar([pos + idx * width for pos in x], plot_df[col], width=width, label=col)
    plt.xticks([pos + width * (len(cols) - 1) / 2 for pos in x], plot_df['model'].astype(str), rotation=20, ha='right')
    plt.title(title)
    plt.ylabel('ratio')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def aggregate_metric_frame(csv_paths: Iterable[Path], model_name: str) -> pd.DataFrame:
    frames = []
    for csv_path in csv_paths:
        df = load_csv(csv_path)
        if df.empty:
            continue
        numeric = df.mean(numeric_only=True).to_dict()
        row = {'model': model_name, 'source': str(csv_path)}
        for metric in DEFAULT_METRIC_COLUMNS:
            if metric in numeric:
                row[metric] = numeric[metric]
        if 'genre' in df.columns:
            row['genre'] = df['genre'].mode().iloc[0]
        frames.append(row)
    return pd.DataFrame(frames)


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
    if rhyme_ok == 0 and str(row.get('genre', '')).endswith('lvshi'):
        return 'normal'
    if format_score >= thresholds['success_format_min'] and repeat_score <= thresholds['success_repeat_max']:
        return 'success'
    return 'normal'


def split_samples(records: List[Dict], labels: List[str]) -> Dict[str, List[Dict]]:
    buckets = {'success': [], 'normal': [], 'failure': []}
    for record, label in zip(records, labels):
        buckets.setdefault(label, []).append(record)
    return buckets


def build_sweep_summary(sweep_root: Path, output_dir: Path) -> None:
    ensure_dir(output_dir)
    sweep_rows = []
    for run_dir in sorted(sweep_root.glob('*')):
        if not run_dir.is_dir():
            continue
        summary_path = run_dir / 'sweep_summary.csv'
        if summary_path.exists():
            df = load_csv(summary_path)
            if not df.empty:
                for _, row in df.iterrows():
                    record = row.to_dict()
                    record['run_name'] = run_dir.name
                    sweep_rows.append(record)
            continue

        sweep_dir = run_dir / 'sweep'
        if not sweep_dir.exists():
            continue
        report_root = ROOT_DIR / 'evaluation' / 'reports' / 'transformer' / f'{run_dir.name}_sweep'
        for case_dir in sorted(sweep_dir.glob('case_*')):
            decode_path = case_dir / 'decode_config.json'
            batch_eval_path = report_root / case_dir.name / 'batch_eval.csv'
            if not decode_path.exists() or not batch_eval_path.exists():
                continue
            df = load_csv(batch_eval_path)
            if df.empty:
                continue
            decode_config = read_json(decode_path)
            row = {'run_name': run_dir.name, 'case_id': case_dir.name}
            row.update(decode_config)
            row.update(df.mean(numeric_only=True).to_dict())
            sweep_rows.append(row)
    summary = pd.DataFrame(sweep_rows)
    if not summary.empty and 'case_id' not in summary.columns and 'sweep_id' in summary.columns:
        summary['case_id'] = summary['sweep_id']
    summary_path = output_dir / 'sweep_summary.csv'
    summary.to_csv(summary_path, index=False, encoding='utf-8-sig')
    write_json(output_dir / 'sweep_summary.json', summary.to_dict(orient='records'))

    if summary.empty:
        return

    summary_sorted = summary.sort_values(by='total_score', ascending=False) if 'total_score' in summary.columns else summary.copy()
    if 'total_score' in summary_sorted.columns:
        plot_bar(summary_sorted.head(20), 'case_id', 'total_score', output_dir / 'plots' / 'total_score_bar.png', 'Sweep total_score top cases')
        if {'temperature', 'top_p', 'total_score'}.issubset(summary.columns):
            plot_scatter(summary, 'temperature', 'total_score', output_dir / 'plots' / 'temperature_vs_total_score.png', 'Temperature vs total_score', label_top_n=8)
            plot_scatter(summary, 'top_p', 'total_score', output_dir / 'plots' / 'top_p_vs_total_score.png', 'Top-p vs total_score', label_top_n=8)
            if {'temperature', 'top_p'}.issubset(summary.columns):
                plot_heatmap(summary, 'temperature', 'top_p', 'total_score', output_dir / 'plots' / 'heatmap_temperature_top_p.png', 'Temperature/Top-p total_score heatmap')
        metric_cols = [col for col in ['format_score', 'bigram_repeat', 'char_repeat', 'unique_word_rate', 'rhyme_ok', 'cangtou_acc'] if col in summary.columns]
        if metric_cols:
            plot_multi_metric_bar(summary_sorted.head(min(10, len(summary_sorted))), metric_cols[:4], output_dir / 'plots' / 'metric_bar.png', 'Top sweep cases metrics')

        param_candidates = [
            ('temperature', 'total_score'),
            ('top_p', 'total_score'),
            ('top_k', 'total_score'),
            ('num_beams', 'total_score'),
            ('repetition_penalty', 'total_score'),
        ]
        for param, metric in param_candidates:
            if param in summary.columns and metric in summary.columns:
                plot_main_effects(summary, param, metric, output_dir / 'plots' / f'main_effect_{param}.png', f'Main effect: {param} -> {metric}')
                plot_box_by_param(summary, param, metric, output_dir / 'plots' / f'box_{param}.png', f'Distribution by {param}')

        heatmap_candidates = [
            ('temperature', 'top_p'),
            ('temperature', 'top_k'),
            ('top_k', 'top_p'),
            ('temperature', 'repetition_penalty'),
        ]
        for left, right in heatmap_candidates:
            if {left, right, 'total_score'}.issubset(summary.columns):
                plot_heatmap(summary, left, right, 'total_score', output_dir / 'plots' / f'heatmap_{left}_{right}.png', f'{left}/{right} heatmap')

        if {'char_repeat', 'total_score'}.issubset(summary.columns):
            plot_pareto_tradeoff(summary, 'char_repeat', 'total_score', output_dir / 'plots' / 'pareto_char_repeat_total_score.png', 'Tradeoff: char_repeat vs total_score', label_top_n=10)
        if {'bigram_repeat', 'total_score'}.issubset(summary.columns):
            plot_pareto_tradeoff(summary, 'bigram_repeat', 'total_score', output_dir / 'plots' / 'pareto_bigram_repeat_total_score.png', 'Tradeoff: bigram_repeat vs total_score', label_top_n=10)


def build_compare_summary(compare_root: Path, output_dir: Path) -> None:
    ensure_dir(output_dir)
    compare_rows = []
    for model_dir in sorted(compare_root.iterdir()):
        if not model_dir.is_dir():
            continue
        for report_dir in sorted((ROOT_DIR / 'evaluation' / 'reports' / model_dir.name).glob('*')):
            if not report_dir.is_dir():
                continue
            csv_path = report_dir / 'batch_eval.csv'
            if not csv_path.exists():
                continue
            df = load_csv(csv_path)
            if df.empty:
                continue
            row = {'model': model_dir.name, 'report': report_dir.name}
            row.update(df.mean(numeric_only=True).to_dict())
            if 'genre' in df.columns:
                row['genre'] = df['genre'].mode().iloc[0]
            compare_rows.append(row)
    summary = pd.DataFrame(compare_rows)
    if not summary.empty and 'case_id' not in summary.columns:
        summary['case_id'] = summary.get('report', summary.index.astype(str))
    summary_path = output_dir / 'compare_summary.csv'
    summary.to_csv(summary_path, index=False, encoding='utf-8-sig')
    write_json(output_dir / 'compare_summary.json', summary.to_dict(orient='records'))

    if summary.empty:
        return

    if 'total_score' in summary.columns:
        plot_bar(summary, 'model', 'total_score', output_dir / 'plots' / 'model_total_score.png', 'Model comparison: total_score')
    metric_cols = [col for col in ['format_score', 'bigram_repeat', 'char_repeat', 'unique_word_rate', 'rhyme_ok', 'cangtou_acc'] if col in summary.columns]
    if metric_cols:
        plot_multi_metric_bar(summary, metric_cols[:4], output_dir / 'plots' / 'model_metrics.png', 'Model comparison metrics')
        if {'model', 'total_score'}.issubset(summary.columns):
            plot_grouped_line(summary, 'report', 'model', 'total_score', output_dir / 'plots' / 'model_trend_by_report.png', 'Model trend by report')

    if {'model', 'genre', 'total_score'}.issubset(summary.columns):
        plot_grouped_bar(summary, 'genre', 'model', 'total_score', output_dir / 'plots' / 'genre_compare.png', 'Genre comparison total_score')
        plot_grouped_bar(summary, 'genre', 'model', 'format_score', output_dir / 'plots' / 'genre_format_score.png', 'Genre comparison format_score')
        plot_grouped_bar(summary, 'genre', 'model', 'bigram_repeat', output_dir / 'plots' / 'genre_bigram_repeat.png', 'Genre comparison bigram_repeat')
        plot_grouped_bar(summary, 'genre', 'model', 'char_repeat', output_dir / 'plots' / 'genre_char_repeat.png', 'Genre comparison char_repeat')
        plot_grouped_line(summary, 'genre', 'model', 'total_score', output_dir / 'plots' / 'genre_compare_line.png', 'Genre comparison total_score (line)')

    if 'model' in summary.columns:
        plot_failure_types(summary, 'model', output_dir / 'plots' / 'failure_types.png', 'Failure type ratios by model')


def build_classify_summary(batch_eval_path: Path, generated_jsonl_path: Path, output_dir: Path, thresholds: Dict[str, float]) -> None:
    ensure_dir(output_dir)
    if not batch_eval_path.exists():
        raise FileNotFoundError(batch_eval_path)
    if not generated_jsonl_path.exists():
        raise FileNotFoundError(generated_jsonl_path)

    df = load_csv(batch_eval_path)
    records = load_jsonl(generated_jsonl_path)
    if len(df) != len(records):
        raise ValueError(f'batch_eval rows ({len(df)}) and generated samples ({len(records)}) do not match')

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
        'source_generated_jsonl': str(generated_jsonl_path),
        'thresholds': thresholds,
        'counts': {name: len(items) for name, items in buckets.items()},
        'labels': labels,
    }
    write_json(output_dir / 'sample_classification.json', summary)

    preview_lines = ['# 样本分档预览', '']
    for bucket_name in ['success', 'normal', 'failure']:
        preview_lines.append(f'## {bucket_name}')
        for record in buckets[bucket_name][:3]:
            preview_lines.append(
                f"- {record.get('id')} | {record.get('genre')} | {record.get('prompt')} | {record.get('poem')}"
            )
        preview_lines.append('')
    (output_dir / 'sample_preview.md').write_text('\n'.join(preview_lines) + '\n', encoding='utf-8')

    counts_df = pd.DataFrame([
        {'bucket': name, 'count': len(items)} for name, items in buckets.items()
    ])
    if not counts_df.empty:
        plot_bar(counts_df, 'bucket', 'count', output_dir / 'plots' / 'bucket_counts.png', 'Sample bucket counts', rotate=0)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Analyze sweep runs and model comparison reports')
    parser.add_argument('--mode', choices=['sweep', 'compare', 'classify'], required=True)
    parser.add_argument('--sweep-root', default=str(DEFAULT_SWEEP_ROOT))
    parser.add_argument('--compare-root', default=str(DEFAULT_COMPARE_ROOT))
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--batch-eval', default=None)
    parser.add_argument('--generated-jsonl', default=None)
    parser.add_argument('--format-min', type=float, default=0.8)
    parser.add_argument('--repeat-max', type=float, default=0.2)
    parser.add_argument('--keyword-min', type=float, default=0.3)
    parser.add_argument('--cangtou-min', type=float, default=1.0)
    parser.add_argument('--success-format-min', type=float, default=0.95)
    parser.add_argument('--success-repeat-max', type=float, default=0.1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.mode == 'sweep':
        sweep_root = Path(args.sweep_root)
        output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_SWEEP_OUTPUT
        build_sweep_summary(sweep_root, output_dir)
        print(f'sweep analysis saved to {output_dir}')
    elif args.mode == 'compare':
        compare_root = Path(args.compare_root)
        output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_COMPARE_OUTPUT
        build_compare_summary(compare_root, output_dir)
        print(f'compare analysis saved to {output_dir}')
    elif args.mode == 'classify':
        if not args.batch_eval or not args.generated_jsonl:
            raise ValueError('--batch-eval and --generated-jsonl are required for classify mode')
        output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_CLASSIFY_OUTPUT
        thresholds = {
            'format_min': args.format_min,
            'repeat_max': args.repeat_max,
            'keyword_min': args.keyword_min,
            'cangtou_min': args.cangtou_min,
            'success_format_min': args.success_format_min,
            'success_repeat_max': args.success_repeat_max,
        }
        build_classify_summary(Path(args.batch_eval), Path(args.generated_jsonl), output_dir, thresholds)
        print(f'classify analysis saved to {output_dir}')


if __name__ == '__main__':
    main()
