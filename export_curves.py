import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import torch

plt.rcParams['font.family'] = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_REPORTS_DIR = ROOT_DIR / 'reports' / 'training'


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open('r', encoding='utf-8-sig') as handle:
        return json.load(handle)


def save_json(path: Path, data: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def count_parameters(checkpoint_path: Path) -> Dict[str, int]:
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model_state = checkpoint.get('model_state') or checkpoint.get('state_dict')
    if model_state is None:
        return {'total_parameters': -1, 'trainable_parameters': -1}
    total_parameters = 0
    for tensor in model_state.values():
        if torch.is_tensor(tensor):
            total_parameters += int(tensor.numel())
    return {'total_parameters': total_parameters, 'trainable_parameters': total_parameters}


def plot_curves(history: List[Dict[str, Any]], output_dir: Path) -> Dict[str, str]:
    if not history:
        return {}
    df = pd.DataFrame(history)
    paths: Dict[str, str] = {}

    if {'epoch', 'train_loss', 'valid_loss'}.issubset(df.columns):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df['epoch'], df['train_loss'], marker='o', label='train_loss')
        ax.plot(df['epoch'], df['valid_loss'], marker='o', label='valid_loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Loss 曲线')
        ax.grid(True, alpha=0.3)
        ax.legend()
        loss_path = output_dir / 'loss_curve.png'
        fig.tight_layout()
        fig.savefig(loss_path)
        plt.close(fig)
        paths['loss_curve'] = str(loss_path)

    if {'epoch', 'valid_loss'}.issubset(df.columns):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df['epoch'], df['valid_loss'], marker='o', color='tab:orange', label='valid_loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('验证集 Loss 曲线')
        ax.grid(True, alpha=0.3)
        ax.legend()
        valid_path = output_dir / 'valid_curve.png'
        fig.tight_layout()
        fig.savefig(valid_path)
        plt.close(fig)
        paths['valid_curve'] = str(valid_path)

    df.to_csv(output_dir / 'history.csv', index=False, encoding='utf-8-sig')
    paths['history_csv'] = str(output_dir / 'history.csv')
    return paths


def build_summary(run_dir: Path) -> Dict[str, Any]:
    run_dir = run_dir.resolve()
    transformer_outputs = run_dir / 'transformer_outputs'
    rnn_results = run_dir / 'results'

    metrics_path = transformer_outputs / 'metrics.json'
    if metrics_path.exists():
        metrics = load_json(metrics_path)
        history = metrics.get('history', [])
        best_valid_loss = metrics.get('best_valid_loss')
        best_epoch = None
        if history:
            best_row = min(history, key=lambda row: row.get('valid_loss', float('inf')))
            best_epoch = best_row.get('epoch')
        checkpoint_path = transformer_outputs / 'best.pt'
        model_kind = 'transformer'
        train_config_path = transformer_outputs / 'train_config.json'
        model_config_path = transformer_outputs / 'model_config.json'
        run_config_path = transformer_outputs / 'run_config.json'
    else:
        metrics_path = rnn_results / 'metrics.json'
        metrics = load_json(metrics_path)
        history = metrics.get('train', {}).get('history', []) if isinstance(metrics.get('train'), dict) else metrics.get('history', [])
        best_valid_loss = metrics.get('best_test_loss', metrics.get('best_valid_loss'))
        best_epoch = metrics.get('best_epoch')
        checkpoint_path = run_dir / 'checkpoints' / 'best.pt'
        model_kind = 'rnn'
        train_config_path = run_dir / 'results' / 'config.json'
        model_config_path = None
        run_config_path = run_dir / 'results' / 'config.json'

    param_info = count_parameters(checkpoint_path) if checkpoint_path.exists() else {'total_parameters': -1, 'trainable_parameters': -1}
    curve_paths = plot_curves(history, run_dir / 'reports')

    total_steps = 0
    if history:
        total_steps = len(history)

    summary: Dict[str, Any] = {
        'run_dir': str(run_dir),
        'model_kind': model_kind,
        'checkpoint': str(checkpoint_path) if checkpoint_path.exists() else None,
        'metrics_path': str(metrics_path) if metrics_path.exists() else None,
        'train_config_path': str(train_config_path) if train_config_path and train_config_path.exists() else None,
        'model_config_path': str(model_config_path) if model_config_path and model_config_path.exists() else None,
        'run_config_path': str(run_config_path) if run_config_path and run_config_path.exists() else None,
        'best_epoch': best_epoch,
        'best_valid_loss': best_valid_loss,
        'epochs_recorded': total_steps,
        **param_info,
        'artifacts': curve_paths,
        'history': history,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description='Export training summary, parameter count and loss curves')
    parser.add_argument('--run-dir', required=True, help='Run directory under runs/...')
    parser.add_argument('--output-dir', default=None, help='Where to write summary files')
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    output_dir = Path(args.output_dir) if args.output_dir else run_dir / 'reports' / 'training'
    ensure_dir(output_dir)

    summary = build_summary(run_dir)
    save_json(output_dir / 'training_summary.json', summary)
    if summary.get('history'):
        pd.DataFrame(summary['history']).to_csv(output_dir / 'training_summary.csv', index=False, encoding='utf-8-sig')
    markdown = [
        f"# 训练汇总",
        f"- run_dir: `{summary['run_dir']}`",
        f"- model_kind: `{summary['model_kind']}`",
        f"- best_epoch: `{summary['best_epoch']}`",
        f"- best_valid_loss: `{summary['best_valid_loss']}`",
        f"- total_parameters: `{summary['total_parameters']}`",
        f"- trainable_parameters: `{summary['trainable_parameters']}`",
        f"- artifacts: `{json.dumps(summary.get('artifacts', {}), ensure_ascii=False)}`",
    ]
    (output_dir / 'training_summary.md').write_text('\n'.join(markdown) + '\n', encoding='utf-8')
    print(f'saved training summary to {output_dir}')


if __name__ == '__main__':
    main()
