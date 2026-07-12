import argparse
import itertools
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
PYTHON = sys.executable
DEFAULT_RUNS_DIR = ROOT_DIR / 'runs'
DEFAULT_DATA_PATH = ROOT_DIR / 'data' / 'processed' / 'all.jsonl'
DEFAULT_TRAIN_DATA = ROOT_DIR / 'data' / 'processed' / 'train.jsonl'
DEFAULT_VALID_DATA = ROOT_DIR / 'data' / 'processed' / 'valid.jsonl'
DEFAULT_TEST_SET = ROOT_DIR / 'evaluation' / 'test_set.jsonl'
DEFAULT_PRESET = 'e1'


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def write_json(path, data):
    ensure_dir(Path(path).parent)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def read_json(path):
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def run_command(args, cwd=ROOT_DIR, env=None):
    print('> ' + ' '.join(str(item) for item in args))
    subprocess.run(args, cwd=cwd, env=env, check=True)


def add_common_training_args(parser):
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--weight-decay', type=float)
    parser.add_argument('--patience', type=int)
    parser.add_argument('--min-delta', type=float)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--max-seq-len', type=int)
    parser.add_argument('--min-frequency', type=int)
    parser.add_argument('--d-model', type=int)
    parser.add_argument('--nhead', type=int)
    parser.add_argument('--num-layers', type=int)
    parser.add_argument('--ffn-dim', type=int)
    parser.add_argument('--dropout', type=float)


def add_decode_args(parser):
    parser.add_argument('--temperature', type=float, nargs='*')
    parser.add_argument('--top-k', type=int, nargs='*')
    parser.add_argument('--top-p', type=float, nargs='*')
    parser.add_argument('--num-beams', type=int, nargs='*')
    parser.add_argument('--repetition-penalty', type=float, nargs='*')
    parser.add_argument('--no-repeat-ngram-size', type=int, nargs='*')


def train_transformer(args, run_name, output_root):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT_DIR / 'transformer' / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    train_cmd = [
        PYTHON, '-m', 'transformer_poetry.train',
        '--train-data', args.train_data,
        '--valid-data', args.valid_data,
        '--output-dir', str(Path(output_root) / args.model / run_name / 'transformer_outputs'),
        '--max-seq-len', str(args.max_seq_len),
        '--min-frequency', str(args.min_frequency),
        '--d-model', str(args.d_model),
        '--nhead', str(args.nhead),
        '--num-layers', str(args.num_layers),
        '--ffn-dim', str(args.ffn_dim),
        '--dropout', str(args.dropout),
        '--batch-size', str(args.batch_size),
        '--epochs', str(args.epochs),
        '--lr', str(args.lr),
        '--weight-decay', str(args.weight_decay),
        '--patience', str(args.patience),
        '--min-delta', str(args.min_delta),
        '--seed', str(args.seed),
    ]
    run_command(train_cmd, cwd=ROOT_DIR, env=env)


def train_rnn(args, run_name, output_root):
    train_script = ROOT_DIR / 'rnn' / 'src' / 'main.py'
    run_dir = Path(output_root) / args.model / run_name
    train_cmd = [
        PYTHON, str(train_script),
        '--data-path', args.data_path,
        '--output-dir', str(run_dir),
        '--epochs', str(args.epochs),
        '--batch-size', str(args.batch_size),
        '--lr', str(args.lr),
        '--weight-decay', str(args.weight_decay),
        '--seed', str(args.seed),
        '--predict-prompt', args.predict_prompt,
        '--acrostic-prompt', args.acrostic_prompt,
    ]
    run_command(train_cmd)


def run_transformer_sweep(args, run_name, output_root):
    if args.model != 'transformer':
        raise ValueError('sweep mode currently targets transformer only')
    run_dir = Path(output_root) / args.model / run_name
    transformer_run_dir = run_dir / 'transformer_outputs'
    checkpoint = (transformer_run_dir / 'best.pt').resolve()
    vocab = (transformer_run_dir / 'vocab.json').resolve()
    test_set = Path(args.test_set).resolve()
    train_data = Path(args.data_path).resolve()

    temperatures = args.temperature or [0.9]
    top_ks = args.top_k or [50]
    top_ps = args.top_p or [0.95]
    num_beams_list = args.num_beams or [1]
    repetition_penalties = args.repetition_penalty or [1.1]
    no_repeat_ngram_sizes = args.no_repeat_ngram_size or [2]

    sweep_root = run_dir / 'sweep'
    ensure_dir(sweep_root)
    records = []
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT_DIR / 'transformer' / 'src') + os.pathsep + env.get('PYTHONPATH', '')

    for index, combo in enumerate(itertools.product(temperatures, top_ks, top_ps, num_beams_list, repetition_penalties, no_repeat_ngram_sizes), 1):
        temperature, top_k, top_p, num_beams, repetition_penalty, no_repeat_ngram_size = combo
        sweep_id = f'case_{index:03d}'
        case_dir = sweep_root / sweep_id
        ensure_dir(case_dir)
        generated_jsonl = case_dir / 'generated_samples.jsonl'
        report_dir = ROOT_DIR / 'evaluation' / 'reports' / 'transformer' / f'{run_name}_sweep' / sweep_id
        ensure_dir(report_dir)

        decode_config = {
            'temperature': temperature,
            'top_k': top_k,
            'top_p': top_p,
            'num_beams': num_beams,
            'repetition_penalty': repetition_penalty,
            'no_repeat_ngram_size': no_repeat_ngram_size,
        }
        write_json(case_dir / 'decode_config.json', decode_config)

        generate_cmd = [
            PYTHON, '-m', 'transformer_poetry.batch_generate',
            '--checkpoint', str(checkpoint),
            '--vocab', str(vocab),
            '--cases', str(test_set),
            '--output', str(generated_jsonl),
            '--temperature', str(temperature),
            '--top-k', str(top_k),
            '--top-p', str(top_p),
            '--num-beams', str(num_beams),
            '--repetition-penalty', str(repetition_penalty),
            '--no-repeat-ngram-size', str(no_repeat_ngram_size),
        ]
        run_command(generate_cmd, cwd=ROOT_DIR / 'transformer' / 'src', env=env)

        if not args.no_eval:
            eval_cmd = [
                PYTHON, str(ROOT_DIR / 'evaluation' / '2_evaluate.py'),
                '--mode', 'jsonl',
                '--generated-jsonl', str(generated_jsonl),
                '--train-data', str(train_data),
                '--output-dir', str(report_dir),
            ]
            run_command(eval_cmd)

        metrics = {}
        batch_eval_path = report_dir / 'batch_eval.csv'
        if batch_eval_path.exists():
            df = pd.read_csv(batch_eval_path)
            if not df.empty:
                metrics = df.mean(numeric_only=True).to_dict()

        records.append({
            'sweep_id': sweep_id,
            'generated_jsonl': str(generated_jsonl),
            'report_dir': str(report_dir),
            'decode_config': decode_config,
            'metrics': metrics,
        })

    summary_rows = []
    for record in records:
        summary_row = {
            'sweep_id': record['sweep_id'],
            'generated_jsonl': record['generated_jsonl'],
            'report_dir': record['report_dir'],
        }
        summary_row.update(record['decode_config'])
        summary_row.update(record.get('metrics', {}))
        summary_rows.append(summary_row)

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df.to_csv(run_dir / 'sweep_summary.csv', index=False, encoding='utf-8-sig')
        write_json(run_dir / 'sweep_summary.json', summary_df.to_dict(orient='records'))

    write_json(run_dir / 'sweep_manifest.json', {
        'run_name': run_name,
        'model': args.model,
        'checkpoint': str(checkpoint),
        'vocab': str(vocab),
        'records': records,
    })
    print(f'sweep done: {run_dir}')


def build_arg_parser():
    parser = argparse.ArgumentParser(description='Train once, sweep decoding params many times')
    parser.add_argument('--mode', choices=['both', 'train-only', 'sweep-only'], default='both')
    parser.add_argument('--preset', default=DEFAULT_PRESET)
    parser.add_argument('--model', choices=['transformer', 'rnn'], default='transformer')
    parser.add_argument('--run-name', default=None)
    parser.add_argument('--output-root', default=str(DEFAULT_RUNS_DIR))
    parser.add_argument('--data-path', default=str(DEFAULT_DATA_PATH))
    parser.add_argument('--train-data', default=str(DEFAULT_TRAIN_DATA))
    parser.add_argument('--valid-data', default=str(DEFAULT_VALID_DATA))
    parser.add_argument('--test-set', default=str(DEFAULT_TEST_SET))
    parser.add_argument('--predict-prompt', default='丽日照残春')
    parser.add_argument('--acrostic-prompt', default='深度学习')
    add_common_training_args(parser)
    add_decode_args(parser)
    parser.add_argument('--no-eval', action='store_true')
    return parser


def main():
    args = build_arg_parser().parse_args()
    run_name = args.run_name or datetime.now().strftime('%Y%m%d_%H%M%S')
    output_root = Path(args.output_root).resolve()
    run_dir = output_root / args.model / run_name
    ensure_dir(run_dir)

    if args.mode in ('both', 'train-only'):
        if args.model == 'transformer':
            train_transformer(args, run_name, output_root)
        else:
            train_rnn(args, run_name, output_root)

    if args.mode in ('both', 'sweep-only'):
        if args.model != 'transformer':
            raise ValueError('sweep-only currently supports transformer only')
        if not (run_dir / 'transformer_outputs' / 'best.pt').exists():
            raise FileNotFoundError('checkpoint not found; run train-only/both first or point to existing run dir')
        run_transformer_sweep(args, run_name, output_root)

    print(f'done: {run_dir}')


if __name__ == '__main__':
    main()
