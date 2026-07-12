import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = ROOT_DIR / 'data' / 'processed' / 'all.jsonl'
DEFAULT_TEST_SET = ROOT_DIR / 'evaluation' / 'test_set.jsonl'
DEFAULT_RUNS_DIR = ROOT_DIR / 'runs'
PRESET_PATH = ROOT_DIR / 'configs' / 'presets.json'
PYTHON = sys.executable
DEFAULT_FOUR_GENRE_CASES = [
    {'id': 'qjj_prefix', 'mode': 'prefix_continue', 'genre': 'qiyan_jueju', 'prompt': '?????'},
    {'id': 'qjj_cangtou', 'mode': 'cangtou', 'genre': 'qiyan_jueju', 'prompt': '????'},
    {'id': 'wjj_1', 'mode': 'normal', 'genre': 'wuyan_jueju', 'prompt': '????'},
    {'id': 'wjj_2', 'mode': 'normal', 'genre': 'wuyan_jueju', 'prompt': '????'},
    {'id': 'wjj_3', 'mode': 'normal', 'genre': 'wuyan_jueju', 'prompt': '????'},
    {'id': 'qjj_2', 'mode': 'normal', 'genre': 'qiyan_jueju', 'prompt': '????'},
    {'id': 'qjj_3', 'mode': 'normal', 'genre': 'qiyan_jueju', 'prompt': '????'},
    {'id': 'wlv_1', 'mode': 'normal', 'genre': 'wuyan_lvshi', 'prompt': '??'},
    {'id': 'wlv_2', 'mode': 'normal', 'genre': 'wuyan_lvshi', 'prompt': '??'},
    {'id': 'wlv_3', 'mode': 'normal', 'genre': 'wuyan_lvshi', 'prompt': '??'},
    {'id': 'qlv_1', 'mode': 'normal', 'genre': 'qiyan_lvshi', 'prompt': '????'},
    {'id': 'qlv_2', 'mode': 'normal', 'genre': 'qiyan_lvshi', 'prompt': '????'},
    {'id': 'qlv_3', 'mode': 'normal', 'genre': 'qiyan_lvshi', 'prompt': '????'},
]


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def write_json(path, data):
    ensure_dir(Path(path).parent)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def collect_output_files(run_dir, model, generated_jsonl):
    run_dir = Path(run_dir)
    if model == 'transformer':
        outputs = run_dir / 'transformer_outputs'
        return {
            'checkpoint': str(outputs / 'best.pt'),
            'latest_checkpoint': str(outputs / 'latest.pt'),
            'vocab': str(outputs / 'vocab.json'),
            'model_config': str(outputs / 'model_config.json'),
            'train_config': str(outputs / 'train_config.json'),
            'run_config': str(outputs / 'run_config.json'),
            'metrics': str(outputs / 'metrics.json'),
            'generated_jsonl': str(generated_jsonl),
        }
    return {
        'checkpoint': str(run_dir / 'checkpoints' / 'best.pt'),
        'metrics': str(run_dir / 'results' / 'metrics.json'),
        'samples': str(run_dir / 'results' / 'samples.json'),
        'config_snapshot': str(run_dir / 'results' / 'config.json'),
        'generated_jsonl': str(generated_jsonl),
    }


def read_json(path):
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def run_command(args, cwd=ROOT_DIR, env=None):
    print('> ' + ' '.join(str(item) for item in args))
    subprocess.run(args, cwd=cwd, env=env, check=True)


def build_cases_from_testset(test_set_path, output_path):
    if test_set_path and Path(test_set_path).exists():
        shutil.copyfile(test_set_path, output_path)
        return output_path
    with open(output_path, 'w', encoding='utf-8') as handle:
        for item in DEFAULT_FOUR_GENRE_CASES:
            handle.write(json.dumps(item, ensure_ascii=False) + '\n')
    return output_path


def build_arg_parser():
    parser = argparse.ArgumentParser(description='One-shot training, generation and evaluation pipeline')
    parser.add_argument('--preset', choices=['rnn_small', 'rnn_main', 'transformer_small', 'transformer_main', 'e0', 'e1', 'e2', 'e3'])
    parser.add_argument('--model', choices=['rnn', 'transformer'])
    parser.add_argument('--data-path', default=str(DEFAULT_DATA_PATH))
    parser.add_argument('--test-set', default=str(DEFAULT_TEST_SET))
    parser.add_argument('--run-name', default=None)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--weight-decay', type=float)
    parser.add_argument('--patience', type=int)
    parser.add_argument('--min-delta', type=float)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--predict-prompt', default='丽日照残春')
    parser.add_argument('--acrostic-prompt', default='深度学习')
    parser.add_argument('--output-root', default=str(DEFAULT_RUNS_DIR))
    parser.add_argument('--train-data', default=str(ROOT_DIR / 'data' / 'processed' / 'train.jsonl'))
    parser.add_argument('--valid-data', default=str(ROOT_DIR / 'data' / 'processed' / 'valid.jsonl'))
    parser.add_argument('--max-seq-len', type=int)
    parser.add_argument('--min-frequency', type=int)
    parser.add_argument('--genres', nargs='+')
    parser.add_argument('--quality-flags', nargs='+')
    parser.add_argument('--include-low-confidence', action='store_true')
    parser.add_argument('--d-model', type=int)
    parser.add_argument('--nhead', type=int)
    parser.add_argument('--num-layers', type=int)
    parser.add_argument('--ffn-dim', type=int)
    parser.add_argument('--dropout', type=float)
    parser.add_argument('--ignore-unk-target', action='store_true')
    parser.add_argument('--temperature', type=float)
    parser.add_argument('--top-k', type=int)
    parser.add_argument('--top-p', type=float)
    parser.add_argument('--num-beams', type=int)
    parser.add_argument('--repetition-penalty', type=float)
    parser.add_argument('--no-repeat-ngram-size', type=int)
    parser.add_argument('--generated-jsonl', default=None)
    parser.add_argument('--no-eval', action='store_true')
    return parser


def apply_preset(args):
    if not args.preset:
        return args
    presets = read_json(PRESET_PATH)
    preset = presets[args.preset]
    for key, value in preset.items():
        if key == 'description':
            continue
        if getattr(args, key, None) in (None, False, '', []):
            setattr(args, key, value)
    if not args.model:
        args.model = preset['model']
    return args


def finalize_args(args):
    if not args.model:
        raise ValueError('请提供 --model 或 --preset')
    defaults = {
        'epochs': 20,
        'batch_size': 128,
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'max_seq_len': 128,
        'min_frequency': 1,
        'd_model': 128,
        'nhead': 4,
        'num_layers': 2,
        'ffn_dim': 512,
        'dropout': 0.1,
        'temperature': 0.8,
        'top_k': 20,
        'top_p': 1.0,
    }
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.genres is None:
        args.genres = ['WUJUE', 'QIJUE', 'WULV', 'QILV']
    if args.quality_flags is None:
        args.quality_flags = ['clean', 'has_placeholder']
    return args


def run_rnn(args, run_dir):
    train_script = ROOT_DIR / 'rnn' / 'src' / 'main.py'
    batch_script = ROOT_DIR / 'rnn' / 'src' / 'batch_generate.py'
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
    checkpoint = run_dir / 'checkpoints' / 'best.pt'
    generated_jsonl = run_dir / 'generated_samples.jsonl'
    cases_path = run_dir / 'test_set.jsonl'
    build_cases_from_testset(args.test_set, cases_path)
    generate_cmd = [
        PYTHON, str(batch_script),
        '--checkpoint', str(checkpoint),
        '--cases', str(cases_path),
        '--output', str(generated_jsonl),
        '--seed', str(args.seed),
    ]
    run_command(generate_cmd)
    return checkpoint, generated_jsonl


def run_transformer(args, run_dir):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT_DIR / 'transformer' / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    train_cmd = [
        PYTHON, '-m', 'transformer_poetry.train',
        '--train-data', args.train_data,
        '--valid-data', args.valid_data,
        '--output-dir', str(run_dir / 'transformer_outputs'),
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
    transformer_run_dir = run_dir / 'transformer_outputs'
    checkpoint = transformer_run_dir / 'best.pt'
    vocab = transformer_run_dir / 'vocab.json'
    generated_jsonl = run_dir / 'generated_samples.jsonl'
    cases_path = run_dir / 'test_set.jsonl'
    build_cases_from_testset(args.test_set, cases_path)
    generate_cmd = [
        PYTHON, '-m', 'transformer_poetry.batch_generate',
        '--checkpoint', str(checkpoint),
        '--vocab', str(vocab),
        '--cases', str(cases_path),
        '--output', str(generated_jsonl),
        '--temperature', str(args.temperature),
        '--top-k', str(args.top_k),
        '--top-p', str(args.top_p),
    ]
    run_command(generate_cmd, cwd=ROOT_DIR / 'transformer' / 'src', env=env)
    return checkpoint, generated_jsonl


def main():
    parser = build_arg_parser()
    args = finalize_args(apply_preset(parser.parse_args()))
    run_name = args.run_name or datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = Path(args.output_root) / args.model / run_name
    ensure_dir(run_dir)

    if args.model == 'rnn':
        checkpoint, generated_jsonl = run_rnn(args, run_dir)
    else:
        checkpoint, generated_jsonl = run_transformer(args, run_dir)

    artifact = {
        'model': args.model,
        'preset': args.preset,
        'run_dir': str(run_dir),
        'checkpoint': str(checkpoint),
        'generated_jsonl': str(generated_jsonl),
        'seed': args.seed,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'patience': args.patience,
        'min_delta': args.min_delta,
        'temperature': args.temperature,
        'top_k': args.top_k,
        'top_p': args.top_p,
        'num_beams': args.num_beams,
        'repetition_penalty': args.repetition_penalty,
        'no_repeat_ngram_size': args.no_repeat_ngram_size,
        'predict_prompt': args.predict_prompt,
        'acrostic_prompt': args.acrostic_prompt,
        'files': collect_output_files(run_dir, args.model, generated_jsonl),
    }
    write_json(run_dir / 'pipeline_artifact.json', artifact)

    if not args.no_eval:
        eval_dir = ROOT_DIR / 'evaluation' / 'reports' / args.model / run_name
        ensure_dir(eval_dir)
        eval_cmd = [
            PYTHON, str(ROOT_DIR / 'evaluation' / '2_evaluate.py'),
            '--mode', 'jsonl',
            '--generated-jsonl', str(generated_jsonl),
            '--train-data', str(args.data_path),
            '--output-dir', str(eval_dir),
        ]
        run_command(eval_cmd)

    write_json(run_dir / 'pipeline_manifest.json', artifact)
    print(f'pipeline done: {run_dir}')


if __name__ == '__main__':
    main()
