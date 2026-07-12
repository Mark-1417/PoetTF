import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from config import Config
from main import PoetryModel2, Trainer, get_data, set_seed

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = ROOT_DIR / 'data' / 'processed' / 'all.jsonl'
DEFAULT_RUNS_DIR = ROOT_DIR / 'runs' / 'rnn'
DEFAULT_TEST_SET = ROOT_DIR / 'evaluation' / 'test_set.jsonl'


def load_cases(path):
    source = Path(path)
    if source.suffix.lower() == '.jsonl':
        with source.open('r', encoding='utf-8-sig') as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with source.open('r', encoding='utf-8-sig') as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError('test cases must be a list')
    return value


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description='RNN batch generate poems as JSONL')
    parser.add_argument('--data-path', default=str(DEFAULT_DATA_PATH))
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--cases', default=str(DEFAULT_TEST_SET))
    parser.add_argument('--output', default=None)
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()

    config = Config()
    config.data_path = args.data_path
    config.pickle_path = str(Path(args.checkpoint).parent.parent / 'cache' / 'peot.npz')
    config.load_path = args.checkpoint
    config.save_path = args.checkpoint
    config.do_train = False
    config.do_test = False
    config.do_predict = False
    set_seed(args.seed)
    config.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data, word2idx, idx2word = get_data(config)
    config.word2idx = word2idx
    config.idx2word = idx2word
    model = PoetryModel2(len(word2idx), config.embedding_dim, config.hidden_dim).to(config.device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=config.device))
    trainer = Trainer(model, config)

    cases = load_cases(args.cases)
    if args.output:
        output_path = Path(args.output)
    else:
        run_name = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = DEFAULT_RUNS_DIR / run_name / 'generated_samples.jsonl'
    ensure_dir(output_path.parent)

    with output_path.open('w', encoding='utf-8') as handle:
        for case_index, case in enumerate(cases):
            mode = case.get('mode', 'normal')
            prompt = case.get('prompt', '')
            prefix_words = case.get('prefix_words')
            if mode == 'cangtou':
                poem_text = ''.join(trainer.gen_acrostic(prompt, prefix_words))
            else:
                poem_text = ''.join(trainer.generate(prompt, prefix_words))
            record = {
                'id': case.get('id', f'case_{case_index + 1}'),
                'mode': mode,
                'genre': case.get('genre', 'qiyan_jueju'),
                'prompt': prompt,
                'keywords': case.get('keywords'),
                'poem': poem_text,
                'checkpoint': args.checkpoint,
                'source': 'rnn',
            }
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(f"{record['id']}: {record['poem']}")
    print(f'saved {len(cases)} poems to {output_path}')


if __name__ == '__main__':
    main()
