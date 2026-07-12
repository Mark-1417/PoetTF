import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import List

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

from .adapter import TransformerAdapter

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = ROOT_DIR / 'runs' / 'transformer'
DEFAULT_TEST_SET = ROOT_DIR / 'evaluation' / 'test_set.jsonl'


def load_cases(path: str) -> List[dict]:
    source = Path(path)
    if source.suffix.lower() == '.jsonl':
        with source.open('r', encoding='utf-8-sig') as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with source.open('r', encoding='utf-8-sig') as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError('JSON test cases must be a list')
    return value


def resolve_output_path(output: str | None) -> Path:
    if output:
        return Path(output)
    run_name = datetime.now().strftime('%Y%m%d_%H%M%S')
    return DEFAULT_RUNS_DIR / run_name / 'generated_samples.jsonl'


def main() -> None:
    parser = argparse.ArgumentParser(description='Batch-generate poems as JSONL')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--vocab', required=True)
    parser.add_argument('--cases', default=str(DEFAULT_TEST_SET))
    parser.add_argument('--output', default=None)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--top-p', type=float, default=1.0)
    parser.add_argument('--num-beams', type=int, default=1)
    parser.add_argument('--repetition-penalty', type=float, default=1.0)
    parser.add_argument('--no-repeat-ngram-size', type=int, default=2)
    parser.add_argument('--candidates', type=int, default=1)
    args = parser.parse_args()

    adapter = TransformerAdapter(
        args.checkpoint,
        args.vocab,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        num_beams=args.num_beams,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
    )
    output_path = resolve_output_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.cases)
    with output_path.open('w', encoding='utf-8') as handle:
        for case_index, case in enumerate(cases):
            for candidate_index in range(args.candidates):
                poem = adapter.generate(case)
                record = {
                    'id': case.get('id', f'case_{case_index + 1}'),
                    'candidate_index': candidate_index,
                    'mode': case.get('mode', 'normal'),
                    'genre': case.get('genre'),
                    'prompt': case.get('prompt', ''),
                    'keywords': case.get('keywords'),
                    'poem': poem,
                    'temperature': args.temperature,
                    'top_k': args.top_k,
                    'top_p': args.top_p,
                    'num_beams': args.num_beams,
                    'repetition_penalty': args.repetition_penalty,
                    'no_repeat_ngram_size': args.no_repeat_ngram_size,
                    'checkpoint': args.checkpoint,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
                print(f"{record['id']}[{candidate_index}]: {poem}")
    print(f'saved {len(cases) * args.candidates} poems to {output_path}')


if __name__ == '__main__':
    main()


