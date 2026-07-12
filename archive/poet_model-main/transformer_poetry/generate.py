import argparse
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

from .config import ModelConfig
from .data import Vocabulary
from .generation import GenerationConfig, generate_poem
from .model import CausalPoetryTransformer


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate constrained Chinese poetry")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--genre", choices=["WUJUE", "QIJUE", "WULV", "QILV"], required=True)
    parser.add_argument("--keywords", nargs="*", default=[])
    parser.add_argument("--start-text", default="")
    parser.add_argument("--acrostic", default="")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    vocab = Vocabulary.load(args.vocab)
    model_config = ModelConfig(**checkpoint["model_config"])
    model = CausalPoetryTransformer(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    poem = generate_poem(
        model,
        vocab,
        args.genre,
        args.keywords,
        args.start_text,
        args.acrostic,
        GenerationConfig(args.temperature, args.top_k, args.top_p),
        device,
    )
    print(poem)


if __name__ == "__main__":
    main()
