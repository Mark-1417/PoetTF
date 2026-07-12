from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

from data import GENRE_TOKEN, Vocabulary


GENRE_FORMAT: Dict[str, tuple] = {
    "WUJUE": (4, 5),
    "QIJUE": (4, 7),
    "WULV": (8, 5),
    "QILV": (8, 7),
}


@dataclass
class GenerationConfig:
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0


def build_prefix(
    vocab: Vocabulary,
    genre: str,
    keywords: Sequence[str],
    keyword_char_budget: int = 24,
) -> List[int]:
    genre = genre.upper()
    tokens = [GENRE_TOKEN.get(genre, GENRE_TOKEN["OTHER"])]
    if keywords:
        tokens.append("<KW_BEGIN>")
        remaining_keyword_chars = keyword_char_budget
        for index, keyword in enumerate(keywords[:4]):
            if remaining_keyword_chars <= 0:
                break
            if index:
                tokens.append("<KW_SEP>")
            keyword_chars = list(keyword)[:remaining_keyword_chars]
            remaining_keyword_chars -= len(keyword_chars)
            for char in keyword_chars:
                tokens.append(char)
        tokens.append("<KW_END>")
    return [vocab.stoi(token) for token in tokens]


def generate_poem(
    model: torch.nn.Module,
    vocab: Vocabulary,
    genre: str,
    keywords: Optional[Sequence[str]] = None,
    start_text: str = "",
    acrostic: str = "",
    generation_config: Optional[GenerationConfig] = None,
    device: Optional[torch.device] = None,
) -> str:
    from transformer_poetry.generation import generate_poem as package_generate_poem
    return package_generate_poem(model, vocab, genre, keywords, start_text, acrostic, generation_config, device)
