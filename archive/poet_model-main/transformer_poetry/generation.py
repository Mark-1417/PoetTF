from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

from .data import GENRE_TOKEN, Vocabulary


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
            tokens.extend(keyword_chars)
            remaining_keyword_chars -= len(keyword_chars)
        tokens.append("<KW_END>")
    tokens.append("<SOP>")
    return [
        vocab.id(token) if token in vocab.token_to_id else vocab.encode_character(token)
        for token in tokens
    ]


def sample_token(logits: torch.Tensor, config: GenerationConfig) -> int:
    temperature = max(config.temperature, 1e-5)
    logits = logits / temperature
    if config.top_k > 0:
        threshold = torch.topk(logits, min(config.top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if config.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probabilities = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probabilities, dim=-1)
        remove = cumulative > config.top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_logits[remove] = float("-inf")
        filtered = torch.full_like(logits, float("-inf"))
        filtered.scatter_(0, sorted_indices, sorted_logits)
        logits = filtered
    if config.temperature == 1.0 and config.top_k == 0 and config.top_p >= 1.0:
        return int(torch.argmax(logits))
    return int(torch.multinomial(torch.softmax(logits, dim=-1), 1))


@torch.no_grad()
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
    model.eval()
    device = device or next(model.parameters()).device
    config = generation_config or GenerationConfig()
    genre = genre.upper()
    if genre not in GENRE_FORMAT:
        raise ValueError("constrained generation supports WUJUE/QIJUE/WULV/QILV")
    line_count, line_length = GENRE_FORMAT[genre]
    if start_text and acrostic:
        raise ValueError("start_text and acrostic cannot be used together")
    acrostic_chars = [char for char in acrostic if not char.isspace()]
    if acrostic_chars and len(acrostic_chars) != line_count:
        raise ValueError(
            f"{genre} acrostic requires {line_count} characters, "
            f"got {len(acrostic_chars)}"
        )
    prefix = build_prefix(vocab, genre, keywords or [])
    forced_chars = [char for char in start_text if char not in "，。！？；,!?; \t\r\n"]
    result: List[str] = []
    generated_ids = list(prefix)
    forbidden_tokens = {
        "<PAD>", "<UNK>", "<SOP>", "<PLACEHOLDER>",
        "<GENRE_WUJUE>", "<GENRE_QIJUE>", "<GENRE_WULV>",
        "<GENRE_QILV>", "<GENRE_OTHER>", "<KW_BEGIN>", "<KW_SEP>",
        "<KW_END>",
    }
    forbidden_ids = [vocab.id(token) for token in forbidden_tokens]
    punctuation_ids = [
        vocab.token_to_id[token]
        for token in ("，", "。", "！", "？", "；")
        if token in vocab.token_to_id
    ]
    eop_id = vocab.id("<EOP>")
    body_position = 0
    for line_index in range(line_count):
        for char_index in range(line_length):
            input_ids = torch.tensor([generated_ids], dtype=torch.long, device=device)
            if input_ids.size(1) > model.config.max_seq_len:
                input_ids = input_ids[:, -model.config.max_seq_len :]
            logits = model(input_ids)[:, -1, :].squeeze(0).clone()
            logits[forbidden_ids] = float("-inf")
            logits[eop_id] = float("-inf")
            if punctuation_ids:
                logits[punctuation_ids] = float("-inf")
            if acrostic_chars and char_index == 0:
                token_id = vocab.encode_character(acrostic_chars[line_index])
                if token_id in {vocab.unk_id, vocab.placeholder_id}:
                    raise ValueError(
                        f"acrostic contains unavailable char: {acrostic_chars[line_index]}"
                    )
            elif body_position < len(forced_chars):
                token_id = vocab.encode_character(forced_chars[body_position])
                if token_id == vocab.unk_id:
                    raise ValueError(f"start_text contains out-of-vocabulary char: {forced_chars[body_position]}")
            else:
                token_id = sample_token(logits, config)
            char = vocab.token(token_id)
            generated_ids.append(token_id)
            result.append(char)
            body_position += 1
        punctuation = "，" if line_index % 2 == 0 else "。"
        if punctuation not in vocab.token_to_id:
            raise ValueError(f"punctuation {punctuation} is missing from vocabulary")
        generated_ids.append(vocab.id(punctuation))
        result.append(punctuation)
    generated_ids.append(eop_id)
    return "".join(result)
