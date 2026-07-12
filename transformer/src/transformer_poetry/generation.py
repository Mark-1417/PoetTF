from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .data import GENRE_TOKEN, Vocabulary


GENRE_FORMAT: Dict[str, Tuple[int, int]] = {
    'WUJUE': (4, 5),
    'QIJUE': (4, 7),
    'WULV': (8, 5),
    'QILV': (8, 7),
}

PUNCTUATION_ORDER = ('，', '。')
FORBIDDEN_TOKENS = {
    '<PAD>',
    '<UNK>',
    '<SOP>',
    '<PLACEHOLDER>',
    '<GENRE_WUJUE>',
    '<GENRE_QIJUE>',
    '<GENRE_WULV>',
    '<GENRE_QILV>',
    '<GENRE_OTHER>',
    '<KW_BEGIN>',
    '<KW_SEP>',
    '<KW_END>',
}


@dataclass
class GenerationConfig:
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    num_beams: int = 1
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 2


def build_prefix(
    vocab: Vocabulary,
    genre: str,
    keywords: Sequence[str],
    keyword_char_budget: int = 24,
) -> List[int]:
    genre = genre.upper()
    tokens = [GENRE_TOKEN.get(genre, GENRE_TOKEN['OTHER'])]
    if keywords:
        tokens.append('<KW_BEGIN>')
        remaining_keyword_chars = keyword_char_budget
        for index, keyword in enumerate(keywords[:4]):
            if remaining_keyword_chars <= 0:
                break
            if index:
                tokens.append('<KW_SEP>')
            keyword_chars = list(keyword)[:remaining_keyword_chars]
            tokens.extend(keyword_chars)
            remaining_keyword_chars -= len(keyword_chars)
        tokens.append('<KW_END>')
    tokens.append('<SOP>')
    return [
        vocab.id(token) if token in vocab.token_to_id else vocab.encode_character(token)
        for token in tokens
    ]


def apply_repetition_penalty(
    logits: torch.Tensor, generated_token_ids: Sequence[int], penalty: float
) -> torch.Tensor:
    if penalty < 1.0:
        raise ValueError('repetition_penalty must be >= 1.0')
    if penalty == 1.0 or not generated_token_ids:
        return logits
    result = logits.clone()
    for token_id in set(generated_token_ids):
        if result[token_id] < 0:
            result[token_id] *= penalty
        else:
            result[token_id] /= penalty
    return result


def sample_token(logits: torch.Tensor, config: GenerationConfig) -> int:
    temperature = max(config.temperature, 1e-5)
    logits = logits / temperature
    if config.top_k > 0:
        threshold = torch.topk(logits, min(config.top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < threshold, float('-inf'))
    if config.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probabilities = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probabilities, dim=-1)
        remove = cumulative > config.top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_logits[remove] = float('-inf')
        filtered = torch.full_like(logits, float('-inf'))
        filtered.scatter_(0, sorted_indices, sorted_logits)
        logits = filtered
    if config.temperature == 1.0 and config.top_k == 0 and config.top_p >= 1.0:
        return int(torch.argmax(logits))
    return int(torch.multinomial(torch.softmax(logits, dim=-1), 1))


def _next_logits(model: torch.nn.Module, sequence: Sequence[int], device: torch.device) -> torch.Tensor:
    input_ids = torch.tensor([sequence], dtype=torch.long, device=device)
    if input_ids.size(1) > model.config.max_seq_len:
        input_ids = input_ids[:, -model.config.max_seq_len :]
    return model(input_ids)[:, -1, :].squeeze(0).clone()


def _prepare_forbidden_ids(vocab: Vocabulary) -> List[int]:
    return [vocab.id(token) for token in FORBIDDEN_TOKENS if token in vocab.token_to_id]


def _would_repeat_ngram(sequence: Sequence[int], candidate_id: int, ngram_size: int) -> bool:
    if ngram_size <= 1:
        return False
    if len(sequence) + 1 < ngram_size:
        return False
    ngram = tuple(sequence[-(ngram_size - 1):] + [candidate_id])
    for index in range(len(sequence) - ngram_size + 1):
        if tuple(sequence[index:index + ngram_size]) == ngram:
            return True
    return False


def _filter_repeat_ngram_logits(
    logits: torch.Tensor,
    sequence: Sequence[int],
    ngram_size: int,
    forbidden_ids: Sequence[int],
) -> torch.Tensor:
    if ngram_size <= 1:
        return logits
    filtered = logits.clone()
    for candidate_id in range(filtered.numel()):
        if candidate_id in forbidden_ids:
            continue
        if _would_repeat_ngram(sequence, candidate_id, ngram_size):
            filtered[candidate_id] = float('-inf')
    return filtered


def _beam_generate(
    model: torch.nn.Module,
    vocab: Vocabulary,
    prefix: List[int],
    line_count: int,
    line_length: int,
    forced_chars: Sequence[str],
    acrostic_chars: Sequence[str],
    forbidden_ids: Sequence[int],
    punctuation_ids: Sequence[int],
    eop_id: int,
    config: GenerationConfig,
    device: torch.device,
) -> str:
    beams = [(list(prefix), [], [], 0.0)]
    body_position = 0
    for line_index in range(line_count):
        for char_index in range(line_length):
            forced_id = None
            if acrostic_chars and char_index == 0:
                forced_id = vocab.encode_character(acrostic_chars[line_index])
            elif body_position < len(forced_chars):
                forced_id = vocab.encode_character(forced_chars[body_position])
            candidates = []
            for sequence, output, body_ids, score in beams:
                logits = _next_logits(model, sequence, device)
                logits[list(forbidden_ids)] = float('-inf')
                logits[eop_id] = float('-inf')
                if punctuation_ids:
                    logits[list(punctuation_ids)] = float('-inf')
                if forced_id is not None:
                    log_probability = torch.log_softmax(logits, dim=-1)[forced_id]
                    candidates.append((sequence + [forced_id], output + [vocab.token(forced_id)], body_ids + [forced_id], score + float(log_probability)))
                    continue
                logits = _filter_repeat_ngram_logits(logits, sequence, config.no_repeat_ngram_size, forbidden_ids)
                logits = apply_repetition_penalty(logits, body_ids, config.repetition_penalty)
                if sequence:
                    logits[sequence[-1]] = float('-inf')
                log_probabilities = torch.log_softmax(logits, dim=-1)
                values, indices = torch.topk(log_probabilities, min(config.num_beams, logits.numel()))
                for value, token_id in zip(values.tolist(), indices.tolist()):
                    candidates.append((sequence + [token_id], output + [vocab.token(token_id)], body_ids + [token_id], score + float(value)))
            beams = sorted(candidates, key=lambda item: item[3], reverse=True)[: config.num_beams]
            body_position += 1
        punctuation = PUNCTUATION_ORDER[line_index % 2]
        punctuation_id = vocab.id(punctuation)
        next_beams = []
        for sequence, output, body_ids, score in beams:
            logits = _next_logits(model, sequence, device)
            log_probability = torch.log_softmax(logits, dim=-1)[punctuation_id]
            next_beams.append((sequence + [punctuation_id], output + [punctuation], body_ids, score + float(log_probability)))
        beams = sorted(next_beams, key=lambda item: item[3], reverse=True)[: config.num_beams]
    _, best_output, _, _ = beams[0]
    return ''.join(best_output)


@torch.no_grad()
def generate_poem(
    model: torch.nn.Module,
    vocab: Vocabulary,
    genre: str,
    keywords: Optional[Sequence[str]] = None,
    start_text: str = '',
    acrostic: str = '',
    generation_config: Optional[GenerationConfig] = None,
    device: Optional[torch.device] = None,
) -> str:
    model.eval()
    device = device or next(model.parameters()).device
    config = generation_config or GenerationConfig()
    if config.num_beams < 1:
        raise ValueError('num_beams must be >= 1')
    if config.repetition_penalty < 1.0:
        raise ValueError('repetition_penalty must be >= 1.0')
    if config.no_repeat_ngram_size < 1:
        raise ValueError('no_repeat_ngram_size must be >= 1')
    genre = genre.upper()
    if genre not in GENRE_FORMAT:
        raise ValueError('constrained generation supports WUJUE/QIJUE/WULV/QILV')
    line_count, line_length = GENRE_FORMAT[genre]
    if start_text and acrostic:
        raise ValueError('start_text and acrostic cannot be used together')
    acrostic_chars = [char for char in acrostic if not char.isspace()]
    if acrostic_chars and len(acrostic_chars) != line_count:
        raise ValueError(f'{genre} acrostic requires {line_count} characters, got {len(acrostic_chars)}')
    prefix = build_prefix(vocab, genre, keywords or [])
    forced_chars = [char for char in start_text if char not in '，。！？；,!?; \t\r\n']
    for char in list(forced_chars) + list(acrostic_chars):
        token_id = vocab.encode_character(char)
        if token_id in {vocab.unk_id, vocab.placeholder_id}:
            raise ValueError(f'forced text contains unavailable char: {char}')
    forbidden_ids = _prepare_forbidden_ids(vocab)
    punctuation_ids = [vocab.token_to_id[token] for token in PUNCTUATION_ORDER if token in vocab.token_to_id]
    eop_id = vocab.id('<EOP>')
    generated_ids = list(prefix)
    result: List[str] = []
    if config.num_beams > 1:
        return _beam_generate(
            model,
            vocab,
            prefix,
            line_count,
            line_length,
            forced_chars,
            acrostic_chars,
            forbidden_ids,
            punctuation_ids,
            eop_id,
            config,
            device,
        )
    body_position = 0
    for line_index in range(line_count):
        for char_index in range(line_length):
            logits = _next_logits(model, generated_ids, device)
            logits[forbidden_ids] = float('-inf')
            logits[eop_id] = float('-inf')
            if punctuation_ids:
                logits[punctuation_ids] = float('-inf')
            if acrostic_chars and char_index == 0:
                token_id = vocab.encode_character(acrostic_chars[line_index])
                if token_id in {vocab.unk_id, vocab.placeholder_id}:
                    raise ValueError(f'acrostic contains unavailable char: {acrostic_chars[line_index]}')
            elif body_position < len(forced_chars):
                token_id = vocab.encode_character(forced_chars[body_position])
                if token_id == vocab.unk_id:
                    raise ValueError(f'start_text contains out-of-vocabulary char: {forced_chars[body_position]}')
            else:
                logits = _filter_repeat_ngram_logits(logits, generated_ids, config.no_repeat_ngram_size, forbidden_ids)
                logits = apply_repetition_penalty(
                    logits,
                    [token_id for token_id in generated_ids[len(prefix):] if token_id not in punctuation_ids],
                    config.repetition_penalty,
                )
                if generated_ids and len(generated_ids) >= 2:
                    last_token = generated_ids[-1]
                    logits[last_token] = float('-inf')
                token_id = sample_token(logits, config)
            generated_ids.append(token_id)
            result.append(vocab.token(token_id))
            body_position += 1
        punctuation = PUNCTUATION_ORDER[line_index % 2]
        if punctuation not in vocab.token_to_id:
            raise ValueError(f'punctuation {punctuation} is missing from vocabulary')
        generated_ids.append(vocab.id(punctuation))
        result.append(punctuation)
    generated_ids.append(eop_id)
    return ''.join(result)
