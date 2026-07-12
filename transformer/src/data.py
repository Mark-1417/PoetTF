import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset


SPECIAL_TOKENS = [
    "<PAD>",
    "<UNK>",
    "<SOP>",
    "<EOP>",
    "<PLACEHOLDER>",
    "<GENRE_WUJUE>",
    "<GENRE_QIJUE>",
    "<GENRE_WULV>",
    "<GENRE_QILV>",
    "<GENRE_OTHER>",
    "<KW_BEGIN>",
    "<KW_SEP>",
    "<KW_END>",
]

GENRE_TOKEN = {
    "WUJUE": "<GENRE_WUJUE>",
    "QIJUE": "<GENRE_QIJUE>",
    "WULV": "<GENRE_WULV>",
    "QILV": "<GENRE_QILV>",
    "OTHER": "<GENRE_OTHER>",
}

PUNCTUATION = set("，。！？；、,.!?;:：\"'“”‘’（）()《》〈〉【】[]")
MAPPED_TOKEN_PATTERN = re.compile(r"\[PLACEHOLDER\]|\[UNK\]")


def tokenize_content(content: str) -> List[str]:
    """Tokenize characters while preserving mapped sentinel strings as one token."""
    tokens: List[str] = []
    cursor = 0
    for match in MAPPED_TOKEN_PATTERN.finditer(content):
        tokens.extend(list(content[cursor : match.start()]))
        tokens.append(
            "<PLACEHOLDER>" if match.group() == "[PLACEHOLDER]" else "<UNK>"
        )
        cursor = match.end()
    tokens.extend(list(content[cursor:]))
    return tokens


@dataclass
class PoetryRecord:
    content: str
    genre: str = "OTHER"
    keywords: Optional[List[str]] = None
    split: Optional[str] = None
    source: str = "unknown"
    record_id: str = ""
    quality_flag: str = "clean"
    high_confidence: bool = True

    def __post_init__(self) -> None:
        self.genre = self.genre.upper() if self.genre else "OTHER"
        if self.genre not in GENRE_TOKEN:
            self.genre = "OTHER"
        self.keywords = self.keywords or []


def _sentences(content: str) -> List[str]:
    if "|" in content:
        parts = content.split("|")
    else:
        parts = re.split(r"[，。！？；,.!?;]+", content)
    return [re.sub(r"\s+", "", part) for part in parts if part.strip()]


def _body_length(sentence: str) -> int:
    return sum(
        1
        for token in tokenize_content(sentence)
        if token not in PUNCTUATION and not token.isspace()
    )


def infer_genre(content: str) -> str:
    sentences = _sentences(content)
    lengths = [_body_length(sentence) for sentence in sentences]
    if len(sentences) == 4 and lengths == [5] * 4:
        return "WUJUE"
    if len(sentences) == 4 and lengths == [7] * 4:
        return "QIJUE"
    if len(sentences) == 8 and lengths == [5] * 8:
        return "WULV"
    if len(sentences) == 8 and lengths == [7] * 8:
        return "QILV"
    return "OTHER"


def normalize_content(content: str) -> str:
    """Convert pipe-separated lines to ordinary Chinese punctuation."""
    content = re.sub(r"\s+", "", content.strip())
    if "|" not in content:
        return content
    sentences = [part for part in content.split("|") if part]
    pieces: List[str] = []
    for index, sentence in enumerate(sentences):
        pieces.append(sentence)
        pieces.append("，" if index % 2 == 0 else "。")
    return "".join(pieces)


def _parse_keywords(value: object) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item for item in re.split(r"[\s|,，]+", value.strip()) if item]
    return []


def load_records(path: str, split: Optional[str] = None) -> List[PoetryRecord]:
    file_path = Path(path)
    records: List[PoetryRecord] = []
    if file_path.suffix.lower() in {".json", ".jsonl"}:
        with file_path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                item_split = item.get("split")
                if split and item_split and item_split != split:
                    continue
                content = item.get("content") or item.get("poem") or ""
                if not content:
                    continue
                genre = item.get("genre") or infer_genre(content)
                records.append(
                    PoetryRecord(
                        content=normalize_content(content),
                        genre=genre,
                        keywords=_parse_keywords(item.get("keywords", [])),
                        split=item_split,
                        source=str(item.get("source", "jsonl")),
                        record_id=str(item.get("id", f"{file_path.stem}_{line_number}")),
                        quality_flag=str(item.get("quality_flag", "clean")),
                        high_confidence=bool(
                            item.get("high_confidence", genre != "OTHER")
                        ),
                    )
                )
    else:
        with file_path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, 1):
                content = line.strip()
                if content:
                    records.append(
                        PoetryRecord(
                            content=normalize_content(content),
                            genre=infer_genre(content),
                            source="txt",
                            record_id=f"{file_path.stem}_{line_number}",
                        )
                    )
    return records


def filter_records(
    records: Sequence[PoetryRecord],
    genres: Optional[Sequence[str]] = None,
    quality_flags: Optional[Sequence[str]] = None,
    high_confidence_only: bool = False,
) -> List[PoetryRecord]:
    allowed_genres = {item.upper() for item in genres} if genres else None
    allowed_quality = set(quality_flags) if quality_flags else None
    return [
        record
        for record in records
        if (allowed_genres is None or record.genre in allowed_genres)
        and (allowed_quality is None or record.quality_flag in allowed_quality)
        and (not high_confidence_only or record.high_confidence)
    ]


def deterministic_split(
    records: Sequence[PoetryRecord], seed: int = 123
) -> Tuple[List[PoetryRecord], List[PoetryRecord], List[PoetryRecord]]:
    values = list(records)
    random.Random(seed).shuffle(values)
    train_end = int(len(values) * 0.8)
    valid_end = train_end + int(len(values) * 0.1)
    return values[:train_end], values[train_end:valid_end], values[valid_end:]


class Vocabulary:
    def __init__(self, token_to_id: Dict[str, int]):
        self.token_to_id = token_to_id
        self.id_to_token = {index: token for token, index in token_to_id.items()}

    @classmethod
    def build(
        cls, records: Iterable[PoetryRecord], min_frequency: int = 1
    ) -> "Vocabulary":
        counter: Counter[str] = Counter()
        for record in records:
            counter.update(
                token
                for token in tokenize_content(record.content)
                if token not in SPECIAL_TOKENS
            )
            for keyword in record.keywords or []:
                counter.update(keyword)
        token_to_id = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
        for token, frequency in sorted(counter.items(), key=lambda pair: pair[0]):
            if frequency >= min_frequency and token not in token_to_id and token != "□":
                token_to_id[token] = len(token_to_id)
        return cls(token_to_id)

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls(json.load(handle))

    def save(self, path: str) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            json.dump(self.token_to_id, handle, ensure_ascii=False, indent=2)

    def __len__(self) -> int:
        return len(self.token_to_id)

    def id(self, token: str) -> int:
        return self.token_to_id[token]

    def token(self, index: int) -> str:
        return self.id_to_token[int(index)]

    @property
    def pad_id(self) -> int:
        return self.id("<PAD>")

    @property
    def unk_id(self) -> int:
        return self.id("<UNK>")

    @property
    def placeholder_id(self) -> int:
        return self.id("<PLACEHOLDER>")

    def encode_character(self, char: str) -> int:
        if char == "□":
            return self.placeholder_id
        return self.token_to_id.get(char, self.unk_id)

    def encode_record(
        self, record: PoetryRecord, keyword_char_budget: int = 24
    ) -> List[int]:
        tokens = [GENRE_TOKEN[record.genre]]
        if record.keywords:
            tokens.append("<KW_BEGIN>")
            remaining_keyword_chars = keyword_char_budget
            for index, keyword in enumerate(record.keywords[:4]):
                if remaining_keyword_chars <= 0:
                    break
                if index:
                    tokens.append("<KW_SEP>")
                keyword_chars = list(keyword)[:remaining_keyword_chars]
                tokens.extend(keyword_chars)
                remaining_keyword_chars -= len(keyword_chars)
            tokens.append("<KW_END>")
        tokens.append("<SOP>")
        tokens.extend(tokenize_content(record.content))
        tokens.append("<EOP>")
        return [
            self.token_to_id[token]
            if token in self.token_to_id
            else self.encode_character(token)
            for token in tokens
        ]


class PoetryDataset(Dataset):
    def __init__(
        self, records: Sequence[PoetryRecord], vocab: Vocabulary, max_seq_len: int
    ):
        self.samples: List[torch.Tensor] = []
        for record in records:
            ids = vocab.encode_record(record)
            if len(ids) < 2:
                continue
            if len(ids) > max_seq_len:
                continue
            self.samples.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.samples[index]


def make_collate_fn(pad_id: int):
    def collate(batch: Sequence[torch.Tensor]) -> torch.Tensor:
        max_length = max(item.numel() for item in batch)
        result = torch.full((len(batch), max_length), pad_id, dtype=torch.long)
        for index, item in enumerate(batch):
            result[index, : item.numel()] = item
        return result

    return collate
