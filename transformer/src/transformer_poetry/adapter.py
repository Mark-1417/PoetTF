from pathlib import Path
from typing import Dict, Optional

import torch

from .config import ModelConfig
from .data import Vocabulary
from .generation import GenerationConfig, generate_poem
from .model import CausalPoetryTransformer


EVALUATOR_GENRE_MAP: Dict[str, str] = {
    "wuyan_jueju": "WUJUE",
    "qiyan_jueju": "QIJUE",
    "wuyan_lvshi": "WULV",
    "qiyan_lvshi": "QILV",
    "WUJUE": "WUJUE",
    "QIJUE": "QIJUE",
    "WULV": "WULV",
    "QILV": "QILV",
}


class TransformerAdapter:
    """Load a checkpoint once and expose the evaluator's meta interface."""

    def __init__(
        self,
        checkpoint_path: str,
        vocab_path: str,
        device: Optional[str] = None,
        temperature: float = 0.8,
        top_k: int = 20,
        top_p: float = 1.0,
        num_beams: int = 1,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 2,
    ):
        selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected_device)
        checkpoint = torch.load(Path(checkpoint_path), map_location=self.device)
        self.vocab = Vocabulary.load(vocab_path)
        self.model = CausalPoetryTransformer(ModelConfig(**checkpoint["model_config"])).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.generation_config = GenerationConfig(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            num_beams=num_beams,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        self.checkpoint_path = str(checkpoint_path)

    def generate(self, meta: dict) -> str:
        genre_name = meta.get("genre", "")
        if genre_name not in EVALUATOR_GENRE_MAP:
            raise ValueError(f"unsupported evaluator genre: {genre_name}")
        genre = EVALUATOR_GENRE_MAP[genre_name]
        mode = meta.get("mode", "normal")
        prompt = str(meta.get("prompt", ""))
        keywords = meta.get("keywords")
        if keywords is None:
            keywords = [prompt] if mode == "normal" and prompt else []
        elif isinstance(keywords, str):
            keywords = [keywords]
        start_text = prompt if mode == "prefix_continue" else ""
        acrostic = prompt if mode == "cangtou" else ""
        return generate_poem(
            self.model,
            self.vocab,
            genre,
            keywords=keywords,
            start_text=start_text,
            acrostic=acrostic,
            generation_config=self.generation_config,
            device=self.device,
        )
