import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

from config import ModelConfig
from data import PoetryDataset, PoetryRecord, Vocabulary, make_collate_fn
from generation import generate_poem
from model import CausalPoetryTransformer
from trainer import language_model_loss
