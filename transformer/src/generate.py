import argparse
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

from config import ModelConfig
from data import Vocabulary
from generation import GenerationConfig, generate_poem
from model import CausalPoetryTransformer
