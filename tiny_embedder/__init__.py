"""Tiny Embedder: small text, image and audio embedding models trained from scratch on top of tiny-bert."""
from tiny_embedder.api import AudioEmbedder, ImageEmbedder, TextEmbedder
from tiny_embedder.checkpoint import load_checkpoint, new_model, save_checkpoint
from tiny_embedder.config import ModelConfig, TrainConfig
from tiny_embedder.loss import info_nce
from tiny_embedder.model import AudioTextModel, ImageTextModel, TextModel, build_model

__version__ = "0.1.0"

__all__ = ["TextEmbedder", "ImageEmbedder", "AudioEmbedder", "ModelConfig", "TrainConfig", "build_model",
           "TextModel", "ImageTextModel", "AudioTextModel", "info_nce", "load_checkpoint", "new_model", "save_checkpoint"]
