"""Small helpers shared by the scripts: command-line config, seeding, device (the same as tiny-bert's)."""
from tiny_bert.runtime import parse_config_args, resolve_device, setup_torch

__all__ = ["parse_config_args", "resolve_device", "setup_torch"]
