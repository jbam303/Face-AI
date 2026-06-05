"""
config.py — Centralized configuration loader.
Reads config.yaml and exposes a single `CFG` dict used throughout the app.
"""
import yaml
import os

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")


def load_config(path: str = _CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


CFG = load_config()
