"""Shared, locked Modal image for CLI phases and the original Jupyter launcher."""
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent


def make_image():
    return (modal.Image.debian_slim(python_version='3.11')
            .uv_sync(str(ROOT), extras=['gpu'], frozen=True)
            .env({'HF_HOME': '/work/hf_cache', 'TOKENIZERS_PARALLELISM': 'false',
                  'PYTHONPATH': '/opt/miniblackpearl'})
            .add_local_dir(ROOT / 'miniblackpearl', '/opt/miniblackpearl/miniblackpearl', copy=True))
