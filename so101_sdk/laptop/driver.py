"""Audio backend."""
from types import ModuleType


def _driver() -> ModuleType:
    try:
        import sounddevice
    except ImportError as exc:
        raise RuntimeError("Audio driver unavailable. Run uv sync and check sounddevice.") from exc
    return sounddevice
