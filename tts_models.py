"""Trusted llama.cpp TTS pairs managed by the VoxFederaide host."""
from dataclasses import dataclass
import os
from pathlib import Path

from filelock import FileLock
from whisper_models import download_model_file


@dataclass(frozen=True)
class TTSModel:
    label: str
    repo: str
    revision: str
    model: str
    projector: str


QWEN = "qwen3-base"
VOXCPM = "voxcpm2"
TTS_MODELS = {
    QWEN: TTSModel(
        "Qwen3-TTS 1.7B Base (Q4_K_M)", "ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF",
        "ca27d74bc954b73dadab5b71ca265d87fc861a7c",
        "Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf", "mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf",
    ),
    VOXCPM: TTSModel(
        "VoxCPM2 (Q8_0, voice guidance)", "ggml-org/VoxCPM2-GGUF",
        "7ea3060b0878d56dc14325b24daadd18de7a943c",
        "VoxCPM2-Q8_0.gguf", "mmproj-VoxCPM2-BF16.gguf",
    ),
}


class TTSModels:
    def __init__(self, data):
        self.directory = Path(data) / "tts-models"

    def paths(self, model):
        entry = TTS_MODELS[model]
        installed = self.directory / model
        paths = installed / entry.model, installed / entry.projector
        if all(path.is_file() for path in paths):
            return paths
        home = Path(os.getenv("HF_HOME", str(Path.home() / ".cache/huggingface")))
        cache = Path(os.getenv("HF_HUB_CACHE", str(home / "hub")))
        snapshot = cache / ("models--" + entry.repo.replace("/", "--")) / "snapshots" / entry.revision
        cached = snapshot / entry.model, snapshot / entry.projector
        return cached if all(path.is_file() for path in cached) else paths

    def installed(self, model):
        return all(path.is_file() for path in self.paths(model))

    def download(self, model, progress=None):
        entry = TTS_MODELS[model]
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with FileLock(self.directory / f"{model}.lock", timeout=2, mode=0o600):
            if self.installed(model):
                return self.paths(model)
            staged = self.directory / f".{model}-download"
            staged.mkdir(exist_ok=True, mode=0o700)
            for index, filename in enumerate((entry.model, entry.projector)):
                def report(done, total):
                    if progress:
                        completed = int(100 * done / total) if total else 0
                        progress(index * 100 + completed, 200)
                source = download_model_file(entry.repo, filename, entry.revision, staged, report)
                with source.open("rb") as stream:
                    if stream.read(4) != b"GGUF":
                        raise ValueError(f"Invalid GGUF file: {filename}")
            staged.rename(self.directory / model)
            return self.paths(model)


def backend_matches(properties, model_path):
    running = properties.get("model_path")
    return isinstance(running, str) and bool(running) and Path(running).resolve() == Path(model_path).resolve()
