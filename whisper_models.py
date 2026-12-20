"""Operator-managed Whisper models and bounded, local speech recognition."""
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock


@dataclass(frozen=True)
class Model:
    label: str
    repo: str
    filename: str
    language: str = ""


BASE = "ggerganov/whisper.cpp"
INDIC = "ukta-app/indic-whisper-ggml"
REVISIONS = {BASE: "5359861c739e955e79d9a303bcbc70fb988958b1",
             INDIC: "a3d637b81797a1d680e6933b71058ac9e00681fd"}
MODELS = {
    "tiny": Model("Whisper Tiny multilingual", BASE, "ggml-tiny.bin"),
    "small": Model("Whisper Small multilingual, Q5", BASE, "ggml-small-q5_1.bin"),
    "medium": Model("Whisper Medium multilingual, Q5", BASE, "ggml-medium-q5_0.bin"),
    "large-v3": Model("Whisper Large v3 multilingual, Q5", BASE, "ggml-large-v3-q5_0.bin"),
    "large-v3-turbo": Model("Whisper Large v3 Turbo multilingual, Q5", BASE, "ggml-large-v3-turbo-q5_0.bin"),
    "indic-hi-small": Model("Indic Whisper Small, Hindi", INDIC, "ggml-hi-small.bin", "hi"),
    "indic-ta-small": Model("Indic Whisper Small, Tamil", INDIC, "ggml-ta-small.bin", "ta"),
    "indic-te-small": Model("Indic Whisper Small, Telugu", INDIC, "ggml-te-small.bin", "te"),
    "indic-gu-small": Model("Indic Whisper Small, Gujarati", INDIC, "ggml-gu-small.bin", "gu"),
    "indic-kn-small": Model("Indic Whisper Small, Kannada", INDIC, "ggml-kn-small.bin", "kn"),
    "indic-ml-small": Model("Indic Whisper Small, Malayalam", INDIC, "ggml-ml-small.bin", "ml"),
    "indic-mr-small": Model("Indic Whisper Small, Marathi", INDIC, "ggml-mr-small.bin", "mr"),
}


def download_model_file(repository, filename, revision, staging, progress=None):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import tqdm
    progress_lock = Lock()
    reported = -1

    def report(done, total):
        nonlocal reported
        with progress_lock:
            if done > reported:
                reported = done
                progress(done, total)

    class DownloadProgress(tqdm):
        def __init__(self, *args, **kwargs):
            self.last_update = 0
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)
            report(self.n, self.total)

        def display(self, *args, **kwargs):
            pass

        def update(self, amount=1):
            super().update(amount)
            now = time.monotonic()
            if now - self.last_update >= 0.15 or self.n == self.total:
                self.last_update = now
                report(self.n, self.total)

    source = Path(hf_hub_download(repository, filename, revision=revision, local_dir=staging,
                                  token=False, tqdm_class=DownloadProgress if progress else None))
    if progress:
        size = source.stat().st_size
        progress(size, size)
    return source


class WhisperModels:
    def __init__(self, directory, executable="whisper-cli", device="auto"):
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("STT device must be auto, cpu or cuda.")
        self.directory = Path(directory)
        self.executable = executable
        self.device = device

    def path(self, model_id):
        return self.directory / MODELS[model_id].filename

    def is_ready(self, model_id):
        return model_id in MODELS and self.path(model_id).is_file()

    def options(self):
        return [{"id": key, "name": model.label, "installed": self.is_ready(key),
                 "language": model.language, "available": self.is_ready(key) and bool(shutil.which(self.executable))}
                for key, model in MODELS.items()]

    def download(self, key, progress=None):
        # This method is called only by the host UI or local provisioning CLI.
        entry = MODELS[key]
        target = self.path(key)
        if target.is_file():
            return target
        self.directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.directory, prefix="download-") as staging:
            source = download_model_file(entry.repo, entry.filename, REVISIONS[entry.repo], staging, progress)
            with source.open("rb") as model:
                if model.read(4) != b"lmgg":
                    raise ValueError("Downloaded file is not a Whisper GGML model.")
            source.replace(target)
        return target

    async def transcribe(self, model_id, language, recording):
        if not self.is_ready(model_id) or not shutil.which(self.executable):
            raise RuntimeError("Whisper model or executable is unavailable.")
        language = MODELS[model_id].language or language
        with tempfile.TemporaryDirectory(prefix="voxfederaide-stt-") as temp:
            directory = Path(temp)
            audio = directory / "audio"
            wav = directory / "audio.wav"
            output = directory / "transcript"
            audio.write_bytes(recording)
            await run(["ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe",
                       "-f", audio_format(recording), "-i", str(audio), "-t", "120", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                       str(wav)], timeout=30)
            argv = [self.executable, "-m", str(self.path(model_id)), "-f", str(wav),
                    "-l", language, "-oj", "-of", str(output),
                    "-t", str(min(8, os.cpu_count() or 1))]
            if self.device == "cpu":
                await run(argv + ["-ng"], timeout=150)
            else:
                try:
                    # Disable optional CUDA flash attention for Pascal builds.
                    gpu_flags = [] if os.environ.get("VOXFEDERAIDE_WHISPER_FLASH") == "1" else ["-nfa"]
                    log = await run(argv + gpu_flags, timeout=150)
                    if self.device == "cuda" and (b"using CUDA" not in log or b"failed to initialize CUDA" in log):
                        raise RuntimeError("Whisper did not initialize a CUDA GPU.")
                except RuntimeError:
                    if self.device != "auto":
                        raise
                    await run(argv + ["-ng"], timeout=150)
            with output.with_suffix(".json").open(encoding="utf-8") as result:
                segments = json.load(result)["transcription"]
            return "".join(segment["text"] for segment in segments).strip()


def audio_format(data):
    # Restrict input to single audio files. Formats such as concat and HLS
    # can open other paths or make network requests and are never accepted.
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return "wav"
    if data.startswith(b"OggS"):
        return "ogg"
    if data.startswith(b"fLaC"):
        return "flac"
    if data.startswith(b"ID3") or (len(data) > 2 and data[0] == 255 and data[1] & 0xE0 == 0xE0):
        return "mp3"
    if data[4:8] == b"ftyp":
        return "mov"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "matroska"
    raise ValueError("Unsupported recording format.")


async def run(argv, timeout):
    process = await asyncio.create_subprocess_exec(
        *argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout)
    except BaseException as exc:
        if process.returncode is None:
            process.kill()
        await process.communicate()
        if isinstance(exc, TimeoutError):
            raise RuntimeError("Audio processing timed out.") from None
        raise
    if process.returncode:
        raise RuntimeError(f"{Path(argv[0]).name} failed ({process.returncode}).")
    return output
