"""Operator-managed streaming Zipformer models."""
import importlib.util
import os
import re
import tempfile
from pathlib import Path
from threading import Lock

from whisper_models import download_model_file

ZIPFORMER = "zipformer-en"
REPO = "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-02-21"
REVISION = "bfbb11950302dad9955f8ede01f0e768595e4fba"
FILES = ("tokens.txt", *(f"{part}-epoch-99-avg-1.int8.onnx" for part in ("encoder", "decoder", "joiner")))
DEFAULT_TRIGGERS = {
    "start": "AGENT, ASSISTANT, COMPUTER",
    "stop": "STOP LISTENING, END DICTATION",
    "send": "EXECUTE, FINISH, SEND IT",
    "delete": "DELETE LAST, REMOVE LAST, SCRAP THAT",
    "agent": "ATTENTION",
}


def words(phrase):
    return " ".join(re.findall(r"[^\W_]+", phrase.upper()))


class Wakewords:
    def __init__(self, config=None):
        config = {} if config is None else config
        triggers = config.get("triggers", {})
        targets = config.get("agents", [])
        if not isinstance(triggers, dict) or not isinstance(targets, list) or len(targets) > 64:
            raise ValueError("Invalid wakeword configuration.")
        self.triggers = DEFAULT_TRIGGERS.copy()
        for action, phrases in triggers.items():
            if action not in self.triggers or not isinstance(phrases, str) or len(phrases) > 400:
                raise ValueError("Invalid wakeword phrases.")
            self.triggers[action] = phrases
        if any(not isinstance(agent, str) or not 0 < len(agent) <= 80 for agent in targets):
            raise ValueError("Invalid agent list.")
        self.targets = sorted((words(agent) for agent in targets), key=len, reverse=True)

    def match(self, text):
        text = f" {words(text)} "
        for action in ("delete", "stop", "send", "agent", "start"):
            if action == "agent":
                keyword = words(self.triggers[action])
                if keyword:
                    for target in self.targets:
                        if target and f" {keyword} {target} " in text:
                            return "start", target
            else:
                for phrase in map(words, self.triggers[action].split(",")):
                    if phrase and f" {phrase} " in text:
                        return action, ""
        return "", ""


class WakewordModels:
    def __init__(self, directory):
        self.path = Path(directory) / ZIPFORMER
        self.recognizer = None
        self.lock = Lock()

    def options(self):
        installed = all((self.path / name).is_file() for name in FILES)
        return [{"id": ZIPFORMER, "name": "Zipformer streaming English", "language": "en",
                 "installed": installed, "available": installed and importlib.util.find_spec("sherpa_onnx") is not None}]

    def download(self, progress=None):
        if self.options()[0]["installed"]:
            return self.path
        self.path.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.path, prefix="download-") as staging:
            for index, filename in enumerate(FILES, 1):
                def report(done, total):
                    fraction = done / total if total else 0
                    progress(int((index - 1 + fraction) * 100), len(FILES) * 100)
                download_model_file(REPO, filename, REVISION, staging, report if progress else None)
                if progress:
                    progress(index * 100, len(FILES) * 100)
            for filename in FILES:
                (Path(staging) / filename).replace(self.path / filename)
        return self.path

    def stream(self):
        with self.lock:
            if self.recognizer is None:
                import sherpa_onnx

                tokens, encoder, decoder, joiner = (str(self.path / name) for name in FILES)
                self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                    tokens=tokens, encoder=encoder, decoder=decoder, joiner=joiner,
                    num_threads=int(os.getenv("VOXFEDERAIDE_ZIPFORMER_THREADS", "2")),
                    sample_rate=16000, feature_dim=80,
                    decoding_method=os.getenv("VOXFEDERAIDE_ZIPFORMER_DECODING", "modified_beam_search"),
                    max_active_paths=int(os.getenv("VOXFEDERAIDE_ZIPFORMER_PATHS", "14")),
                    enable_endpoint_detection=True,
                )
        stream = self.recognizer.create_stream()
        return ZipformerStream(self.recognizer, stream)

class ZipformerStream:
    def __init__(self, recognizer, stream):
        self.recognizer = recognizer
        self.stream = stream

    def decode(self, pcm):
        import numpy as np

        self.stream.accept_waveform(16000, np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768)
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        text = self.recognizer.get_result(self.stream)
        if self.recognizer.is_endpoint(self.stream):
            self.reset()
        return text

    def reset(self):
        self.recognizer.reset(self.stream)
