"""Offer the operator optional, consented downloads for a new installation."""
import os
import shutil
import subprocess
from pathlib import Path

import httpx
from huggingface_hub import snapshot_download

from serve import confirm_model_download, data_directory, model_description, model_manager
from tts_models import QWEN, VOXCPM, TTSModels
from voice_api import voice_design_python
from wakeword_models import ZIPFORMER, WakewordModels

DESIGN_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
DESIGN_REVISION = "5ecdb67327fd37bb2e042aab12ff7391903235d3"


def install_design(data):
    venv = data / "design-venv"
    python = venv / "bin/python"
    if not python.exists():
        if shutil.which("uv"):
            subprocess.run(["uv", "venv", "--seed", "--python", "3.12", str(venv)], check=True)
        else:
            interpreter = shutil.which("python3.12")
            if interpreter is None:
                raise RuntimeError("Optional VoiceDesign requires uv or Python 3.12.")
            subprocess.run([interpreter, "-m", "venv", str(venv)], check=True)
    pip = [str(python), "-m", "pip", "install"]
    torch = ["torch==2.6.0", "torchaudio==2.6.0"]
    if os.uname().sysname == "Linux":
        torch = ["--index-url", "https://download.pytorch.org/whl/cpu", *torch]
    subprocess.run([*pip, *torch], check=True)
    subprocess.run([*pip, "qwen-tts==0.1.1"], check=True)
    target = data / "design-model"
    snapshot_download(DESIGN_REPO, revision=DESIGN_REVISION, local_dir=target, token=False,
                      allow_patterns=["*.safetensors", "*.json", "*.txt"])
    (target / ".voxfederaide-ready").touch()


def main():
    data = data_directory().resolve()
    tts = TTSModels(data)
    whisper = model_manager()
    wakewords = WakewordModels(data / "models")
    offers = [(*model_description(key), tts.installed(key), tts.download, (key,))
              for key in (QWEN, VOXCPM)]
    offers.extend([
        (*model_description("small"), whisper.is_ready("small"), whisper.download, ("small",)),
        (*model_description(ZIPFORMER), wakewords.options()[0]["installed"],
         wakewords.download, ()),
        ("Qwen VoiceDesign (optional separate CPU environment)", DESIGN_REPO,
         bool(voice_design_python(data)), install_design, (data,)),
    ])
    failed = False
    for label, repository, installed, download, args in offers:
        if installed:
            print(f"Already configured: {label}")
        elif confirm_model_download(label, repository):
            try:
                download(*args)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, httpx.HTTPError) as error:
                print(f"Could not finish {label}: {error}")
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
