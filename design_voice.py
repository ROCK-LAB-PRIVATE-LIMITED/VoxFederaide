"""Qwen VoiceDesign worker. Run this with the separate Qwen environment."""
import json
import os
import sys
from pathlib import Path


def main():
    import soundfile
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    request = json.load(sys.stdin)
    model_path = os.environ.get("VOXFEDERAIDE_DESIGN_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    if not Path(model_path).is_dir():
        model_path = snapshot_download(model_path, local_files_only=True)
    device = "cpu"
    if os.environ.get("VOXFEDERAIDE_DESIGN_DEVICE", "cpu") in ("auto", "cuda") and torch.cuda.is_available():
        device = "cuda"

    def generate(target):
        dtype = torch.float32
        if target == "cuda":
            # Pascal has no native BF16. FP16 keeps the reference designer
            # within the VRAM left by the live GGUF backend.
            dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        model = Qwen3TTSModel.from_pretrained(model_path, device_map=target, dtype=dtype, local_files_only=True)
        return model.generate_voice_design(text=request["input"], language="Auto", instruct=request["instructions"])

    if device == "cuda":
        try:
            wavs, rate = generate(device)
        except RuntimeError:
            device = "cpu"
    if device == "cpu":
        wavs, rate = generate(device)
    output = Path(sys.argv[1])
    soundfile.write(output, wavs[0], rate, subtype="PCM_16")
    output.with_suffix(".device").write_text(device, encoding="ascii")


if __name__ == "__main__":
    main()
