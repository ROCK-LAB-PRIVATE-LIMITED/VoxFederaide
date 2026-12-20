#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
data_root=${XDG_DATA_HOME:-"$HOME/.local/share"}
default_data="$data_root/voxfederaide"
legacy_data="$data_root/"fed"voice"
if [[ ! -e "$default_data" && -d "$legacy_data" ]]; then
    default_data=$legacy_data
fi
data_dir=${VOXFEDERAIDE_DATA:-"$default_data"}
voice_venv=${VOXFEDERAIDE_VENV:-"$data_dir/venv"}
voice_python="$voice_venv/bin/python"
installed="$voice_venv/.voxfederaide-requirements.txt"
umask 077

if [[ ! -x "$voice_python" ]]; then
    mkdir -p -- "$(dirname -- "$voice_venv")"
    if command -v uv >/dev/null; then
        uv venv "$voice_venv"
    else
        python3 -m venv "$voice_venv"
    fi
fi

if ! cmp -s requirements.txt "$installed"; then
    if command -v uv >/dev/null; then
        uv pip install --python "$voice_python" -r requirements.txt
    else
        "$voice_python" -m ensurepip
        "$voice_python" -m pip install -r requirements.txt
    fi
    cp requirements.txt "$installed"
fi

case "${1:-}" in
    --setup-only) exit 0 ;;
    setup-models) shift; exec "$voice_python" -B install_models.py "$@" ;;
    backend) shift; exec "$voice_python" -B serve.py --run-llama "$@" ;;
    serve) shift; exec "$voice_python" -B serve.py "$@" ;;
    *) exec "$voice_python" -B voxfederaide.py "$@" ;;
esac
