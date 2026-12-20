#!/usr/bin/env bash
set -euo pipefail
umask 077

# A function keeps the bootstrap from running before a piped download finishes.
main() {
    local repo=https://github.com/ROCK-LAB-PRIVATE-LIMITED/VoxFederaide.git
    local data_root=${XDG_DATA_HOME:-"$HOME/.local/share"}
    local default_data="$data_root/voxfederaide"
    local legacy_data="$data_root/"fed"voice"
    if [[ ! -e "$default_data" && -d "$legacy_data" ]]; then
        default_data=$legacy_data
    fi
    local destination=${VOXFEDERAIDE_INSTALL_DIR:-"$default_data/source"}
    if [[ -e "$destination" ]]; then
        printf 'Install folder already exists: %s\nRun its install.sh to resume, or set VOXFEDERAIDE_INSTALL_DIR to a new folder.\n' "$destination" >&2
        return 1
    fi
    mkdir -p -- "$(dirname -- "$destination")"
    git clone --depth 1 --branch main -- "$repo" "$destination"
    exec bash "$destination/install.sh" "$@"
}

main "$@"
