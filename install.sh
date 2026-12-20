#!/usr/bin/env bash
set -euo pipefail
invocation_dir=$PWD
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
umask 077

launch=true
models=true
backends=true
for option in "$@"; do
    case "$option" in
        --no-launch) launch=false ;;
        --skip-models) models=false ;;
        --skip-backends) backends=false ;;
        -h|--help)
            printf 'Usage: ./install.sh [--no-launch] [--skip-models] [--skip-backends]\n'
            exit 0 ;;
        *) printf 'Unknown option: %s\n' "$option" >&2; exit 2 ;;
    esac
done

data_root=${XDG_DATA_HOME:-"$HOME/.local/share"}
default_data="$data_root/voxfederaide"
legacy_data="$data_root/"fed"voice"
if [[ ! -e "$default_data" && -d "$legacy_data" ]]; then
    default_data=$legacy_data
fi
data_dir=${VOXFEDERAIDE_DATA:-"$default_data"}
mkdir -p -- "$data_dir"
data_dir=$(cd -- "$data_dir" && pwd -P)
export VOXFEDERAIDE_DATA="$data_dir"

bash ./run.sh --setup-only
if ! { exec 3<>/dev/tty; } 2>/dev/null; then
    printf 'Python environment ready. Re-run ./install.sh in a terminal to choose downloads and open the TUI.\n'
    exit 0
fi

confirm() {
    local answer
    printf '%s [y/N] ' "$1" >&3
    read -r answer <&3 && [[ $answer =~ ^([yY]|[yY][eE][sS])$ ]]
}

configure_llama() {
    local path default candidate absolute pending
    default=${VOXFEDERAIDE_LLAMA_SERVER:-}
    if [[ -z $default && -r "$data_dir/llama-server.path" ]]; then
        IFS= read -r default <"$data_dir/llama-server.path"
    fi
    if [[ -z $default ]]; then
        default=$(command -v llama-server || true)
        if [[ -z $default && -x "$HOME/llama.cpp/build/bin/llama-server" ]]; then
            default="$HOME/llama.cpp/build/bin/llama-server"
        fi
    fi
    printf '\nSelect your existing llama.cpp checkout, build directory or llama-server executable.\n' >&3
    while true; do
        if [[ -n $default ]]; then
            printf 'Path [%s] (or skip): ' "$default" >&3
        else
            printf 'Path (leave blank to configure it later in the TUI): ' >&3
        fi
        IFS= read -r path <&3 || return 0
        path=${path:-"$default"}
        if [[ -z $path || $path == skip ]]; then return; fi
        case "$path" in
            "~/"*) path="$HOME/${path:2}" ;;
        esac
        if [[ $path != /* ]]; then path="$invocation_dir/$path"; fi
        for candidate in "$path" "$path/llama-server" "$path/bin/llama-server" "$path/build/bin/llama-server"; do
            if [[ -f $candidate && -x $candidate ]]; then
                absolute="$(cd -- "$(dirname -- "$candidate")" && pwd -P)/$(basename -- "$candidate")"
                pending=$(mktemp "$data_dir/.llama-server.path.XXXXXX")
                printf '%s\n' "$absolute" >"$pending"
                mv -f -- "$pending" "$data_dir/llama-server.path"
                printf 'Using llama-server at %s.\n' "$absolute"
                return
            fi
        done
        printf 'Could not find an executable llama-server at that path.\n' >&3
    done
}

install_backend() {
    local executable=$1 repository=$2 tag=$3 revision=$4 source binary
    shift 4
    if [[ -x "$data_dir/bin/$executable" ]]; then return; fi
    binary=${VOXFEDERAIDE_WHISPER_CLI:-whisper-cli}
    if [[ -x $binary ]] || command -v "$binary" >/dev/null || command -v "$executable" >/dev/null; then return; fi
    if ! confirm "Build the missing $executable CPU backend from $repository ($tag)?"; then return; fi
    source="$data_dir/build/$executable-$tag"
    mkdir -p -- "$data_dir/build" "$data_dir/bin"
    if [[ ! -d "$source/.git" ]]; then
        git clone --quiet --depth 1 --branch "$tag" "$repository" "$source"
    fi
    if [[ $(git -C "$source" rev-parse HEAD) != "$revision" ]]; then
        printf 'Unexpected revision in %s.\n' "$source" >&2
        return 1
    fi
    cmake -S "$source" -B "$source/build" -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=OFF "$@"
    cmake --build "$source/build" --target "$executable" --parallel "${VOXFEDERAIDE_BUILD_JOBS:-2}"
    install -m 0700 -- "$source/build/bin/$executable" "$data_dir/bin/$executable"
}

if $backends; then
    configure_llama
    install_backend whisper-cli https://github.com/ggml-org/whisper.cpp.git v1.8.3 \
        2eeeba56e9edd762b4b38467bab96c2517163158 -DWHISPER_BUILD_TESTS=OFF
fi

setup_status=0
if $models && ! bash ./run.sh setup-models <&3 >&3; then
    printf 'Some optional downloads did not finish. Re-run this installer to retry them.\n' >&2
    setup_status=1
fi
if ! command -v ffmpeg >/dev/null; then
    printf 'Install FFmpeg through your package manager for transcription and audio conversion.\n'
fi
printf 'VoxFederaide is ready in %s. Start the gateway from the TUI when you want clients to connect.\n' "$PWD"
if $launch; then
    exec bash ./run.sh <&3 >&3
fi
exit "$setup_status"
