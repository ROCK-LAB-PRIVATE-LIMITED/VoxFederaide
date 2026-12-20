# VoxFederaide

VoxFederaide is a self-hosted voice gateway for FedLite and FEDERaiDE Mobile. It
serves speech through llama.cpp, dictation through whisper.cpp, and optional
English wakeword detection through Zipformer. Each client account has its own
reference voices. The host runs the Textual terminal UI to manage the gateway,
accounts, and models.

## Install

Use a Linux or macOS terminal with Bash, Python 3, and either Python's `venv`
module or `uv`. Have a compatible llama.cpp build with `llama-server` for
your machine. Install Git for the web installer. The optional whisper.cpp
CPU build also needs CMake and a C/C++ toolchain.
Install FFmpeg for dictation and audio conversion. VoiceDesign can use `uv`
or an existing Python 3.12 installation.

From a clone or an extracted source archive:

```sh
bash install.sh
```

Or download and run the bootstrap with either tool:

```sh
curl -fsSL https://raw.githubusercontent.com/ROCK-LAB-PRIVATE-LIMITED/VoxFederaide/main/webinstall.sh | bash
wget -qO- https://raw.githubusercontent.com/ROCK-LAB-PRIVATE-LIMITED/VoxFederaide/main/webinstall.sh | bash
```

The bootstrap clones into `$XDG_DATA_HOME/voxfederaide/source` (normally
`~/.local/share/voxfederaide/source`). Set `VOXFEDERAIDE_INSTALL_DIR` to use another
location. The installer creates an isolated gateway environment and asks
where your existing llama.cpp checkout, build directory, or executable is.
It saves the path for future launches. It reuses an existing `whisper-cli`
or offers to build a CPU copy for dictation. It shows the model card and asks for agreement before each model
download. A blank answer skips that model. Allow several gigabytes if you
enable both speech models and VoiceDesign.

- **Qwen3-TTS Base** is the default speech model. **VoxCPM2** adds delivery
  guidance. Both need a reference WAV for each voice.
- **Whisper Small** is the suggested multilingual dictation model. Install
  additional Whisper sizes and Indic variants from the server UI.
- **Zipformer** provides English wakeword detection for FedLite.
- **Qwen VoiceDesign** creates new reference voices. It has its own optional
  CPU environment so it does not change the gateway or an existing CUDA setup.

After setup, the installer opens the TUI. Use `./run.sh` to reopen it.
Use `--no-launch`, `--skip-models`, or `--skip-backends` to skip those steps.
An unattended install creates the gateway environment and skips interactive
downloads and launch.

## Start and connect

1. Open **API keys** in the TUI and create a distinct client account and token.
   VoxFederaide needs an unlocked [system keyring](https://keyring.readthedocs.io/en/latest/), such as Secret Service on Linux or Keychain on macOS.
2. Select a TTS backend and press **Start / Check Gateway**. The default bind
   address is `127.0.0.1` on port `8080`.
3. For LAN use, bind to the host's private IP. Use the gateway address and
   port in every client. If the host firewall filters incoming traffic, allow
   TCP `8080` from the intended LAN subnet only. Use HTTPS on untrusted
   networks. On trusted LAN HTTP, the gateway can limit clients to a private
   subnet, but traffic is unencrypted.
4. In FedLite, use `/voice server <URL>`, `/voice account <name>`, and
   `/voice key`. In FEDERaiDE Mobile, open **Voice → VoxFederaide** and fill in
   the server URL, username, and API key.
5. Design a voice, preview it, and accept it for
   the agent. Private voices can share an agent name across accounts. A clean
   checkout starts with an empty voice library.

To switch llama.cpp builds, edit the path in the TUI and select
**Save llama-server path**. The next backend launch uses the new path.
`VOXFEDERAIDE_LLAMA_SERVER` overrides the saved path when opening the TUI.
Set `VOXFEDERAIDE_WHISPER_CLI` to select an existing Whisper build. VoxFederaide can use a
compatible GPU build for either backend. Follow the
upstream [llama.cpp TTS instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal/tts.md)
and [whisper.cpp build instructions](https://github.com/ggml-org/whisper.cpp).
The [operator manual](FED_LITE_TTS_MANUAL.md) covers LAN DNS, TLS, Pascal CUDA
12.4, headless serving, and client commands.

## Data and licensing

Client and llama-server API keys live in the system keyring. For an older
installation, stop the old gateway and choose **API keys → Migrate legacy keys**,
or run `./run.sh serve --migrate-keyring`. See the operator manual if an external
llama-server service uses the old API key file.

The application stores certificates, voice references, and models under
`$XDG_DATA_HOME/voxfederaide` (normally `~/.local/share/voxfederaide`).
Existing installations continue to use their previous default data directory
and keyring credentials when the new default directory does not exist.
For a custom installation, set `VOXFEDERAIDE_DATA` to the existing data directory.
Update service definitions to use the `VOXFEDERAIDE_` environment variable prefix.
The new LAN default is `http://voxfederaide:8080`. Publish the new hostname
before switching clients to it, or keep using your configured server URL.

Operators can put deliberately shared
WAVs in the `shared-voices` subdirectory. Personal audio and credentials
belong in the data directory. The source is licensed under [Apache 2.0](LICENSE).
Downloaded models retain the terms of their respective model cards.
