# VoxFederaide on the LAN

VoxFederaide serves text-to-speech, voice design, and Whisper transcription.
The default LAN client URL is `http://voxfederaide:8080`. Set up a LAN DNS alias
named `voxfederaide`, or publish `voxfederaide.local` over mDNS on the server. FedLite
and Mobile try the mDNS name when the short name cannot be resolved. The gateway
can bind to a private LAN address and use a separate llama-server on loopback.

## Connect a FedLite client

Install `ffplay` (from FFmpeg) or `mpv` on the client for streaming playback.

1. In FedLite run `/voice server http://voxfederaide:8080`.
2. Run `/voice account <name>`, copy that account’s token to the clipboard, and run
   `/voice key`. FedLite saves it in the selected keystore for that server.
3. Open `/edit Example` to choose or design that agent's voice. You can also
   run `/edit Example voice use shared/Example` and `/edit Example voice yes` directly.
4. Use `/edit Example voice preview` to audition the current voice or draft.
   Use `/edit Example voice no` to silence only Example.

Name the voice after the agent when accepting it. For example, account
tokens for two different people can both access a voice named `Example`, and
each account receives its own reference. When the account has no private
Example voice, VoxFederaide uses the shared Example sample if present. Existing clients
can keep using `shared/Example`. Server operators can map legacy IDs to agent
names in `voice-aliases.json` in the VoxFederaide data directory.
To create a voice from FedLite, run `/edit Example voice design Example <directions>`,
preview the result, then accept it.

Use `/voice models` to see server models and `/voice model <id>` to select
a transcription model. Use `/voice transcribe /path/to/audio.wav` to test a
saved recording. `/voice stt yes` enables microphone recording. Hold F12 or
Ctrl+R and release to transcribe. `/voice send yes` sends on release and
`/voice hotword yes` enables live wakeword detection.

## Operate the gateway

Run these commands from the VoxFederaide directory. The launcher creates a fresh
Python environment at `~/.local/share/voxfederaide/venv` if needed and installs the
dependencies from `requirements.txt`. Set `VOXFEDERAIDE_VENV` to use a different
environment.

```sh
./run.sh
./run.sh serve --create-user example-account
./run.sh serve --copy-key example-account
```

`--create-user` issues or rotates a token. Run `--copy-key` to reuse a token
on a Wayland or X11 desktop. Each client account should have its own token.
In the Textual TUI, open **API keys** or press **Ctrl+K**. The **VoxFederaide
clients** tab lets you enter, generate, save, and copy an account key for
either HTTP or HTTPS. Saving a replacement requires confirmation because the
old key stops working.

The **llama-server** tab sets the upstream key that VoxFederaide sends to its
loopback backend. If you start llama-server separately, use the key it already
accepts. VoxFederaide starts a managed llama-server with an anonymous pipe for
`--api-key-file`. Saving a key takes effect on new VoxFederaide requests and leaves
the running llama-server's own configuration in place. Update both sides when
rotating its key.

On a host that used VoxFederaide's legacy key files, stop the older gateway and
run `./run.sh serve --migrate-keyring` from a session with access to the unlocked
system keyring. The **API keys → Migrate legacy keys** action does the same
after confirmation. Both preserve the existing tokens and remove the old files
only after verifying the installed keyring entries. If a separately managed
backend referenced VoxFederaide's old `llama-server-api-key` file, change its launch
command to `./run.sh backend` followed by its llama-server options, omitting
`--api-key-file`. The service must run as the same user with access to the
keyring session.

The default host data directory is `~/.local/share/voxfederaide`, configurable with
`VOXFEDERAIDE_DATA`. Keep the certificate private key on the server. Place shared WAV
references in the data directory’s `shared-voices` folder.
Both transports authenticate synthesis, voice design, transcription, and
catalog reads. `/health` exposes only liveness.

To run the gateway in LAN HTTP mode with an existing TTS backend:

```sh
./run.sh serve --host "$VOXFEDERAIDE_BIND_IP" --client-host voxfederaide --port 8080 --http
```

HTTP binds to a private IP or loopback and accepts only peers in the configured
subnet. IPv4 defaults to the bind address's /24 and private IPv6 to its /64.
The bind address and client hostname are separate settings. In the TUI, use
**Client hostname** to change the displayed URL. With Avahi, advertise the
default name with `avahi-publish-address -a -R voxfederaide.local "$VOXFEDERAIDE_BIND_IP"`
or configure the equivalent alias in your LAN DNS.
Set `--lan-subnet` when the LAN uses a different prefix. HTTP sends tokens,
text, and audio unencrypted. Use HTTPS on networks you do not trust.

```sh
./run.sh serve --create-certificate "$VOXFEDERAIDE_BIND_IP"
./run.sh serve --host "$VOXFEDERAIDE_BIND_IP" --port 8080 \
  --cert ~/.local/share/voxfederaide/lan-cert.pem --key ~/.local/share/voxfederaide/lan-key.pem
```

For HTTPS with this certificate, copy the public `lan-cert.pem` to each
client, then set the HTTPS URL with the IP on the certificate and use
`/voice cert /path/to/lan-cert.pem`. Run `/voice key` when changing schemes,
since FedLite saves tokens per server URL.

The gateway streams WAV on `POST /v1/audio/speech` (also `/tts`) and applies
per-account and global queue limits. Qwen3-TTS 1.7B Base is the default. It
uses the reference audio and optional transcript for direct speech. Preserve
the Qwen VoiceDesign workflow to prepare new reference samples.

To use delivery guidance, download **VoxCPM2** from **Model downloads** and
select it under **TTS backend** before starting the gateway. When two gateways
run side by side, each needs its own frontend and loopback backend ports.
The headless equivalent uses `./run.sh serve --tts-model voxcpm2 --backend-port
<loopback-port>` after starting llama-server with the installed VoxCPM2 files.
The host can provision either pair with `./run.sh serve --download-model
voxcpm2` or `./run.sh serve --download-model qwen3-base`.

VoxCPM2 enables `POST /v1/audio/speech/guided` when its backend is online.
VoxFederaide waits for each VoxCPM2 clip to finish before sending audio, which
prevents gaps during playback when synthesis is slower than real time.
FedLite clients opt in with `/voice guidance yes`. The agent’s current affect
drives a delivery direction for the same reply and reference voice. Ordinary
speech and `/readback` keep the reply text as written. Qwen Base leaves the
guided endpoint unavailable. The VoxFederaide client does not select the TTS model.

Set `VOXFEDERAIDE_DESIGN_PYTHON` to the interpreter in a separate environment
with Qwen VoiceDesign, PyTorch, and SoundFile. The model must be cached or
available at the local path in `VOXFEDERAIDE_DESIGN_MODEL`. Clients can generate
a preview with `/edit <agent> voice design <id> <directions>` and explicitly
accept it into their private voice catalog. The worker uses CPU by default.
Set `VOXFEDERAIDE_DESIGN_DEVICE=auto` to try CUDA and fall back to CPU if GPU
generation fails. The gateway log records which device produced each preview.
VoxCPM2 and Qwen Base reply synthesis run through llama-server and use its
GPU layer setting. The VoiceDesign PyTorch environment is separate.

## Whisper models and CUDA

Run `./run.sh` to open the Textual TUI. Set the bind IP, frontend port, and
transport, then press **Start / Check Gateway**. The TUI reuses a healthy
loopback TTS backend and shows when a separately started VoxFederaide gateway is
already online. It stops processes it started when you stop the gateway or
exit the TUI. Select an STT model and press **Download selected model** to
install it for clients, including when the gateway is running headlessly. The
operator can also run `./run.sh serve --download-model small`. The TUI shows
transfer progress and follows the headless gateway and TTS backend logs.
The API lists models and their installed and available status.

For live wakewords, choose **Zipformer streaming English** in the model
dropdown or run `./run.sh serve --download-model zipformer-en`. FedLite
uses the main FEDERaiDE trigger phrases by default. Change phrases with
`/voice triggers <start|stop|send|delete|agent> <phrases>` and adjust speech
detection with `/voice vad <energy|silence|preroll|minimum> <value>`.
Use `/mictest` to monitor audio levels, detected text, and simulated actions.
The server supports `VOXFEDERAIDE_ZIPFORMER_THREADS`,
`VOXFEDERAIDE_ZIPFORMER_DECODING`, and `VOXFEDERAIDE_ZIPFORMER_PATHS`.

The model list includes multilingual Tiny, Small, Medium, Large v3, Large v3
Turbo, and Indic fine-tunes. The endpoint is
`POST /v1/audio/transcriptions`, with multipart fields `file`, `model`
and optional `language`. The server accepts recordings up to 16 MiB and
processes the first 120 seconds using FFmpeg and Whisper. Downloads use a fixed
catalog and clients can select installed models only.

VoxFederaide leaves the existing Pascal TTS CUDA 12.4 build in place. The server
TUI preserves that runtime by default when launching TTS. Set
`VOXFEDERAIDE_TTS_CUDA_LIBS` to your runtime library path, or to an empty value
to use the configured binary's native runtime on a newer system.

For transcription, point `VOXFEDERAIDE_WHISPER_CLI` at a whisper.cpp CLI built
with `-DGGML_CUDA=ON`. On Pascal, build with the installed CUDA 12.4 toolkit,
GCC 13, and `-DCMAKE_CUDA_ARCHITECTURES=61`. On newer hardware use a
driver-compatible CUDA toolkit and the matching architecture, such as
`86`, `89`, or `90`. Use `VOXFEDERAIDE_WHISPER_FLASH=1` to enable flash
attention on supported newer cards. VoxFederaide defaults to `auto` GPU
selection and retries on CPU after a GPU failure. Set
`VOXFEDERAIDE_STT_DEVICE=cpu` for CPU-only operation or `cuda` to require CUDA.
