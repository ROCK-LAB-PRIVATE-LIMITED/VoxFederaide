import os
import time
import socket
import logging
import threading
import subprocess
from typing import Optional
from pathlib import Path
from api_keys_tui import APIKeysScreen
from serve import (
    DEFAULT_CLIENT_HOST, client_endpoint, data_directory, gateway_config, llama_environment, llama_server_path,
    model_description, model_manager, resolve_llama_server, save_llama_server_path,
)
from credentials import LlamaServerKey, llama_key_arguments
from whisper_models import MODELS
from wakeword_models import ZIPFORMER, WakewordModels
from tts_models import QWEN, TTS_MODELS, TTSModels, backend_matches

# Networking / API
import httpx
import uvicorn

# Textual TUI
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Header, Footer, Button, Input, Label, ProgressBar, RichLog, Select
from textual.screen import ModalScreen
from textual.binding import Binding
from rich.markup import escape

# ==============================================================================
# GLOBAL RUNTIME CONFIGURATION & STATE
# ==============================================================================
tts_models = TTSModels(data_directory())
qwen_model, qwen_projector = tts_models.paths(QWEN)
default_profile = next((profile for profile in TTS_MODELS if tts_models.installed(profile)), QWEN)
CONFIG = {
    "host": os.environ.get("VOXFEDERAIDE_HOST", "127.0.0.1"),
    "port": int(os.environ.get("VOXFEDERAIDE_PORT", "8080")),
    "backend_port": int(os.environ.get("VOXFEDERAIDE_BACKEND_PORT", "8091")),
    "tts_model": os.environ.get("VOXFEDERAIDE_TTS_PROFILE", default_profile),
    "ngl": "99",
    "model_path": os.environ.get("VOXFEDERAIDE_TTS_MODEL", str(qwen_model)),
    "mmproj_path": os.environ.get("VOXFEDERAIDE_TTS_MMPROJ", str(qwen_projector)),
}

def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

def clean_drag_drop_path(raw: str) -> str:
    path = raw.strip()
    if path.startswith("file://"):
        path = path[7:]
    if (path.startswith('"') and path.endswith('"')) or (path.startswith("'") and path.endswith("'")):
        path = path[1:-1]
    return os.path.expanduser(path.replace("\\ ", " "))

# ==============================================================================
# LOG INTERCEPTION
# ==============================================================================
class TuiLogHandler(logging.Handler):
    def __init__(self, callback):
        super().__init__()
        self.callback = callback

    def emit(self, record):
        self.callback(escape(self.format(record)))

# ==============================================================================
# ONBOARDING WIZARD MODAL (DRAG & DROP READY)
# ==============================================================================
class WizardScreen(ModalScreen):
    CSS = """
    WizardScreen {
        align: center middle;
        background: rgba(0, 0, 0, 0.7);
    }
    #wizard-box {
        width: 75;
        max-width: 100%;
        height: auto;
        max-height: 100%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    .wizard-hint {
        color: $accent;
        margin-bottom: 1;
    }
    .step-input {
        margin-bottom: 1;
    }
    #wizard-btn-row {
        align-horizontal: right;
        height: auto;
    }
    """

    def __init__(self, current_cfg):
        super().__init__()
        self.cfg = current_cfg
        self.step = 1

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="wizard-box"):
            yield Label("[bold magenta]FED-LITE Guided Path Setup[/bold magenta]", id="wizard-title")
            yield Label("Drag & drop files from your file manager directly into inputs.", classes="wizard-hint")

            yield Label("1. llama.cpp checkout, build directory, or llama-server executable:")
            yield Input(value=self.cfg["llama_bin"], id="wiz-bin", classes="step-input")

            yield Label("2. Base Qwen3-TTS Model GGUF:")
            yield Input(value=self.cfg["model_path"], id="wiz-model", classes="step-input")

            yield Label("3. Multimodal Projector (mmproj) GGUF:")
            yield Input(value=self.cfg["mmproj_path"], id="wiz-mmproj", classes="step-input")


            yield Label("", id="wizard-error", markup=False)
            with Horizontal(id="wizard-btn-row"):
                yield Button("Cancel", variant="error", id="btn-wiz-cancel")
                yield Button("Apply & Save", variant="success", id="btn-wiz-save")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-wiz-save":
            try:
                self.cfg["llama_bin"] = save_llama_server_path(clean_drag_drop_path(self.query_one("#wiz-bin", Input).value))
            except (OSError, ValueError) as error:
                self.query_one("#wizard-error", Label).update(str(error))
                return
            self.cfg["model_path"] = clean_drag_drop_path(self.query_one("#wiz-model", Input).value)
            self.cfg["mmproj_path"] = clean_drag_drop_path(self.query_one("#wiz-mmproj", Input).value)
            self.dismiss(self.cfg)
        else:
            self.dismiss(None)


class ModelAgreement(ModalScreen[bool]):
    BINDINGS = [Binding("escape", "dismiss", "Cancel")]
    CSS = """
    ModelAgreement { align: center middle; background: $background 65%; }
    ModelAgreement Vertical { width: 72; max-width: 100%; height: auto;
                              border: round $primary; background: $surface; padding: 1 2; }
    ModelAgreement Horizontal { height: auto; margin-top: 1; }
    """

    def __init__(self, name, repository):
        super().__init__()
        self.model_label = name
        self.repository = repository

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(self.model_label, markup=False)
            yield Label(f"Review the model card and terms:\nhttps://huggingface.co/{self.repository}", markup=False)
            with Horizontal():
                yield Button("Cancel", id="model-decline")
                yield Button("Agree and download", id="model-agree", variant="primary")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "model-agree")


# ==============================================================================
# MAIN TEXTUAL TUI APPLICATION
# ==============================================================================
class FedLiteHubApp(App):
    CSS = """
    Screen {
        layout: vertical;
        background: #0f111a;
    }
    #main-container {
        height: 1fr;
    }
    #left-pane {
        width: 46%;
        border-right: heavy #2b3045;
        padding: 0 1;
    }
    #right-pane {
        width: 54%;
        padding: 0 1;
    }
    .panel-header {
        text-style: bold;
        background: #1c2033;
        color: #7aa2f7;
        padding: 0 1;
        margin-bottom: 1;
    }
    .config-label {
        color: #9aa5ce;
        margin-top: 1;
    }
    .cfg-input {
        background: #161822;
        border: tall #2b3045;
    }
    #btn-bar {
        margin-top: 1;
        height: auto;
    }
    #network-row, #network-row > Vertical {
        height: auto;
    }
    #log-box {
        height: 1fr;
        background: #10121b;
        border: tall #1c2033;
    }
    #lan-badge {
        color: #9ece6a;
        text-style: bold;
        margin-bottom: 1;
    }
    """

    BINDINGS = [
        Binding("ctrl+k", "open_api_keys", "API keys"),
        Binding("ctrl+o", "open_wizard", "Onboarding Wizard"),
        Binding("ctrl+s", "toggle_server", "Start/Stop"),
        Binding("ctrl+q", "quit", "Quit")
    ]

    def __init__(self):
        super().__init__()
        self.server_process: Optional[subprocess.Popen] = None
        self.uvicorn_server: Optional[uvicorn.Server] = None
        self.running = False
        self.lan_ip = get_lan_ip()
        self.log_offsets = {}

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="main-container"):
            # LEFT COLUMN: Configuration
            with VerticalScroll(id="left-pane"):
                yield Label("⚙ NETWORK & SERVER CONTROL", classes="panel-header")
                yield Label("Gateway stopped", id="lan-badge")
                with Horizontal(id="btn-bar"):
                    yield Button("Start / Check Gateway", variant="success", id="btn-toggle")
                    yield Button("Wizard", variant="primary", id="btn-wizard")
                yield Button("API keys", id="btn-api-keys")
                yield Label("Bind IP", classes="config-label")
                yield Input(value=CONFIG["host"], id="in-host", classes="cfg-input")
                yield Label("Client hostname (optional)", classes="config-label")
                yield Input(value=os.environ.get("VOXFEDERAIDE_CLIENT_HOST", ""), placeholder=DEFAULT_CLIENT_HOST,
                            id="in-client-host", classes="cfg-input")
                with Horizontal(id="network-row"):
                    with Vertical():
                        yield Label("Client LAN port", classes="config-label")
                        yield Input(value=str(CONFIG["port"]), id="in-port", classes="cfg-input")
                    with Vertical():
                        yield Label("GPU Layers (-ngl):", classes="config-label")
                        yield Input(value=CONFIG["ngl"], id="in-ngl", classes="cfg-input")

                yield Label("Transport", classes="config-label")
                yield Select([("LAN HTTP (no certificate)", "http"), ("HTTPS", "https")],
                             value="http", allow_blank=False, id="in-transport")
                yield Label("TTS backend", classes="config-label")
                yield Select([(entry.label, key) for key, entry in TTS_MODELS.items()],
                             value=CONFIG["tts_model"], allow_blank=False, id="in-tts-profile")
                yield Label("Internal llama.cpp port (advanced)", classes="config-label")
                yield Input(value=str(CONFIG["backend_port"]), id="in-backend-port", classes="cfg-input")
                yield Label("HTTP client subnet (optional)", classes="config-label")
                yield Input(value=os.environ.get("VOXFEDERAIDE_LAN_SUBNET", ""), id="in-subnet",
                            classes="cfg-input")
                yield Label("HTTPS certificate", classes="config-label")
                yield Input(value=os.environ.get("VOXFEDERAIDE_TLS_CERT", str(data_directory() / "lan-cert.pem")),
                            id="in-cert", classes="cfg-input")
                yield Label("HTTPS private key", classes="config-label")
                yield Input(value=os.environ.get("VOXFEDERAIDE_TLS_KEY", str(data_directory() / "lan-key.pem")),
                            id="in-key", classes="cfg-input")
                yield Label("Model downloads", classes="panel-header")
                yield Select([*((entry.label, key) for key, entry in MODELS.items()),
                              ("Zipformer streaming English (wakeword)", ZIPFORMER),
                              *((entry.label, key) for key, entry in TTS_MODELS.items())],
                             value="small", allow_blank=False, id="stt-model")
                yield Button("Download selected model", id="btn-stt-download")
                yield Label("", id="stt-download-status")
                yield ProgressBar(total=None, show_eta=False, id="stt-download-progress")

                yield Label("Qwen Base Model GGUF:", classes="config-label")
                yield Input(value=CONFIG["model_path"], id="in-model", classes="cfg-input")

                yield Label("Qwen mmproj GGUF:", classes="config-label")
                yield Input(value=CONFIG["mmproj_path"], id="in-mmproj", classes="cfg-input")

                yield Label("llama.cpp checkout, build directory, or executable:", classes="config-label")
                yield Input(value=llama_server_path(), id="in-bin", classes="cfg-input")
                yield Button("Save llama-server path", id="btn-save-bin")

            # RIGHT COLUMN: Server Logs
            with Vertical(id="right-pane"):
                yield Label("⚡ LIVE SERVER OUTPUT", classes="panel-header")
                yield RichLog(id="log-box", wrap=True, highlight=False, markup=True, max_lines=500)

        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#stt-download-progress", ProgressBar).display = False
        self.tail_server_logs()
        self.set_interval(0.5, self.tail_server_logs)
        self.log_msg(f"[green]FED-LITE Voice Hub Initialized.[/green] LAN IP: [bold cyan]{self.lan_ip}[/bold cyan]")
        self.log_msg("Press [bold magenta]Ctrl+O[/bold magenta] anytime for guided drag-and-drop path setup.")
        self.log_msg("Use Start / Check Gateway to launch a gateway or check an existing one.")
        if os.environ.get("VOXFEDERAIDE_AUTO_START") == "1":
            self.set_timer(0.1, self.start_all)
            return
        if "VOXFEDERAIDE_HOST" not in os.environ and self.lan_ip != CONFIG["host"]:
            endpoint = self.find_gateway(self.lan_ip, CONFIG["port"])
            if endpoint:
                self.query_one("#in-host", Input).value = self.lan_ip
                self.query_one("#in-transport", Select).value = endpoint.split(":", 1)[0]
                self.show_external_gateway(endpoint)
                return
        endpoint = self.find_gateway(CONFIG["host"], CONFIG["port"])
        if endpoint:
            self.query_one("#in-transport", Select).value = endpoint.split(":", 1)[0]
            self.show_external_gateway(endpoint)

    @staticmethod
    def endpoint(host, port, scheme):
        authority = f"[{host}]" if ":" in host else host
        return f"{scheme}://{authority}:{port}"

    def find_gateway(self, host, port):
        for scheme in ("http", "https"):
            endpoint = self.endpoint(host, port, scheme)
            try:
                response = httpx.get(f"{endpoint}/health", timeout=0.3, trust_env=False, verify=False)
                if response.is_success and response.json() == {"service": "VoxFederaide", "status": "online"}:
                    return endpoint
            except (httpx.HTTPError, ValueError):
                continue
        return None

    def show_external_gateway(self, endpoint):
        bind = httpx.URL(endpoint)
        try:
            address = self.advertised_endpoint(bind.host, bind.port, bind.scheme)
        except ValueError:
            address = endpoint
        self.query_one("#lan-badge", Label).update(f"External gateway · {address}")
        self.log_msg(escape(f"VoxFederaide is online at {endpoint}. Client URL: {address}."))

    def advertised_endpoint(self, host, port, scheme):
        name = self.query_one("#in-client-host", Input).value.strip()
        if not name:
            name = DEFAULT_CLIENT_HOST if scheme == "http" and host not in ("localhost", "127.0.0.1", "::1") else host
        return client_endpoint(name, port, scheme)

    def log_msg(self, text: str) -> None:
        box = self.screen_stack[0].query_one("#log-box", RichLog)
        box.write(text)

    def tail_server_logs(self):
        for filename, label in (("gateway.log", "Gateway"), ("tts-backend.log", "TTS")):
            try:
                with (data_directory() / filename).open("rb") as stream:
                    stat = os.fstat(stream.fileno())
                    file_id = stat.st_dev, stat.st_ino
                    previous, offset = self.log_offsets.get(filename, (None, 0))
                    if file_id != previous or stat.st_size < offset:
                        offset = max(0, stat.st_size - 8192)
                        if offset:
                            stream.seek(offset)
                            stream.readline()
                            offset = stream.tell()
                    stream.seek(offset)
                    data = stream.read(32768)
                    end = data.rfind(b"\n") + 1
                    self.log_offsets[filename] = file_id, offset + (end or (32768 if len(data) == 32768 else 0))
            except OSError:
                continue
            for line in data[:end].decode("utf-8", errors="replace").splitlines():
                self.log_msg(f"[dim]{label}[/dim] {escape(line)}")

    def action_open_wizard(self) -> None:
        if self.running:
            self.log_msg("[red]Stop the server before running path configuration![/red]")
            return

        def on_wizard_close(res):
            if res:
                self.query_one("#in-bin", Input).value = res["llama_bin"]
                self.query_one("#in-model", Input).value = res["model_path"]
                self.query_one("#in-mmproj", Input).value = res["mmproj_path"]
                self.log_msg("[green]llama-server path saved. Model paths applied for this session.[/green]")

        fields = {"llama_bin": "#in-bin", "model_path": "#in-model", "mmproj_path": "#in-mmproj"}
        config = {name: self.query_one(field, Input).value for name, field in fields.items()}
        self.push_screen(WizardScreen(config), on_wizard_close)

    def save_backend_path(self):
        field = self.query_one("#in-bin", Input)
        try:
            field.value = save_llama_server_path(clean_drag_drop_path(field.value))
            if os.environ.get("VOXFEDERAIDE_LLAMA_SERVER"):
                self.log_msg("llama-server path saved. VOXFEDERAIDE_LLAMA_SERVER overrides it on the next TUI launch.")
            else:
                self.log_msg("llama-server path saved for the next backend launch.")
        except (OSError, ValueError) as error:
            self.log_msg(escape(str(error)))

    def action_toggle_server(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        if not self.running:
            self.start_all()
        elif self.uvicorn_server and not self.uvicorn_server.should_exit:
            self.uvicorn_server.should_exit = True
            self.query_one("#btn-toggle", Button).disabled = True
            self.query_one("#lan-badge", Label).update("Stopping gateway…")

    def action_open_api_keys(self) -> None:
        if not isinstance(self.screen, ModalScreen):
            self.push_screen(APIKeysScreen(data_directory()))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-toggle":
            self.action_toggle_server()
        elif event.button.id == "btn-wizard":
            self.action_open_wizard()
        elif event.button.id == "btn-save-bin":
            self.save_backend_path()
        elif event.button.id == "btn-api-keys":
            self.action_open_api_keys()
        elif event.button.id == "btn-stt-download":
            model = self.query_one("#stt-model", Select).value
            self.push_screen(ModelAgreement(*model_description(model)),
                             lambda agreed: self.start_model_download(model) if agreed else None)

    def start_model_download(self, model):
        self.query_one("#btn-stt-download", Button).disabled = True
        bar = self.query_one("#stt-download-progress", ProgressBar)
        bar.update(total=None, progress=0)
        bar.display = True
        bar.scroll_visible(immediate=True)
        self.query_one("#stt-download-status", Label).update(f"Preparing {self.download_name(model)}…")
        self.run_worker(lambda: self.download_stt_model(model), thread=True)

    @staticmethod
    def download_name(model):
        return model_description(model)[0]

    def download_stt_model(self, model):
        is_bundle = model == ZIPFORMER or model in TTS_MODELS
        name = self.download_name(model)
        def progress(done, total):
            self.call_from_thread(self.update_download_progress, done, total, is_bundle, name)

        try:
            if model in TTS_MODELS:
                TTSModels(data_directory()).download(model, progress)
            elif model == ZIPFORMER:
                WakewordModels(data_directory() / "models").download(progress)
            else:
                model_manager().download(model, progress)
            message = f"{name} is installed. Select it under TTS backend to use it." if model in TTS_MODELS else f"{name} is ready for clients."
        except Exception:
            message = "Model download failed. Check disk space and the host's network connection."
        self.call_from_thread(self.finish_stt_download, message)

    def update_download_progress(self, done, total, is_bundle, name):
        main = self.screen_stack[0]
        main.query_one("#stt-download-progress", ProgressBar).update(total=total, progress=done)
        size = f" / {total / (1 << 20):.1f} MiB" if total else ""
        status = f"{name} · {done / total:.0%} of model bundle" if is_bundle else f"{done / (1 << 20):.1f} MiB{size}"
        main.query_one("#stt-download-status", Label).update(status)

    def finish_stt_download(self, message):
        main = self.screen_stack[0]
        main.query_one("#btn-stt-download", Button).disabled = False
        main.query_one("#stt-download-progress", ProgressBar).display = False
        main.query_one("#stt-download-status", Label).update(message)
        self.log_msg(escape(message))

    def start_all(self) -> None:
        host = self.query_one("#in-host", Input).value.strip()
        transport = self.query_one("#in-transport", Select).value
        profile = self.query_one("#in-tts-profile", Select).value
        try:
            port = int(self.query_one("#in-port", Input).value)
            backend_port = int(self.query_one("#in-backend-port", Input).value)
            if not host or not 1 <= port <= 65535 or not 1 <= backend_port <= 65535 or port == backend_port:
                raise ValueError("Choose a bind address and separate ports for LAN clients and llama.cpp.")
            endpoint = self.find_gateway(host, port)
            if endpoint:
                self.show_external_gateway(endpoint)
                return
            config = gateway_config(
                host, port, backend_port, http=transport == "http",
                subnet=self.query_one("#in-subnet", Input).value.strip() or None,
                cert=clean_drag_drop_path(self.query_one("#in-cert", Input).value),
                key=clean_drag_drop_path(self.query_one("#in-key", Input).value),
                log_config=None,
                tts_model=profile,
            )
            config.load()
            endpoint = self.advertised_endpoint(config.host, port, transport)
        except (ValueError, OSError) as error:
            self.log_msg(escape(str(error)))
            return

        model, mmproj = self.selected_model_paths(profile)
        properties = self.backend_properties(backend_port)
        if properties is not None:
            if not backend_matches(properties, model):
                self.log_msg(f"The backend on port {backend_port} serves a different model. Choose an unused loopback backend port.")
                return
            self.log_msg(f"Reusing the live llama-server at 127.0.0.1:{backend_port}.")
        else:
            self.server_process = self.launch_backend(backend_port, profile, model, mmproj)
            if self.server_process is None:
                return

        server = uvicorn.Server(config)
        self.uvicorn_server = server
        self.query_one("#lan-badge", Label).update(f"Starting · {endpoint}")
        button = self.query_one("#btn-toggle", Button)
        button.label = "Stop Gateway"
        button.variant = "error"
        self.running = True
        if self.server_process:
            threading.Thread(target=self._stream_backend_logs, args=(self.server_process,), daemon=True).start()
        threading.Thread(target=self._run_gateway, args=(server, self.server_process, backend_port),
                         daemon=True).start()
        self.set_timer(0.2, lambda: self.update_start_status(server, endpoint, profile))

    def update_start_status(self, server, endpoint, profile):
        if self.uvicorn_server is not server or server.should_exit:
            return
        if server.started:
            self.screen_stack[0].query_one("#lan-badge", Label).update(f"Online · {endpoint}")
            self.log_msg(escape(f"VoxFederaide is online at {endpoint} using {TTS_MODELS[profile].label}."))
        else:
            self.set_timer(0.2, lambda: self.update_start_status(server, endpoint, profile))

    @staticmethod
    def backend_ready(port):
        try:
            response = httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5, trust_env=False)
            return response.is_success and response.json().get("status") == "ok"
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

    @staticmethod
    def backend_properties(port):
        try:
            token = LlamaServerKey(data_directory()).read()
            headers = {"Authorization": "Bearer " + token} if token else None
            response = httpx.get(f"http://127.0.0.1:{port}/props", headers=headers, timeout=0.5, trust_env=False)
            data = response.json() if response.is_success else None
            return data if isinstance(data, dict) else None
        except (httpx.HTTPError, OSError, ValueError):
            return None

    def selected_model_paths(self, profile):
        if profile == QWEN:
            model = Path(clean_drag_drop_path(self.query_one("#in-model", Input).value))
            mmproj = Path(clean_drag_drop_path(self.query_one("#in-mmproj", Input).value))
            if model.is_file() and mmproj.is_file():
                return model, mmproj
        return TTSModels(data_directory()).paths(profile)

    def launch_backend(self, port, profile, model, mmproj):
        layers = self.query_one("#in-ngl", Input).value.strip()
        for label, path in (("Base model", model), ("mmproj model", mmproj)):
            if not Path(path).is_file():
                self.log_msg(escape(f"{label} file is missing: {path}"))
                return None
        self.log_msg(f"Starting llama-server on port {port} (GPU layers {layers}).")
        try:
            binary = resolve_llama_server(clean_drag_drop_path(self.query_one("#in-bin", Input).value))
            command = [binary, "-m", str(model), "-mm", str(mmproj), "--host", "127.0.0.1",
                       "--port", str(port), "-ngl", layers]
            if profile != QWEN:
                command.extend(["-np", "1"])
            key = LlamaServerKey(data_directory()).read()
            with llama_key_arguments(key) as (arguments, descriptors):
                return subprocess.Popen(
                    [*command, *arguments], pass_fds=descriptors,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=llama_environment(), text=True, bufsize=1,
                )
        except (OSError, ValueError) as error:
            self.log_msg(escape(f"Failed to launch llama-server: {error}"))
            return None

    def _stream_backend_logs(self, process):
        with process.stdout:
            for line in process.stdout:
                if self.server_process is not process:
                    break
                self.call_from_thread(self.log_msg, escape(line.rstrip()))

    def _run_gateway(self, server, process, backend_port):
        message = "Gateway stopped."
        try:
            if process:
                for _ in range(40):
                    if server.should_exit:
                        return
                    if process.poll() is not None:
                        break
                    if self.backend_ready(backend_port):
                        break
                    time.sleep(1)
                else:
                    message = "llama-server did not become ready."
                    return
                if process.poll() is not None:
                    message = "llama-server exited before becoming ready."
                    return
            if not server.should_exit:
                logger = logging.getLogger("uvicorn")
                previous_level = logger.level
                handler = TuiLogHandler(lambda text: self.call_from_thread(self.log_msg, text))
                logger.addHandler(handler)
                logger.setLevel(logging.INFO)
                try:
                    server.run()
                finally:
                    logger.removeHandler(handler)
                    logger.setLevel(previous_level)
        except (OSError, SystemExit) as error:
            message = f"Gateway could not start. Check the bind address and port. ({error})"
        finally:
            if self.uvicorn_server is server:
                self.call_from_thread(self.gateway_exited, server, message)

    def gateway_exited(self, server, message):
        if self.uvicorn_server is server:
            self.stop_all()
            self.log_msg(escape(message))

    def stop_all(self, update_ui=True) -> None:
        server, self.uvicorn_server = self.uvicorn_server, None
        if server:
            server.should_exit = True
        process, self.server_process = self.server_process, None
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

        self.running = False
        if update_ui:
            main = self.screen_stack[0]
            button = main.query_one("#btn-toggle", Button)
            button.label = "Start / Check Gateway"
            button.variant = "success"
            button.disabled = False
            main.query_one("#lan-badge", Label).update("Gateway stopped")

    def on_unmount(self) -> None:
        self.stop_all(update_ui=False)

if __name__ == "__main__":
    app = FedLiteHubApp()
    app.run()
