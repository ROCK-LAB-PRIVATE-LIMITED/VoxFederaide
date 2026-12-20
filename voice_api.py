"""Authenticated LAN speech gateway. Local operator tools own provisioning."""
import asyncio
import base64
from ipaddress import ip_address
import json
import logging
import os
import re
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.datastructures import UploadFile

from credentials import AccountKeys, IDENTIFIER, LlamaServerKey
from whisper_models import WhisperModels
from wakeword_models import WakewordModels, Wakewords
from tts_models import QWEN, VOXCPM, TTSModels, backend_matches

AUDIO_LIMIT = 16 << 20
REQUEST_LIMIT = AUDIO_LIMIT + (64 << 10)
REFERENCE_LIMIT = 2 << 20
LOG = logging.getLogger("uvicorn.error.voxfederaide")
DATA_ROOT = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
DEFAULT_DATA = DATA_ROOT / "voxfederaide"
LEGACY_DATA = DATA_ROOT / ("fed" + "voice")
if not DEFAULT_DATA.exists() and LEGACY_DATA.is_dir():
    DEFAULT_DATA = LEGACY_DATA


def voice_design_ready(data):
    model = Path(data) / "design-model"
    return any((model / marker).is_file() for marker in (".voxfederaide-ready", ".fed" + "voice-ready"))


def shared_voice_directory(data):
    configured = os.environ.get("VOXFEDERAIDE_SHARED_VOICES")
    if configured:
        return Path(configured).expanduser()
    shared = Path(data) / "shared-voices"
    legacy = Path(__file__).parent / "voices"
    return legacy if legacy.is_dir() and not shared.exists() else shared


def voice_design_python(data):
    configured = os.environ.get("VOXFEDERAIDE_DESIGN_PYTHON")
    if configured is not None:
        return configured
    data = Path(data)
    python = data / "design-venv/bin/python"
    return str(python) if voice_design_ready(data) and os.access(python, os.X_OK) else None


def write_private(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        pending = Path(handle.name)
        try:
            handle.write(data)
            handle.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def identifier(value):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise HTTPException(400, "Use a voice ID made of letters, digits, dots, dashes or underscores.")
    return value


class VoiceFiles:
    def __init__(self, data, shared):
        self.directory = data / "voices"
        self.shared = shared
        aliases = data / "voice-aliases.json"
        self.aliases = {}
        if aliases.is_file():
            if aliases.stat().st_size > 65536:
                raise ValueError("VoxFederaide voice-aliases.json is too large.")
            values = json.loads(aliases.read_text(encoding="utf-8"))
            if not isinstance(values, dict) or any(
                not isinstance(target, str) or not IDENTIFIER.fullmatch(name) or not IDENTIFIER.fullmatch(target)
                for name, target in values.items()
            ):
                raise ValueError("VoxFederaide voice-aliases.json must map voice IDs to agent names.")
            self.aliases = values

    def scopes(self, owner):
        return ((self.directory / owner, ""), (self.shared, "shared/"))

    def list(self, owner):
        return sorted(prefix + path.stem for directory, prefix in self.scopes(owner)
                      for path in directory.glob("*.wav")
                      if IDENTIFIER.fullmatch(path.stem) and self.safe_file(path))

    @staticmethod
    def safe_file(path):
        return path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= REFERENCE_LIMIT

    def read(self, owner, value):
        if not isinstance(value, str):
            raise HTTPException(400, "A voice ID is required.")
        name = identifier(value.removeprefix("shared/"))
        agent = self.aliases.get(name, name)
        private = self.directory / owner
        candidates = [private / (agent + ".wav")]
        if agent != name:
            candidates.append(private / (name + ".wav"))
        candidates.append(self.shared / (agent + ".wav"))
        path = next((candidate for candidate in candidates if self.safe_file(candidate)), None)
        if path is None:
            raise HTTPException(404, "No voice for this agent in your VoxFederaide account or the shared library.")
        with path.open("rb") as f:
            data = f.read(REFERENCE_LIMIT + 1)
        if len(data) > REFERENCE_LIMIT:
            raise HTTPException(400, "Voice reference exceeds the size limit.")
        transcript = path.with_suffix(".txt")
        ref = {"speaker_ref_b64": base64.b64encode(data).decode("ascii")}
        if transcript.is_file() and not transcript.is_symlink() and transcript.stat().st_size <= 4096:
            ref["speaker_ref_text"] = transcript.read_text(encoding="utf-8").strip()
        return ref

    def upload(self, owner, name, data, sample=""):
        name = identifier(name)
        name = self.aliases.get(name, name)
        path = self.directory / owner / (name + ".wav")
        if not 44 <= len(data) <= REFERENCE_LIMIT or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            raise HTTPException(400, "A voice design must be a WAV of at most 2 MiB.")
        write_private(path, data)
        if sample:
            write_private(path.with_suffix(".txt"), sample.encode())
        else:
            path.with_suffix(".txt").unlink(missing_ok=True)
        return name


class InferenceQueue:
    def __init__(self, capacity=16, per_account=3):
        self.gpu = asyncio.Lock()
        self.active = {}
        self.capacity = capacity
        self.per_account = per_account

    def reserve(self, owner):
        if sum(self.active.values()) >= self.capacity or self.active.get(owner, 0) >= self.per_account:
            raise HTTPException(429, "Speech queue is full. Try again shortly.")
        self.active[owner] = self.active.get(owner, 0) + 1

    def release(self, owner):
        left = self.active[owner] - 1
        if left:
            self.active[owner] = left
        else:
            del self.active[owner]


def parse_speech(body, guided=False):
    if not isinstance(body, dict):
        raise HTTPException(400, "Send a JSON speech request.")
    text = body.get("input", body.get("prompt"))
    if not isinstance(text, str) or not text.strip() or len(text) > 2500:
        raise HTTPException(400, "Provide between 1 and 2500 characters.")
    instructions = body.get("instructions")
    if guided:
        if not isinstance(instructions, str) or not 0 < len(instructions.strip()) <= 300:
            raise HTTPException(400, "Provide a delivery direction between 1 and 300 characters.")
        instruction = " ".join(instructions.replace("(", " ").replace(")", " ").split())
        if not instruction:
            raise HTTPException(400, "Provide a delivery direction.")
        text = f"({instruction}){text}"
    elif instructions:
        raise HTTPException(400, "Delivery directions require the guided speech endpoint.")
    fmt = body.get("response_format", "wav")
    if fmt not in ("wav", "pcm", "pcm16"):
        raise HTTPException(400, "Supported speech formats are wav and pcm.")
    stream = body.get("stream", body.get("stream_format", "audio") == "audio")
    if not isinstance(stream, bool):
        raise HTTPException(400, "stream must be boolean.")
    result = {"input": text, "response_format": "pcm16" if fmt == "pcm" else fmt,
              "stream": stream, "n_predict": 1024}
    lang = body.get("lang", "")
    if lang:
        if lang not in ("en", "zh", "de", "it", "pt", "es", "ja", "ko", "fr", "ru"):
            raise HTTPException(400, "Unsupported language for the configured speech backend.")
        result["lang"] = lang
    return result


def create_app(data=DEFAULT_DATA, shared=None, backend_port=8091, whisper_cli="whisper-cli",
               stt_device="auto", client_network=None, tts_model=QWEN):
    data = Path(data)
    keys = AccountKeys(data)
    llama_key = LlamaServerKey(data)
    tts_models = TTSModels(data)
    voices = VoiceFiles(data, Path(shared) if shared else shared_voice_directory(data))
    models = WhisperModels(data / "models", whisper_cli, stt_device)
    wakeword = WakewordModels(data / "models")
    listeners = InferenceQueue(capacity=6, per_account=2)
    design_python = voice_design_python(data)

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{int(backend_port)}", trust_env=False,
                                     timeout=httpx.Timeout(180, connect=3)) as client:
            app.state.client = client
            app.state.queue = InferenceQueue()
            yield

    app = FastAPI(title="VoxFederaide", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    async def upstream_headers():
        try:
            token = await asyncio.to_thread(llama_key.read)
        except (OSError, ValueError):
            raise HTTPException(503, "The llama-server API key could not be read.") from None
        return {"Authorization": "Bearer " + token} if token else None

    async def vox_ready(headers=None):
        if tts_model != VOXCPM:
            return False
        try:
            reply = await app.state.client.get("/props", headers=headers, timeout=2)
            return reply.is_success and backend_matches(reply.json(), tts_models.paths(VOXCPM)[0])
        except (httpx.HTTPError, ValueError, AttributeError, OSError):
            return False

    def allowed_peer(request):
        if client_network is None:
            return True
        try:
            return request.client is not None and ip_address(request.client.host) in client_network
        except ValueError:
            return False

    async def account(request):
        auth = request.headers.get("authorization", "")
        token = auth[7:] if auth.startswith("Bearer ") else request.headers.get("x-api-key", "")
        return await asyncio.to_thread(keys.identify, token)

    @app.middleware("http")
    async def authorize(request, call_next):
        if not allowed_peer(request):
            LOG.warning("VoxFederaide HTTP access denied outside the configured LAN subnet")
            return JSONResponse({"detail": "HTTP access is limited to the configured LAN subnet."}, status_code=403)
        if request.url.path == "/health":
            return await call_next(request)
        try:
            owner = await account(request)
        except (OSError, ValueError):
            LOG.error("VoxFederaide account store is unavailable")
            return JSONResponse({"detail": "VoxFederaide credentials are unavailable."}, status_code=503)
        if not owner:
            LOG.info("VoxFederaide HTTP authentication rejected")
            return JSONResponse({"detail": "A valid VoxFederaide account token is required."}, status_code=401)
        request.state.owner = owner
        size = request.headers.get("content-length")
        if request.method in ("POST", "PUT"):
            # Bounded bodies also protect Starlette's multipart decoder.
            if size is None or not size.isascii() or not size.isdecimal():
                return JSONResponse({"detail": "Content-Length is required."}, status_code=411)
            if len(size) > 8 or int(size) > REQUEST_LIMIT:
                return JSONResponse({"detail": "Request is too large."}, status_code=413)
        response = await call_next(request)
        if response.status_code >= 400 or request.method in ("POST", "PUT"):
            route = getattr(request.scope.get("route"), "path", "unknown route")
            LOG.log(logging.WARNING if response.status_code >= 500 else logging.INFO,
                    "VoxFederaide %s %s returned %d", request.method, route, response.status_code)
        return response

    @app.get("/health")
    async def health():
        return {"service": "VoxFederaide", "status": "online"}

    @app.get("/v1/capabilities")
    async def capabilities(request: Request):
        return {"account": request.state.owner,
                "speech": {"stream": True, "model": tts_model,
                           "directions": await vox_ready(await upstream_headers()) if tts_model == VOXCPM else False,
                           "design": bool(design_python)},
                "voices": voices.list(request.state.owner), "transcription": models.options(),
                "wakeword": wakeword.options()}

    @app.get("/v1/voices")
    async def list_voices(request: Request):
        return {"voices": voices.list(request.state.owner)}

    @app.put("/v1/voices/{voice}/design")
    async def accept_voice(voice: str, request: Request):
        if int(request.headers["content-length"]) > 3 << 20:
            raise HTTPException(413, "Voice reference exceeds the size limit.")
        try:
            body = await request.json()
            data = base64.b64decode(body["audio"], validate=True)
            sample = body.get("sample", "")
            if not isinstance(sample, str) or len(sample.encode()) > 4096:
                raise ValueError
        except (TypeError, ValueError, KeyError, AttributeError):
            raise HTTPException(400, "Invalid voice reference.") from None
        return {"voice": voices.upload(request.state.owner, voice, data, sample)}

    @app.post("/v1/audio/design")
    async def design_voice(request: Request):
        if not design_python:
            raise HTTPException(503, "Voice design is not configured on this server.")
        if int(request.headers["content-length"]) > 8192:
            raise HTTPException(413, "Voice design request exceeds the size limit.")
        try:
            body = await request.json()
            design = {key: body[key].strip() for key in ("input", "instructions")}
            if any(not 0 < len(value) <= 1000 for value in design.values()):
                raise ValueError
        except (AttributeError, KeyError, TypeError, ValueError):
            raise HTTPException(400, "Supply sample text and voice directions.") from None
        owner = request.state.owner
        queue = app.state.queue
        queue.reserve(owner)
        try:
            async with queue.gpu:
                with tempfile.TemporaryDirectory(prefix="voxfederaide-design-") as directory:
                    output = Path(directory) / "design.wav"
                    worker_env = os.environ.copy()
                    installed_design = data / "design-model"
                    if voice_design_ready(data):
                        worker_env.setdefault("VOXFEDERAIDE_DESIGN_MODEL", str(installed_design.resolve()))
                    process = await asyncio.create_subprocess_exec(
                        design_python, str(Path(__file__).with_name("design_voice.py")), str(output),
                        env=worker_env,
                        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    try:
                        await asyncio.wait_for(process.communicate(json.dumps(design).encode()), 270)
                    finally:
                        if process.returncode is None:
                            process.kill()
                            await process.wait()
                    if process.returncode or not voices.safe_file(output):
                        raise ValueError
                    device_file = output.with_suffix(".device")
                    if device_file.is_file() and device_file.stat().st_size <= 4:
                        device = device_file.read_text(encoding="ascii")
                        if device in ("cuda", "cpu"):
                            LOG.info("VoiceDesign generated a preview on %s", device)
                    return Response(output.read_bytes(), media_type="audio/wav", headers={"Cache-Control": "no-store"})
        except (OSError, ValueError, TimeoutError):
            LOG.warning("Voice design worker did not produce a preview.")
            raise HTTPException(502, "The VoiceDesign worker could not generate a preview.") from None
        finally:
            queue.release(owner)

    @app.websocket("/v1/audio/wakeword")
    async def listen(socket: WebSocket):
        try:
            owner = await account(socket) if allowed_peer(socket) and not socket.headers.get("origin") else None
            if not owner or not wakeword.options()[0]["available"]:
                await socket.close(code=1008)
                return
            listeners.reserve(owner)
        except (OSError, ValueError, HTTPException):
            await socket.close(code=1008)
            return
        try:
            stream = await asyncio.to_thread(wakeword.stream)
            await socket.accept()
            last = ""
            matcher = Wakewords()
            listening_since = asyncio.get_running_loop().time()
            pcm_bytes = 0
            while True:
                frame = await asyncio.wait_for(socket.receive(), timeout=15)
                if frame["type"] == "websocket.disconnect":
                    return
                if frame.get("text") == "reset":
                    stream.reset()
                    last = ""
                    continue
                if frame.get("text") and not pcm_bytes:
                    message = frame["text"]
                    if len(message) > 8192:
                        await socket.close(code=1009)
                        return
                    try:
                        configuration = json.loads(message)
                        if not isinstance(configuration, dict):
                            raise ValueError
                        matcher = Wakewords(configuration)
                    except (TypeError, ValueError):
                        await socket.close(code=1008)
                        return
                    continue
                pcm = frame.get("bytes")
                if not pcm or len(pcm) > 16000 or len(pcm) % 2:
                    await socket.close(code=1003)
                    return
                pcm_bytes += len(pcm)
                if pcm_bytes / 32000 > (asyncio.get_running_loop().time() - listening_since) * 2 + 2:
                    await socket.close(code=1008)
                    return
                text = await asyncio.to_thread(stream.decode, pcm)
                if text != last:
                    last = text
                    action, target = matcher.match(text)
                    await socket.send_json({"text": text, "action": action, "target": target})
        except WebSocketDisconnect:
            pass
        except (OSError, RuntimeError, TimeoutError, ValueError, ImportError):
            await socket.close(code=1011)
        finally:
            listeners.release(owner)

    async def synthesize(request: Request, *, guided):
        owner = request.state.owner
        if int(request.headers["content-length"]) > 32 << 10:
            raise HTTPException(413, "Speech request is too large.")
        try:
            body = await request.json()
        except (ValueError, UnicodeError):
            raise HTTPException(400, "Invalid JSON.") from None
        payload = parse_speech(body, guided=guided)
        if tts_model == VOXCPM:
            # VoxCPM2 can generate slower than real time. Complete synthesis
            # before sending the first samples so clients can play continuously.
            payload["stream"] = False
        payload.update(voices.read(owner, body.get("voice")))
        headers = await upstream_headers()
        if tts_model == VOXCPM and not await vox_ready(headers):
            raise HTTPException(404 if guided else 503, "The selected VoxCPM2 backend is unavailable.")
        queue, client = app.state.queue, app.state.client
        queue.reserve(owner)
        try:
            # Hold the GPU until the response stream closes, even on disconnect.
            await queue.gpu.acquire()
        except BaseException:
            queue.release(owner)
            raise
        try:
            reply = await client.send(client.build_request("POST", "/tts", json=payload, headers=headers), stream=True)
            if not reply.is_success:
                await reply.aclose()
                if reply.status_code in (401, 403):
                    raise HTTPException(502, "llama-server rejected the upstream API key.")
                raise HTTPException(502, "Speech backend rejected the request.")
        except BaseException as exc:
            queue.gpu.release()
            queue.release(owner)
            if isinstance(exc, httpx.HTTPError):
                raise HTTPException(502, "Speech backend is unavailable.") from None
            raise
        content_type = reply.headers.get("content-type", "")
        if not content_type.startswith(("audio/wav", "audio/pcm", "audio/x-wav")):
            try:
                await reply.aclose()
            finally:
                queue.gpu.release()
                queue.release(owner)
            raise HTTPException(502, "Speech backend returned a non-audio response.")

        async def audio():
            try:
                async for chunk in reply.aiter_raw():
                    yield chunk
            finally:
                try:
                    with anyio.CancelScope(shield=True):
                        await reply.aclose()
                finally:
                    queue.gpu.release()
                    queue.release(owner)

        return StreamingResponse(audio(), headers={"Content-Type": content_type, "Cache-Control": "no-store"})

    @app.post("/tts")
    @app.post("/v1/audio/speech")
    async def speech(request: Request):
        return await synthesize(request, guided=False)

    if tts_model == VOXCPM:
        @app.post("/v1/audio/speech/guided")
        async def guided_speech(request: Request):
            return await synthesize(request, guided=True)

    @app.get("/v1/audio/transcriptions/models")
    async def installed_models():
        return {"models": models.options()}

    @app.post("/v1/audio/transcriptions")
    async def transcribe(request: Request):
        owner = request.state.owner
        queue = app.state.queue
        queue.reserve(owner)
        try:
            async with request.form(max_files=1, max_fields=4, max_part_size=4096) as form:
                upload, model = form.get("file"), form.get("model")
                lang = form.get("language", "auto")
                if not isinstance(upload, UploadFile):
                    raise HTTPException(400, "Upload one audio file.")
                if not isinstance(model, str) or not models.is_ready(model):
                    raise HTTPException(404, "This transcription model is not installed on the server.")
                if not isinstance(lang, str) or not re.fullmatch(r"auto|[a-z]{2,3}", lang):
                    raise HTTPException(400, "Use a language code or auto.")
                recording = await upload.read(AUDIO_LIMIT + 1)
                if not recording or len(recording) > AUDIO_LIMIT:
                    raise HTTPException(413, "Recording must be between 1 byte and 16 MiB.")
            async with queue.gpu:
                try:
                    transcript = await models.transcribe(model, lang, recording)
                except (RuntimeError, OSError, ValueError):
                    LOG.warning("Transcription failed for model %s", model)
                    raise HTTPException(502, "Transcription failed on the server.") from None
            return {"text": transcript}
        finally:
            queue.release(owner)

    return app
