import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

import install_models
from credentials import AccountKeys, CredentialStore, ExistingAccountKey, LlamaServerKey, llama_key_arguments
from serve import client_endpoint, gateway_config, http_network, llama_server_path, resolve_http_bind, save_llama_server_path
from tts_models import QWEN, VOXCPM, TTSModels
from voice_api import VoiceFiles, create_app
from wakeword_models import Wakewords
from whisper_models import WhisperModels

WAV_A = b"RIFF" + b"\x00" * 4 + b"WAVE" + b"a" * 48
WAV_B = b"RIFF" + b"\x00" * 4 + b"WAVE" + b"b" * 48


class MemoryKeyring:
    def __init__(self):
        self.items = {}

    def get_password(self, service, user):
        return self.items.get((service, user))

    def set_password(self, service, user, password):
        self.items[service, user] = password


class CredentialTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.backend = MemoryKeyring()
        self.enterContext(patch("credentials.system_keyring", return_value=self.backend))

    def legacy_files(self):
        store = CredentialStore(self.data)
        store.accounts_file.write_text('{"sample":"legacy-client-key"}')
        store.llama_file.write_text("legacy-backend-key\n")
        store.accounts_file.chmod(0o600)
        store.llama_file.chmod(0o600)
        return store

    def test_migration_preserves_tokens_and_removes_verified_legacy_files(self):
        store = self.legacy_files()
        self.assertTrue(store.migrate())
        self.assertFalse(store.has_legacy)
        self.assertEqual(AccountKeys(self.data).identify("legacy-client-key"), "sample")
        self.assertEqual(LlamaServerKey(self.data).read(), "legacy-backend-key")
        self.assertFalse(store.migrate())
        self.assertEqual(len(self.backend.items), 1)

    def test_migration_keeps_unverified_files(self):
        store = self.legacy_files()
        with patch.object(self.backend, "set_password"):
            with self.assertRaisesRegex(OSError, "verify"):
                store.migrate()
        self.assertTrue(store.accounts_file.is_file())
        self.assertTrue(store.llama_file.is_file())

    def test_gateway_rename_preserves_keyring_credentials(self):
        store = CredentialStore(self.data)
        self.backend.set_password(store.legacy_service, "api-keys",
                                  '{"accounts":{"sample":"existing-token"},"llama":"existing-backend-key"}')
        self.assertEqual(AccountKeys(self.data).identify("existing-token"), "sample")
        self.assertEqual(LlamaServerKey(self.data).read(), "existing-backend-key")
        LlamaServerKey(self.data).clear()
        self.assertEqual(LlamaServerKey(self.data).read(), "")
        self.assertEqual(AccountKeys(self.data).identify("existing-token"), "sample")

    def test_headless_backend_reads_key_from_inherited_pipe(self):
        with llama_key_arguments("test-only-token") as (arguments, descriptors):
            child = subprocess.run(
                [sys.executable, "-c",
                 "from pathlib import Path; import sys; "
                 "sys.exit(Path(sys.argv[2]).read_text() != 'test-only-token\\n')", *arguments],
                pass_fds=descriptors, check=False,
            )
            self.assertEqual(child.returncode, 0)
            self.assertNotIn("test-only-token", arguments)


class InstallerTests(unittest.TestCase):
    def test_model_download_requires_individual_consent(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"VOXFEDERAIDE_DATA": directory, "VOXFEDERAIDE_DESIGN_PYTHON": ""}), \
                patch("builtins.input", side_effect=["", "no", "yes", "no", ""]), \
                patch("builtins.print"), \
                patch.object(TTSModels, "installed", return_value=False), \
                patch.object(TTSModels, "download") as speech, \
                patch.object(WhisperModels, "download") as dictation, \
                patch("install_models.WakewordModels.download") as wakewords, \
                patch("install_models.install_design") as design:
            self.assertEqual(install_models.main(), 0)
        speech.assert_not_called()
        dictation.assert_called_once_with("small")
        wakewords.assert_not_called()
        design.assert_not_called()

    def test_saved_llama_path_survives_a_new_launch(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"VOXFEDERAIDE_DATA": directory, "VOXFEDERAIDE_LLAMA_SERVER": ""}):
            checkout = Path(directory) / "a checkout with spaces"
            path = checkout / "build/bin/llama-server"
            path.parent.mkdir(parents=True)
            path.touch(mode=0o700)
            self.assertEqual(save_llama_server_path(str(checkout)), str(path))
            self.assertEqual(llama_server_path(), str(path))
            with self.assertRaises(ValueError):
                save_llama_server_path(str(checkout / "missing"))
            self.assertEqual(llama_server_path(), str(path))
            with patch.dict(os.environ, {"VOXFEDERAIDE_LLAMA_SERVER": "/usr/bin/llama-server"}):
                self.assertEqual(llama_server_path(), "/usr/bin/llama-server")


class WakewordTests(unittest.TestCase):
    def test_main_app_trigger_groups_and_agent_names(self):
        matcher = Wakewords({"agents": ["Sample", "Sample Two", "TEAM"]})
        for text, result in (
            ("Computer", ("start", "")),
            ("Attention Sample Two", ("start", "SAMPLE TWO")),
            ("Attention team", ("start", "TEAM")),
            ("Attention, someone else", ("", "")),
            ("Stop listening", ("stop", "")),
            ("Send it", ("send", "")),
            ("Delete last", ("delete", "")),
            ("Agentive", ("", "")),
        ):
            self.assertEqual(matcher.match(text), result)

    def test_client_specific_triggers(self):
        matcher = Wakewords({"triggers": {"start": "Good morning", "send": ""}})
        self.assertEqual(matcher.match("Good morning"), ("start", ""))
        self.assertEqual(matcher.match("Agent"), ("", ""))
        self.assertEqual(matcher.match("Send it"), ("", ""))


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch("credentials.system_keyring", return_value=MemoryKeyring()))
        scratch = self.enterContext(tempfile.TemporaryDirectory())
        self.data = Path(scratch)
        self.keys = AccountKeys(self.data)
        self.alice = self.keys.issue("alice")
        self.bob = self.keys.issue("beta")
        self.app = create_app(self.data, self.data / "shared")
        await self.enterAsyncContext(self.app.router.lifespan_context(self.app))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="https://voxfederaide.test",
        ))

    async def asyncTearDown(self):
        await self.client.aclose()

    def headers(self, token):
        return {"Authorization": "Bearer " + token}

    async def accept_voice(self, token, name, audio):
        payload = {"audio": base64.b64encode(audio).decode(), "sample": "Test sample."}
        response = await self.client.put(f"/v1/voices/{name}/design", json=payload, headers=self.headers(token))
        self.assertEqual(response.status_code, 200, response.text)

    async def test_guidance_is_disabled_for_qwen(self):
        headers = self.headers(self.alice)
        caps = (await self.client.get("/v1/capabilities", headers=headers)).json()
        self.assertEqual(caps["speech"]["model"], QWEN)
        self.assertFalse(caps["speech"]["directions"])
        request = {"input": "The build is ready.", "voice": "Sample", "instructions": "Cheerfully"}
        reply = await self.client.post("/v1/audio/speech/guided", json=request, headers=headers)
        self.assertEqual(reply.status_code, 404)

    async def test_voxcpm_guidance_requires_the_selected_backend(self):
        headers = self.headers(self.alice)
        await self.accept_voice(self.alice, "fixture", WAV_A)
        app = create_app(self.data, tts_model=VOXCPM)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        backend = TTSModels(self.data).paths(VOXCPM)[0]
        reported = backend.with_name("qwen.gguf")
        inputs = []

        class Audio(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield WAV_A

        def respond(request):
            if request.url.path == "/props":
                return httpx.Response(200, json={"model_path": str(reported)})
            inputs.append(json.loads(request.content))
            return httpx.Response(200, stream=Audio(), headers={"content-type": "audio/wav"})

        app.state.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://127.0.0.1:8091",
        ))
        client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://voxfederaide.test",
        ))
        request = {"input": "The build is ready.", "voice": "fixture", "instructions": "Cheerfully"}
        self.assertFalse((await client.get("/v1/capabilities", headers=headers)).json()["speech"]["directions"])
        reply = await client.post("/v1/audio/speech/guided", headers=headers, json=request)
        self.assertEqual(reply.status_code, 404)
        reported = backend
        self.assertTrue((await client.get("/v1/capabilities", headers=headers)).json()["speech"]["directions"])
        reply = await client.post("/v1/audio/speech/guided", headers=headers, json=request)
        self.assertEqual(reply.content, WAV_A)
        self.assertEqual(inputs[0]["input"], "(Cheerfully)The build is ready.")
        self.assertEqual(base64.b64decode(inputs[0]["speaker_ref_b64"]), WAV_A)
        self.assertIs(inputs[0]["stream"], False)
        reply = await client.post("/v1/audio/speech", json={"input": "The build is ready.", "voice": "fixture", "stream": True}, headers=headers)
        self.assertEqual(reply.content, WAV_A)
        self.assertIs(inputs[1]["stream"], False)

    async def test_custom_account_key_cannot_replace_or_reuse_without_authorization(self):
        self.keys.set("custom", "custom-test-key")
        self.assertEqual(self.keys.identify("custom-test-key"), "custom")
        with self.assertRaises(ExistingAccountKey):
            self.keys.set("custom", "replacement-test-key")
        with self.assertRaises(ValueError):
            self.keys.set("another", "custom-test-key")
        self.keys.set("custom", "replacement-test-key", replace=True)
        self.assertFalse(self.keys.identify("custom-test-key"))
        self.assertEqual(self.keys.identify("replacement-test-key"), "custom")

    async def test_llama_key_is_separate_from_client_key_and_reloads(self):
        key = LlamaServerKey(self.data)
        await self.accept_voice(self.alice, "fixture", WAV_A)

        class Audio(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield WAV_A

        def respond(request):
            upstream = request.headers.get("authorization")
            if upstream != "Bearer llama-test-key":
                return httpx.Response(401)
            self.assertIs(json.loads(request.content)["stream"], True)
            return httpx.Response(200, stream=Audio(), headers={"content-type": "audio/wav"})

        backend = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://127.0.0.1:8091",
        ))
        self.app.state.client = backend
        payload = {"voice": "fixture", "input": "Test."}
        denied = await self.client.post("/tts", json=payload, headers=self.headers(self.alice))
        self.assertEqual(denied.status_code, 502)
        key.set("llama-test-key")
        accepted = await self.client.post("/tts", json=payload, headers=self.headers(self.alice))
        self.assertEqual(accepted.status_code, 200)
        self.assertEqual(accepted.content, WAV_A)
        with_upstream_token = await self.client.post("/tts", json=payload, headers=self.headers("llama-test-key"))
        self.assertEqual(with_upstream_token.status_code, 401)

    async def test_http_is_limited_to_the_configured_lan(self):
        config = gateway_config("192.168.50.20", 8080, 8091, http=True)
        self.assertFalse(config.proxy_headers)
        self.assertFalse(config.is_ssl)
        app = create_app(self.data, client_network=http_network("192.168.50.20"))
        headers = self.headers(self.alice) | {"X-Forwarded-For": "192.168.50.30"}
        for peer, status in (("192.168.50.30", 200), ("192.168.51.30", 403), ("203.0.113.1", 403)):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app, client=(peer, 1234)),
                                         base_url="http://voxfederaide.test") as client:
                result = await client.get("/v1/capabilities", headers=headers)
                self.assertEqual(result.status_code, status, peer)
                if status == 200:
                    self.assertEqual((await client.get("/v1/capabilities")).status_code, 401)

    def test_invalid_http_bind_and_subnet(self):
        for bind, subnet in (("0.0.0.0", None), ("203.0.113.1", None), ("example.com", None),
                             ("192.168.50.20", "0.0.0.0/0"), ("192.168.50.20", "192.168.51.0/24")):
            with self.subTest(bind=bind, subnet=subnet), self.assertRaises(ValueError):
                http_network(bind, subnet)
        self.assertEqual(str(http_network("fd00::1")), "fd00::/64")

    def test_lan_client_hostname_and_bind_validation(self):
        self.assertEqual(client_endpoint("VoxFederaide", 8080, "http"), "http://voxfederaide:8080")
        self.assertEqual(client_endpoint("fd00::1", 8443, "https"), "https://[fd00::1]:8443")
        with self.assertRaises(ValueError):
            client_endpoint("http://voxfederaide:8080", 8080, "http")
        with patch("serve.socket.getaddrinfo", return_value=[(0, 0, 0, "", ("192.168.51.7", 0))]):
            self.assertEqual(resolve_http_bind("voxfederaide"), "192.168.51.7")
            self.assertEqual(gateway_config("voxfederaide", 8080, 8091, http=True).host, "192.168.51.7")
        with patch("serve.socket.getaddrinfo", return_value=[(0, 0, 0, "", ("203.0.113.1", 0))]):
            with self.assertRaises(ValueError):
                gateway_config("voxfederaide", 8080, 8091, http=True)

    async def test_auth_and_account_isolation(self):
        unauthorized = await self.client.get("/v1/voices")
        self.assertEqual(unauthorized.status_code, 401)
        for token, audio in ((self.alice, WAV_A), (self.bob, WAV_B)):
            await self.accept_voice(token, "Sample", audio)
        missing = await self.client.post("/tts", json={"voice": "../alice/Sample", "input": "Test"},
                                         headers=self.headers(self.bob))
        self.assertEqual(missing.status_code, 400)
        cleared = await self.client.post("/tts", json={"voice": "Unknown", "input": "Test"},
                                         headers=self.headers(self.alice))
        self.assertEqual(cleared.status_code, 404)
        direction = await self.client.post("/tts", json={"voice": "Sample", "input": "Test", "instructions": "soft"},
                                           headers=self.headers(self.alice))
        self.assertEqual(direction.status_code, 400)

    def test_agent_voice_uses_the_signed_in_accounts_reference(self):
        shared = self.data / "shared"
        shared.mkdir(exist_ok=True)
        (shared / "Sample.wav").write_bytes(WAV_A)
        (self.data / "voice-aliases.json").write_text('{"A":"Sample"}')
        voices = VoiceFiles(self.data, shared)
        self.assertEqual(voices.upload("beta", "A", WAV_B), "Sample")

        def read(account, voice):
            return base64.b64decode(voices.read(account, voice)["speaker_ref_b64"])

        for requested in ("Sample", "shared/Sample", "A"):
            self.assertEqual(read("beta", requested), WAV_B)
            self.assertEqual(read("alice", requested), WAV_A)
        voices.upload("alice", "Sample", WAV_A, "Alice's reference")
        self.assertEqual(voices.read("alice", "A")["speaker_ref_text"], "Alice's reference")
        self.assertNotIn("speaker_ref_text", voices.read("beta", "A"))

    async def test_direct_voice_upload_route_is_removed(self):
        reply = await self.client.put("/v1/voices/imported", content=WAV_A, headers=self.headers(self.alice))
        self.assertEqual(reply.status_code, 404)
        self.assertFalse((self.data / "voices/alice/imported.wav").exists())

    async def test_accept_stores_a_private_voice_and_reference_transcript(self):
        payload = {"audio": base64.b64encode(WAV_A).decode(), "sample": "Draft preview"}
        result = await self.client.put("/v1/voices/designed/design", json=payload, headers=self.headers(self.alice))
        self.assertEqual(result.status_code, 200)
        self.assertEqual((self.data / "voices/alice/designed.txt").read_text(), "Draft preview")
        result = await self.client.get("/v1/voices", headers=self.headers(self.bob))
        self.assertNotIn("designed", result.json()["voices"])

    async def test_generated_preview_is_not_saved(self):
        with patch.dict("os.environ", {"VOXFEDERAIDE_DESIGN_PYTHON": "/fixture/voice-design"}):
            app = create_app(self.data, self.data / "shared")
        await self.enterAsyncContext(app.router.lifespan_context(app))
        class Worker:
            returncode = 0

            async def communicate(self, data):
                self.data = json.loads(data)

        async def worker(python, script, output, **kwargs):
            self.assertEqual(python, "/fixture/voice-design")
            self.assertEqual(Path(script).name, "design_voice.py")
            self.assertEqual(kwargs["stdin"], asyncio.subprocess.PIPE)
            Path(output).write_bytes(WAV_A)
            return Worker()

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="https://voxfederaide.test") as client:
            with patch("asyncio.create_subprocess_exec", worker):
                reply = await client.post("/v1/audio/design", headers=self.headers(self.alice),
                                          json={"input": "Draft preview.", "instructions": "Calm voice."})
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertEqual(reply.content, WAV_A)
            self.assertFalse((self.data / "voices/alice").exists())

    async def test_stream_holds_slot_and_uses_each_accounts_voice(self):
        for token, audio in ((self.alice, WAV_A), (self.bob, WAV_B)):
            await self.accept_voice(token, "Sample", audio)
        received = []
        entered, release = asyncio.Event(), asyncio.Event()

        class Audio(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"RIFF"
                entered.set()
                await release.wait()
                yield b"WAVE"

        async def backend(req):
            received.append(base64.b64decode(json.loads(req.content)["speaker_ref_b64"]))
            return httpx.Response(200, headers={"content-type": "audio/wav"}, stream=Audio())

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend), base_url="http://localhost") as mock:
            self.app.state.client = mock

            async def speak(token):
                return await self.client.post("/v1/audio/speech", headers=self.headers(token),
                                              json={"input": "Hello", "voice": "Sample", "stream": True})

            one = asyncio.create_task(speak(self.alice))
            two = None
            try:
                await asyncio.wait_for(entered.wait(), 1)
                two = asyncio.create_task(speak(self.bob))
                await asyncio.sleep(0.05)
                self.assertEqual(received, [WAV_A])
            finally:
                release.set()
            first, second = await asyncio.wait_for(asyncio.gather(one, two), 1)
            self.assertEqual(first.content, b"RIFFWAVE")
            self.assertEqual(second.content, b"RIFFWAVE")
            self.assertEqual(received, [WAV_A, WAV_B])

    async def test_clients_cannot_download_models(self):
        headers = self.headers(self.alice)
        response = await self.client.post("/v1/audio/transcriptions/models/download",
                                          headers=headers, json={"model": "small"})
        self.assertEqual(response.status_code, 404)
        response = await self.client.post("/v1/audio/transcriptions", headers=headers,
                                          files={"file": ("speech.wav", WAV_A)}, data={"model": "small"})
        self.assertEqual(response.status_code, 404)
        directory = self.data / "models"
        directory.mkdir()
        (directory / "ggml-small-q5_1.bin").touch()
        with patch.object(WhisperModels, "transcribe", return_value="Recognized words") as transcribe:
            response = await self.client.post("/v1/audio/transcriptions", headers=headers,
                                              files={"file": ("speech.wav", WAV_A)}, data={"model": "small"})
            self.assertEqual(response.json(), {"text": "Recognized words"})
            transcribe.assert_awaited_once_with("small", "auto", WAV_A)


if __name__ == "__main__":
    unittest.main()
