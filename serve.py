"""Start the VoxFederaide gateway or provision it locally from the command line."""
import argparse
import re
import shutil
import ipaddress
import os
import socket
import subprocess
from pathlib import Path

import uvicorn
from credentials import AccountKeys, CredentialStore, LlamaServerKey, llama_key_arguments
from voice_api import DEFAULT_DATA, create_app, write_private
from whisper_models import MODELS, WhisperModels
from wakeword_models import REPO as ZIPFORMER_REPO, ZIPFORMER, WakewordModels
from tts_models import QWEN, TTS_MODELS, TTSModels

DEFAULT_CLIENT_HOST = "voxfederaide"


def model_description(key):
    if key == ZIPFORMER:
        return "Zipformer streaming English", ZIPFORMER_REPO
    model = TTS_MODELS.get(key) or MODELS[key]
    return model.label, model.repo


def confirm_model_download(label, repository):
    print(f"\n{label}\nModel card and terms: https://huggingface.co/{repository}")
    try:
        return input("Agree to the model terms and download? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def client_endpoint(host, port, scheme):
    host = host.strip()
    try:
        ip = ipaddress.ip_address(host)
        authority = f"[{ip}]" if ip.version == 6 else str(ip)
    except ValueError:
        if len(host) > 253 or not re.fullmatch(
                r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)*\.?", host):
            raise ValueError("Enter a client hostname or IP address without a scheme or port.") from None
        authority = host.lower()
    return f"{scheme}://{authority}:{port}"


def resolve_http_bind(host):
    if host == "localhost":
        return "127.0.0.1"
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        results = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        addresses = {result[4][0] for result in results}
        if len(addresses) != 1:
            raise ValueError("The HTTP bind hostname must resolve to one private address. Use a bind IP if it has multiple addresses.")
        return addresses.pop()


def data_directory():
    return Path(os.environ.get("VOXFEDERAIDE_DATA", str(DEFAULT_DATA))).expanduser()


def llama_server_path():
    configured = os.environ.get("VOXFEDERAIDE_LLAMA_SERVER")
    if configured:
        return str(Path(configured).expanduser())
    saved = data_directory() / "llama-server.path"
    if saved.is_file():
        path = saved.read_text(encoding="utf-8").rstrip("\n")
        if path:
            return path
    bundled = data_directory() / "bin/llama-server"
    legacy = Path.home() / "llama.cpp/build/bin/llama-server"
    return next((str(path) for path in (bundled, legacy) if path.is_file() and os.access(path, os.X_OK)),
                shutil.which("llama-server") or str(bundled))


def resolve_llama_server(value):
    if not value or any(character in value for character in "\r\n\0"):
        raise ValueError("Enter a llama.cpp checkout, build directory, or executable path.")
    path = Path(value).expanduser()
    for candidate in (path, path / "llama-server", path / "bin/llama-server", path / "build/bin/llama-server"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate.parent.resolve() / candidate.name)
    raise ValueError("No executable llama-server was found at that path.")


def save_llama_server_path(value):
    path = resolve_llama_server(value)
    write_private(data_directory() / "llama-server.path", (path + "\n").encode())
    return path


def llama_environment():
    env = os.environ.copy()
    env.pop("LLAMA_API_KEY", None)
    env.pop("LLAMA_ARG_API_KEY_FILE", None)
    cuda_libs = env.get("VOXFEDERAIDE_TTS_CUDA_LIBS", "/usr/local/cuda-12.4/targets/x86_64-linux/lib")
    if cuda_libs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (cuda_libs, env.get("LD_LIBRARY_PATH"))))
    return env


def run_llama_server(arguments):
    if any(argument.split("=", 1)[0] in ("--api-key", "--api-key-file") for argument in arguments):
        raise ValueError("Set the upstream key in VoxFederaide's API keys screen.")
    binary = resolve_llama_server(llama_server_path())
    key = LlamaServerKey(data_directory()).read()
    with llama_key_arguments(key) as (key_args, descriptors):
        for descriptor in descriptors:
            os.set_inheritable(descriptor, True)
        os.execve(binary, [binary, *arguments, *key_args], llama_environment())


def model_manager():
    bundled_cli = data_directory() / "bin" / "whisper-cli"
    executable = os.environ.get("VOXFEDERAIDE_WHISPER_CLI",
                                str(bundled_cli) if bundled_cli.is_file() else "whisper-cli")
    return WhisperModels(
        data_directory() / "models", executable,
        os.environ.get("VOXFEDERAIDE_STT_DEVICE", "auto"),
    )


def tls_options(cert=None, key=None):
    cert = cert or os.environ.get("VOXFEDERAIDE_TLS_CERT")
    key = key or os.environ.get("VOXFEDERAIDE_TLS_KEY")
    if cert and key and Path(cert).is_file() and Path(key).is_file():
        return {"ssl_certfile": cert, "ssl_keyfile": key}
    if cert or key:
        raise ValueError("Supply both a TLS certificate and its private key.")
    raise ValueError("Supply a TLS certificate and key, or select LAN HTTP mode.")


def http_network(host, subnet=None):
    try:
        address = ipaddress.ip_address("127.0.0.1" if host == "localhost" else host)
    except ValueError:
        raise ValueError("HTTP requires a private LAN IP or loopback bind address.") from None
    allowed = [ipaddress.ip_network(value) for value in
               ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7", "127.0.0.0/8", "::1/128")]
    private = next((network for network in allowed if address in network), None)
    if private is None:
        raise ValueError("HTTP requires a private LAN IP or loopback bind address.")
    prefix = private.prefixlen if address.is_loopback else (24 if address.version == 4 else 64)
    network = ipaddress.ip_network(subnet or f"{address}/{prefix}", strict=False)
    if address not in network or not network.subnet_of(private):
        raise ValueError("The HTTP subnet must be private and contain the bind address.")
    return network


def gateway_config(host, port, backend_port, *, http=False, subnet=None, cert=None, key=None,
                   log_config=uvicorn.config.LOGGING_CONFIG, tts_model=QWEN):
    host = resolve_http_bind(host) if http else host
    network = http_network(host, subnet) if http else None
    ssl = {} if http else tls_options(cert, key)
    models = model_manager()
    app = create_app(data_directory(), backend_port=backend_port, whisper_cli=models.executable,
                     stt_device=models.device, client_network=network, tts_model=tts_model)
    return uvicorn.Config(app, host=host, port=port, access_log=False, proxy_headers=False,
                          log_config=log_config,
                          ws_max_size=32768, ws_max_queue=4,
                          timeout_graceful_shutdown=5, **ssl)


def create_certificate(ip):
    ip = ipaddress.ip_address(ip)
    root = data_directory()
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    key, cert = root / "lan-key.pem", root / "lan-cert.pem"
    if key.exists() or cert.exists():
        raise ValueError("A LAN certificate already exists.")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:3072", "-nodes", "-sha256",
                    "-days", "365", "-subj", "/CN=VoxFederaide LAN",
                    "-addext", f"subjectAltName=IP:{ip}",
                    "-keyout", str(key), "-out", str(cert)], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.PIPE)
    key.chmod(0o600)
    print(cert)


def copy_account_key(accounts, account):
    token = accounts.read().get(account)
    if not token:
        raise ValueError("VoxFederaide account not found.")
    if shutil.which("wl-copy") and os.environ.get("WAYLAND_DISPLAY"):
        clipboard = ["wl-copy"]
    elif shutil.which("xclip") and os.environ.get("DISPLAY"):
        clipboard = ["xclip", "-selection", "clipboard"]
    else:
        raise ValueError("The host clipboard requires wl-copy or xclip.")
    subprocess.run(clipboard, input=token.encode(), check=True, timeout=5)


def main():
    parser = argparse.ArgumentParser(description="VoxFederaide local operator interface")
    parser.add_argument("--host", default=os.environ.get("VOXFEDERAIDE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("VOXFEDERAIDE_PORT", "8080")))
    parser.add_argument("--client-host", default=os.environ.get("VOXFEDERAIDE_CLIENT_HOST"),
                        help="Client-facing DNS name or IP (LAN HTTP default: voxfederaide)")
    parser.add_argument("--backend-port", type=int, default=int(os.environ.get("VOXFEDERAIDE_BACKEND_PORT", "8091")))
    parser.add_argument("--tts-model", choices=TTS_MODELS, default=os.environ.get("VOXFEDERAIDE_TTS_PROFILE", QWEN))
    parser.add_argument("--http", action="store_true", help="Use plain HTTP on a private LAN or loopback")
    parser.add_argument("--lan-subnet", default=os.environ.get("VOXFEDERAIDE_LAN_SUBNET"),
                        help="Allowed HTTP client subnet (default IPv4 /24 or IPv6 /64)")
    parser.add_argument("--cert")
    parser.add_argument("--key")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--create-user", metavar="ACCOUNT", help="Issue or rotate this account's token")
    actions.add_argument("--create-certificate", metavar="LAN_IP")
    actions.add_argument("--copy-key", metavar="ACCOUNT", help="Copy an existing token to the host clipboard")
    actions.add_argument("--migrate-keyring", action="store_true",
                         help="Verify migration to the system keyring and remove the legacy API key files")
    actions.add_argument("--run-llama", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    actions.add_argument("--download-model", choices=[*MODELS, ZIPFORMER, *TTS_MODELS])
    parser.add_argument("--accept-model-terms", action="store_true",
                        help="Confirm the requested model's terms for an unattended download")
    args = parser.parse_args()
    if args.accept_model_terms and not args.download_model:
        parser.error("--accept-model-terms requires --download-model")
    try:
        if args.run_llama is not None:
            run_llama_server(args.run_llama)
        elif args.create_user:
            print(AccountKeys(data_directory()).issue(args.create_user))
        elif args.copy_key:
            copy_account_key(AccountKeys(data_directory()), args.copy_key)
            print("VoxFederaide account token copied.")
        elif args.migrate_keyring:
            migrated = CredentialStore(data_directory()).migrate()
            print("API keys migrated to the system keyring." if migrated else "No legacy API key files found.")
        elif args.create_certificate:
            create_certificate(args.create_certificate)
        elif args.download_model:
            if not args.accept_model_terms and not confirm_model_download(*model_description(args.download_model)):
                print("Download skipped.")
                return
            if args.download_model in TTS_MODELS:
                for path in TTSModels(data_directory()).download(args.download_model):
                    print(path)
            elif args.download_model == ZIPFORMER:
                print(WakewordModels(data_directory() / "models").download())
            else:
                print(model_manager().download(args.download_model))
        else:
            if args.http and (args.cert or args.key):
                raise ValueError("Choose either LAN HTTP or TLS certificate options.")
            http = args.http or (args.host in ("localhost", "127.0.0.1", "::1") and
                                 not (args.cert or args.key or os.environ.get("VOXFEDERAIDE_TLS_CERT") or
                                      os.environ.get("VOXFEDERAIDE_TLS_KEY")))
            config = gateway_config(args.host, args.port, args.backend_port, http=http,
                                    subnet=args.lan_subnet, cert=args.cert, key=args.key,
                                    tts_model=args.tts_model)
            client_host = args.client_host or (DEFAULT_CLIENT_HOST if http and not ipaddress.ip_address(config.host).is_loopback else args.host)
            print(f"VoxFederaide client URL: {client_endpoint(client_host, args.port, 'http' if http else 'https')}", flush=True)
            uvicorn.Server(config).run()
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
