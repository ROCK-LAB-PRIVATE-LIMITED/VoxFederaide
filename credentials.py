"""System-keyring storage and verified migration of legacy VoxFederaide API keys."""

import hashlib
import hmac
import json
import os
import re
import secrets
import stat
from contextlib import contextmanager
from pathlib import Path

import keyring
from filelock import FileLock

IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
API_KEY = re.compile(r"[!-~]{1,256}\Z")
SYSTEM_BACKENDS = {
    "keyring.backends.SecretService", "keyring.backends.kwallet", "keyring.backends.libsecret",
    "keyring.backends.macOS", "keyring.backends.Windows",
}
KEYRING_UNAVAILABLE = ("VoxFederaide needs an unlocked system keyring. On Linux, start a Secret Service "
                       "or KWallet session. On macOS, unlock Keychain.")


def system_keyring():
    try:
        backend = keyring.get_keyring()
        candidates = backend.backends if type(backend).__module__ == "keyring.backends.chainer" else (backend,)
        return next(candidate for candidate in candidates if type(candidate).__module__ in SYSTEM_BACKENDS)
    except Exception:
        raise OSError(KEYRING_UNAVAILABLE) from None


def valid_llama_key(key):
    return isinstance(key, str) and API_KEY.fullmatch(key) and not key.startswith("#")


class CredentialStore:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        fingerprint = hashlib.sha256(os.fsencode(self.directory)).hexdigest()
        self.service = f"VoxFederaide:{fingerprint}"
        self.legacy_service = "Fed" + f"Voice:{fingerprint}"
        self.accounts_file = self.directory / "accounts.json"
        self.llama_file = self.directory / "llama-server-api-key"

    @property
    def has_legacy(self):
        return any(path.exists() or path.is_symlink() for path in (self.accounts_file, self.llama_file))

    @staticmethod
    def validate(data):
        if not isinstance(data, dict) or set(data) != {"accounts", "llama"}:
            raise ValueError("The VoxFederaide keyring entry has an unexpected format.")
        accounts, llama = data["accounts"], data["llama"]
        if not isinstance(accounts, dict) or any(
                not IDENTIFIER.fullmatch(name) or name == "shared" or
                not isinstance(token, str) or not API_KEY.fullmatch(token)
                for name, token in accounts.items()):
            raise ValueError("The VoxFederaide keyring contains invalid client credentials.")
        if llama != "" and not valid_llama_key(llama):
            raise ValueError("The VoxFederaide keyring contains an invalid llama-server key.")
        return data

    def read(self, *, migrating=False):
        if self.has_legacy and not migrating:
            raise ValueError("Legacy API keys need migration. Use API keys → Migrate legacy keys or "
                             "run ./run.sh serve --migrate-keyring.")
        try:
            backend = system_keyring()
            raw = backend.get_password(self.service, "api-keys")
            if raw is None:
                raw = backend.get_password(self.legacy_service, "api-keys")
        except Exception:
            raise OSError(KEYRING_UNAVAILABLE) from None
        if raw is None:
            return {"accounts": {}, "llama": ""}
        try:
            return self.validate(json.loads(raw))
        except (TypeError, ValueError):
            raise ValueError("VoxFederaide could not read its API key record from the system keyring.") from None

    def write(self, data):
        encoded = json.dumps(self.validate(data), separators=(",", ":"))
        try:
            system_keyring().set_password(self.service, "api-keys", encoded)
        except Exception:
            raise OSError("VoxFederaide could not save the API keys in the system keyring.") from None

    @contextmanager
    def edit(self):
        with self.lock():
            data = self.read()
            yield data
            self.write(data)

    def lock(self):
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        return FileLock(self.directory / ".credentials.lock", timeout=5, mode=0o600)

    @staticmethod
    def read_legacy(path):
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, encoding="utf-8") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
                raise ValueError(f"{path.name} must be a private regular file (chmod 600).")
            return stream.read()

    def migrate(self):
        with self.lock():
            if not self.has_legacy:
                return False
            entries = self.read(migrating=True)
            files = []
            if self.accounts_file.exists() or self.accounts_file.is_symlink():
                try:
                    accounts = json.loads(self.read_legacy(self.accounts_file))
                except json.JSONDecodeError:
                    raise ValueError("The legacy accounts file is invalid.") from None
                self.validate({"accounts": accounts, "llama": ""})
                for name, token in accounts.items():
                    if name in entries["accounts"] and entries["accounts"][name] != token:
                        raise ValueError("A legacy account conflicts with an existing keyring entry.")
                    if any(account != name and key == token for account, key in entries["accounts"].items()):
                        raise ValueError("A legacy key is already assigned to another account.")
                    entries["accounts"][name] = token
                files.append(self.accounts_file)
            if self.llama_file.exists() or self.llama_file.is_symlink():
                llama = self.read_legacy(self.llama_file).rstrip("\n")
                if not valid_llama_key(llama):
                    raise ValueError("The legacy llama-server key is invalid.")
                if entries["llama"] and entries["llama"] != llama:
                    raise ValueError("The legacy llama-server key conflicts with the existing keyring entry.")
                entries["llama"] = llama
                files.append(self.llama_file)
            self.write(entries)
            if self.read(migrating=True) != entries:
                raise OSError("Could not verify the migrated keys. The legacy files were kept.")
            for path in files:
                path.unlink()
            return True


class ExistingAccountKey(ValueError):
    pass


class AccountKeys:
    def __init__(self, directory):
        self.store = CredentialStore(directory)

    def read(self):
        return self.store.read()["accounts"]

    def identify(self, token):
        if not token or len(token) > 256 or not token.isascii():
            return ""
        for account, key in self.read().items():
            if hmac.compare_digest(token, key):
                return account
        return ""

    def issue(self, owner):
        key = self.generate()
        self.set(owner, key, replace=True)
        return key

    @staticmethod
    def generate():
        return secrets.token_urlsafe(32)

    def set(self, owner, key, *, replace=False):
        if not IDENTIFIER.fullmatch(owner) or owner == "shared":
            raise ValueError("Use a unique account ID consisting of letters, digits, dots, dashes or underscores.")
        if not API_KEY.fullmatch(key):
            raise ValueError("Use an API key of 1–256 printable ASCII characters without spaces.")
        with self.store.edit() as data:
            accounts = data["accounts"]
            if any(account != owner and hmac.compare_digest(saved, key) for account, saved in accounts.items()):
                raise ValueError("That API key already belongs to another account.")
            if owner in accounts and not replace and not hmac.compare_digest(accounts[owner], key):
                raise ExistingAccountKey("Replacing the API key will disconnect clients using the old key.")
            accounts[owner] = key


class LlamaServerKey:
    def __init__(self, directory):
        self.store = CredentialStore(directory)

    def read(self):
        return self.store.read()["llama"]

    def set(self, key):
        if not valid_llama_key(key):
            raise ValueError("Enter a key of 1–256 printable ASCII characters without spaces or a leading #.")
        with self.store.edit() as data:
            data["llama"] = key

    def clear(self):
        with self.store.edit() as data:
            data["llama"] = ""


@contextmanager
def llama_key_arguments(key):
    if not key:
        yield [], ()
        return
    reader, writer = os.pipe()
    try:
        with os.fdopen(writer, "wb") as stream:
            stream.write((key + "\n").encode("ascii"))
        yield ["--api-key-file", f"/dev/fd/{reader}"], (reader,)
    finally:
        os.close(reader)
