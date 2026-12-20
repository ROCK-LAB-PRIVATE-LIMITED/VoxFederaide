"""Local operator controls for inbound VoxFederaide and upstream llama-server keys."""
import subprocess

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Select, TabbedContent, TabPane

from serve import copy_account_key
from credentials import AccountKeys, CredentialStore, ExistingAccountKey, LlamaServerKey


class APIKeysScreen(ModalScreen):
    BINDINGS = [Binding("escape", "dismiss", "Close")]
    CSS = """
    APIKeysScreen { align: center middle; background: $background 65%; }
    #api-keys-box { width: 74; max-width: 100%; height: auto; max-height: 100%;
                    border: round $primary; background: $surface; padding: 0 1; }
    #api-key-tabs, #api-key-tabs TabPane { height: auto; }
    APIKeysScreen Horizontal { height: auto; }
    APIKeysScreen Label { width: 100%; height: auto; }
    """

    def __init__(self, data):
        super().__init__()
        self.accounts = AccountKeys(data)
        self.llama = LlamaServerKey(data)
        self.store = CredentialStore(data)
        self.pending_action = ""

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="api-keys-box"):
            yield Label("API keys")
            yield Label("VoxFederaide stores API keys in the system keyring.")
            with TabbedContent(id="api-key-tabs"):
                with TabPane("llama-server", id="llama-key-pane"):
                    yield Label("VoxFederaide sends this upstream key to llama-server.")
                    yield Label("", id="llama-key-status", markup=False)
                    yield Input(password=True, max_length=256, placeholder="llama-server API key", id="llama-key")
                    with Horizontal():
                        yield Button("Save upstream key", id="llama-key-save", variant="primary")
                        yield Button("Clear upstream key", id="llama-key-clear")
                with TabPane("VoxFederaide clients", id="client-key-pane"):
                    yield Label("Client account keys work with LAN HTTP and HTTPS.")
                    yield Select([], prompt="Choose an existing account", id="account-select")
                    yield Input(max_length=80, placeholder="Account name", id="account-name")
                    yield Input(password=True, max_length=256, placeholder="Client API key", id="account-key")
                    with Horizontal():
                        yield Button("Generate", id="account-generate")
                        yield Button("Save client key", id="account-save", variant="primary")
                        yield Button("Copy saved key", id="account-copy")
            yield Label("", id="api-key-result", markup=False)
            if self.store.has_legacy:
                yield Button("Migrate legacy keys", id="api-key-migrate", variant="primary")
            yield Button("Close", id="api-key-close")

    def on_mount(self):
        self.refresh_status()

    def refresh_status(self):
        status = self.query_one("#llama-key-status", Label)
        try:
            status.update("Upstream key saved." if self.llama.read() else "No upstream key configured.")
            names = sorted(self.accounts.read())
            self.query_one("#account-select", Select).set_options((name, name) for name in names)
        except (OSError, ValueError) as error:
            status.update(str(error))

    def result(self, text):
        self.query_one("#api-key-result", Label).update(text)

    def reset_confirmation(self):
        self.pending_action = ""
        self.query_one("#account-save", Button).label = "Save client key"
        self.query_one("#llama-key-clear", Button).label = "Clear upstream key"
        for button in self.query("#api-key-migrate"):
            button.label = "Migrate legacy keys"

    def on_input_changed(self, event: Input.Changed):
        if self.pending_action:
            self.reset_confirmation()
            self.result("")

    def on_select_changed(self, event: Select.Changed):
        if event.select.id == "account-select" and isinstance(event.value, str):
            self.query_one("#account-name", Input).value = event.value
            self.query_one("#account-key", Input).value = ""
            self.reset_confirmation()
            self.result("")

    def on_button_pressed(self, event: Button.Pressed):
        event.stop()
        action = event.button.id
        account = self.query_one("#account-name", Input).value.strip()
        account_key = self.query_one("#account-key", Input)
        backend_key = self.query_one("#llama-key", Input)
        try:
            if action == "api-key-close":
                self.dismiss()
            elif action == "api-key-migrate":
                if self.pending_action != action:
                    self.reset_confirmation()
                    self.pending_action = action
                    event.button.label = "Confirm key migration"
                    self.result("Stop older VoxFederaide processes first. Switch external backends that use the old key file to "
                                "./run.sh backend. Migration removes the old files after verifying the keyring.")
                    return
                self.store.migrate()
                self.reset_confirmation()
                event.button.remove()
                self.refresh_status()
                self.result("API keys migrated to the system keyring.")
            elif action == "llama-key-save":
                self.llama.set(backend_key.value.strip())
                backend_key.value = ""
                self.reset_confirmation()
                self.refresh_status()
                self.result("Upstream key saved. It must match the key accepted by the running llama-server.")
            elif action == "llama-key-clear":
                if self.pending_action != action:
                    self.reset_confirmation()
                    self.pending_action = action
                    event.button.label = "Confirm clear"
                    self.result("Clearing the saved key will stop VoxFederaide from authenticating to llama-server.")
                    return
                self.llama.clear()
                backend_key.value = ""
                self.reset_confirmation()
                self.refresh_status()
                self.result("Upstream key cleared.")
            elif action == "account-generate":
                self.reset_confirmation()
                account_key.value = self.accounts.generate()
                self.result("Generated a key. Press Save client key to store it.")
            elif action == "account-save":
                self.accounts.set(account, account_key.value.strip(), replace=self.pending_action == action)
                account_key.value = ""
                self.reset_confirmation()
                self.refresh_status()
                self.result("Client key saved. Use Copy saved key, then /voice key in FedLite.")
            elif action == "account-copy":
                copy_account_key(self.accounts, account)
                self.result("Client key copied.")
        except ExistingAccountKey as error:
            self.reset_confirmation()
            self.pending_action = action
            event.button.label = "Confirm replace"
            self.result(f"{error} Press Confirm replace to continue.")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.result(str(error))
