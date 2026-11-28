"""Start FlatHunt for people who do not program.

Called by start_windows.bat and start_mac_linux.sh after they install the
dependencies. It:
  1. checks the Python version;
  2. makes sure .env has a Groq API key (asks for it once, checks it with Groq);
  3. starts the server and opens the browser when the site is ready.

The key is stored only in the .env file on this computer and is never printed.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
ENV_EXAMPLE = ROOT / ".env.example"
KEY_NAMES = ("QWEN_API_KEY", "GROQ_API_KEY")
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"

HELP = """
FlatHunt needs a free Groq API key (about 2 minutes, no credit card):
  1. Open https://console.groq.com/keys and sign in with Google, GitHub or e-mail.
  2. Click "Create API Key", give it any name, and copy the key (it starts with gsk_).
     Groq shows it only once.
  3. Paste it below and press Enter.
"""


def say(text: str = "") -> None:
    print(text, flush=True)


def check_python() -> bool:
    if sys.version_info < (3, 11):
        say(f"FlatHunt needs Python 3.11 or newer; this is {sys.version.split()[0]}.")
        say("Install the latest Python from https://www.python.org/downloads/ and start again.")
        return False
    return True


def read_env() -> list[str]:
    if not ENV_FILE.exists():
        if ENV_EXAMPLE.exists():
            ENV_FILE.write_text(ENV_EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            ENV_FILE.write_text("", encoding="utf-8")
    return ENV_FILE.read_text(encoding="utf-8").splitlines()


def current_key(lines: list[str]) -> str:
    for line in lines:
        name, _, value = line.partition("=")
        if name.strip() in KEY_NAMES and not line.lstrip().startswith("#") and value.strip():
            return value.strip()
    return ""


def save_key(lines: list[str], key: str) -> None:
    out, written = [], False
    for line in lines:
        name = line.partition("=")[0].strip()
        if name == "QWEN_API_KEY" and not line.lstrip().startswith("#"):
            if not written:
                out.append(f"QWEN_API_KEY={key}")
                written = True
            continue
        out.append(line)
    if not written:
        out.append(f"QWEN_API_KEY={key}")
    ENV_FILE.write_text("\n".join(out) + "\n", encoding="utf-8")


def check_key(key: str) -> str:
    """Return 'ok', 'rejected' or 'offline'. Never prints the key."""
    import httpx

    try:
        response = httpx.get(GROQ_MODELS_URL, headers={"Authorization": f"Bearer {key}"}, timeout=10)
    except httpx.HTTPError:
        return "offline"
    if response.status_code in (401, 403):
        return "rejected"
    return "ok" if response.status_code < 400 else "offline"


def ensure_key(interactive: bool = True) -> bool:
    lines = read_env()
    key = current_key(lines)
    while True:
        if key:
            status = check_key(key)
            if status == "ok":
                say("Groq key: OK.")
                return True
            if status == "offline":
                say("Could not reach Groq to check the key (no internet?). Starting anyway;")
                say("the AI analysis will work once the connection is back.")
                return True
            say("Groq rejected this key. It may be mistyped or deleted. Let's enter a new one.")
        if not interactive:
            say("No working Groq key in .env.")
            return False
        say(HELP)
        key = input("Groq API key: ").strip().strip('"').strip("'")
        if not key:
            say("No key entered. You can still open the site; the AI analysis needs a key.")
            return True
        if not key.startswith("gsk_"):
            say("Note: Groq keys usually start with gsk_. Checking it anyway...")
        save_key(read_env(), key)
        say("Key saved in the .env file on this computer only.")


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex(("127.0.0.1", port)) != 0


def flathunt_running(port: int) -> bool:
    import httpx

    try:
        return httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=2).status_code in (200, 503)
    except httpx.HTTPError:
        return False


def open_when_ready(url: str, timeout: float = 60.0) -> None:
    import httpx

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx.get(url + "api/health", timeout=2).status_code in (200, 503):
                webbrowser.open(url)
                say(f"\nFlatHunt is open in your browser: {url}")
                say("Keep this window open while you use it. Close it (or press Ctrl+C) to stop.\n")
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    say(f"The site did not start within {timeout:.0f} s. Look for an error message above.")


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    if not check_python():
        return 1
    if not ensure_key(interactive=sys.stdin.isatty()):
        return 1

    port = 8000
    if not port_free(port):
        if flathunt_running(port):
            url = f"http://127.0.0.1:{port}/"
            say(f"FlatHunt is already running. Opening {url}")
            webbrowser.open(url)
            return 0
        port = next((p for p in range(8001, 8011) if port_free(p)), 0)
        if not port:
            say("Ports 8000-8010 are all busy. Close other programs and try again.")
            return 1

    url = f"http://127.0.0.1:{port}/"
    threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    import uvicorn

    uvicorn.run("backend.app:app", host="127.0.0.1", port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
