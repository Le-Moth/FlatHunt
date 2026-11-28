"""The one-click launcher's key handling (scripts/launch.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("flathunt_launch", ROOT / "scripts" / "launch.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    example = tmp_path / ".env.example"
    example.write_text("FLATHUNT_DEFAULT_MARKET=tbilisi_ge\nQWEN_API_KEY=\nQWEN_MODEL=qwen/qwen3.8-27b\n", encoding="utf-8")
    monkeypatch.setattr(launch, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(launch, "ENV_EXAMPLE", example)
    return tmp_path / ".env"


def test_env_is_created_from_example_and_key_saved_in_place(env):
    lines = launch.read_env()
    assert launch.current_key(lines) == ""
    launch.save_key(lines, "gsk_abc")
    text = env.read_text(encoding="utf-8")
    assert "QWEN_API_KEY=gsk_abc" in text
    assert "FLATHUNT_DEFAULT_MARKET=tbilisi_ge" in text and "QWEN_MODEL=qwen/qwen3.8-27b" in text
    assert text.count("QWEN_API_KEY=") == 1


def test_groq_key_name_is_accepted(env):
    env.write_text("GROQ_API_KEY=gsk_from_groq\n", encoding="utf-8")
    assert launch.current_key(launch.read_env()) == "gsk_from_groq"


def test_commented_key_is_ignored(env):
    env.write_text("# QWEN_API_KEY=gsk_old\nQWEN_API_KEY=\n", encoding="utf-8")
    assert launch.current_key(launch.read_env()) == ""


def test_rejected_key_asks_again_and_saves_new_one(env, monkeypatch, capsys):
    env.write_text("QWEN_API_KEY=gsk_bad\n", encoding="utf-8")
    monkeypatch.setattr(launch, "check_key", lambda key: "ok" if key == "gsk_good" else "rejected")
    monkeypatch.setattr("builtins.input", lambda _prompt: "  gsk_good  ")

    assert launch.ensure_key(interactive=True) is True
    assert launch.current_key(launch.read_env()) == "gsk_good"
    out = capsys.readouterr().out
    assert "rejected" in out and "console.groq.com/keys" in out
    assert "gsk_good" not in out and "gsk_bad" not in out  # never printed


def test_no_key_without_a_terminal_stops_clearly(env, capsys):
    assert launch.ensure_key(interactive=False) is False
    assert "No working Groq key" in capsys.readouterr().out


def test_offline_check_still_starts(env, monkeypatch):
    env.write_text("QWEN_API_KEY=gsk_x\n", encoding="utf-8")
    monkeypatch.setattr(launch, "check_key", lambda _k: "offline")
    assert launch.ensure_key(interactive=False) is True


def test_empty_input_lets_the_site_open(env, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _prompt: "")
    assert launch.ensure_key(interactive=True) is True
    assert launch.current_key(launch.read_env()) == ""


def test_windows_launcher_has_crlf_line_endings():
    data = (ROOT / "start_windows.bat").read_bytes()
    assert b"\r\n" in data and data.count(b"\n") == data.count(b"\r\n")
