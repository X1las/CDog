"""The Discord notifier: opt-in by env var, best-effort, never raises. No network: urlopen is stubbed."""
import json
import urllib.error

import pytest

from cdogsim import notify
from cdogsim.notify import Notifier, fmt_minutes


class _Resp:
    """A context-manager stand-in for urllib's response, with just the `status` the notifier reads."""
    def __init__(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_disabled_without_url(monkeypatch):
    sent = []
    monkeypatch.setattr(notify.urllib.request, "urlopen", lambda *a, **k: sent.append(a))
    n = Notifier(None)
    assert not n.enabled
    n.send("hello")   # no-op: nothing posted, no error
    assert sent == []


def test_from_env_reads_webhook(monkeypatch):
    monkeypatch.setenv("CDOG_DISCORD_WEBHOOK", "https://discord.test/webhooks/1/tok")
    assert Notifier.from_env().enabled
    monkeypatch.delenv("CDOG_DISCORD_WEBHOOK")
    assert not Notifier.from_env().enabled


def test_posts_json_content(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append((req, timeout))
        return _Resp(204)

    monkeypatch.setattr(notify.urllib.request, "urlopen", fake_urlopen)
    Notifier("https://discord.test/webhooks/1/tok").send("a message")
    assert len(calls) == 1
    req, timeout = calls[0]
    assert req.method == "POST"
    assert req.get_header("Content-type") == "application/json"
    assert req.get_header("User-agent") == "cdogsim/1.0"   # Cloudflare 403s urllib's default agent
    assert timeout == notify.TIMEOUT_S
    assert json.loads(req.data.decode("utf-8")) == {"content": "a message"}


def test_content_is_truncated(monkeypatch):
    captured = {}
    monkeypatch.setattr(notify.urllib.request, "urlopen",
                        lambda req, timeout=None: captured.setdefault("body", json.loads(req.data)) or _Resp(204))
    Notifier("https://discord.test/x").send("x" * (notify.MAX_CONTENT + 50))
    assert len(captured["body"]["content"]) == notify.MAX_CONTENT


def test_network_error_is_swallowed(monkeypatch):
    logged = []

    def boom(*a, **k):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(notify.urllib.request, "urlopen", boom)
    n = Notifier("https://discord.test/x", log=logged.append)
    n.send("still fine")   # must not raise
    assert logged and "ping dropped" in logged[0]


def test_malformed_url_is_swallowed(monkeypatch):
    sent, logged = [], []
    monkeypatch.setattr(notify.urllib.request, "urlopen", lambda *a, **k: sent.append(a))
    Notifier("not-a-url", log=logged.append).send("still fine")   # Request() raises ValueError: must not escape
    assert sent == []
    assert logged and "ValueError" in logged[0] and "ping dropped" in logged[0]


def test_non_2xx_status_logged(monkeypatch):
    logged = []
    monkeypatch.setattr(notify.urllib.request, "urlopen", lambda req, timeout=None: _Resp(500))
    Notifier("https://discord.test/x", log=logged.append).send("hi")
    assert logged and "HTTP 500" in logged[0]


@pytest.mark.parametrize("seconds,expected", [(408.8, "6.8 min"), (3600, "1.0 h"), (57_240, "15.9 h")])
def test_fmt_minutes(seconds, expected):
    assert fmt_minutes(seconds) == expected
