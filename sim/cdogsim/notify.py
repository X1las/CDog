"""Discord webhook notifications for a long `cdogsim run`.

Opt-in and best-effort. The webhook URL is read from the environment variable
`CDOG_DISCORD_WEBHOOK`: a Discord incoming-webhook URL lets anyone who holds it post to
the channel, so it is credential-like and never belongs in a tracked file or on the
command line (where `ps`/`pgrep` would expose it). With the variable unset, every call
is a silent no-op, so a run without it behaves exactly as before.

A Discord incoming webhook takes an HTTP POST whose JSON body carries a `content` field
(the message text, capped by Discord at 2000 characters) and answers `204 No Content`
on success (verified against the `discord/discord-api-docs` webhook resource, not from
memory). The POST must carry a `User-Agent`: Discord sits behind Cloudflare, which
rejects urllib's default `Python-urllib/x.y` agent with `403 Forbidden`, so a plain
generic agent is sent (no personal or project identity, per the no-personal-data rule).
Delivery here must never crash or slow the search: each POST is wrapped in a
try/except with a short timeout, and any network error, non-2xx status or timeout is
swallowed (one line to the run's log) so the run goes on untouched.
"""
from __future__ import annotations

import json
import os
import urllib.request

WEBHOOK_ENV = "CDOG_DISCORD_WEBHOOK"
TIMEOUT_S = 10.0
MAX_CONTENT = 2000   # Discord's hard cap on the `content` field


class Notifier:
    """Posts short messages to a Discord incoming webhook, or does nothing if none is set."""

    def __init__(self, url: str | None, log=print):
        self.url = (url or "").strip()
        self.log = log

    @classmethod
    def from_env(cls, log=print) -> "Notifier":
        """Read the webhook URL from `CDOG_DISCORD_WEBHOOK`; absent/empty → a disabled notifier."""
        return cls(os.environ.get(WEBHOOK_ENV), log)

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def send(self, content: str) -> None:
        """POST one message. Never raises: a webhook problem must not touch the run."""
        if not self.enabled:
            return
        body = json.dumps({"content": content[:MAX_CONTENT]}).encode("utf-8")
        try:
            # Built inside the try: a malformed URL (`not-a-url`) raises ValueError here, and
            # that too must drop the ping instead of aborting the run.
            # Discord sits behind Cloudflare, which 403s urllib's default `Python-urllib/x.y`
            # agent, so send a plain generic User-Agent (no personal or project identity).
            req = urllib.request.Request(self.url, data=body, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "User-Agent": "cdogsim/1.0"})
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                if resp.status >= 300:   # 2xx (usually 204) is success; urllib raises for 4xx/5xx
                    self.log(f"discord webhook: HTTP {resp.status}, ping dropped")
        except Exception as e:   # network error, timeout, bad URL, non-2xx: drop the ping, keep the run
            self.log(f"discord webhook failed ({type(e).__name__}): ping dropped")


def fmt_minutes(seconds: float) -> str:
    """A compact duration for a message: `6.8 min` under an hour, `2.3 h` above."""
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.1f} min"
