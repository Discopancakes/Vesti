"""Delivering finished background work back to you.

Three channels, all optional:

* **Web push** -- a real phone notification from the installed PWA, even when
  the app is closed. Needs VAPID keys (`vesti push keys` generates them) and
  the `pywebpush` package.
* **Telegram** -- a message from the bot, if the bridge is running.
* **In-app** -- the task list in the web UI, which always works.

Anything that fails is logged and skipped; a notification never breaks a task.
"""

from __future__ import annotations

import json
import logging
from typing import Any

log = logging.getLogger("vesti.notify")


class WebPush:
    """Web Push via VAPID.

    Push is genuinely useful on iOS: an installed PWA can receive notifications
    while closed. It needs a keypair, generated once and kept in the config.
    """

    def __init__(self, settings: Any, store: Any):
        self.settings = settings
        self.store = store

    @property
    def configured(self) -> bool:
        push = self.settings.push
        return bool(push.enabled and push.public_key and push.private_key)

    @property
    def available(self) -> bool:
        try:
            import pywebpush  # noqa: F401
        except ImportError:
            return False
        return self.configured

    def status(self) -> dict[str, Any]:
        try:
            import pywebpush  # noqa: F401

            installed = True
        except ImportError:
            installed = False
        return {
            "enabled": self.settings.push.enabled,
            "configured": bool(self.settings.push.public_key),
            "library": installed,
            "subscriptions": len(self.store.list_subscriptions()),
        }

    async def send(self, title: str, body: str, url: str = "/") -> int:
        """Push to every subscribed browser. Returns how many were delivered."""
        if not self.available:
            return 0
        import asyncio

        from pywebpush import WebPushException, webpush

        payload = json.dumps({"title": title, "body": body[:400], "url": url})
        claims = {"sub": f"mailto:{self.settings.push.contact}"}
        delivered = 0

        def push_one(subscription: dict[str, Any]) -> bool:
            try:
                webpush(
                    subscription_info={
                        "endpoint": subscription["endpoint"],
                        "keys": subscription["keys"],
                    },
                    data=payload,
                    vapid_private_key=self.settings.push.private_key,
                    vapid_claims=dict(claims),
                )
                return True
            except WebPushException as exc:
                # 404/410 mean the browser dropped the subscription for good.
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (404, 410):
                    self.store.remove_subscription(subscription["endpoint"])
                    log.info("dropped stale push subscription")
                else:
                    log.warning("web push failed: %s", exc)
                return False
            except Exception:
                log.exception("web push failed")
                return False

        for subscription in self.store.list_subscriptions():
            if await asyncio.to_thread(push_one, subscription):
                delivered += 1
        return delivered


def generate_vapid_keys() -> dict[str, str]:
    """Make a VAPID keypair for web push. Requires `cryptography`."""
    import base64

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    private = ec.generate_private_key(ec.SECP256R1())
    raw_private = private.private_numbers().private_value.to_bytes(32, "big")
    raw_public = private.public_key().public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint
    )

    def b64(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).rstrip(b"=").decode()

    return {"public_key": b64(raw_public), "private_key": b64(raw_private)}


class Notifier:
    """Fan-out to every configured channel."""

    def __init__(self, settings: Any, store: Any):
        self.settings = settings
        self.store = store
        self.web_push = WebPush(settings, store)
        # Set by the Telegram bridge when it is running in this process.
        self.telegram_send: Any = None

    async def task_finished(self, task: dict[str, Any]) -> None:
        from .tasks import format_result

        message = format_result(task)
        origin = task.get("origin") or ""

        # Reply where the request came from, if we know.
        if origin.startswith("telegram:") and self.telegram_send:
            chat_id = origin.split(":", 1)[1]
            try:
                await self.telegram_send(int(chat_id), message)
            except Exception:
                log.exception("could not deliver task %s to telegram", task["id"])

        title = "Task failed" if task.get("error") else "Task finished"
        summary = task.get("error") or task.get("result", "")
        try:
            await self.web_push.send(
                title, f"{task['prompt'][:80]}\n{summary[:200]}", url="/?task=" + task["id"]
            )
        except Exception:
            log.exception("web push failed for task %s", task["id"])

    def status(self) -> dict[str, Any]:
        return {
            "web_push": self.web_push.status(),
            "telegram": bool(self.telegram_send),
        }
