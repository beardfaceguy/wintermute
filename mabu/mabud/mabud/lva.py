"""Connection to the voice client (Linux Voice Assistant), peripheral API v1.

Messages can contain what Mabu heard and said, so this module logs event names only.

Context: mabu/CONTEXT.md
"""

import asyncio
import json
import logging
from collections.abc import Callable

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from mabud.behavior import GESTURE_LIGHT, GESTURES

# Home Assistant reads the light after the status "connected".
_REGISTRATION = (
    {"command": "peripheral_status", "data": {"status": "started"}},
    {
        "command": "register_light",
        "data": {
            "name": "Mabu gesture",
            "object_id": GESTURE_LIGHT,
            "effects": list(GESTURES),
            "supports_rgb": False,
            "supports_brightness": False,
        },
    },
    {"command": "peripheral_status", "data": {"status": "connected"}},
)

log = logging.getLogger(__name__)


class LvaClient:
    def __init__(
        self, url: str, on_event: Callable[[str, dict], None], retry_s: float = 2.0
    ) -> None:
        self._url = url
        self._on_event = on_event
        self._retry_s = retry_s
        self._lost = False

    async def run(self) -> None:
        """Deliver events, and reconnect until this task is cancelled."""
        while True:
            reason = "it closed the connection"
            try:
                async with connect(self._url, proxy=None) as ws:
                    for command in _REGISTRATION:
                        await ws.send(json.dumps(command))
                    self._lost = False
                    log.info("connected to the voice client")
                    async for raw in ws:
                        self._deliver(raw)
            except (OSError, TimeoutError, WebSocketException) as error:
                reason = type(error).__name__
            if not self._lost:
                self._lost = True
                log.warning("voice client lost (%s), retrying", reason)
                self._on_event("voice_client_lost", {})
            await asyncio.sleep(self._retry_s)

    def _deliver(self, raw: str | bytes) -> None:
        try:
            message = json.loads(raw)
        except ValueError:
            message = None
        if not isinstance(message, dict) or not isinstance(message.get("event"), str):
            log.warning("skipped a message that is not an event")
            return
        data = message.get("data")
        log.debug("event %s", message["event"])
        self._on_event(message["event"], data if isinstance(data, dict) else {})
