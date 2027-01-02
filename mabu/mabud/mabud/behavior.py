"""Turns voice client events into a pose and screen text. Knows nothing about motors' limits.

Every method receives the time as an argument and never waits.

Context: mabu/CONTEXT.md
"""

import math
import random
from dataclasses import dataclass
from enum import Enum, auto

from mabud.driver import Pose
from mabud.protocol import Motor

LOST_AFTER_S = 10.0  # hides the short reconnect after each start of mabud
ERROR_S = 3.0
NOD_HEIGHT = 0.25
NOD_HZ = 0.5


class Mode(Enum):
    STARTING = auto()
    IDLE = auto()
    ASLEEP = auto()
    LISTENING = auto()
    THINKING = auto()
    SPEAKING = auto()
    MUTED = auto()
    PROBLEM = auto()


@dataclass(frozen=True)
class View:
    """What the screen shows."""

    status: str
    heard: str
    said: str
    dark: bool


def _pose(lids: float = 0.0, **others: float) -> Pose:
    pose = dict.fromkeys(Motor, 0.0)
    pose[Motor.LID_LEFT] = pose[Motor.LID_RIGHT] = lids
    for name, value in others.items():
        pose[Motor[name.upper()]] = value
    return pose


REST = _pose(lids=1.0, neck_lift=-1.0)

_POSES = {
    Mode.STARTING: _pose(),
    Mode.LISTENING: _pose(lids=-1.0, neck_lift=0.5),
    Mode.THINKING: _pose(eyes_lift=0.7, eyes_turn=0.5, neck_tilt=0.2),
    Mode.MUTED: _pose(lids=1.0),
    Mode.PROBLEM: _pose(neck_tilt=0.6),
}

_STATUS = {
    Mode.STARTING: "Starting...",
    Mode.IDLE: "Ready",
    Mode.LISTENING: "Listening...",
    Mode.THINKING: "Thinking...",
    Mode.SPEAKING: "Speaking...",
    Mode.MUTED: "Microphone off",
}

_ACTIVITY = {
    "wake_word_detected": Mode.LISTENING,
    "listening": Mode.LISTENING,
    "thinking": Mode.THINKING,
    "tts_speaking": Mode.SPEAKING,
}


class Behavior:
    def __init__(self, now: float, rng: random.Random) -> None:
        self._rng = rng
        self._activity: Mode | None = None
        self._activity_at = now
        self._muted = False
        self._started = False  # True after the first snapshot
        self._client_lost_at: float | None = now
        self._ha_lost_at: float | None = None
        self._error_at = -math.inf
        self._heard = self._said = ""

    def handle(self, event: str, data: dict, now: float) -> None:
        """Process one event. Ignore unknown events and unusable data."""
        if event in _ACTIVITY:
            self._set_activity(_ACTIVITY[event], now)
            if event == "listening":
                self._heard = self._said = ""
        elif event in ("idle", "tts_finished"):
            self._set_activity(None, now)
        elif event == "pipeline_error":
            self._set_activity(None, now)
            self._error_at = now
        elif event == "snapshot":
            self._started = True
            self._client_lost_at = None
            self._set_muted(data)
            if isinstance(data.get("ha_connected"), bool):
                self._set_ha_connected(data["ha_connected"], now)
        elif event == "voice_client_lost":
            self._set_activity(None, now)
            if self._client_lost_at is None:
                self._client_lost_at = now
        elif event == "muted":
            self._set_muted(data)
        elif event in ("zeroconf", "lva_status"):
            # `disconnected` is not used here: the client also sends it when one of several
            # connections drops. lva_status reports the loss of the last one.
            if data.get("status") == "connected":
                self._set_ha_connected(True, now)
            elif data.get("status") == "disconnected":
                self._set_ha_connected(False, now)
        elif event == "stt_text" and isinstance(data.get("text"), str):
            self._heard = data["text"]
        elif event == "tts_text" and isinstance(data.get("text"), str):
            self._said = data["text"]

    def mode(self, now: float) -> Mode:
        if self._muted:
            return Mode.MUTED
        if self._problem(now):
            return Mode.PROBLEM
        if not self._started:
            return Mode.STARTING
        return self._activity or Mode.IDLE

    def pose(self, now: float) -> Pose:
        mode = self.mode(now)
        if mode is Mode.SPEAKING:
            angle = 2 * math.pi * NOD_HZ * (now - self._activity_at)
            return _pose(neck_lift=NOD_HEIGHT * math.sin(angle))
        return _POSES.get(mode, _pose())

    def view(self, now: float, motor_fault: str | None = None) -> View:
        mode = self.mode(now)
        status = motor_fault or self._status(mode, now)
        return View(status, self._heard, self._said, dark=False)

    def _status(self, mode: Mode, now: float) -> str:
        return self._problem(now) if mode is Mode.PROBLEM else _STATUS[mode]

    def _problem(self, now: float) -> str:
        if self._client_lost_at is not None and now - self._client_lost_at >= LOST_AFTER_S:
            return "Voice client is not running"
        if self._ha_lost_at is not None and now - self._ha_lost_at >= LOST_AFTER_S:
            return "Home Assistant is not connected"
        if now - self._error_at < ERROR_S:
            return "Something went wrong"
        return ""

    def _set_activity(self, activity: Mode | None, now: float) -> None:
        if activity is not self._activity:
            self._activity = activity
            self._activity_at = now

    def _set_muted(self, data: dict) -> None:
        if isinstance(data.get("muted"), bool):
            self._muted = data["muted"]

    def _set_ha_connected(self, connected: bool, now: float) -> None:
        if connected:
            self._ha_lost_at = None
            return
        self._set_activity(None, now)
        if self._ha_lost_at is None:
            self._ha_lost_at = now
