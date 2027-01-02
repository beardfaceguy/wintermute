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

BLINK_S = 0.25
BLINK_EVERY_S = (3.0, 6.0)
LOOK_EVERY_S = (2.0, 5.0)
LOOK_TURN = 0.4
LOOK_LIFT = 0.2
SLEEP_AFTER_S = 300.0

# Home Assistant shows one light, and its effects start the gestures.
GESTURE_LIGHT = "mabu_gesture"
GESTURES = ("Ready", "Nod", "Shake head", "Sleep")
GESTURE_MOTORS = {"Nod": Motor.NECK_LIFT, "Shake head": Motor.NECK_TURN}
GESTURE_STEPS = (0.5, -0.5, 0.5, -0.5)
GESTURE_STEP_S = 0.4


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


def _pose(lids: float = 0.0, **others: float) -> dict[Motor, float]:
    pose = dict.fromkeys(Motor, 0.0)
    pose[Motor.LID_LEFT] = pose[Motor.LID_RIGHT] = lids
    for name, value in others.items():
        pose[Motor[name.upper()]] = value
    return pose


REST = _pose(lids=1.0, neck_lift=-1.0)

_POSES = {
    Mode.ASLEEP: REST,
    Mode.STARTING: _pose(),
    Mode.LISTENING: _pose(lids=-1.0, neck_lift=0.5),
    Mode.THINKING: _pose(eyes_lift=0.7, eyes_turn=0.5, neck_tilt=0.2),
    Mode.MUTED: _pose(lids=1.0),
    Mode.PROBLEM: _pose(neck_tilt=0.6),
}

_STATUS = {
    Mode.STARTING: "Starting...",
    Mode.IDLE: "Ready",
    Mode.ASLEEP: "Asleep",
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

        self._idle_since = now
        self._gesture: Motor | None = None
        self._gesture_at = now
        self._blink_at = now + rng.uniform(*BLINK_EVERY_S)
        self._look_at = now + rng.uniform(*LOOK_EVERY_S)
        self._look = (0.0, 0.0)

    def handle(self, event: str, data: dict, now: float) -> None:
        """Process one event. Ignore unknown events and unusable data."""
        if event in _ACTIVITY:
            self._wake(now)
            self._set_activity(_ACTIVITY[event], now)
            if event == "listening":
                self._heard = self._said = ""
        elif event in ("idle", "tts_finished"):
            self._set_activity(None, now)
        elif event == "pipeline_error":
            self._set_activity(None, now)
            self._error_at = now
            self._wake(now + ERROR_S)
        elif event == "snapshot":
            if not self._started:
                self._started = True
                self._wake(now)
            self._client_lost_at = None
            self._set_muted(data, now)
            if isinstance(data.get("ha_connected"), bool):
                self._set_ha_connected(data["ha_connected"], now)
        elif event == "voice_client_lost":
            self._set_activity(None, now)
            if self._client_lost_at is None:
                self._client_lost_at = now
        elif event == "muted":
            self._set_muted(data, now)
        elif event == "light_command" and data.get("object_id") == GESTURE_LIGHT:
            self._request_gesture(data.get("state"), data.get("effect"), now)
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
        if self._activity:
            return self._activity
        return Mode.ASLEEP if now - self._idle_since >= SLEEP_AFTER_S else Mode.IDLE

    def pose(self, now: float) -> Pose:
        mode = self.mode(now)
        if mode is Mode.SPEAKING:
            angle = 2 * math.pi * NOD_HZ * (now - self._activity_at)
            return _pose(self._lids(now), neck_lift=NOD_HEIGHT * math.sin(angle))
        if mode is Mode.IDLE:
            return self._idle_pose(now)
        return _POSES[mode]

    def view(self, now: float, motor_fault: str | None = None) -> View:
        mode = self.mode(now)
        status = motor_fault or self._status(mode, now)
        return View(status, self._heard, self._said, dark=mode is Mode.ASLEEP)

    def _idle_pose(self, now: float) -> Pose:
        if now >= self._look_at:
            self._look_at = now + self._rng.uniform(*LOOK_EVERY_S)
            self._look = (
                self._rng.uniform(-LOOK_TURN, LOOK_TURN),
                self._rng.uniform(-LOOK_LIFT, LOOK_LIFT),
            )
        pose = _pose(self._lids(now), eyes_turn=self._look[0], eyes_lift=self._look[1])
        step = int((now - self._gesture_at) / GESTURE_STEP_S)
        if self._gesture is not None and step < len(GESTURE_STEPS):
            pose[self._gesture] = GESTURE_STEPS[step]
        return pose

    def _lids(self, now: float) -> float:
        if now >= self._blink_at + BLINK_S:
            self._blink_at = now + self._rng.uniform(*BLINK_EVERY_S)
        return 1.0 if now >= self._blink_at else 0.0

    def _request_gesture(self, state: object, effect: object, now: float) -> None:
        if self.mode(now) not in (Mode.IDLE, Mode.ASLEEP):
            return
        if state is False or (state is True and effect == "Ready"):
            self._wake(now)
        elif state is True and effect == "Sleep":
            self._gesture = None
            self._idle_since = -math.inf
        elif state is True and isinstance(effect, str) and effect in GESTURE_MOTORS:
            self._wake(now)
            self._gesture = GESTURE_MOTORS[effect]
            self._gesture_at = now

    def _wake(self, idle_since: float) -> None:
        """Cancel a gesture and restart the time until sleep."""
        self._gesture = None
        self._idle_since = idle_since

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
            if activity is None:
                self._wake(now)
            self._activity = activity
            self._activity_at = now

    def _set_muted(self, data: dict, now: float) -> None:
        muted = data.get("muted")
        if not isinstance(muted, bool):
            return
        if self._muted and not muted:
            self._wake(now)
        self._muted = muted

    def _set_ha_connected(self, connected: bool, now: float) -> None:
        if connected:
            self._ha_lost_at = None
            return
        self._set_activity(None, now)
        if self._ha_lost_at is None:
            self._ha_lost_at = now
