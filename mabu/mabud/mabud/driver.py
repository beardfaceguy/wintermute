"""Motor driver: wake, smooth motion and limits. The only owner of the serial port.

`tick` receives the time as an argument and never waits. Call it about 25 times per
second.

Context: mabu/CONTEXT.md
"""

import math
from collections.abc import Callable, Mapping
from enum import Enum, auto
from typing import Protocol

from mabud.calibration import Calibration
from mabud.protocol import POWER_ON, FrameParser, Motor, Position, encode_move

Pose = Mapping[Motor, float]  # values from -1 to +1, see mabud.calibration

WAKE_FRAMES = 5
WAKE_INTERVAL_S = 0.2
WAKE_SETTLE_S = 1.0
MAX_STEP_S = 0.1  # a longer gap between ticks means that the program was paused
SEND_THRESHOLD = 1.0  # units


class Port(Protocol):
    def read(self) -> bytes: ...  # never blocks

    def write(self, data: bytes) -> None: ...

    def close(self) -> None: ...


class State(Enum):
    WAKING = auto()
    READY = auto()
    LOST = auto()
    FAILED = auto()
    CLOSED = auto()


class MotorDriver:
    def __init__(self, open_port: Callable[[], Port], calibration: Calibration) -> None:
        self._open_port = open_port
        self._cal = calibration
        self._port: Port | None = None
        self._parser = FrameParser()
        self._state = State.WAKING
        self._last_tick: float | None = None
        self._wakes_sent = 0
        self._wake_due = -math.inf

        self._target = {motor: calibration.to_units(motor, 0) for motor in Motor}
        self._command = dict(self._target)
        self._sent: dict[Motor, float] = {}
        self._reported: dict[Motor, float] | None = None

    @property
    def state(self) -> State:
        return self._state

    @property
    def at_target(self) -> bool:
        return self._state is State.READY and self._sent == self._target

    @property
    def fault(self) -> str | None:
        return None

    def set_pose(self, pose: Pose) -> None:
        """Set new targets. Motors that the pose does not name keep theirs."""
        if not all(math.isfinite(value) for value in pose.values()):
            raise ValueError(f"pose values must be finite: {pose}")
        for motor, value in pose.items():
            self._target[motor] = self._cal.to_units(motor, value)

    def tick(self, now: float) -> None:
        if self._state is State.CLOSED:
            return
        elapsed = 0.0 if self._last_tick is None else max(0.0, now - self._last_tick)
        self._last_tick = now
        if self._port is None:
            self._port = self._open_port()
        self._read()
        if self._state is State.WAKING:
            self._wake(now)
        elif self._state is State.READY:
            self._move(min(elapsed, MAX_STEP_S))

    def close(self) -> None:
        self._state = State.CLOSED
        if self._port is not None:
            port, self._port = self._port, None
            port.close()

    def _read(self) -> None:
        for frame in self._parser.feed(self._port.read()):
            if isinstance(frame, Position):
                self._reported = frame.units

    def _wake(self, now: float) -> None:
        if now < self._wake_due:
            return
        if self._wakes_sent < WAKE_FRAMES:
            self._port.write(POWER_ON)
            self._wakes_sent += 1
            last = self._wakes_sent == WAKE_FRAMES
            self._wake_due = now + (WAKE_SETTLE_S if last else WAKE_INTERVAL_S)
            return
        # Without a report nothing tells us where the head is, so start at neutral. The
        # board then makes this one move at its own speed.
        for motor in Motor:
            start = self._reported[motor] if self._reported else self._cal.motors[motor].neutral
            self._command[motor] = self._cal.clamp(motor, start)
        self._state = State.READY
        self._send()

    def _move(self, seconds: float) -> None:
        for motor, target in self._target.items():
            step = self._cal.motors[motor].speed * seconds
            distance = target - self._command[motor]
            if abs(distance) <= step:
                self._command[motor] = target
            else:
                self._command[motor] += math.copysign(step, distance)
        if any(self._needs_sending(motor) for motor in Motor):
            self._send()

    def _needs_sending(self, motor: Motor) -> bool:
        command, sent = self._command[motor], self._sent[motor]
        arrived = command == self._target[motor] and command != sent
        return arrived or abs(command - sent) >= SEND_THRESHOLD

    def _send(self) -> None:
        self._port.write(encode_move(self._command))
        self._sent = dict(self._command)
