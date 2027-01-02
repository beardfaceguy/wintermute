"""Motor driver: wake, smooth motion, limits and faults. The only owner of the serial port.

`tick` receives the time as an argument and never waits. Call it about 25 times per
second.

Context: mabu/CONTEXT.md
"""

import logging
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

FAR_UNITS = 8.0
FAR_S = 1.0  # also the age at which a position report is too old
HOLD_S = 10.0
MAX_HOLDS = 3  # the third hold is permanent
HOLD_COUNT_RESET_S = 60.0
SILENCE_S = 3.0
RETRY_S = 10.0
MAX_RECOVERIES = 3
RECOVERY_COUNT_RESET_S = 60.0
FAULT_CLEAR_S = 1.0
FAULT_TEXT = "Head motors stopped responding"
BLOCKED_TEXT = "Head is blocked, restart needed"

log = logging.getLogger(__name__)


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
        # The last report. Before the first report, the first command stands in for it.
        self._position: dict[Motor, float] | None = None

        self._frame_at = self._report_at = self._ready_at = -math.inf
        self._far_since: dict[Motor, float] = {}
        self._held_until: dict[Motor, float] = {}
        self._holds: dict[Motor, int] = {}
        self._last_hold: dict[Motor, float] = {}
        self._fault: str | None = None
        self._recoveries = 0
        self._retry_at = -math.inf

    @property
    def state(self) -> State:
        return self._state

    @property
    def at_target(self) -> bool:
        """True when every motor has its final command. A held motor does not count."""
        return self._state is State.READY and all(
            self._sent[motor] == self._goal(motor) for motor in Motor
        )

    @property
    def held(self) -> frozenset[Motor]:
        return frozenset(self._held_until)

    @property
    def fault(self) -> str | None:
        if self._fault is None and math.inf in self._held_until.values():
            return BLOCKED_TEXT
        return self._fault

    def set_pose(self, pose: Pose) -> None:
        """Set new targets. Motors that the pose does not name keep theirs."""
        if not all(math.isfinite(value) for value in pose.values()):
            raise ValueError(f"pose values must be finite: {pose}")
        for motor, value in pose.items():
            self._target[motor] = self._cal.to_units(motor, value)

    def tick(self, now: float) -> None:
        if self._state in (State.CLOSED, State.FAILED):
            return
        elapsed = 0.0 if self._last_tick is None else max(0.0, now - self._last_tick)
        self._last_tick = now
        try:
            self._step(now, elapsed)
        except OSError as error:
            self._lose(now, str(error))

    def close(self) -> None:
        self._state = State.CLOSED
        self._close_port()

    def _step(self, now: float, elapsed: float) -> None:
        if self._state is State.LOST:
            if now < self._retry_at:
                return
            self._recoveries += 1
            self._state = State.WAKING
        if self._port is None:
            self._parser = FrameParser()
            self._wakes_sent = 0
            self._wake_due = now
            self._port = self._open_port()
        self._read(now)
        if self._state is State.WAKING:
            self._wake(now)
            return
        if elapsed > MAX_STEP_S:
            self._skip_in_fault_timers(elapsed - MAX_STEP_S)
        if self._check_faults(now):
            self._move(min(elapsed, MAX_STEP_S))

    def _close_port(self) -> None:
        if self._port is not None:
            port, self._port = self._port, None
            try:
                port.close()
            except OSError as error:
                log.warning("could not close the motor port: %s", error)

    def _read(self, now: float) -> None:
        for frame in self._parser.feed(self._port.read()):
            self._frame_at = now
            if isinstance(frame, Position):
                self._position = frame.units
                self._report_at = now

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
            # A start outside the limits is not clamped, because that would be a jump.
            # Targets are inside the limits, so the head returns at limited speed.
            neutral = self._cal.motors[motor].neutral
            self._command[motor] = self._position[motor] if self._position else neutral
        self._position = self._position or dict(self._command)
        self._state = State.READY
        self._ready_at = now
        self._restart_fault_timers(now)
        if self._fault:
            log.info("motor board answers the wake again")
        self._send()

    def _restart_fault_timers(self, now: float) -> None:
        self._frame_at = now
        self._far_since.clear()

    def _skip_in_fault_timers(self, seconds: float) -> None:
        """Do not count time in which the program was paused.

        Restarting the timers instead would hide every fault if short delays repeat.
        """
        self._frame_at += seconds
        self._report_at += seconds
        for motor in self._far_since:
            self._far_since[motor] += seconds

    def _check_faults(self, now: float) -> bool:
        """Return False if the board is lost."""
        if now - self._frame_at > SILENCE_S:
            self._lose(now, "no data from the motor board")
            return False
        for motor in Motor:
            far = abs(self._command[motor] - self._position[motor]) > FAR_UNITS
            if motor in self._held_until:
                if now >= self._held_until[motor]:
                    del self._held_until[motor]
                    self._command_reported_position(motor)
                elif far:  # someone moves the head, so follow the hand
                    self._command_reported_position(motor)
                continue
            if not far:
                self._far_since.pop(motor, None)
            elif now - self._far_since.setdefault(motor, now) >= FAR_S:
                if now - self._report_at > FAR_S:
                    self._lose(now, f"{motor.name.lower()} does not move and nothing is reported")
                    return False
                self._hold(motor, now)
        if now - self._ready_at >= FAULT_CLEAR_S:
            self._fault = None
        if now - self._ready_at >= RECOVERY_COUNT_RESET_S:
            self._recoveries = 0
        return True

    def _hold(self, motor: Motor, now: float) -> None:
        """Stop pushing: command the position where the motor really is."""
        if now - self._last_hold.get(motor, -math.inf) > HOLD_COUNT_RESET_S:
            self._holds[motor] = 0
        self._holds[motor] += 1
        self._last_hold[motor] = now
        permanent = self._holds[motor] >= MAX_HOLDS
        self._held_until[motor] = math.inf if permanent else now + HOLD_S
        self._command_reported_position(motor)
        log.warning(
            "%s is held, %s",
            motor.name.lower(),
            "it stays relaxed until restart" if permanent else f"retry in {HOLD_S:.0f} s",
        )

    def _command_reported_position(self, motor: Motor) -> None:
        self._far_since.pop(motor, None)
        self._command[motor] = self._position[motor]

    def _lose(self, now: float, reason: str) -> None:
        self._close_port()
        self._fault = FAULT_TEXT
        if self._recoveries >= MAX_RECOVERIES:
            self._state = State.FAILED
            log.error("motor board lost: %s. No more retries.", reason)
        else:
            self._state = State.LOST
            self._retry_at = now + RETRY_S
            log.warning("motor board lost: %s. Retry in %.0f s.", reason, RETRY_S)

    def _goal(self, motor: Motor) -> float:
        return self._command[motor] if motor in self._held_until else self._target[motor]

    def _move(self, seconds: float) -> None:
        for motor in Motor:
            target = self._goal(motor)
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
        arrived = command == self._goal(motor) and command != sent
        return arrived or abs(command - sent) >= SEND_THRESHOLD

    def _send(self) -> None:
        self._port.write(encode_move(self._command))
        self._sent = dict(self._command)
