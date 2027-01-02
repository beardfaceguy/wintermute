"""Simulated motor board, used by the tests and the demo.

Each `advance` queues one frame: a position report if a motor was away from its
commanded value when the step began, otherwise a heartbeat.

Context: mabu/CONTEXT.md
"""

from mabud.protocol import (
    POWER_ON,
    FrameParser,
    Motor,
    Move,
    PowerOnEcho,
    encode_frame,
    encode_position,
)

MOTOR_SPEED = 200.0  # units per second


class SimBoard:
    """The board and the serial port that reaches it."""

    def __init__(self, positions: dict[Motor, float] | None = None, wakes_needed: int = 3) -> None:
        self.positions = dict(positions or dict.fromkeys(Motor, 50.0))
        self.moves: list[dict[Motor, int]] = []
        self.power_ons = 0
        self.opens = 0
        self.closed = False

        self.stuck: set[Motor] = set()
        self.deaf = False  # ignores moves, still sends heartbeats
        self.mute = False  # sends nothing
        self.absent = False  # the port does not open
        self.report_on_wake = False  # also sends a position after each power-on echo

        self._wakes_needed = wakes_needed
        self._commanded = dict(self.positions)
        self._parser = FrameParser()
        self._output = b""

    def open(self) -> "SimBoard":
        self.opens += 1
        if self.absent:
            raise OSError("no such port")
        self.closed = False
        return self

    def read(self) -> bytes:
        output, self._output = self._output, b""
        return output

    def write(self, data: bytes) -> None:
        for frame in self._parser.feed(data):
            if isinstance(frame, PowerOnEcho):  # the echo is the same frame
                self.power_ons += 1
                self._send(POWER_ON)
                if self.report_on_wake:
                    self._send(encode_position(self.positions))
            elif isinstance(frame, Move) and self.power_ons >= self._wakes_needed:
                if not self.deaf:
                    self.moves.append(frame.wire)
                    for motor, wire in frame.wire.items():
                        self._commanded[motor] = wire * 100 / 255

    def close(self) -> None:
        self.closed = True

    def advance(self, seconds: float) -> None:
        moving = self.positions != self._commanded
        step = MOTOR_SPEED * seconds
        for motor in set(Motor) - self.stuck:
            distance = self._commanded[motor] - self.positions[motor]
            if abs(distance) <= step:
                self.positions[motor] = self._commanded[motor]
            else:
                self.positions[motor] += step if distance > 0 else -step
        self._send(encode_position(self.positions) if moving else encode_frame(b"\x00"))

    def _send(self, frame: bytes) -> None:
        if not self.mute:
            self._output += frame
