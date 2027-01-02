"""Motor board protocol: bytes to frames, and frames to bytes.

Frame: FA 00 <length> <payload> <s2> <s1>. The checksum is Fletcher-8 modulo 255
over every byte before it, header included.

Context: mabu/CONTEXT.md
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum

HEADER = b"\xfa\x00"
MAX_PAYLOAD = 10  # a move of all seven motors is the longest known payload


class Motor(IntEnum):
    """Mask bits. Values in a frame follow this order, highest bit first."""

    LID_LEFT = 0x40
    LID_RIGHT = 0x20
    EYES_TURN = 0x10
    EYES_LIFT = 0x08
    NECK_LIFT = 0x04
    NECK_TURN = 0x02
    NECK_TILT = 0x01


@dataclass(frozen=True)
class Heartbeat:
    pass


@dataclass(frozen=True)
class PowerOnEcho:
    pass


@dataclass(frozen=True)
class Position:
    units: dict[Motor, float]


@dataclass(frozen=True)
class Move:
    """A move command. Only the simulated board receives these."""

    wire: dict[Motor, int]


Frame = Heartbeat | PowerOnEcho | Position | Move


def _checksum(data: bytes) -> bytes:
    s1 = s2 = 0
    for byte in data:
        s1 = (s1 + byte) % 255
        s2 = (s2 + s1) % 255
    return bytes([s2, s1])


def encode_frame(payload: bytes) -> bytes:
    frame = HEADER + bytes([len(payload)]) + payload
    return frame + _checksum(frame)


POWER_ON = encode_frame(b"\x4f\x7f")


def to_wire(units: float) -> int:
    """Convert 0-100 units to the 0-255 value in a frame."""
    return max(0, min(255, math.floor(units * 255 / 100 + 0.5)))


def encode_position(units: Mapping[Motor, float]) -> bytes:
    """Build the report that the board sends. Only the simulated board uses this."""
    return encode_frame(b"\x01\x00" + bytes(to_wire(units[motor]) for motor in Motor))


def encode_move(units: Mapping[Motor, float]) -> bytes:
    if not units:
        raise ValueError("a move needs at least one motor")
    if not all(math.isfinite(value) for value in units.values()):
        raise ValueError(f"motor values must be finite: {units}")
    motors = [motor for motor in Motor if motor in units]
    return encode_frame(
        bytes([0x01, sum(motors), 0x01]) + bytes(to_wire(units[motor]) for motor in motors)
    )


def _decode(payload: bytes) -> Frame | None:
    """Return None for a valid frame of unknown type."""
    if payload == b"\x00":
        return Heartbeat()
    if payload == b"\x4f\x7f":
        return PowerOnEcho()
    if payload[:2] == b"\x01\x00" and len(payload) == 2 + len(Motor):
        return Position(
            {motor: byte * 100 / 255 for motor, byte in zip(Motor, payload[2:], strict=True)}
        )
    if len(payload) > 3 and payload[0] == 0x01 and payload[2] == 0x01:
        motors = [motor for motor in Motor if motor & payload[1]]
        if len(motors) == len(payload) - 3:
            return Move(dict(zip(motors, payload[3:], strict=True)))
    return None


class FrameParser:
    """Finds frames in a byte stream. Skips noise and damaged frames."""

    def __init__(self) -> None:
        self._buffer = b""

    def feed(self, data: bytes) -> list[Frame]:
        self._buffer += data
        frames = []
        while True:
            start = self._buffer.find(HEADER)
            if start < 0:
                # The last byte may be the first half of a header.
                self._buffer = self._buffer[-1:]
                return frames
            self._buffer = self._buffer[start:]
            if len(self._buffer) < 3:
                return frames
            length = self._buffer[2]
            if not 1 <= length <= MAX_PAYLOAD:
                self._buffer = self._buffer[1:]
                continue
            end = 3 + length + 2
            if len(self._buffer) < end:
                return frames
            if _checksum(self._buffer[: end - 2]) != self._buffer[end - 2 : end]:
                self._buffer = self._buffer[1:]
                continue
            frame = _decode(self._buffer[3 : 3 + length])
            self._buffer = self._buffer[end:]
            if frame is not None:
                frames.append(frame)
