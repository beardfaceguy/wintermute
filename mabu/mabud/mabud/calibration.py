"""Limits, neutral position, direction and top speed of each motor.

A pose value runs from -1 to +1. Zero is neutral, and the ends are the limits, so a
pose cannot name a position outside them. +1 always means: lids closed, eyes right,
eyes up, head up, head turned right, head tilted right.

Context: mabu/CONTEXT.md
"""

import math
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path

from mabud.protocol import Motor


@dataclass(frozen=True)
class MotorCal:
    minimum: float
    maximum: float
    neutral: float
    inverted: bool  # True when +1 is at `minimum`
    speed: float  # units per second


class CalibrationError(ValueError):
    pass


@dataclass(frozen=True)
class Calibration:
    motors: dict[Motor, MotorCal]

    def to_units(self, motor: Motor, value: float) -> float:
        cal = self.motors[motor]
        value = max(-1.0, min(1.0, value))
        if cal.inverted:
            value = -value
        span = cal.maximum - cal.neutral if value > 0 else cal.neutral - cal.minimum
        return cal.neutral + value * span

    def clamp(self, motor: Motor, units: float) -> float:
        cal = self.motors[motor]
        return max(cal.minimum, min(cal.maximum, units))


# Estimates until the real robot is calibrated. The limits are narrow on purpose.
_INVERTED = {Motor.EYES_LIFT, Motor.NECK_TURN, Motor.NECK_TILT}
_SPEED = {
    Motor.LID_LEFT: 200.0,
    Motor.LID_RIGHT: 200.0,
    Motor.EYES_TURN: 80.0,
    Motor.EYES_LIFT: 40.0,
    Motor.NECK_LIFT: 30.0,
    Motor.NECK_TURN: 30.0,
    Motor.NECK_TILT: 30.0,
}


def default_calibration() -> Calibration:
    return Calibration(
        {motor: MotorCal(30.0, 70.0, 50.0, motor in _INVERTED, _SPEED[motor]) for motor in Motor}
    )


def load_calibration(path: Path) -> Calibration:
    """Read a TOML file with one table per motor. Values it leaves out keep their default."""
    try:
        tables = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:  # ValueError covers bad TOML and bad UTF-8
        raise CalibrationError(f"{path}: {error}") from error
    motors = default_calibration().motors
    names = {motor.name.lower(): motor for motor in Motor}
    for name, table in tables.items():
        if name not in names:
            raise CalibrationError(f"{path}: unknown motor '{name}'")
        if not isinstance(table, dict):
            raise CalibrationError(f"{path}: '{name}' must be a table")
        try:
            motors[names[name]] = _merge(motors[names[name]], table)
        except ValueError as error:
            raise CalibrationError(f"{path}: [{name}] {error}") from error
    return Calibration(motors)


def _merge(default: MotorCal, table: dict) -> MotorCal:
    known = {field.name for field in fields(MotorCal)}
    for key, value in table.items():
        if key not in known:
            raise ValueError(f"unknown setting '{key}'")
        if key == "inverted":
            if not isinstance(value, bool):
                raise ValueError("'inverted' must be true or false")
        elif isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"'{key}' must be a number")
    cal = replace(default, **table)
    if not (0 <= cal.minimum <= cal.neutral <= cal.maximum <= 100 and cal.minimum < cal.maximum):
        raise ValueError("needs 0 <= minimum <= neutral <= maximum <= 100, minimum < maximum")
    if not (math.isfinite(cal.speed) and cal.speed > 0):
        raise ValueError("'speed' must be above 0")
    return cal
