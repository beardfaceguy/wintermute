# Mabu: glossary

Date: 2027-01-01

_Anchors:_ `mabu/mabud/mabud/protocol.py::Motor`, `mabu/mabud/mabud/protocol.py::to_wire`,
`mabu/mabud/mabud/calibration.py::MotorCal`, `mabu/mabud/mabud/driver.py::MotorDriver`,
`mabu/mabud/mabud/driver.py::State`, `mabu/mabud/mabud/behavior.py::REST`,
`mabu/mabud/mabud/lva.py::LvaClient`

Decisions and reasons: `docs/superpowers/specs/2027-01-01-mabu-design.md`

- **Pose**: a value from -1 to +1 per motor. Zero is neutral, and the ends are the calibrated limits.
- **Units**: a motor position from 0 to 100, as the calibration file states it.
- **Wire value**: a motor position from 0 to 255, as a frame carries it.
- **Neutral**: the calibrated middle position of a motor. Eyes and head look straight ahead.
- **Rest pose**: eyes closed and head down. Mabu takes it when it sleeps and before `mabud` stops.
- **Wake**: the five power-on frames and the 1 s pause that the motor board needs before it moves.
- **Held motor**: a motor that something blocks. The driver relaxes it and tries again after 10 s. The third hold lasts until restart.
- **Lost board**: the motor board stopped answering. The driver sends nothing and repeats the wake later.
- **Voice client**: Linux Voice Assistant (LVA). It listens and speaks, and sends its events to `mabud`.
