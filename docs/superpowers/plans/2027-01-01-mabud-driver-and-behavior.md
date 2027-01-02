# Mabu Motor Driver and Behavior Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `mabud`, the robot program that drives Mabu's seven motors and moves with the conversation, and prove it against a simulated motor board before the robot arrives.

**Architecture:** `MotorDriver` is the only owner of the serial port. `Behavior` turns voice client events into a pose. One asyncio loop passes the pose to the driver 25 times per second. Both classes receive the time as an argument, so tests use a fake clock and never sleep.

**Tech Stack:** Python 3.13, pyserial 3.5, websockets 17.4, pytest, uv

**Spec:** `docs/superpowers/specs/2027-01-01-mabu-design.md` (steps 1 and 2 of its order of work)

**Not in this plan:** the Linux image, the systemd unit, the screen and touch input, and the calibration tool. They need facts from the real robot. `Behavior.view()` already supplies the text that the screen will show.

## Global Constraints

- All code lives in `mabu/mabud/`. Run every command from there, unless a step says otherwise.
- Code must run on Python 3.11 or later. Develop on 3.13, the version in Debian 13.
- The only runtime dependencies are `pyserial==3.5` and `websockets==17.4`.
- Use the published protocol facts only. Do not copy code from the Mabu-Flash-Utility repository (GPL-3.0).
- `mabud` opens no listening port. It connects only to the voice client, by default `ws://127.0.0.1:6055/v1`.
- Never log what Mabu heard or said.
- Write comments and documents in short, plain sentences. Commits carry no attribution lines.
- Follow the root `ruff` settings (line length 100).

## Review Focus

1. Someone holds the head still: that motor relaxes, the others continue, and it works again later (Task 5).
2. The voice client stops in the middle of a reply: Mabu stops nodding and reports the problem (Task 6).
3. `mabud` starts while the head is turned: if the board reports its position, the head moves to neutral at limited speed, without a jump (Task 4).
4. The program pauses for seconds, for example under load: the next step stays small, and no false fault appears (Tasks 4 and 5).
5. The calibration file has a typing error: `mabud` refuses to start and names the error (Task 2).

## Files

| File in `mabu/mabud/` | Responsibility |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | Project setup |
| `mabud/protocol.py` | Bytes to frames, and frames to bytes |
| `mabud/calibration.py` | Limits, neutral, direction and speed per motor |
| `mabud/sim.py` | Simulated motor board, used by tests and the demo |
| `mabud/driver.py` | Wake, motion, limits, faults |
| `mabud/serial_port.py` | The real serial port |
| `mabud/behavior.py` | Events to poses and screen text |
| `mabud/lva.py` | Connection to the voice client |
| `mabud/__main__.py` | The 25 Hz loop and the command line |
| `mabud/demo.py` | A simulated conversation in the terminal |
| `tests/` | One test file per module, plus `conversation.jsonl` |

`mabu/CONTEXT.md` holds the glossary.

---

### Task 1: Project setup and motor protocol

**Files:**
- Create: `pyproject.toml`, `.python-version`, `mabud/__init__.py`, `mabud/protocol.py`
- Test: `tests/test_protocol.py`

**Interfaces:**
- Produces:
  - `class Motor(IntEnum)`: `LID_LEFT=0x40, LID_RIGHT=0x20, EYES_TURN=0x10, EYES_LIFT=0x08, NECK_LIFT=0x04, NECK_TURN=0x02, NECK_TILT=0x01`, declared in this order
  - `POWER_ON: bytes`
  - `encode_move(units: Mapping[Motor, float]) -> bytes`. Units run from 0 to 100.
  - `@dataclass(frozen=True) Heartbeat()`, `PowerOnEcho()`, `Position(units: dict[Motor, float])`
  - `class FrameParser` with `feed(data: bytes) -> list[Heartbeat | PowerOnEcho | Position]`

- [ ] **Step 1: Create the branch and project**

From the repository root, run `git switch -c feat/mabud --no-track origin/main`. The untracked `docs/` folder stays in place. Set `.python-version` to `3.13`. In `pyproject.toml`, set name `mabud`, version `0.1.0`, `requires-python = ">=3.11"`, the two pinned dependencies, a `dev` dependency group with `pytest` and `pytest-asyncio`, `[tool.uv] package = false`, and `[tool.pytest.ini_options]` with `pythonpath = ["."]`, `testpaths = ["tests"]`, `asyncio_mode = "auto"`.

- [ ] **Step 2: Write the failing tests**

```python
ALL_50 = bytes.fromhex("FA000A017F01" + "80" * 7 + "C80A")
REPORT = bytes.fromhex("FA0009010033338080808080" "48ED")
HEARTBEAT = bytes.fromhex("FA000100EDFB")

def test_published_frames():
    assert POWER_ON == bytes.fromhex("FA00024F7F0BCB")
    assert encode_move({Motor.NECK_TURN: 100}) == bytes.fromhex("FA0004010201FFFC03")

def test_values_follow_mask_order_not_argument_order():
    frame = encode_move({Motor.NECK_TILT: 0, Motor.LID_LEFT: 100})
    assert frame[3:8] == bytes([0x01, 0x41, 0x01, 255, 0])

def test_fifty_rounds_up_to_128():
    assert encode_move(dict.fromkeys(Motor, 50)) == ALL_50

def test_parser_reads_every_frame_type():
    heartbeat, echo, position = FrameParser().feed(HEARTBEAT + POWER_ON + REPORT)
    assert heartbeat == Heartbeat() and echo == PowerOnEcho()
    assert position.units[Motor.LID_LEFT] == pytest.approx(20)
    assert position.units[Motor.NECK_TILT] == pytest.approx(50, abs=0.2)

def test_parser_handles_split_frames():
    parser = FrameParser()
    assert [f for b in REPORT for f in parser.feed(bytes([b]))] == FrameParser().feed(REPORT)

def test_parser_recovers_after_noise_and_bad_checksum():
    bad = REPORT[:-1] + b"\x00"
    assert FrameParser().feed(b"\x13\xfa\x07" + bad + HEARTBEAT) == [Heartbeat()]

@pytest.mark.parametrize("units", [{}, {Motor.NECK_TURN: float("nan")}])
def test_encode_rejects_unusable_moves(units):
    with pytest.raises(ValueError):
        encode_move(units)
```

- [ ] **Step 3: Run `uv run pytest -v`.** Expected: FAIL, because `mabud.protocol` does not exist.

- [ ] **Step 4: Implement `mabud/protocol.py`**

Frame: `FA 00 <length> <payload> <s2> <s1>`. The checksum is Fletcher-8 modulo 255 over all bytes before it, header included. Move payload: `01 <mask> 01 <values>`. Wire value: `floor(units * 255 / 100 + 0.5)`, limited to 0–255. Payload `00` is a heartbeat, `4F 7F` is the power-on echo, and `01 00` plus seven values is a position report. After a bad checksum, drop one byte and search for the next `FA 00`. Ignore valid frames of unknown type. The longest known payload has 10 bytes, so treat a longer length as noise.

- [ ] **Step 5: Run `uv run pytest -v`.** Expected: PASS.

- [ ] **Step 6: Commit** the spec, this plan, `mabu/mabud/` and its `uv.lock`: `feat(mabu): add motor protocol`

---

### Task 2: Calibration

**Files:**
- Create: `mabud/calibration.py`
- Test: `tests/test_calibration.py`

**Interfaces:**
- Consumes: `Motor`
- Produces:
  - `@dataclass(frozen=True) MotorCal(minimum: float, maximum: float, neutral: float, inverted: bool, speed: float)`. Speed is in units per second.
  - `class CalibrationError(ValueError)`
  - `class Calibration` with `motors: dict[Motor, MotorCal]`, `to_units(motor: Motor, value: float) -> float`
  - `default_calibration() -> Calibration`, `load_calibration(path: Path) -> Calibration`

A pose value runs from -1 to +1. Zero is neutral, and the ends are the calibrated limits. A pose therefore cannot name a position outside the limits. The meaning of +1 is fixed: lids closed, eyes right, eyes up, head up, head turned right, head tilted right. `inverted` means that +1 is at `minimum`.

Defaults for every motor: minimum 30, maximum 70, neutral 50. Inverted: `EYES_LIFT`, `NECK_TURN`, `NECK_TILT`. Speed: lids 200, `EYES_TURN` 80, `EYES_LIFT` 40, neck motors 30.

- [ ] **Step 1: Write the failing tests**

```python
def test_default_limits_are_narrow():
    cal = default_calibration()
    assert cal.to_units(Motor.LID_LEFT, 1) == 70
    assert cal.to_units(Motor.NECK_TURN, 1) == 30      # inverted
    assert cal.to_units(Motor.NECK_LIFT, 0) == 50
    assert cal.to_units(Motor.NECK_LIFT, 9) == 70      # cannot pass the limit

def test_file_overrides_only_what_it_names(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[lid_left]\nminimum = 0\nmaximum = 100\nneutral = 20\n")
    cal = load_calibration(path)
    assert cal.to_units(Motor.LID_LEFT, -0.5) == 10
    assert cal.to_units(Motor.LID_LEFT, 0.5) == 60
    assert cal.motors[Motor.LID_LEFT].speed == 200
    assert cal.motors[Motor.LID_RIGHT].maximum == 70

@pytest.mark.parametrize("text, hint", [
    ("[lid_left]\nminimum = 80\n", "lid_left"),        # above neutral
    ("[lid_left]\nmaximum = 120\n", "lid_left"),
    ("[lid_left]\nspeed = 0\n", "lid_left"),
    ("[lid_left]\nspeed = nan\n", "lid_left"),
    ("[lid_left]\ninverted = 1\n", "lid_left"),
    ("[lid_left]\nmaximun = 60\n", "maximun"),
    ("[left_lid]\nneutral = 50\n", "left_lid"),
    ("[lid_left\n", "c.toml"),
])
def test_bad_file_names_the_error(tmp_path, text, hint):
    path = tmp_path / "c.toml"
    path.write_text(text)
    with pytest.raises(CalibrationError, match=hint):
        load_calibration(path)
```

- [ ] **Step 2: Run `uv run pytest tests/test_calibration.py -v`.** Expected: FAIL on import.

- [ ] **Step 3: Implement `mabud/calibration.py`** with `tomllib`. Table names are the lower-case motor names. Require `0 <= minimum <= neutral <= maximum <= 100`, `minimum < maximum`, and a finite speed above 0. A missing file also raises `CalibrationError`.

- [ ] **Step 4: Run `uv run pytest -v`.** Expected: PASS.

- [ ] **Step 5: Commit:** `feat(mabu): add motor calibration`

---

### Task 3: Simulated motor board

**Files:**
- Create: `mabud/sim.py`
- Test: `tests/test_sim.py`

**Interfaces:**
- Consumes: `Motor`, `POWER_ON`, `encode_move`, `FrameParser`, `Position`
- Produces: `class SimBoard`, which is also a serial port:
  - `SimBoard(positions: dict[Motor, float] | None = None, wakes_needed: int = 3)`. Positions default to 50.
  - Port side: `read() -> bytes`, `write(data: bytes) -> None`, `close() -> None`
  - `open() -> SimBoard`: adds 1 to `opens`, and raises `OSError` if `absent`
  - `advance(seconds: float) -> None`: moves the motors and queues reports
  - Observe: `positions: dict[Motor, float]`, `moves: list[dict[Motor, int]]` (wire values), `power_ons: int`, `opens: int`, `closed: bool`
  - Faults: `stuck: set[Motor]`, `deaf: bool` (heartbeats only), `mute: bool` (no output), `absent: bool`

- [ ] **Step 1: Write the failing tests**

```python
def wake(board):
    for _ in range(3):
        board.write(POWER_ON)

def test_ignores_moves_until_woken():
    board = SimBoard()
    board.write(encode_move({Motor.NECK_TURN: 60}))
    assert board.moves == []
    wake(board)
    board.write(encode_move({Motor.NECK_TURN: 60}))
    assert board.moves == [{Motor.NECK_TURN: 153}]

def test_reports_positions_while_moving_then_heartbeats():
    board = SimBoard()
    wake(board)
    board.read()
    board.write(encode_move({Motor.NECK_TURN: 60}))
    board.advance(0.02)                                 # 200 units per second
    [report] = FrameParser().feed(board.read())
    assert report.units[Motor.NECK_TURN] == pytest.approx(54, abs=0.3)
    board.advance(1)
    board.read()
    board.advance(1)
    assert FrameParser().feed(board.read()) == [Heartbeat()]

def test_stuck_motor_keeps_reporting_its_real_position():
    board = SimBoard()
    wake(board)
    board.read()
    board.stuck = {Motor.NECK_TURN}
    board.write(encode_move({Motor.NECK_TURN: 70}))
    board.advance(1)
    [report] = FrameParser().feed(board.read())
    assert report.units[Motor.NECK_TURN] == pytest.approx(50, abs=0.3)

def test_drops_bad_checksum():
    board = SimBoard()
    wake(board)
    board.write(encode_move({Motor.NECK_TURN: 60})[:-1] + b"\x00")
    assert board.moves == []
```

- [ ] **Step 2: Run `uv run pytest tests/test_sim.py -v`.** Expected: FAIL on import.

- [ ] **Step 3: Implement `mabud/sim.py`.** Each `advance` queues one frame: a position report if any motor is away from its commanded value at the start of the step, otherwise a heartbeat. The board echoes each power-on frame. `deaf` discards moves. To read moves, extend `FrameParser` with a `Move(wire: dict[Motor, int])` frame type. Payload `01 00` is a position report, and payload `01 <mask above 0>` is a move.

- [ ] **Step 4: Run `uv run pytest -v`.** Expected: PASS.

- [ ] **Step 5: Commit:** `feat(mabu): add simulated motor board`

---

### Task 4: Motor driver, wake and motion

**Files:**
- Create: `mabud/driver.py`
- Test: `tests/test_driver.py`

**Interfaces:**
- Consumes: `Calibration`, `default_calibration`, `encode_move`, `FrameParser`, `POWER_ON`, `SimBoard`
- Produces:
  - `Pose = Mapping[Motor, float]`, with values from -1 to +1
  - `class Port(Protocol)`: `read() -> bytes` (never blocks), `write(data: bytes) -> None`, `close() -> None`
  - `class State(Enum)`: `WAKING, READY, LOST, FAILED, CLOSED`
  - `class MotorDriver(open_port: Callable[[], Port], calibration: Calibration)` with `set_pose(pose: Pose) -> None`, `tick(now: float) -> None`, `close() -> None`, and properties `state: State`, `at_target: bool`, `fault: str | None`

Rules:
- The first `tick` opens the port. Power-on frames go out at 0, 0.2, 0.4, 0.6 and 0.8 s. `READY` starts 1 s after the last one.
- Motion starts at the reported position if the board sent one, even outside the limits. Otherwise it starts at neutral, because nothing reports where the head is. The board then makes that one move at its own speed.
- In `READY`, each tick moves the command toward the target by at most `speed * dt`. `dt` never exceeds 0.1 s.
- The driver sends all seven values in one frame. It sends when a motor changed by 1.0 unit or more since the last frame, or reached its target with an unsent change. The first `READY` tick always sends.
- `set_pose` may name only some motors. The others keep their target. It raises `ValueError` for a value that is not finite.

- [ ] **Step 1: Write the failing tests**

```python
class Rig:
    """Runs the driver and the simulated board on one fake clock."""
    def __init__(self, board=None, cal=None):
        self.board = board or SimBoard()
        self.driver = MotorDriver(self.board.open, cal or default_calibration())
        self.now = 100.0
    def run(self, seconds, step=0.04):
        for _ in range(round(seconds / step)):
            self.driver.tick(self.now)
            self.board.advance(step)
            self.now += step

def test_wake_sequence_precedes_any_move():
    rig = Rig()
    rig.driver.set_pose({Motor.NECK_TURN: 1})
    rig.run(1.6)
    assert rig.board.power_ons == 5
    assert rig.board.moves == [] and rig.driver.state is State.WAKING
    rig.run(0.6)
    assert rig.driver.state is State.READY and rig.board.moves
    assert rig.board.opens == 1

def test_reaches_pose_and_then_stays_quiet():
    rig = Rig()
    rig.driver.set_pose({Motor.NECK_TURN: 1, Motor.LID_LEFT: 1})
    rig.run(5)
    assert rig.driver.at_target
    assert rig.board.positions[Motor.NECK_TURN] == pytest.approx(30, abs=0.3)
    assert rig.board.positions[Motor.LID_LEFT] == pytest.approx(70, abs=0.3)
    sent = len(rig.board.moves)
    rig.run(5)
    assert len(rig.board.moves) == sent

def test_no_pose_can_pass_the_limits():
    rig = Rig()
    for value in (50, -50):
        rig.driver.set_pose(dict.fromkeys(Motor, value))
        rig.run(5)
    assert all(77 <= v <= 179 for move in rig.board.moves for v in move.values())

def test_speed_is_limited_even_after_a_pause():
    rig = Rig()
    rig.run(3)
    rig.driver.set_pose({Motor.NECK_LIFT: 1})
    rig.now += 30                                        # the program was paused
    rig.run(2)
    wire = [move[Motor.NECK_LIFT] for move in rig.board.moves]
    assert max(b - a for a, b in pairwise(wire)) <= 9   # 0.1 s at 30 units/s

def test_starts_from_the_reported_position():
    rig = Rig(SimBoard({**dict.fromkeys(Motor, 50.0), Motor.NECK_TURN: 65.0}))
    rig.board.report_on_wake = True
    rig.run(4)
    wire = [move[Motor.NECK_TURN] for move in rig.board.moves]
    assert wire[0] == pytest.approx(166, abs=4) and wire[-1] == 128

def test_rejects_values_that_are_not_numbers():
    with pytest.raises(ValueError):
        Rig().driver.set_pose({Motor.NECK_LIFT: float("nan")})
```

- [ ] **Step 2: Run `uv run pytest tests/test_driver.py -v`.** Expected: FAIL on import.

- [ ] **Step 3: Implement `mabud/driver.py`** by the rules above. Add `report_on_wake: bool = False` to `SimBoard`. When it is set, the board also queues a position report after each power-on echo. Put each time and threshold in a named constant at the top of the file.

- [ ] **Step 4: Run `uv run pytest -v`.** Expected: PASS.

- [ ] **Step 5: Commit:** `feat(mabu): drive motors with limits and smooth motion`

---

### Task 5: Motor faults and the real serial port

**Files:**
- Modify: `mabud/driver.py`
- Create: `mabud/serial_port.py`
- Test: `tests/test_driver.py`, `tests/test_serial_port.py`

**Interfaces:**
- Consumes: everything from Task 4
- Produces: `open_serial(path: str) -> Port`, and the property `MotorDriver.held: frozenset[Motor]`

Rules, in `READY`:
- Each tick reads the port before it checks for faults. If more than 0.1 s passed since the last tick, leave the excess out of the fault timers, because the program itself was paused.
- A motor is *far* when the command and its last known position differ by more than 8 units. Before the first report, the first command counts as the known position.
- **Held motor:** if a motor is far for 1 s and a position report arrived within the last second, command its reported position, and follow the head if someone moves it. Ignore its target for 10 s, then try again. Sixty seconds without a new hold clears the count. A third hold before that is permanent until restart, and `fault` is then `"Head is blocked, restart needed"`.
- **Lost board:** if a motor is far for 1 s without a position report in the last second, or no valid frame arrives for 3 s, or the port raises `OSError`, close the port and enter `LOST`. Send nothing. Set `fault` to `"Head motors stopped responding"`.
- From `LOST`, reopen and repeat the full wake after 10 s. After three failed recoveries, enter `FAILED` and stop trying. Sixty seconds in `READY` clears the count. `fault` clears after 1 s in `READY` without a new fault.
- An `OSError` from the first open follows the same path.
- Log each hold, loss and recovery once, with the motor name.

- [ ] **Step 1: Write the failing driver tests**

```python
def test_held_motor_relaxes_and_others_continue():
    rig = Rig()
    rig.run(3)
    rig.board.stuck = {Motor.NECK_TURN}
    rig.driver.set_pose({Motor.NECK_TURN: 1, Motor.NECK_LIFT: 1})
    rig.run(3)
    assert rig.driver.held == {Motor.NECK_TURN}
    assert rig.board.moves[-1][Motor.NECK_TURN] == 128    # where it really is
    assert rig.board.positions[Motor.NECK_LIFT] == pytest.approx(70, abs=0.3)
    assert rig.driver.state is State.READY

def test_released_motor_works_again():
    rig = Rig()
    rig.run(3)
    rig.board.stuck = {Motor.NECK_TURN}
    rig.driver.set_pose({Motor.NECK_TURN: 1})
    rig.run(3)
    rig.board.stuck = set()
    rig.run(13)
    assert rig.driver.held == frozenset()
    assert rig.board.positions[Motor.NECK_TURN] == pytest.approx(30, abs=0.3)

def test_motor_held_three_times_stays_held():
    rig = Rig()
    rig.run(3)
    rig.board.stuck = {Motor.NECK_TURN}
    rig.driver.set_pose({Motor.NECK_TURN: 1})
    rig.run(45)
    rig.board.stuck = set()
    rig.run(60)
    assert rig.driver.held == {Motor.NECK_TURN}

@pytest.mark.parametrize("fault", ["deaf", "mute"])
def test_lost_board_stops_sending_then_recovers(fault):
    rig = Rig()
    rig.run(3)
    setattr(rig.board, fault, True)
    rig.driver.set_pose({Motor.NECK_TURN: 1})
    rig.run(5)
    assert rig.driver.state is State.LOST
    assert rig.driver.fault == "Head motors stopped responding"
    sent = len(rig.board.moves)
    rig.run(2)
    assert len(rig.board.moves) == sent and rig.board.closed
    setattr(rig.board, fault, False)
    rig.run(20)
    assert rig.driver.state is State.READY and rig.driver.fault is None
    assert rig.board.positions[Motor.NECK_TURN] == pytest.approx(30, abs=0.3)

def test_gives_up_after_three_recoveries():
    rig = Rig()
    rig.board.absent = True
    rig.run(120)
    assert rig.driver.state is State.FAILED and rig.board.opens == 4

def test_pause_while_moving_is_not_a_fault():
    rig = Rig()
    rig.run(3)
    rig.driver.set_pose({Motor.NECK_TURN: 1})
    rig.run(0.2)
    rig.now += 30
    rig.run(5)
    assert rig.driver.state is State.READY and rig.driver.held == frozenset()
    assert rig.board.opens == 1

def test_still_head_is_not_a_fault():
    rig = Rig()
    rig.run(300)
    assert rig.driver.state is State.READY and rig.board.opens == 1
```

- [ ] **Step 2: Run `uv run pytest tests/test_driver.py -v`.** Expected: the new tests FAIL, and the Task 4 tests pass.

- [ ] **Step 3: Implement the fault rules in `mabud/driver.py`.** In `SimBoard`, `open` counts an attempt before it raises, and sets `closed` to false on success. `mute` must also suppress the power-on echo.

- [ ] **Step 4: Run `uv run pytest -v`.** Expected: PASS.

- [ ] **Step 5: Write the failing serial test** on a virtual serial port

```python
def test_serial_port_is_raw_and_does_not_block():
    board_side, path_side = os.openpty()
    port = open_serial(os.ttyname(path_side))
    assert port.read() == b""
    every_byte = bytes(range(256))
    port.write(every_byte)
    received = b""
    while len(received) < 256:
        received += os.read(board_side, 256)
    assert received == every_byte
    os.write(board_side, every_byte)
    time.sleep(0.05)
    assert port.read() == every_byte
    assert not termios.tcgetattr(path_side)[2] & termios.HUPCL
    port.close()

def test_missing_port_raises_oserror():
    with pytest.raises(OSError):
        open_serial("/dev/does-not-exist")
```

- [ ] **Step 6: Implement `mabud/serial_port.py`** with pyserial: 57600 baud, 8N1, no flow control, `timeout=0`, `write_timeout=0.5`, `exclusive=True`. `read` returns everything available. `close` waits until all output is sent. Clear `HUPCL` with `termios` after opening, because the published recovery steps need it cleared.

- [ ] **Step 7: Run `uv run pytest -v`.** Expected: PASS.

- [ ] **Step 8: Commit:** `feat(mabu): handle motor faults and add serial port`

---

### Task 6: Behavior during a conversation

**Files:**
- Create: `mabud/behavior.py`, `tests/conversation.jsonl`
- Test: `tests/test_behavior.py`

**Interfaces:**
- Consumes: `Motor`, `Pose`
- Produces:
  - `class Mode(Enum)`: `STARTING, IDLE, ASLEEP, LISTENING, THINKING, SPEAKING, MUTED, PROBLEM`
  - `@dataclass(frozen=True) View(status: str, heard: str, said: str, dark: bool)`
  - `REST: Pose`, with all seven motors: lids 1, `NECK_LIFT` -1, others 0
  - `class Behavior(now: float, rng: random.Random)` with `handle(event: str, data: dict, now: float) -> None`, `mode(now: float) -> Mode`, `pose(now: float) -> Pose` (always all seven motors), `view(now: float, motor_fault: str | None = None) -> View`

Mode, first match wins:

| Condition | Mode | Status text | Pose |
|---|---|---|---|
| Muted | `MUTED` | `Microphone off` | lids 1, others 0 |
| Voice client lost for 10 s | `PROBLEM` | `Voice client is not running` | `NECK_TILT` 0.6, others 0 |
| Home Assistant lost for 10 s | `PROBLEM` | `Home Assistant is not connected` | same |
| Within 3 s of `pipeline_error` | `PROBLEM` | `Something went wrong` | same |
| No snapshot yet | `STARTING` | `Starting...` | all 0 |
| `wake_word_detected`, `listening` | `LISTENING` | `Listening...` | lids -1, `NECK_LIFT` 0.5, others 0, no movement |
| `thinking` | `THINKING` | `Thinking...` | `EYES_LIFT` 0.7, `EYES_TURN` 0.5, `NECK_TILT` 0.2, others 0 |
| `tts_speaking` | `SPEAKING` | `Speaking...` | `NECK_LIFT` = 0.25 · sin(2π · 0.5 · t), others 0 |
| Otherwise | `IDLE` | `Ready` | Task 7 |

- The voice client counts as lost from the start until the first `snapshot`, and from each `voice_client_lost` until the next `snapshot`. `voice_client_lost` also ends the current activity. `mabud` creates this event itself (Task 8).
- `snapshot` carries `muted` and `ha_connected`. `muted` carries `{"muted": bool}`. `disconnected` marks Home Assistant as lost. `zeroconf` or `lva_status` with `{"status": "connected"}` marks it as connected.
- The 10 s delays hide the short reconnect that Home Assistant makes after each start of `mabud`.
- `tts_finished`, `idle` and `pipeline_error` end the current activity. An `idle` event does not shorten the 3 s error display.
- `stt_text` and `tts_text` set `heard` and `said`. `listening` clears both.
- `motor_fault` replaces the status text. It does not change the pose.
- Ignore unknown events and missing or wrongly typed data fields.

- [ ] **Step 1: Write `tests/conversation.jsonl`**, one object per line with `t` (seconds), `event` and `data`. It follows the documented format of the voice client 2.2.1. Replace it with a real recording when Mabu runs.

```
0.0 snapshot {"muted": false, "ha_connected": true, "lva_status": "connected"}
2.0 wake_word_detected {"wake_word_id": "okay_nabu", "slot": 0, "score": 0.98}
2.5 listening
5.0 stt_text {"text": "turn on the lamp"}
5.1 thinking
7.0 tts_text {"text": "The lamp is on."}
7.1 tts_speaking
10.0 tts_finished
10.1 idle
```

- [ ] **Step 2: Write the failing tests**

```python
def ready(now=0.0):
    behavior = Behavior(now, random.Random(1))
    behavior.handle("snapshot", {"muted": False, "ha_connected": True}, now)
    return behavior

def test_recorded_conversation():
    behavior = Behavior(0.0, random.Random(1))
    lines = Path(__file__).with_name("conversation.jsonl").read_text().splitlines()
    seen = []
    for line in map(json.loads, lines):
        behavior.handle(line["event"], line.get("data", {}), line["t"])
        seen.append(behavior.mode(line["t"]))
    M = Mode
    assert seen == [M.IDLE, M.LISTENING, M.LISTENING, M.LISTENING, M.THINKING,
                    M.THINKING, M.SPEAKING, M.IDLE, M.IDLE]
    assert behavior.view(10.1) == View("Ready", "turn on the lamp", "The lamp is on.", False)

def test_every_pose_names_all_motors():
    behavior = ready()
    for event in ("idle", "listening", "thinking", "tts_speaking", "pipeline_error"):
        behavior.handle(event, {}, 1.0)
        assert set(behavior.pose(1.0)) == set(Motor)

def test_listening_holds_still_and_speaking_nods():
    behavior = ready()
    behavior.handle("listening", {}, 1.0)
    assert behavior.pose(1.1) == behavior.pose(2.3)
    assert behavior.pose(1.1)[Motor.LID_LEFT] == -1
    behavior.handle("tts_speaking", {}, 3.0)
    lifts = [behavior.pose(3 + i / 25)[Motor.NECK_LIFT] for i in range(50)]
    assert max(lifts) == pytest.approx(0.25, abs=0.01)
    assert min(lifts) == pytest.approx(-0.25, abs=0.01)

def test_mute_on_and_off():
    behavior = ready()
    behavior.handle("muted", {"muted": True}, 1.0)
    assert behavior.mode(1.0) is Mode.MUTED and behavior.pose(1.0)[Motor.LID_LEFT] == 1
    behavior.handle("muted", {"muted": False}, 2.0)
    assert behavior.mode(2.0) is Mode.IDLE

def test_client_lost_while_speaking():
    behavior = ready()
    behavior.handle("tts_speaking", {}, 1.0)
    behavior.handle("voice_client_lost", {}, 2.0)
    assert behavior.mode(2.0) is Mode.IDLE
    assert behavior.view(12.1).status == "Voice client is not running"

def test_short_home_assistant_reconnect_is_hidden():
    behavior = ready()
    behavior.handle("disconnected", {}, 1.0)
    assert behavior.mode(9.0) is Mode.IDLE
    assert behavior.view(11.1).status == "Home Assistant is not connected"
    behavior.handle("zeroconf", {"status": "connected"}, 12.0)
    assert behavior.mode(12.0) is Mode.IDLE

def test_error_stays_visible_after_idle():
    behavior = ready()
    behavior.handle("pipeline_error", {}, 1.0)
    behavior.handle("idle", {}, 1.1)
    assert behavior.mode(3.9) is Mode.PROBLEM and behavior.mode(4.1) is Mode.IDLE

def test_start_and_motor_fault_text():
    behavior = Behavior(0.0, random.Random(1))
    assert behavior.view(1.0).status == "Starting..."
    assert behavior.view(1.0, "Head motors stopped responding").status == (
        "Head motors stopped responding")

def test_odd_events_are_ignored():
    behavior = ready()
    for event, data in [("new_event", {}), ("stt_text", {}), ("muted", {"muted": "x"}),
                        ("zeroconf", {"status": 7}), ("light_command", {})]:
        behavior.handle(event, data, 1.0)
    assert behavior.mode(1.0) is Mode.IDLE
```

- [ ] **Step 3: Run `uv run pytest tests/test_behavior.py -v`.** Expected: FAIL on import.

- [ ] **Step 4: Implement `mabud/behavior.py`.** In this task, `IDLE` returns zero for all motors.

- [ ] **Step 5: Run `uv run pytest -v`.** Expected: PASS.

- [ ] **Step 6: Commit:** `feat(mabu): move with the conversation`

---

### Task 7: Idle life, sleep and gestures

**Files:**
- Modify: `mabud/behavior.py`
- Test: `tests/test_behavior.py`

**Interfaces:**
- Produces: `GESTURE_LIGHT = "mabu_gesture"`, `GESTURES = ("Ready", "Nod", "Shake head", "Sleep")`

Rules:
- **Blinks:** in `IDLE` and `SPEAKING`, the lids go to 1 for 0.25 s. The time between blinks is random, from 3 to 6 s.
- **Eye movement:** in `IDLE`, every 2 to 5 s choose a random `EYES_TURN` within ±0.4 and `EYES_LIFT` within ±0.2.
- **Sleep:** after 300 s in `IDLE`, the mode is `ASLEEP`. The pose is `REST`, the status is `Asleep` and `dark` is true. `wake_word_detected`, `listening`, `thinking`, `tts_speaking` and `pipeline_error` wake Mabu. The 300 s start again when that activity ends. An `idle` event alone does not wake it.
- **Gestures** arrive as `light_command` with `object_id` `mabu_gesture`. They run only from `IDLE` or `ASLEEP`, and a request with `state: true` starts one gesture. The same events cancel a gesture.
  - `Nod`: `NECK_LIFT` 0.5, -0.5, 0.5, -0.5, for 0.7 s each
  - `Shake head`: `NECK_TURN` 0.5, -0.5, 0.5, -0.5, for 0.7 s each
  - `Sleep`: `ASLEEP` at once. `Ready`, or `state: false`: wake.

- [ ] **Step 1: Write the failing tests**

```python
def gesture(behavior, effect, now, state=True, object_id="mabu_gesture"):
    behavior.handle("light_command",
                    {"object_id": object_id, "state": state, "effect": effect}, now)

def sample(behavior, motor, start, seconds):
    return [behavior.pose(start + i / 25)[motor] for i in range(round(seconds * 25))]

def test_idle_blinks_and_looks_around():
    behavior = ready()
    poses = [behavior.pose(i / 25) for i in range(1500)]
    lids = [pose[Motor.LID_LEFT] for pose in poses]
    eyes = [pose[Motor.EYES_TURN] for pose in poses]
    blinks = sum(a == 0 and b == 1 for a, b in pairwise(lids))
    assert 9 <= blinks <= 20                               # one minute
    assert len(set(eyes)) >= 10 and all(abs(e) <= 0.4 for e in eyes)

def test_sleeps_after_five_minutes_and_wakes():
    behavior = ready()
    assert behavior.mode(299) is Mode.IDLE
    assert behavior.mode(301) is Mode.ASLEEP
    assert behavior.pose(301) == REST and behavior.view(301).dark
    behavior.handle("tts_speaking", {}, 400)               # an announcement
    assert behavior.mode(400) is Mode.SPEAKING
    behavior.handle("idle", {}, 410)
    assert behavior.mode(700) is Mode.IDLE and behavior.mode(711) is Mode.ASLEEP

@pytest.mark.parametrize("effect, motor", [
    ("Nod", Motor.NECK_LIFT), ("Shake head", Motor.NECK_TURN)])
def test_gesture_plays_once_per_request(effect, motor):
    behavior = ready()
    for start in (1.0, 5.0):
        gesture(behavior, effect, start)
        values = sample(behavior, motor, start, 3)
        assert max(values) == 0.5 and min(values) == -0.5 and values[-1] == 0

def test_sleep_and_wake_on_request():
    behavior = ready()
    gesture(behavior, "Sleep", 1.0)
    assert behavior.mode(1.0) is Mode.ASLEEP
    gesture(behavior, "Sleep", 2.0, state=False)
    assert behavior.mode(2.0) is Mode.IDLE

def test_conversation_wins_over_gestures():
    behavior = ready()
    gesture(behavior, "Nod", 1.0)
    behavior.handle("listening", {}, 1.1)
    gesture(behavior, "Shake head", 1.2)
    assert set(sample(behavior, Motor.NECK_LIFT, 1.2, 2)) == {0.5}
    assert set(sample(behavior, Motor.NECK_TURN, 1.2, 2)) == {0}

def test_other_lights_are_ignored():
    behavior = ready()
    gesture(behavior, "Sleep", 1.0, object_id="leds")
    assert behavior.mode(1.0) is Mode.IDLE
```

- [ ] **Step 2: Run `uv run pytest tests/test_behavior.py -v`.** Expected: the new tests FAIL.

- [ ] **Step 3: Implement the rules in `mabud/behavior.py`.** Take every random value from the `rng` argument.

- [ ] **Step 4: Run `uv run pytest -v`.** Expected: PASS.

- [ ] **Step 5: Commit:** `feat(mabu): add idle life, sleep and gestures`

---

### Task 8: Voice client connection

**Files:**
- Create: `mabud/lva.py`
- Test: `tests/test_lva.py`

**Interfaces:**
- Consumes: `GESTURE_LIGHT`, `GESTURES`
- Produces: `class LvaClient(url: str, on_event: Callable[[str, dict], None], retry_s: float = 2.0)` with `async run() -> None`, which reconnects until it is cancelled

- [ ] **Step 1: Write the failing tests**

```python
SNAPSHOT = json.dumps({"event": "snapshot", "data": {"muted": False, "ha_connected": True}})

async def until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(0.01)

async def test_registers_survives_bad_messages_and_reconnects():
    commands, events, connections = [], [], []

    async def voice_client(ws):
        connections.append(ws)
        for raw in (SNAPSHOT, "not json", "[]", '{"event": 5}', '{"event": "idle", "data": 3}'):
            await ws.send(raw)
        for _ in range(3):
            commands.append(json.loads(await ws.recv()))
        await ws.close()

    async with serve(voice_client, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        client = LvaClient(f"ws://127.0.0.1:{port}/v1", lambda e, d: events.append((e, d)), 0.01)
        task = asyncio.create_task(client.run())
        await until(lambda: len(connections) >= 2)
        task.cancel()

    assert commands[:3] == [
        {"command": "peripheral_status", "data": {"status": "started"}},
        {"command": "register_light", "data": {
            "name": "Mabu gesture", "object_id": "mabu_gesture",
            "effects": ["Ready", "Nod", "Shake head", "Sleep"],
            "supports_rgb": False, "supports_brightness": False}},
        {"command": "peripheral_status", "data": {"status": "connected"}},
    ]
    assert events[:3] == [("snapshot", {"muted": False, "ha_connected": True}),
                          ("idle", {}), ("voice_client_lost", {})]

async def test_keeps_trying_when_nothing_listens():
    events = []
    client = LvaClient("ws://127.0.0.1:9/v1", lambda e, d: events.append(e), 0.01)
    task = asyncio.create_task(client.run())
    await asyncio.sleep(0.2)
    assert not task.done() and events == ["voice_client_lost"]
    task.cancel()
```

- [ ] **Step 2: Run `uv run pytest tests/test_lva.py -v`.** Expected: FAIL on import.

- [ ] **Step 3: Implement `mabud/lva.py`** with `websockets.asyncio.client.connect`. Pass `proxy=None`, because the connection is local. Skip a message that is not an object with a text `event`. Replace `data` that is not an object with `{}`. Retry after `OSError`, `TimeoutError` and `WebSocketException`. Report `voice_client_lost` once per loss. Log event names only, never their data.

- [ ] **Step 4: Run `uv run pytest -v`.** Expected: PASS.

- [ ] **Step 5: Commit:** `feat(mabu): connect to the voice client`

---

### Task 9: The program, the demo and the glossary

**Files:**
- Create: `mabud/__main__.py`, `mabud/demo.py`, `README.md`, `../CONTEXT.md`
- Test: `tests/test_main.py`

**Interfaces:**
- Consumes: everything above
- Produces:
  - `async run(driver: MotorDriver, behavior: Behavior, client: LvaClient | None, stop: asyncio.Event) -> None`
  - `main(argv: list[str] | None = None) -> int`

Command line: `python -m mabud --port /dev/ttyS1 [--calibration FILE] [--lva URL]`. Without `--calibration`, use the narrow defaults and log a warning. The port has no default, because its name under our kernel is not known yet.

- [ ] **Step 1: Write the failing tests.** `SNAPSHOT` is the same text as in `tests/test_lva.py`.

```python
async def test_conversation_moves_the_simulated_robot():
    """Real sockets and real time. The test takes about 7 s."""
    board = SimBoard()
    stop, heard = asyncio.Event(), asyncio.Event()

    async def voice_client(ws):
        await ws.send(SNAPSHOT)
        await asyncio.sleep(2.5)                         # the motor board wakes
        await ws.send('{"event": "listening"}')
        await asyncio.sleep(1.5)
        assert board.positions[Motor.NECK_LIFT] == pytest.approx(60, abs=1)
        assert board.positions[Motor.LID_LEFT] == pytest.approx(30, abs=1)
        heard.set()
        await ws.wait_closed()

    async def physics():
        while True:
            board.advance(0.02)
            await asyncio.sleep(0.02)

    async with serve(voice_client, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        behavior = Behavior(time.monotonic(), random.Random(1))
        client = LvaClient(f"ws://127.0.0.1:{port}/v1",
                           lambda e, d: behavior.handle(e, d, time.monotonic()))
        driver = MotorDriver(board.open, default_calibration())
        world = asyncio.create_task(physics())
        program = asyncio.create_task(run(driver, behavior, client, stop))
        async with asyncio.timeout(10):
            await heard.wait()
            stop.set()
            await program
        await asyncio.sleep(0.1)                         # the last move completes
        world.cancel()

    assert board.closed
    assert board.positions[Motor.LID_LEFT] == pytest.approx(70, abs=1)    # rest pose
    assert board.positions[Motor.NECK_LIFT] == pytest.approx(30, abs=1)

async def test_stop_does_not_wait_for_a_dead_board():
    board = SimBoard()
    board.absent = True
    stop = asyncio.Event()
    stop.set()
    driver = MotorDriver(board.open, default_calibration())
    async with asyncio.timeout(1):
        await run(driver, Behavior(time.monotonic(), random.Random(1)), None, stop)

def test_bad_calibration_stops_the_start(tmp_path, capsys):
    path = tmp_path / "c.toml"
    path.write_text("[left_lid]\n")
    assert main(["--port", "/dev/null", "--calibration", str(path)]) == 2
    assert "left_lid" in capsys.readouterr().err
```

- [ ] **Step 2: Run `uv run pytest tests/test_main.py -v`.** Expected: FAIL on import.

- [ ] **Step 3: Implement `mabud/__main__.py`.** The loop runs 25 times per second on `time.monotonic()`. When `stop` is set, it sends `REST`, continues until `at_target` or for 4 s at most, and then closes the driver. If the driver is not `READY`, it closes at once. `SIGTERM` and `SIGINT` set `stop`. If the client task fails unexpectedly, `run` moves to rest and then raises the error, so that systemd restarts the program.

- [ ] **Step 4: Run `uv run pytest -v`.** Expected: PASS.

- [ ] **Step 5: Implement `mabud/demo.py`.** `uv run python -m mabud.demo` replays `tests/conversation.jsonl` in real time against `SimBoard`, starting 2.5 s after launch, and ends with the `Nod` gesture. It prints a line twice per second with the time, the status text and the seven positions.

- [ ] **Step 6: Run `uv run python -m mabud.demo`.** Expected: the status goes through `Ready`, `Listening...`, `Thinking...`, `Speaking...` and `Ready`. `neck_lift` reaches about 60 while listening and moves up and down while speaking.

- [ ] **Step 7: Write the documents.** `README.md`: what `mabud` is, and the test, demo and run commands. `mabu/CONTEXT.md`: today's date, an `_Anchors:_` line with `path::symbol` entries, and one line each for *pose*, *units*, *wire value*, *neutral*, *rest pose*, *wake*, *held motor*, *lost board* and *voice client*.

- [ ] **Step 8: Check the whole change.** From the repository root, run `uvx ruff@0.11.13 check mabu`, `uvx ruff@0.11.13 format --check mabu` and `graphify update .`. Expected: no findings. Commit only files that belong to this change.

- [ ] **Step 9: Commit:** `feat(mabu): add robot program and simulated demo`

---

## To confirm on the real robot

These values are estimates until Mabu arrives: the motor speeds, the 8-unit fault distance, the 3 s silence limit, whether a wake produces a position report, and every pose value. Each is a named constant or a calibration entry.
