from itertools import pairwise

import pytest
from mabud.calibration import default_calibration
from mabud.driver import MotorDriver, State
from mabud.protocol import Motor
from mabud.sim import SimBoard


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
    rig.now += 30  # the program was paused
    rig.run(2)
    wire = [move[Motor.NECK_LIFT] for move in rig.board.moves]
    assert max(b - a for a, b in pairwise(wire)) <= 9  # 0.1 s at 30 units/s


def test_starts_from_the_reported_position():
    rig = Rig(SimBoard({**dict.fromkeys(Motor, 50.0), Motor.NECK_TURN: 65.0}))
    rig.board.report_on_wake = True
    rig.run(4)
    wire = [move[Motor.NECK_TURN] for move in rig.board.moves]
    assert wire[0] == pytest.approx(166, abs=4) and wire[-1] == 128


def test_rejects_values_that_are_not_numbers():
    with pytest.raises(ValueError):
        Rig().driver.set_pose({Motor.NECK_LIFT: float("nan")})
