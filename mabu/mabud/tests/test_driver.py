import random
from itertools import pairwise

import pytest
from mabud.behavior import Behavior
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


def test_held_motor_relaxes_and_others_continue():
    rig = Rig()
    rig.run(3)
    rig.board.stuck = {Motor.NECK_TURN}
    rig.driver.set_pose({Motor.NECK_TURN: 1, Motor.NECK_LIFT: 1})
    rig.run(3)
    assert rig.driver.held == {Motor.NECK_TURN}
    assert rig.board.moves[-1][Motor.NECK_TURN] == 128  # where it really is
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


def test_repeated_short_delays_do_not_hide_a_held_motor():
    rig = Rig()
    rig.run(3)
    rig.board.stuck = {Motor.NECK_TURN}
    rig.driver.set_pose({Motor.NECK_TURN: 1})
    for _ in range(5):
        rig.run(0.8)
        rig.now += 0.1  # one late tick in each second
    assert rig.driver.held == {Motor.NECK_TURN}


def test_repeated_short_delays_do_not_hide_a_silent_board():
    rig = Rig()
    rig.run(3)
    rig.board.mute = True
    rig.run(6, step=0.12)
    assert rig.driver.state is State.LOST


def test_head_outside_the_limits_returns_at_limited_speed():
    rig = Rig(SimBoard({**dict.fromkeys(Motor, 50.0), Motor.NECK_TURN: 90.0}))
    rig.board.report_on_wake = True
    rig.run(5)
    wire = [move[Motor.NECK_TURN] for move in rig.board.moves]
    assert wire[0] == pytest.approx(230, abs=4) and wire[-1] == 128
    assert max(a - b for a, b in pairwise(wire)) <= 9


def test_held_motor_follows_the_hand_even_past_the_limits():
    rig = Rig()
    rig.run(3)
    rig.board.stuck = {Motor.NECK_TURN}
    rig.driver.set_pose({Motor.NECK_TURN: 1})
    rig.run(3)
    rig.board.positions[Motor.NECK_TURN] = 90.0  # the person turns the head
    rig.run(1)
    assert rig.driver.held == {Motor.NECK_TURN}
    assert rig.board.moves[-1][Motor.NECK_TURN] == pytest.approx(230, abs=1)


def test_permanent_hold_is_reported():
    rig = Rig()
    rig.run(3)
    rig.board.stuck = {Motor.NECK_TURN}
    rig.driver.set_pose({Motor.NECK_TURN: 1})
    rig.run(5)
    assert rig.driver.fault is None
    rig.run(40)
    assert rig.driver.fault == "Head is blocked, restart needed"


@pytest.mark.parametrize(
    "effect, motor", [("Nod", Motor.NECK_LIFT), ("Shake head", Motor.NECK_TURN)]
)
def test_gesture_swings_the_head_to_both_sides(effect, motor):
    rig = Rig()
    rig.run(3)
    behavior = Behavior(rig.now, random.Random(1))
    behavior.handle("snapshot", {"muted": False, "ha_connected": True}, rig.now)
    request = {"object_id": "mabu_gesture", "state": True, "effect": effect}
    behavior.handle("light_command", request, rig.now)
    positions = []
    for _ in range(100):
        rig.driver.set_pose(behavior.pose(rig.now))
        rig.run(0.04)
        positions.append(rig.board.positions[motor])
    assert max(positions) > 58 and min(positions) < 42
