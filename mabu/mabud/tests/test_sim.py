import pytest
from mabud.protocol import POWER_ON, FrameParser, Heartbeat, Motor, encode_move
from mabud.sim import SimBoard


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
    board.advance(0.02)  # 200 units per second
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
