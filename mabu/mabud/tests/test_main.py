import asyncio
import json
import random
import time

import pytest
from mabud.__main__ import main, run
from mabud.behavior import Behavior
from mabud.calibration import default_calibration
from mabud.driver import MotorDriver
from mabud.lva import LvaClient
from mabud.protocol import Motor
from mabud.sim import SimBoard
from websockets.asyncio.server import serve

SNAPSHOT = json.dumps({"event": "snapshot", "data": {"muted": False, "ha_connected": True}})


async def test_conversation_moves_the_simulated_robot():
    """Real sockets and real time. The test takes about 7 s."""
    board = SimBoard()
    stop, heard = asyncio.Event(), asyncio.Event()

    async def voice_client(ws):
        await ws.send(SNAPSHOT)
        await asyncio.sleep(2.5)  # the motor board wakes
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
        client = LvaClient(
            f"ws://127.0.0.1:{port}/v1", lambda e, d: behavior.handle(e, d, time.monotonic())
        )
        driver = MotorDriver(board.open, default_calibration())
        world = asyncio.create_task(physics())
        program = asyncio.create_task(run(driver, behavior, client, stop))
        async with asyncio.timeout(10):
            await heard.wait()
            stop.set()
            await program
        await asyncio.sleep(0.1)  # the last move completes
        world.cancel()

    assert board.closed
    assert board.positions[Motor.LID_LEFT] == pytest.approx(70, abs=1)  # rest pose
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


async def test_client_bug_moves_to_rest_and_then_stops_the_program():
    board = SimBoard()

    class BrokenClient:
        async def run(self):
            await asyncio.sleep(2.2)
            raise RuntimeError("bug")

    driver = MotorDriver(board.open, default_calibration())
    behavior = Behavior(time.monotonic(), random.Random(1))
    with pytest.raises(RuntimeError, match="bug"):
        async with asyncio.timeout(8):
            await run(driver, behavior, BrokenClient(), asyncio.Event())
    assert board.closed and board.moves[-1][Motor.LID_LEFT] == 179  # 70 units


def test_bad_url_stops_the_start(capsys):
    assert main(["--port", "/dev/null", "--lva", "http://127.0.0.1:6055"]) == 2
    assert "http://127.0.0.1:6055" in capsys.readouterr().err
