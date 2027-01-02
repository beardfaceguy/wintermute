"""Plays a simulated conversation against the simulated board. Needs no robot.

Run: uv run python -m mabud.demo
"""

import asyncio
import json
import random
import time
from pathlib import Path

from mabud.__main__ import run
from mabud.behavior import GESTURE_LIGHT, Behavior
from mabud.calibration import default_calibration
from mabud.driver import MotorDriver
from mabud.sim import SimBoard

CONVERSATION = Path(__file__).parent.parent / "tests" / "conversation.jsonl"
START_S = 2.5  # the motor board is awake by then
PHYSICS_S = 0.02
PRINT_S = 0.5


async def _physics(board: SimBoard) -> None:
    while True:
        board.advance(PHYSICS_S)
        await asyncio.sleep(PHYSICS_S)


async def _print(board: SimBoard, behavior: Behavior, driver: MotorDriver) -> None:
    start = time.monotonic()
    print("time  status        " + " ".join(f"{m.name.lower():>9}" for m in board.positions))
    while True:
        now = time.monotonic()
        positions = " ".join(f"{units:9.0f}" for units in board.positions.values())
        status = behavior.view(now, driver.fault).status
        print(f"{now - start:4.1f}  {status:<13} {positions}", flush=True)
        await asyncio.sleep(PRINT_S)


async def _play(behavior: Behavior) -> None:
    start = time.monotonic() + START_S
    events = [json.loads(line) for line in CONVERSATION.read_text().splitlines()]
    nod = {"object_id": GESTURE_LIGHT, "state": True, "effect": "Nod"}
    events.append({"t": events[-1]["t"] + 1, "event": "light_command", "data": nod})
    for event in events:
        await asyncio.sleep(max(0.0, start + event["t"] - time.monotonic()))
        behavior.handle(event["event"], event.get("data", {}), time.monotonic())
    await asyncio.sleep(3)


async def main() -> None:
    board = SimBoard()
    behavior = Behavior(time.monotonic(), random.Random())
    driver = MotorDriver(board.open, default_calibration())
    stop = asyncio.Event()
    background = [
        asyncio.create_task(_physics(board)),
        asyncio.create_task(_print(board, behavior, driver)),
    ]
    program = asyncio.create_task(run(driver, behavior, None, stop))
    await _play(behavior)
    stop.set()
    await program
    for task in background:
        task.cancel()


if __name__ == "__main__":
    asyncio.run(main())
