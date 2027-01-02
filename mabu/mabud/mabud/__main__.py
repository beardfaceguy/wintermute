"""The robot program: a 25 Hz loop that passes poses to the motor driver.

Context: mabu/CONTEXT.md
"""

import argparse
import asyncio
import logging
import random
import signal
import sys
import time
from functools import partial
from pathlib import Path

from websockets.exceptions import InvalidURI
from websockets.uri import parse_uri

from mabud.behavior import REST, Behavior
from mabud.calibration import CalibrationError, default_calibration, load_calibration
from mabud.driver import MotorDriver, State
from mabud.lva import LvaClient
from mabud.serial_port import open_serial

PERIOD_S = 1 / 25
REST_TIMEOUT_S = 4.0
DEFAULT_LVA_URL = "ws://127.0.0.1:6055/v1"

log = logging.getLogger(__name__)


async def run(
    driver: MotorDriver, behavior: Behavior, client: LvaClient | None, stop: asyncio.Event
) -> None:
    """Run until `stop` is set or the client fails. Then move to the rest pose."""
    client_task = asyncio.create_task(client.run()) if client else None
    try:
        while not stop.is_set() and not (client_task and client_task.done()):
            now = time.monotonic()
            driver.set_pose(behavior.pose(now))
            driver.tick(now)
            await asyncio.sleep(PERIOD_S)
        await _rest(driver)
    finally:
        driver.close()
        if client_task:
            client_task.cancel()
    if client_task and client_task.done():
        client_task.result()  # raises the client's error, so that systemd restarts mabud


async def _rest(driver: MotorDriver) -> None:
    driver.set_pose(REST)
    deadline = time.monotonic() + REST_TIMEOUT_S
    while driver.state is State.READY and not driver.at_target and time.monotonic() < deadline:
        driver.tick(time.monotonic())
        await asyncio.sleep(PERIOD_S)


async def _serve(driver: MotorDriver, lva_url: str) -> None:
    stop = asyncio.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(signum, stop.set)
    behavior = Behavior(time.monotonic(), random.Random())
    client = LvaClient(lva_url, lambda event, data: behavior.handle(event, data, time.monotonic()))
    await run(driver, behavior, client, stop)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mabud", description="Robot program for Mabu")
    parser.add_argument("--port", required=True, help="serial port of the motor board")
    parser.add_argument("--calibration", type=Path, help="TOML file with the motor limits")
    parser.add_argument("--lva", default=DEFAULT_LVA_URL, help="voice client (%(default)s)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:
        parse_uri(args.lva)
        calibration = (
            load_calibration(args.calibration) if args.calibration else default_calibration()
        )
    except (CalibrationError, InvalidURI) as error:
        print(f"mabud: {error}", file=sys.stderr)
        return 2
    if not args.calibration:
        log.warning("no calibration file, using narrow default limits")

    asyncio.run(_serve(MotorDriver(partial(open_serial, args.port), calibration), args.lva))
    return 0


if __name__ == "__main__":
    sys.exit(main())
