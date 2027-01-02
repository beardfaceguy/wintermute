import os
import termios
import time

import pytest
from mabud.serial_port import open_serial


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
