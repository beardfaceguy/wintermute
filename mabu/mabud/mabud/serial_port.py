"""The real serial port to the motor board. Context: mabu/CONTEXT.md"""

import termios

import serial

BAUD = 57600


class SerialPort:
    """Every failure appears as an OSError. pyserial lets some termios errors through."""

    def __init__(self, path: str) -> None:
        self._serial = serial.Serial(
            path, BAUD, timeout=0, write_timeout=0.5, exclusive=True
        )  # 8N1 without flow control is the default
        try:
            # Keep the control lines steady when the port closes. The published recovery
            # steps for the motor board need this.
            settings = termios.tcgetattr(self._serial.fd)
            settings[2] &= ~termios.HUPCL
            termios.tcsetattr(self._serial.fd, termios.TCSANOW, settings)
        except termios.error as error:
            self._serial.close()
            raise OSError(*error.args) from error

    def read(self) -> bytes:
        return self._serial.read(self._serial.in_waiting)

    def write(self, data: bytes) -> None:
        self._serial.write(data)

    def close(self) -> None:
        try:
            self._serial.flush()  # wait until all output is sent
        except termios.error as error:
            raise OSError(*error.args) from error
        finally:
            self._serial.close()


def open_serial(path: str) -> SerialPort:
    return SerialPort(path)
