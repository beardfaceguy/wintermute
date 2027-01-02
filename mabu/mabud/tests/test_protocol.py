import pytest
from mabud.protocol import (
    POWER_ON,
    FrameParser,
    Heartbeat,
    Motor,
    PowerOnEcho,
    encode_move,
)

ALL_50 = bytes.fromhex("FA000A017F01" + "80" * 7 + "C80A")
REPORT = bytes.fromhex("FA000901003333808080808048ED")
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
