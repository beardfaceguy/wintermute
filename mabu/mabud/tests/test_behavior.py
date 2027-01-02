import json
import random
from pathlib import Path

import pytest
from mabud.behavior import Behavior, Mode, View
from mabud.protocol import Motor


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
    assert seen == [
        M.IDLE,
        M.LISTENING,
        M.LISTENING,
        M.LISTENING,
        M.THINKING,
        M.THINKING,
        M.SPEAKING,
        M.IDLE,
        M.IDLE,
    ]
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
    behavior.handle("lva_status", {"status": "disconnected"}, 1.0)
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
        "Head motors stopped responding"
    )


def test_odd_events_are_ignored():
    behavior = ready()
    for event, data in [
        ("new_event", {}),
        ("stt_text", {}),
        ("muted", {"muted": "x"}),
        ("zeroconf", {"status": 7}),
        ("light_command", {}),
    ]:
        behavior.handle(event, data, 1.0)
    assert behavior.mode(1.0) is Mode.IDLE


def test_one_of_several_connections_dropping_is_not_a_problem():
    """Voice client 2.2.1 sends `disconnected` even if Home Assistant is still connected."""
    behavior = ready()
    behavior.handle("disconnected", {}, 1.0)
    assert behavior.mode(20.0) is Mode.IDLE


def test_home_assistant_lost_while_speaking_ends_the_activity():
    behavior = ready()
    behavior.handle("tts_speaking", {}, 1.0)
    behavior.handle("lva_status", {"status": "disconnected"}, 2.0)
    behavior.handle("lva_status", {"status": "connected"}, 4.0)
    assert behavior.mode(4.0) is Mode.IDLE
