import json
import random
from itertools import pairwise
from pathlib import Path

import pytest
from mabud.behavior import REST, Behavior, Mode, View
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


def gesture(behavior, effect, now, state=True, object_id="mabu_gesture"):
    behavior.handle(
        "light_command", {"object_id": object_id, "state": state, "effect": effect}, now
    )


def sample(behavior, motor, start, seconds):
    return [behavior.pose(start + i / 25)[motor] for i in range(round(seconds * 25))]


def test_idle_blinks_and_looks_around():
    behavior = ready()
    poses = [behavior.pose(i / 25) for i in range(1500)]
    lids = [pose[Motor.LID_LEFT] for pose in poses]
    eyes = [pose[Motor.EYES_TURN] for pose in poses]
    blinks = sum(a == 0 and b == 1 for a, b in pairwise(lids))
    assert 9 <= blinks <= 20  # one minute
    assert len(set(eyes)) >= 10 and all(abs(e) <= 0.4 for e in eyes)


def test_sleeps_after_five_minutes_and_wakes():
    behavior = ready()
    assert behavior.mode(299) is Mode.IDLE
    assert behavior.mode(301) is Mode.ASLEEP
    assert behavior.pose(301) == REST and behavior.view(301).dark
    behavior.handle("tts_speaking", {}, 400)  # an announcement
    assert behavior.mode(400) is Mode.SPEAKING
    behavior.handle("idle", {}, 410)
    assert behavior.mode(700) is Mode.IDLE and behavior.mode(711) is Mode.ASLEEP


@pytest.mark.parametrize(
    "effect, motor", [("Nod", Motor.NECK_LIFT), ("Shake head", Motor.NECK_TURN)]
)
def test_gesture_plays_once_per_request(effect, motor):
    behavior = ready()
    for start in (1.0, 5.0):
        gesture(behavior, effect, start)
        values = sample(behavior, motor, start, 3)
        assert max(values) == 0.5 and min(values) == -0.5 and values[-1] == 0


def test_sleep_and_wake_on_request():
    behavior = ready()
    gesture(behavior, "Sleep", 1.0)
    assert behavior.mode(1.0) is Mode.ASLEEP
    gesture(behavior, "Sleep", 2.0, state=False)
    assert behavior.mode(2.0) is Mode.IDLE


def test_conversation_wins_over_gestures():
    behavior = ready()
    gesture(behavior, "Nod", 1.0)
    behavior.handle("listening", {}, 1.1)
    gesture(behavior, "Shake head", 1.2)
    assert set(sample(behavior, Motor.NECK_LIFT, 1.2, 2)) == {0.5}
    assert set(sample(behavior, Motor.NECK_TURN, 1.2, 2)) == {0}


def test_other_lights_are_ignored():
    behavior = ready()
    gesture(behavior, "Sleep", 1.0, object_id="leds")
    assert behavior.mode(1.0) is Mode.IDLE


@pytest.mark.parametrize("event", ["wake_word_detected", "pipeline_error"])
def test_activity_wakes_and_a_late_idle_event_does_not(event):
    behavior = ready()
    behavior.handle("idle", {}, 400)
    assert behavior.mode(400) is Mode.ASLEEP
    behavior.handle(event, {}, 401)
    behavior.handle("idle", {}, 410)
    assert behavior.mode(410) is Mode.IDLE


def test_nod_wakes_mabu_but_not_while_muted():
    behavior = ready()
    gesture(behavior, "Nod", 400)
    assert behavior.mode(400) is Mode.IDLE and behavior.pose(400)[Motor.NECK_LIFT] == 0.5
    behavior.handle("muted", {"muted": True}, 410)
    gesture(behavior, "Nod", 411)
    assert behavior.pose(411)[Motor.NECK_LIFT] == 0
