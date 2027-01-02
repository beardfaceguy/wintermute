import pytest
from mabud.calibration import CalibrationError, default_calibration, load_calibration
from mabud.protocol import Motor


def test_default_limits_are_narrow():
    cal = default_calibration()
    assert cal.to_units(Motor.LID_LEFT, 1) == 70
    assert cal.to_units(Motor.NECK_TURN, 1) == 30  # inverted
    assert cal.to_units(Motor.NECK_LIFT, 0) == 50
    assert cal.to_units(Motor.NECK_LIFT, 9) == 70  # cannot pass the limit
    assert cal.clamp(Motor.NECK_LIFT, 95) == 70


def test_file_overrides_only_what_it_names(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[lid_left]\nminimum = 0\nmaximum = 100\nneutral = 20\n")
    cal = load_calibration(path)
    assert cal.to_units(Motor.LID_LEFT, -0.5) == 10
    assert cal.to_units(Motor.LID_LEFT, 0.5) == 60
    assert cal.motors[Motor.LID_LEFT].speed == 200
    assert cal.motors[Motor.LID_RIGHT].maximum == 70


@pytest.mark.parametrize(
    "text, hint",
    [
        ("[lid_left]\nminimum = 80\n", "lid_left"),  # above neutral
        ("[lid_left]\nmaximum = 120\n", "lid_left"),
        ("[lid_left]\nspeed = 0\n", "lid_left"),
        ("[lid_left]\nspeed = nan\n", "lid_left"),
        ("[lid_left]\ninverted = 1\n", "lid_left"),
        ("[lid_left]\nmaximun = 60\n", "maximun"),
        ("[left_lid]\nneutral = 50\n", "left_lid"),
        ("[lid_left\n", "c.toml"),
    ],
)
def test_bad_file_names_the_error(tmp_path, text, hint):
    path = tmp_path / "c.toml"
    path.write_text(text)
    with pytest.raises(CalibrationError, match=hint):
        load_calibration(path)
