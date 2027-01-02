# mabud

`mabud` is the robot program for Mabu. It drives the seven motors of the head and moves
with the conversation. It gets its events from Linux Voice Assistant 2.2.1, which runs on
the same computer. `mabud` opens no listening port.

It is tested against a simulated motor board only. Motor speeds, poses and fault limits are
estimates until the real robot confirms them.

- Terms: [`mabu/CONTEXT.md`](../CONTEXT.md)
- Design: [`2027-01-01-mabu-design.md`](../../docs/superpowers/specs/2027-01-01-mabu-design.md)

Run each command from this folder.

## Test

```bash
uv run pytest
```

## Demo

The demo needs no robot. It plays `tests/conversation.jsonl` and prints the motor positions.

```bash
uv run python -m mabud.demo
```

## Run on Mabu

```bash
uv run python -m mabud --port /dev/ttyS1 --calibration calibration.toml
```

Without `--calibration`, every motor keeps the narrow limits of 30 to 70. The file needs only
the values that differ from the defaults:

```toml
[neck_turn]
minimum = 20
maximum = 80
neutral = 52
inverted = true   # +1 turns the head right
speed = 30        # units per second
```

A mistake in the calibration file stops the start, and the message names the mistake.

## Faults

- If something blocks a motor, `mabud` relaxes it and tries again after 10 s. After three
  blocks close together it stays relaxed, and the status text asks for a restart.
- If the motor board stops answering, `mabud` stops sending and tries to recover three times.

Unplugging Mabu is the emergency stop.
