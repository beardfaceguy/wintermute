# Mabu: own Linux image and robot program (design)

Date: 2027-01-01
Status: approved by Patrick on 2027-01-01
Related: Vikunja #1810 (voice assistant), `os_image` voice-assistant design of 2026-12-24

Labels used below:
- **[decided]**: Patrick decided this.
- **[call]**: the designer chose this. Patrick can overrule it.
- **[verify]**: nobody has confirmed this on Patrick's unit.

## Intent

Patrick bought a used Mabu, a tabletop robot from the defunct Catalia Health. He wants the
hardware and none of the original software. Mabu becomes a physical body for Wintermute: it
listens, speaks, and moves its head, eyes and eyelids.

## Goals

1. Mabu boots a Linux image that we build. No Android or Catalia software runs.
2. A robot program that we write drives all seven motors safely.
3. Mabu is the "ears and mouth" of the planned voice assistant, in place of the spare laptop. **[call]**
4. Mabu moves in step with the conversation.
5. We can restore the original storage contents at any time.

## Non-goals

- New firmware for the motor board. It stays as it is. **[decided]**
- AI models on Mabu. llm-host does that work.
- The camera. The first version leaves it disabled. **[call]**
- Wintermute's own memory and chat. They come after voice works, on the llm-host side. **[call]**
- The llm-host half of the voice assistant. `os_image` owns it, and it is not built yet.

## Anti-goals

- A robot that streams its microphone before the wake word.
- A network port that anyone on the LAN can use.
- A flash that we cannot undo.
- Motors that strain against an end stop.

## What we know about the hardware

| Part | Fact | Source |
|---|---|---|
| Processor | Rockchip RK3288, 32-bit ARMv7, board name H7R. One FCC-based page says RK3228. **[verify]** | [flash guide][fg], [RECESSIM][rs] |
| Stock system | Android 8.1, Rockchip loader | [flash guide][fg] |
| Internal storage | eMMC. User data starts at about 3.3 GB. Total size unknown. **[verify]** | [flash guide][fg] |
| microSD slot | Unknown **[verify]** | |
| Screen | 1024x600, touch | [sample index][si] |
| Access | 30-pin internal header with USB, a serial port and power. There is no external USB port. | [flash guide][fg] |
| Motor link | `/dev/ttyS1` under Android, 57600 baud, 8N1 | [sample index][si] |
| GPIO lines | A vendor driver controls three lines of unknown purpose. One may switch motor or speaker power. **[verify]** | [motor guide][mg] |

The sources are community notes from other units. We use the facts and none of their code. **[decided]**

[fg]: https://github.com/GetCircuitBent/Mabu-Flash-Utility/blob/main/FLASH-A-NEW-MABU.md
[si]: https://github.com/GetCircuitBent/Mabu-Flash-Utility/blob/main/sample-apps/SAMPLE-APP-FUNCTION-INDEX.md
[mg]: https://github.com/GetCircuitBent/Mabu-Flash-Utility/blob/main/guides/MABU_MOTOR_GUIDE.md
[rs]: https://wiki.recessim.com/view/Catalia_Health_Mabu_2AK8Y-M0208
[ar]: https://github.com/tbarbette/archos
[lva]: https://github.com/OHF-Voice/linux-voice-assistant/blob/v2.2.1/docs/peripheral_api/v1.md

## Approaches

**Which computer to program.** Patrick picked the first. **[decided]**

1. **Main board first. Chosen.** We control everything except the low-level motor loop.
2. Main board and motor board. This gives full control. The motor chip is unidentified, and its
   original firmware may be impossible to back up.
3. An added controller, such as an ESP32. This is quick, but it loses the screen and probably the sound.

**Which Linux.** **[call]**

1. **Debian 13 (armhf) with our own kernel build. Chosen.** The voice client needs glibc or Docker, and
   Debian offers both. We write only the kernel configuration, hardware description and setup.
2. postmarketOS. It has the closest existing port, but it uses musl and targets phone screens.
3. Buildroot or Yocto. The image is small, but we would package the voice client and its libraries ourselves.

## Design

### Parts

```
 Mabu main board (our Linux)                           llm-host
 +--------------------------------------------+        +----------------------+
 | voice client (LVA) <--- encrypted, 6053 ---|--------| Home Assistant       |
 |   |  events on 127.0.0.1:6055              |        | speech <-> text      |
 |   v                                        |        | Ollama               |
 | mabud (our robot program)                  |        +----------------------+
 |   |-- motors: serial --> motor board       |
 |   '-- screen and touch                     |
 +--------------------------------------------+
```

Everything lives in `mabu/` in this repository. **[call]**

| Path | Content |
|---|---|
| `mabu/image/` | Kernel configuration, device tree, image build script |
| `mabu/mabud/` | The robot program and its tests |
| `mabu/docs/` | Board notes, backup and restore steps |

### The Linux image

- **Build:** one script runs in Docker and produces `boot.img` and a root filesystem image.
- **Kernel:** a mainline long-term release, pinned to an exact version. RK3288 support is already upstream.
- **Hardware description:** we translate the stock Android device tree into a mainline one. Order of work:
  serial console and storage, USB network, motor serial port and GPIO lines, Wi-Fi, sound, screen and touch.
- **Loader:** the stock Rockchip loader stays in place. We never write to it. It is the recovery path.
- **Boot image format:** on [another RK3288 tablet][ar], the loader takes the device tree from a Rockchip
  resource image and does not check signatures. Mabu's loader is newer and may differ. **[verify]**
- **Root filesystem:** on microSD if the board has a slot. Otherwise it replaces the Android user data
  partition, and only after the full backup passes its check.
- **First boot:** the image holds no password and no Wi-Fi key. A local, git-ignored file supplies the
  Wi-Fi settings and an SSH public key at build time. Built images are git-ignored too.

### The robot program: `mabud`

`mabud` is one Python program and one systemd service. Python matches this repository, and the chip only
needs to send about 25 updates per second. **[call]**

**1. Motor driver.** It is the only owner of the serial port. We write it from the documented format:

- Frame: `FA 00 <length> <payload> <s2> <s1>`. The checksum is Fletcher-8, modulo 255, over the whole frame.
- Move payload: `01 <motor mask> 01 <values>`. Values run from 0 to 255, highest mask bit first.
- Motors, highest bit first: left lid, right lid, eyes left/right, eyes up/down, neck up/down, neck turn, neck tilt.
- Wake: send `FA 00 02 4F 7F 0B CB` five times, 200 ms apart. Then wait 1 s. Use one open port for all of it.
- The board reports seven positions while it moves, and a heartbeat while it is idle.

**2. Motion.** Poses and gestures set targets. A 25 Hz loop moves toward the targets and sends a frame only
when a value changes enough to matter.

**3. Behavior.** Events from the voice client choose what Mabu does:

| Voice client event | Mabu |
|---|---|
| `idle` | Slow blinks and small eye movements. After 5 minutes: head down, eyes closed, screen dark. |
| `wake_word_detected`, `listening` | Wakes, lifts its head, opens its eyes wide, holds still |
| `thinking` | Looks up and to one side |
| `tts_speaking` | Small nods and blinks until `tts_finished` |
| `muted` | Eyes closed, and the screen shows that the microphone is off |
| `pipeline_error`, `disconnected` | Head tilts, and the screen states the problem |

**4. Screen.** It shows one state, plus what Mabu heard and said. A tap starts listening. A long press
turns the microphone off or on.

```
+------------------------------------------+
|  Listening...                            |
|                                          |
|  "turn on the lamp"                      |
|                                          |
|  [ tap: talk ]        [ hold: mic off ]  |
+------------------------------------------+
```

**5. Gestures on request.** `mabud` registers one light, "Mabu gesture", through the voice client. Its
effects are Ready, Nod, Shake head and Sleep. Home Assistant automations choose an effect to start a gesture.
Patrick exposes the light there if the language model should use it too. Mabu therefore needs no network
service of its own. (Corrected after approval: version 2.2.1 of the voice client cannot register several
buttons, and its one button only reports presses to Home Assistant.)

### Voice

Mabu runs Linux Voice Assistant 2.2.1, the version that `os_image` already pins. Its container registry
lists a 32-bit ARM build of that version. The wake word is detected on Mabu. On llm-host, Mabu's address
goes in `VOICE_SATELLITES`, as the laptop's would.

On 32-bit ARM we use a microWakeWord model (`okay_nabu` by default). Memory and processor load on this
chip are unmeasured. **[verify]**

### Motor safety

- Every motor has a minimum, maximum, neutral position, direction and top speed in one calibration file.
- Limits start narrow, at 30 to 70 of 100. Patrick widens them per motor during calibration, while watching.
- The driver clamps every value, so no caller can pass the limits.
- If a reported position stays far from its target for 1 s, `mabud` commands the reported position and logs a fault.
- If reports stop during a move, `mabud` stops sending and the screen shows a fault. It does not retry without limit.
- On a normal stop, `mabud` moves to the rest pose and closes the port.

A software fault cannot cut motor power unless a GPIO line turns out to control it. Unplugging Mabu is the
emergency stop.

### Security and privacy

- The firewall accepts SSH from Patrick's computer and port 6053 from llm-host. It rejects other incoming connections.
- SSH accepts keys only. The link to Home Assistant is encrypted.
- Port 6055 has no login, so it stays on `127.0.0.1`.
- The backup may contain a previous patient's data. It stays on an encrypted disk, outside git and cloud sync.
  Nobody browses it. We extract only the partitions that the port needs.

## Order of work

Each step ends with something that Patrick can see.

| # | Step | Done when | Needs Mabu |
|---|---|---|---|
| 1 | Motor driver against a simulated motor board | Tests pass for the published frames, limits, wake sequence and faults | No |
| 2 | Behavior against recorded voice client events | A simulated conversation produces the expected poses | No |
| 3 | Inspect the unit | Photos and chip markings of both boards are recorded, and header voltages are measured | Yes |
| 4 | Partial backup through the loader | Partition table, boot, recovery and resource areas are read twice with matching checksums | Yes |
| 5 | Boot our kernel from RAM | A shell answers over the serial console or USB. Android still boots normally. | Yes |
| 6 | Full backup from our kernel | The full image matches the device checksum, and one restored partition boots | Yes |
| 7 | Move the head | Each motor is calibrated, and Mabu nods from our program | Yes |
| 8 | Wi-Fi and sound | Mabu records and plays a sentence | Yes |
| 9 | Permanent install | Mabu starts our system from a cold power-on, ten times out of ten | Yes |
| 10 | Screen and touch | The state screen and tap to talk work | Yes |
| 11 | Conversation | "Okay Nabu, turn on the lamp" works, and Mabu moves with it | Yes, and llm-host voice |

**Why two backups:** other owners report that loader reads stall after about 28 MB per session. Step 4 reads
in small pieces. Step 5 writes our image to the recovery partition only, so Android stays the default.
Step 6 then copies everything without that limit.

**Stop points.** We stop and decide together if:
- the processor is not an RK3288
- the partial backup cannot be read reliably
- the loader refuses our image. The fallback is then approach 3, which needs its own design.

## Testing

- **Automatic:** `mabud` is built test-first with a simulated motor board on a virtual serial port. Expected
  frames come from the published examples, such as `FA 00 04 01 02 01 FF FC 03` for neck turn at 100.
- **On the robot:** each row in the order of work has a check, and `mabu/docs/` records its result.

## Equipment

- 2 mm jumper wires and a USB breakout adapter. The factory cable stays connected, because it carries power.
- A USB-to-serial adapter with selectable voltage. Measure the line before connecting.
- A multimeter and a Phillips screwdriver.
- `rkdeveloptool` on Linux. It is not installed yet.

## Left to the builder

- The exact kernel version, and the Python libraries for the screen and serial port.
- Pose values, timing and the fault threshold, tuned on the real robot.
- Which extracted stock files Wi-Fi needs. They stay out of git.
