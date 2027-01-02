import asyncio
import json

from mabud.lva import LvaClient
from websockets.asyncio.server import serve

SNAPSHOT = json.dumps({"event": "snapshot", "data": {"muted": False, "ha_connected": True}})


async def until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(0.01)


async def test_registers_survives_bad_messages_and_reconnects():
    commands, events, connections = [], [], []

    async def voice_client(ws):
        connections.append(ws)
        for raw in (SNAPSHOT, "not json", "[]", '{"event": 5}', '{"event": "idle", "data": 3}'):
            await ws.send(raw)
        for _ in range(3):
            commands.append(json.loads(await ws.recv()))
        await ws.close()

    async with serve(voice_client, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        client = LvaClient(f"ws://127.0.0.1:{port}/v1", lambda e, d: events.append((e, d)), 0.01)
        task = asyncio.create_task(client.run())
        await until(lambda: len(connections) >= 2)
        task.cancel()

    assert commands[:3] == [
        {"command": "peripheral_status", "data": {"status": "started"}},
        {
            "command": "register_light",
            "data": {
                "name": "Mabu gesture",
                "object_id": "mabu_gesture",
                "effects": ["Ready", "Nod", "Shake head", "Sleep"],
                "supports_rgb": False,
                "supports_brightness": False,
            },
        },
        {"command": "peripheral_status", "data": {"status": "connected"}},
    ]
    assert events[:3] == [
        ("snapshot", {"muted": False, "ha_connected": True}),
        ("idle", {}),
        ("voice_client_lost", {}),
    ]


async def test_keeps_trying_when_nothing_listens():
    events = []
    client = LvaClient("ws://127.0.0.1:9/v1", lambda e, d: events.append(e), 0.01)
    task = asyncio.create_task(client.run())
    await asyncio.sleep(0.2)
    assert not task.done() and events == ["voice_client_lost"]
    task.cancel()
