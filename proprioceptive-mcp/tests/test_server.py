import json
import os
import sys

import anyio
import pytest

from mcp import Client, StdioServerParameters

from proprioceptive_confidence import ConfidenceClient
from proprioceptive_confidence.testing import FakeModelServer
from proprioceptive_mcp.server import build_server

ANSWERS = {
    "complete sentence": [("Albert", 0.99), (" Einstein", 0.99), (" was", 0.99), (" born", 0.99), (" in", 0.99), (" 1879", 0.95), (".", 0.99)],
    "einstein": [("190", 0.66), ("4", 0.97)],
    "france": [("Paris", 0.98)],
}


def _payload(result):
    if getattr(result, "structured_content", None):
        return result.structured_content
    text = "".join(getattr(c, "text", "") for c in result.content)
    return json.loads(text)


@pytest.fixture
def fake():
    with FakeModelServer(answers=ANSWERS) as srv:
        yield srv


def test_tools_listed_with_read_only_annotations(fake):
    server = build_server(lambda: ConfidenceClient(base_url=fake.url))

    async def go():
        async with Client(server) as client:
            tools = (await client.list_tools()).tools
            return {t.name: t for t in tools}

    tools = anyio.run(go)
    assert set(tools) == {"ask_local_model", "list_local_models"}
    assert tools["ask_local_model"].annotations.read_only_hint is True
    assert "prompt" in tools["ask_local_model"].input_schema["properties"]


def test_ask_shaky_answer_with_double_check(fake):
    server = build_server(lambda: ConfidenceClient(base_url=fake.url))

    async def go():
        async with Client(server) as client:
            return await client.call_tool("ask_local_model", {"prompt": "In what year was Albert Einstein born?"})

    res = anyio.run(go)
    assert not res.is_error
    data = _payload(res)
    assert data["answer"] == "1904"
    assert data["verdict"] == "shaky"
    assert data["shaky_words"][0]["text"] == "190"
    assert data["double_check"]["agrees"] is False
    assert "proprioceptive-lens" in data["more"]


def test_ask_confident_and_threshold_validation(fake):
    server = build_server(lambda: ConfidenceClient(base_url=fake.url))

    async def go():
        async with Client(server) as client:
            ok = await client.call_tool("ask_local_model", {"prompt": "Capital of France?"})
            bad = await client.call_tool("ask_local_model", {"prompt": "x", "threshold": 5})
            return ok, bad

    ok, bad = anyio.run(go)
    assert _payload(ok)["verdict"] == "confident" and "double_check" not in _payload(ok)
    assert bad.is_error


def test_list_models_and_unreachable_server(fake):
    good = build_server(lambda: ConfidenceClient(base_url=fake.url))
    down = build_server(lambda: ConfidenceClient(base_url="http://127.0.0.1:9", timeout=2))

    async def go():
        async with Client(good) as c1:
            listed = await c1.call_tool("list_local_models", {})
        async with Client(down) as c2:
            failed = await c2.call_tool("ask_local_model", {"prompt": "hi"})
        return listed, failed

    listed, failed = anyio.run(go)
    assert "llama3.2" in _payload(listed)["models"]
    assert failed.is_error
    assert "ollama serve" in "".join(getattr(c, "text", "") for c in failed.content)


def test_runs_over_stdio_as_a_real_subprocess(fake):
    env = dict(os.environ, PCONF_BASE_URL=fake.url, PCONF_MODEL="llama3.2")
    params = StdioServerParameters(command=sys.executable, args=["-m", "proprioceptive_mcp"], env=env)

    async def go():
        async with Client(params) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            res = await client.call_tool("ask_local_model", {"prompt": "Capital of France?", "double_check": False})
            return names, res, client.server_info, client.protocol_version

    names, res, info, version = anyio.run(go)
    assert "ask_local_model" in names
    assert _payload(res)["answer"] == "Paris"
    assert info.name == "proprioceptive"
    assert version  # negotiated protocol version


def test_older_clients_on_the_2025_handshake_still_work(fake):
    env = dict(os.environ, PCONF_BASE_URL=fake.url)
    params = StdioServerParameters(command=sys.executable, args=["-m", "proprioceptive_mcp"], env=env)

    async def go():
        async with Client(params, mode="legacy") as client:
            res = await client.call_tool("ask_local_model", {"prompt": "Capital of France?", "double_check": False})
            return client.protocol_version, _payload(res)["answer"]

    version, answer = anyio.run(go)
    assert version.startswith("2025") and answer == "Paris"
