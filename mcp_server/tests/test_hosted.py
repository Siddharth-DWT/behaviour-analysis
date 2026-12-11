"""
The hosted server as it runs in production: a separate process speaking HTTP,
with tokens from a throwaway sign-in authority standing in for Auth0 and a
stand-in NEXUS that records who each request was made for.
"""
import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

ROOT = Path(__file__).resolve().parents[1]
ISSUER = "https://tenant.example.auth0.com/"
EMAIL_CLAIM = "https://nexus.example/email"
SERVICE_TOKEN = "nxm_" + "s" * 44
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/jwks.json":
                key = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(KEY.public_key()))
                return self._reply({"keys": [{**key, "kid": "k1", "use": "sig", "alg": "RS256"}]})
            email = self.headers.get("X-Nexus-User-Email")
            seen.append((self.path, email, self.headers.get("Authorization")))
            time.sleep(0.05)                                   # let two people's requests overlap
            rows = [] if "lightweight" in self.path else [{"id": "s", "title": f"call of {email}"}]
            self._reply({"sessions": rows})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers.get("X-Nexus-User-Email"), body))
            if self.path == "/v1/upload-links":
                return self._reply({"id": "up_1", "path": "/u/secret", "valid_minutes": 30})
            self._reply({"session_id": "new", "analysis": {"transcript": True, "audio_analysis": True,
                                                           "video_analysis": False}})

        def log_message(self, *a):
            pass

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    upstream_url = f"http://127.0.0.1:{upstream.server_port}"

    port = _free_port()
    audience = f"http://127.0.0.1:{port}/mcp"
    # To a file, not a pipe: nobody reads it while the tests run, and a full pipe
    # makes the server stop in the middle of a log line.
    log = tmp_path_factory.mktemp("server") / "log.txt"
    process = subprocess.Popen(
        [sys.executable, "-m", "nexus_mcp"], cwd=ROOT, stderr=log.open("wb"),
        env=_environment(MCP_PORT=str(port), MCP_OAUTH_AUDIENCE=audience, NEXUS_API_URL=upstream_url,
                         MCP_OAUTH_JWKS_URI=f"{upstream_url}/jwks.json"),
    )
    for _ in range(100):
        try:
            httpx.get(audience, timeout=1)
            break
        except httpx.TransportError:
            assert process.poll() is None, log.read_text(errors="replace")
            time.sleep(0.1)
    yield {"url": audience, "base": f"http://127.0.0.1:{port}", "seen": seen, "log": log}
    process.terminate()
    upstream.shutdown()


def _environment(**overrides):
    base = {k: v for k, v in os.environ.items() if not k.startswith(("MCP_", "NEXUS_"))}
    return {**base, "MCP_TRANSPORT": "http", "MCP_OAUTH_ISSUER": ISSUER, "MCP_EMAIL_CLAIM": EMAIL_CLAIM,
            "MCP_SERVICE_TOKEN": SERVICE_TOKEN, "NEXUS_API_URL": "http://127.0.0.1:1", **overrides}


def _token(world, email="ana@team.com", key=KEY, algorithm="RS256", **claims):
    now = int(time.time())
    payload = {"iss": ISSUER, "aud": world["url"], "sub": f"auth0|{email}", "iat": now, "exp": now + 600,
               EMAIL_CLAIM: email, **claims}
    payload = {k: v for k, v in payload.items() if v is not None}
    return jwt.encode(payload, key, algorithm=algorithm, headers={"kid": "k1"})


def _post(world, token=None, **headers):
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.post(world["url"], headers={"Accept": "application/json, text/event-stream", **headers},
                      json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})


async def _call(world, token, name, arguments=None):
    async with streamablehttp_client(world["url"], headers={"Authorization": f"Bearer {token}"}) as (r, w, _):
        async with ClientSession(r, w) as session:
            await session.initialize()
            result = await session.call_tool(name, arguments or {})
            return result.isError, result.content[0].text


# ── getting in ───────────────────────────────────────────────────────────────

def test_without_a_token_clients_are_sent_to_sign_in(world):
    response = _post(world)
    assert response.status_code == 401
    metadata_url = f"{world['base']}/.well-known/oauth-protected-resource/mcp"
    assert metadata_url in response.headers["www-authenticate"]
    metadata = httpx.get(metadata_url).json()
    assert metadata["resource"] == world["url"] and metadata["authorization_servers"] == [ISSUER]


def test_a_good_token_gets_in(world):
    reply = _post(world, _token(world))
    assert reply.status_code == 200
    assert "get_upload_link" in reply.text and "analyze_video_link" in reply.text


@pytest.mark.parametrize("why, changes", [
    ("expired", {"exp": int(time.time()) - 10}),
    ("made for another app in the same Auth0 tenant", {"aud": "https://keyword.pathtodeal.com/mcp"}),
    ("from another issuer", {"iss": "https://evil.example/"}),
    ("no audience", {"aud": None}),
    ("no expiry", {"exp": None}),
    ("signed with someone else's key", {"key": OTHER_KEY}),
    ("signed with a shared-secret algorithm", {"key": "k" * 40, "algorithm": "HS256"}),
    ("unsigned", {"key": None, "algorithm": "none"}),
])
def test_bad_tokens_are_refused(world, why, changes):
    before = len(world["seen"])
    assert _post(world, _token(world, **changes)).status_code == 401
    assert len(world["seen"]) == before


def test_the_nexus_service_token_is_not_a_way_in(world):
    assert _post(world, SERVICE_TOKEN).status_code == 401


def test_a_page_on_another_site_cannot_call_it(world):
    assert _post(world, _token(world), Origin="https://evil.example").status_code == 403


# ── being the right person ───────────────────────────────────────────────────

def test_each_person_reaches_nexus_as_themselves_even_at_the_same_time(world):
    people = [f"person{i}@team.com" for i in range(6)]

    async def everyone():
        return await asyncio.gather(*(_call(world, _token(world, p), "list_recordings") for p in people))
    for person, (error, text) in zip(people, asyncio.run(everyone())):
        assert not error and json.loads(text)["recordings"][0]["title"] == f"call of {person}"
    assert {auth for path, _, auth in world["seen"] if path.startswith("/sessions")} == {f"Bearer {SERVICE_TOKEN}"}


def test_a_token_without_an_email_reads_nothing(world):
    before = len(world["seen"])
    error, text = asyncio.run(_call(world, _token(world, **{EMAIL_CLAIM: None}), "list_recordings"))
    assert error and "email" in text and len(world["seen"]) == before


# ── recordings by link ───────────────────────────────────────────────────────

CHOICES = {"transcript": True, "audio_analysis": True}


@pytest.mark.parametrize("path", ["C:\\Recordings\\call.mp4", "/etc/passwd.mp3", "file:///etc/hosts.mp3"])
def test_files_on_the_server_cannot_be_opened(world, path):
    before = len(world["seen"])
    error, text = asyncio.run(_call(world, _token(world), "analyze_recording", {"recording": path, **CHOICES}))
    assert error and "get_upload_link" in text and len(world["seen"]) == before


def test_upload_page_is_on_the_public_address_for_that_person(world):
    error, text = asyncio.run(_call(world, _token(world), "get_upload_link", CHOICES))
    assert not error and json.loads(text)["upload_page"] == f"{world['base']}/u/secret"      # not the private address
    assert world["seen"][-1][:2] == ("/v1/upload-links", "ana@team.com")


def test_a_link_is_passed_to_nexus_for_that_person(world):
    error, text = asyncio.run(_call(world, _token(world), "analyze_recording",
                                    {"recording": "https://files.example/call.mp3", **CHOICES}))
    assert not error
    path, email, body = world["seen"][-1]
    assert (path, email, body["url"]) == ("/v1/analyze-url", "ana@team.com", "https://files.example/call.mp3")


# ── refusing to run open ─────────────────────────────────────────────────────

@pytest.mark.parametrize("missing", [
    "MCP_OAUTH_ISSUER", "MCP_OAUTH_AUDIENCE", "MCP_EMAIL_CLAIM", "MCP_SERVICE_TOKEN", "NEXUS_API_URL"])
def test_it_will_not_start_half_configured(missing):
    env = _environment(MCP_PORT=str(_free_port()), MCP_OAUTH_AUDIENCE="https://m.example/mcp", **{})
    env[missing] = ""
    done = subprocess.run([sys.executable, "-m", "nexus_mcp"], cwd=ROOT, env=env, capture_output=True, timeout=60)
    assert done.returncode != 0 and missing.encode() in done.stderr


# ── video-site links ─────────────────────────────────────────────────────────

def _in_hosted_mode(code, **env):
    """Run `code` in a fresh process configured like the hosted server."""
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, timeout=60,
                          env=_environment(MCP_OAUTH_AUDIENCE="https://n.example/mcp", **env))
    assert done.returncode == 0, done.stderr.decode()
    return json.loads(done.stdout)


LIST = """
import asyncio, json
from nexus_mcp import server
tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
tool = tools.get("analyze_video_link")
print(json.dumps([tool.inputSchema if tool else None, server.mcp.instructions]))
"""


def test_video_links_are_on_unless_switched_off():
    schema, instructions = _in_hosted_mode(LIST, VIDEO_SITES="off")
    assert schema is None and "analyze_video_link" not in instructions and "can't be used" in instructions
    _, instructions = _in_hosted_mode(LIST, VIDEO_SITES="facebook, x")
    assert "public Facebook and X link" in instructions
    schema, instructions = _in_hosted_mode(LIST, VIDEO_SITES="")
    assert "public YouTube, Facebook, Instagram and X link use analyze_video_link" in instructions
    assert {"url", "user_confirmed_permission", "audio_analysis"} == set(schema["required"])
    assert "get_download_link" in schema["properties"]["save_video"]["description"]
    assert "turn on save_video" in instructions


CALL = """
import asyncio, json
from nexus_mcp import server
sent = []
class Nexus:
    async def submit_link(self, url, **kw):
        sent.append([url, kw]); return {"session_id": "s", "title": "Film"}
server.client = lambda: Nexus()
async def go(allowed, url="https://fb.watch/abc/", **more):
    try: return (await server.analyze_video_link_hosted(url, allowed, False, **more))["session_id"]
    except server.NexusError as e: return str(e)
print(json.dumps([asyncio.run(go(False)), len(sent), asyncio.run(go(True)), list(sent), asyncio.run(go(True, "https://x.com/a/status/1")), len(sent),
                  asyncio.run(go(True, save_video=True)) and sent[-1][1]["save_video"]]))
"""


def test_a_video_link_is_passed_on_only_with_permission_and_if_its_site_is_on():
    refused, sent_before, session, sent, switched_off, sent_after, saved = _in_hosted_mode(CALL, VIDEO_SITES="facebook")
    assert "permission" in refused and sent_before == 0 and session == "s"
    (url, options), = sent
    assert "Only Facebook links" in switched_off and sent_after == 1
    assert url == "https://fb.watch/abc/" and options["rights_confirmed"] is True
    assert options["save_video"] is False and saved is True
    assert options["config"]["analysis"]["run_video"] is False
