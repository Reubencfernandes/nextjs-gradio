import contextlib
import inspect
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import gradio as gr
import httpx
import pytest
from gradio_client import Client

from nextjs_gradio import mount_nextjs

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")

# Stands in for `next start`, and reports how each request reached it.
FAKE_NEXT = """
const args = process.argv;
const port = args[args.indexOf("--port") + 1];
if (require("fs").existsSync("broken")) process.exit(1);
let aborted = 0;
require("http").createServer(async (req, res) => {
    if (req.url === "/aborted") return res.end(String(aborted));
    if (req.url === "/upload") {
        req.on("error", () => {});
        return req.on("close", () => { if (!req.complete) aborted++; }).resume();
    }
    if (req.url === "/" && require("fs").existsSync("slow")) await new Promise((r) => setTimeout(r, 4000));
    if (req.url === "/" && require("fs").existsSync("missing")) return res.writeHead(404).end();
    if (req.url === "/stream") {
        res.write("first");
        return setTimeout(() => res.end("last"), 1000);
    }
    if (req.url === "/cookies") {
        res.setHeader("set-cookie", ["a=1", "b=2"]);
        res.writeHead(307, { location: "/elsewhere" });
        return res.end();
    }
    if (req.url.startsWith("/redirect")) {
        const to = new URL(req.url, "http://x").searchParams.get("to").replace("PORT", port);
        return res.writeHead(307, { location: to }).end();
    }
    if (req.url === "/env") return res.end(process.env.NEXTAUTH_URL ?? "");
    if (req.url === "/freeze") while (true);
    if (req.url === "/crash") process.exit(1);
    if (req.url === "/close") return req.socket.end();
    if (req.url === "/reject") return res.writeHead(413).end("too large");
    if (req.url === "/duplex") return req.pipe(res);
    let body = "";
    for await (const chunk of req) body += chunk;
    res.setHeader("x-from", "next");
    res.end(JSON.stringify({ method: req.method, url: req.url, headers: req.headers, body }));
}).listen(port, "127.0.0.1");
"""


def make_project(root):
    script = root / "node_modules" / "next" / "dist" / "bin" / "next"
    script.parent.mkdir(parents=True)
    script.write_text(FAKE_NEXT)
    (root / "package.json").write_text("{}")
    (root / ".next").mkdir()
    (root / ".next" / "BUILD_ID").write_text("test")
    (root / ".next" / "prerender-manifest.json").write_text("{}")
    return root


@pytest.fixture
def project(tmp_path):
    return make_project(tmp_path / "frontend")


@pytest.fixture(scope="class")
def url(tmp_path_factory):
    """One server for all tests of a class. They must not stop it or change it."""
    server = gr.Server()
    mount_nextjs(server, make_project(tmp_path_factory.mktemp("shared") / "frontend"))
    _, url, _ = server.launch(prevent_thread_lock=True, quiet=True)
    yield url.rstrip("/")
    gr.close_all()


@pytest.fixture
def launch(project):
    """Launches a server with Next.js and an /echo endpoint, and returns its URL."""

    def _launch(server=None, **kwargs):
        server = server or gr.Server()

        @server.api(name="echo")
        def echo(message: str) -> str:
            return message

        if "nextjs_route" not in vars(server):
            mount_nextjs(server, project)
        _, url, _ = server.launch(prevent_thread_lock=True, quiet=True, **kwargs)
        return url.rstrip("/")

    yield _launch
    gr.close_all()


def is_listening(port):
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_until(condition):
    """Gradio stops waiting for its own shutdown after 5 seconds, so it can end later."""
    deadline = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.1)


class TestProxy:
    @pytest.mark.parametrize(
        "path", ["/", "/a%2Fb/%5Bid%5D?x=1&y=%20", "/favicon.ico", "/assets/app.js"]
    )
    def test_path_arrives_unchanged(self, url, path):
        response = httpx.get(url + path)
        assert response.headers["x-from"] == "next"
        assert response.json()["url"] == path

    @pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
    def test_method_and_body(self, url, method):
        response = httpx.request(method, url + "/api/x", content=b"hello" * 50_000)
        assert response.json()["method"] == method
        assert response.json()["body"] == "hello" * 50_000

    def test_headers(self, url):
        request = httpx.Request("GET", url + "/", headers={"x-ip-token": "abc"})
        with httpx.Client() as client:
            seen = client.send(request).json()["headers"]
        # Server Actions compare the origin with the host.
        assert seen["host"] == url.removeprefix("http://")
        assert seen["x-ip-token"] == "abc"
        assert seen["x-forwarded-for"] == "127.0.0.1"
        assert seen["x-forwarded-proto"] == "http"
        # The visitor didn't offer this, so Next.js must not compress.
        assert "accept-encoding" not in seen

    def test_existing_forwarded_headers_are_kept(self, url):
        headers = {"x-forwarded-for": "1.2.3.4", "x-forwarded-proto": "https"}
        seen = httpx.get(url + "/", headers=headers).json()["headers"]
        assert seen["x-forwarded-for"] == "1.2.3.4"
        assert seen["x-forwarded-proto"] == "https"

    def test_redirects_and_cookies_go_to_the_visitor(self, url):
        response = httpx.get(url + "/cookies")
        assert response.status_code == 307
        assert response.headers["location"] == "/elsewhere"
        assert response.headers.get_list("set-cookie") == ["a=1", "b=2"]
        # Another visitor must not get the cookies of the first one.
        assert "cookie" not in httpx.get(url + "/").json()["headers"]

    @pytest.mark.parametrize(
        ("location", "expected"),
        [
            ("https://localhost:PORT/login?a=1", "/login?a=1"),
            ("http://127.0.0.1:PORT", "/"),
            ("http://localhost:PORT?a=1", "/?a=1"),
            ("http://localhost:PORT//example.com", "/example.com"),
            ("https://example.com/login", "https://example.com/login"),
            ("http://localhost:1/", "http://localhost:1/"),
            ("/login", "/login"),
        ],
    )
    def test_redirect_to_the_private_address(self, url, location, expected):
        response = httpx.get(url + "/redirect", params={"to": location})
        assert response.headers["location"] == expected

    def test_streams(self, url):
        with httpx.stream("GET", url + "/stream") as response:
            start = time.monotonic()
            chunks = response.iter_text()
            assert next(chunks) == "first"
            assert time.monotonic() - start < 0.8
            assert "".join(chunks) == "last"

    def test_answer_starts_before_the_body_is_complete(self, url):
        body = b"x" * 20_000_000  # More than fits in the buffers on the way
        host, port = url.removeprefix("http://").split(":")
        with socket.create_connection((host, int(port)), timeout=20) as sock:
            head = f"POST /duplex HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n"
            head += f"Content-Length: {len(body)}\r\n\r\n"
            sender = threading.Thread(target=sock.sendall, args=(head.encode() + body,))
            sender.start()
            received = 0
            while data := sock.recv(2**16):
                received += data.count(b"x")
            sender.join()
        assert received >= len(body)

    def test_answer_without_reading_the_body(self, url):
        # Next.js closes the connection while the body is still being sent. Whether that
        # is noticed before or after the answer is a matter of luck, so try it often.
        for size in (200_000, 5_000_000) * 50:
            response = httpx.post(url + "/reject", content=b"x" * size)
            assert (response.status_code, response.text) == (413, "too large")

    def test_visitor_leaves_during_an_upload(self, url):
        host, port = url.removeprefix("http://").split(":")
        with socket.create_connection((host, int(port)), timeout=20) as sock:
            head = (
                f"POST /upload HTTP/1.1\r\nHost: {host}\r\nContent-Length: 1000\r\n\r\n"
            )
            sock.sendall(head.encode() + b"only the start")
            time.sleep(0.5)
        # Next.js hears about it, so that it can stop its work.
        wait_until(lambda: httpx.get(url + "/aborted").text == "1")

    def test_chunked_body(self, url):
        parts = (b"part" for _ in range(3))
        assert httpx.post(url + "/", content=parts).json()["body"] == "part" * 3

    def test_many_requests_at_once(self, url):
        start = time.monotonic()
        with ThreadPoolExecutor(50) as pool, httpx.Client() as client:
            statuses = list(pool.map(lambda _: client.get(url).status_code, range(300)))
        assert statuses == [200] * 300
        assert time.monotonic() - start < 10


class TestPrecedence:
    def test_gradio_api(self, launch):
        url = launch()
        assert "components" in httpx.get(url + "/config").json()
        assert httpx.get(url + "/gradio_api/info").status_code == 200
        client = Client(url, verbose=False)
        assert client.predict("hi", api_name="/echo") == "hi"

    def test_user_routes_win_in_any_order(self, project, launch):
        server = gr.Server()
        server.get("/before")(lambda: "python")
        mount_nextjs(server, project)
        server.get("/after")(lambda: "python")
        url = launch(server)
        assert httpx.get(url + "/before").json() == "python"
        assert httpx.get(url + "/after").json() == "python"
        assert httpx.get(url + "/other").headers["x-from"] == "next"

    @pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
    def test_default_api_docs_are_off(self, url, path):
        assert httpx.get(url + path).headers["x-from"] == "next"

    def test_own_api_docs_stay(self, launch):
        server = gr.Server(docs_url="/py/docs", openapi_url="/openapi.json")
        server.get("/redoc")(lambda: "mine")
        url = launch(server)
        assert "swagger" in httpx.get(url + "/py/docs").text
        assert "paths" in httpx.get(url + "/openapi.json").json()
        assert httpx.get(url + "/redoc").json() == "mine"
        assert httpx.get(url + "/docs").headers["x-from"] == "next"

    def test_auth(self, launch):
        url = launch(auth=("user", "pass"))
        form = {"username": "user", "password": "pass"}
        assert httpx.get(url + "/gradio_api/info").status_code == 401
        assert httpx.post(url + "/login", data=form).json() == {"success": True}
        # A login page of the Next.js app, and a Server Action on it.
        assert httpx.get(url + "/login").headers["x-from"] == "next"
        action = httpx.post(url + "/login", headers={"next-action": "1"})
        assert action.headers["x-from"] == "next"

    @pytest.mark.parametrize("path", ["/", "/{anything:path}"])
    def test_conflicting_homepage(self, project, path):
        before = gr.Server()
        before.get(path)(lambda: "")
        with pytest.raises(ValueError, match="already serves GET /"):
            mount_nextjs(before, project)

        after = gr.Server()
        mount_nextjs(after, project)
        after.get(path)(lambda: "")
        with pytest.raises(ValueError, match="already serves GET /"):
            after.launch(prevent_thread_lock=True)


class TestProcess:
    def test_next_stops_working(self, project, launch):
        url = launch()
        assert httpx.get(url + "/close").status_code == 502
        (project / "broken").touch()  # Restarts fail too
        assert httpx.get(url + "/crash").status_code == 502
        assert httpx.get(url + "/config").status_code == 200

        # A page that reloads itself for browsers, plain text for everything else
        page = httpx.get(url, headers={"accept": "text/html,*/*;q=0.8"})
        assert page.status_code == 502
        assert 'http-equiv="refresh"' in page.text
        response = httpx.post(url, headers={"accept": "text/html"})
        assert (response.status_code, response.text) == (502, "Next.js did not answer.")

    def test_stops_with_the_server(self, project, launch):
        server = gr.Server()
        mount_nextjs(server, project)
        launch(server)
        port = server.nextjs_route.port
        assert is_listening(port)
        gr.close_all()
        wait_until(lambda: not is_listening(port))

    @pytest.mark.parametrize("homepage", ["slow", "missing"])
    def test_homepage_does_not_stop_the_launch(self, project, launch, homepage):
        (project / homepage).touch()
        assert httpx.get(launch() + "/other").status_code == 200

    def test_restarts_after_a_crash(self, launch):
        url = launch()
        for _ in range(2):
            httpx.get(url + "/crash")
            deadline = time.monotonic() + 15
            while httpx.get(url).status_code != 200:
                assert time.monotonic() < deadline
                time.sleep(0.1)
        assert Client(url, verbose=False).predict("hi", api_name="/echo") == "hi"

    def test_restarts_after_a_freeze(self, launch, monkeypatch, capfd):
        monkeypatch.setattr("nextjs_gradio._route.FREEZE_TIMEOUT", 2)
        url = launch()
        time.sleep(4)  # Without a freeze, nothing happens
        assert httpx.get(url).status_code == 200
        assert "did not react" not in capfd.readouterr().err
        # The visitor who waits gets an answer too.
        assert httpx.get(url + "/freeze", timeout=15).status_code == 502
        assert "did not react for 2 seconds" in capfd.readouterr().err
        wait_until(lambda: httpx.get(url).status_code == 200)

    @pytest.mark.parametrize("frozen", [False, True])
    def test_stops_if_python_is_killed(self, project, frozen):
        code = f"""
import os, gradio as gr
from nextjs_gradio import mount_nextjs
server = gr.Server()
mount_nextjs(server, {str(project)!r})
_, url, _ = server.launch(prevent_thread_lock=True, quiet=True)
print("ready", os.getpid(), server.nextjs_route.port, flush=True)
input()
"""
        pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "text": True}
        with subprocess.Popen([sys.executable, "-c", code], **pipes) as process:
            line = next(line for line in process.stdout if line.startswith("ready"))
            _, pid, port = line.split()
            if frozen:
                with pytest.raises(httpx.TimeoutException):
                    httpx.get(f"http://127.0.0.1:{port}/freeze", timeout=1)
            # Not process.kill(): in a virtual environment on Windows, that is a launcher.
            os.kill(int(pid), getattr(signal, "SIGKILL", signal.SIGTERM))
            wait_until(lambda: not is_listening(int(port)))

    def test_no_restart_after_the_server_stopped(self, project, launch):
        server = gr.Server()
        mount_nextjs(server, project)
        url = launch(server)
        httpx.get(url + "/crash")
        gr.close_all()
        time.sleep(1.5)  # Longer than the first restart delay
        assert server.nextjs_route.process is None
        assert not is_listening(server.nextjs_route.port)

    def test_installs_and_builds_only_if_needed(self, project, monkeypatch):
        commands = []
        shutil.copytree(project / "node_modules", project.parent / "installed")
        shutil.rmtree(project / "node_modules")
        (project / ".next" / "BUILD_ID").unlink()
        (project / "package-lock.json").write_text("{}")

        def npm(self, *args):
            commands.append(args[0])
            if args[0] == "ci":
                shutil.copytree(project.parent / "installed", project / "node_modules")
            else:
                (project / ".next" / "BUILD_ID").write_text("new")
                (project / ".next" / "prerender-manifest.json").write_text("{}")

        monkeypatch.setattr("nextjs_gradio._route.NextjsRoute._npm", npm)
        server = gr.Server()
        mount_nextjs(server, project)
        try:
            server.nextjs_route.start()
            assert commands == ["ci", "run"]
            server.nextjs_route.start()
            assert commands == ["ci", "run"]
        finally:
            server.nextjs_route.stop()

    def test_builds_again_after_a_failed_build(self, project, monkeypatch):
        (project / ".next" / "prerender-manifest.json").unlink()  # BUILD_ID is there
        commands = []
        monkeypatch.setattr(
            "nextjs_gradio._route.NextjsRoute._npm",
            lambda self, *args: commands.append(args),
        )
        server = gr.Server()
        mount_nextjs(server, project)
        try:
            server.nextjs_route.start()
        finally:
            server.nextjs_route.stop()
        assert commands == [("run", "build")]

    def test_address_for_auth_js(self, project, launch, monkeypatch):
        for name in ("AUTH_URL", "NEXTAUTH_URL"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("SPACE_HOST", "user-space.hf.space,example.com")
        assert httpx.get(launch() + "/env").text == "https://user-space.hf.space"
        gr.close_all()
        (project / ".env.production").write_text("A=1\nAUTH_URL=https://example.com")
        assert httpx.get(launch() + "/env").text == ""

    def test_errors(self, project, tmp_path):
        with pytest.raises(ValueError, match="No package.json"):
            mount_nextjs(gr.Server(), tmp_path)

        with gr.Blocks() as blocks, pytest.raises(TypeError, match="needs a gr.Server"):
            mount_nextjs(blocks, project)

        server = gr.Server()
        mount_nextjs(server, project)
        with pytest.raises(ValueError, match="already has a Next.js app"):
            mount_nextjs(server, project)

        (project / "broken").touch()
        with pytest.raises(RuntimeError, match="stopped while starting"):
            server.launch(prevent_thread_lock=True)

    def test_npm_failure(self, project):
        (project / ".next" / "BUILD_ID").unlink()
        (project / "package.json").write_text(json.dumps({"scripts": {}}))
        server = gr.Server()
        mount_nextjs(server, project)
        with pytest.raises(RuntimeError, match="`npm run build` failed"):
            server.launch(prevent_thread_lock=True)

    def test_stops_if_launch_fails(self, project):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            server = gr.Server()
            mount_nextjs(server, project)
            with pytest.raises(OSError):
                server.launch(
                    prevent_thread_lock=True, server_port=sock.getsockname()[1]
                )
        assert not is_listening(server.nextjs_route.port)


def test_launch_options_still_work(project, launch):
    """launch() is wrapped, so its own options and the user's lifespan must survive."""
    events = []

    @contextlib.asynccontextmanager
    async def lifespan(app):
        events.append("start")
        yield
        events.append("stop")

    server = gr.Server()
    mount_nextjs(server, project)
    assert "server_port" in inspect.signature(server.launch).parameters
    launch(server, app_kwargs={"lifespan": lifespan}, ssr_mode=True)
    gr.close_all()
    wait_until(lambda: events == ["start", "stop"])
