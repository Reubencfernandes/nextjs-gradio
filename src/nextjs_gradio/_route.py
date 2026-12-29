"""Starts the Next.js server and forwards requests to it."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import TYPE_CHECKING

import h11  # Installed by uvicorn and httpx
from starlette._utils import get_route_path
from starlette.datastructures import Headers
from starlette.requests import ClientDisconnect, Request
from starlette.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from starlette.routing import BaseRoute, Match, NoMatchFound

if TYPE_CHECKING:
    from gradio.routes import App
    from starlette.types import Receive, Scope, Send

HOST = "127.0.0.1"
STARTUP_TIMEOUT = 60
MAX_RESTART_DELAY = 60
FREEZE_TIMEOUT = 30  # Seconds without a reaction until Next.js is restarted
WATCHDOG = Path(__file__).with_name("watchdog.cjs")

# Shown instead of a page while Next.js restarts. It reloads itself.
UNAVAILABLE_PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<meta name="color-scheme" content="light dark">
<meta http-equiv="refresh" content="3">
<title>Restarting</title>
<body style="font-family: system-ui; text-align: center; padding: 20vh 1rem">
<h1>This page is restarting</h1>
<p>It will reload by itself in a few seconds.</p>
</body>
</html>
"""

# Requests that stay with Gradio. Next.js gets everything else, including paths
# of Gradio's own UI such as / and /favicon.ico.
GRADIO_PREFIXES = ("/gradio_api/", "/monitoring/")
GRADIO_PATHS = ("/config/", "/logout/", "/login/huggingface/", "/login/callback/")

# These describe one connection, so a proxy must not pass them on (RFC 9110).
# The Python server also sets its own Date.
CONNECTION_HEADERS = frozenset(
    {
        b"connection",
        b"date",
        b"keep-alive",
        b"proxy-connection",
        b"te",
        b"trailer",
        b"transfer-encoding",
        b"upgrade",
    }
)


class NextjsRoute(BaseRoute):
    """
    Starts the Next.js production server and forwards requests to it.

    It has to sit after the user's own routes, which win over Next.js, and before
    Gradio's, because Gradio also has a page at `/`.
    """

    def __init__(self, app: App, project_dir: str | Path):
        self.app = app
        self.project_dir = Path(project_dir).resolve()
        if not (self.project_dir / "package.json").is_file():
            raise ValueError(
                f"No package.json in {self.project_dir}. Pass the folder of the "
                "Next.js project, not the folder of its build."
            )
        self.process: subprocess.Popen | None = None
        self.port: int | None = None
        self._lock = threading.Lock()  # For changes of self.process

    # Startup and shutdown

    def attach(self) -> None:
        """Puts this route after all the routes that the app has so far."""
        routes = self.app.router.routes
        if self in routes:
            routes.remove(self)
        self._remove_default_docs()
        homepage = {
            "type": "http",
            "method": "GET",
            "path": "/",
            "root_path": "",
            "headers": [],
        }
        if any(route.matches(homepage)[0] is Match.FULL for route in routes):
            raise ValueError(
                "Another route already serves GET /, so the Next.js app would never "
                "be shown. Remove that route or the mount_nextjs() call."
            )
        routes.append(self)

    def _remove_default_docs(self) -> None:
        """
        Removes the API docs that FastAPI adds by itself. They list the user's own routes
        for everybody, also with a login, and hide Next.js pages such as /docs. Docs that
        the user moved to another path stay.
        """
        app = self.app
        paths = {
            path
            for path, default in ((app.docs_url, "/docs"), (app.redoc_url, "/redoc"))
            if path == default
        }
        if "/docs" in paths:
            paths.add(app.swagger_ui_oauth2_redirect_url)
        if {app.docs_url, app.redoc_url} <= {"/docs", "/redoc", None}:
            if app.openapi_url == "/openapi.json":
                paths.add(app.openapi_url)
        app.router.routes[:] = [
            route
            for route in app.router.routes
            if getattr(route, "path", None) not in paths
            or route.endpoint.__module__ != "fastapi.applications"
        ]

    def start(self, quiet: bool = False) -> None:
        """Builds the project if it has no build yet, and starts Next.js."""
        self.stop()  # An earlier launch() may have failed after this point.
        node = os.environ.get("GRADIO_NODE_PATH") or shutil.which("node")
        if not node:
            raise RuntimeError("mount_nextjs() needs Node.js, which was not found.")
        script = self._find_next(node)
        if script is None:
            locked = (self.project_dir / "package-lock.json").is_file()
            # Next.js builds need dev dependencies such as TypeScript, and npm
            # leaves them out if NODE_ENV is "production".
            self._npm("ci" if locked else "install", "--include=dev", "--no-audit")
            script = self._find_next(node)
            if script is None:
                raise RuntimeError(
                    f"{self.project_dir / 'package.json'} doesn't depend on next."
                )
        if not self._is_built():
            self._npm("run", "build")
        elif not quiet:
            print(
                "* Using the existing Next.js build. After changes, run "
                f"`npm run build` in {self.project_dir}"
            )

        self.process = process = self._start_process(node, script)
        atexit.register(self.stop)
        self._wait_until_ready()
        threading.Thread(
            target=self._keep_running, args=(process, node, script), daemon=True
        ).start()

    def _is_built(self) -> bool:
        # A build that failed can have a BUILD_ID, but not the other file.
        files = ("BUILD_ID", "prerender-manifest.json")
        return all((self.project_dir / ".next" / file).is_file() for file in files)

    def _environment(self) -> dict[str, str]:
        """
        Next.js only knows its private address. Auth.js would tell Hugging Face, Google and
        so on to send visitors back to that one, so give it the address of the Space.
        """
        env = dict(os.environ)
        host = env.get("SPACE_HOST", "").split(",")[0].strip()
        names = ("AUTH_URL", "NEXTAUTH_URL")
        if not host or any(name in env for name in names):
            return env
        # Variables win over the .env files of the project, so don't hide a value there.
        for file in (".env", ".env.local", ".env.production", ".env.production.local"):
            path = self.project_dir / file
            if path.is_file() and re.search(
                rf"^\s*(export\s+)?({'|'.join(names)})\s*=",
                path.read_text(encoding="utf-8", errors="replace"),
                re.MULTILINE,
            ):
                return env
        # Auth.js 5 reads both names, and version 4 only this one.
        return env | {"NEXTAUTH_URL": f"https://{host}"}

    def _start_process(self, node: str, script: str) -> subprocess.Popen:
        with contextlib.closing(socket.socket()) as sock:
            sock.bind((HOST, 0))
            self.port = sock.getsockname()[1]
        return subprocess.Popen(
            [node, "--require", str(WATCHDOG), script, "start"]
            + ["--hostname", HOST, "--port", str(self.port)],
            cwd=self.project_dir,
            env=self._environment()
            | {
                "NEXTJS_GRADIO_PARENT": str(os.getpid()),
                "NEXTJS_GRADIO_FREEZE_TIMEOUT": str(FREEZE_TIMEOUT),
            },
        )

    def _keep_running(self, process: subprocess.Popen, node: str, script: str) -> None:
        """Restarts Next.js if it crashes, or if the watchdog ended it."""
        delay = 1
        while True:
            started = time.monotonic()
            code = process.wait()
            if self.process is not process:
                return  # stop() ended it
            if time.monotonic() - started > MAX_RESTART_DELAY:
                delay = 1
            print(f"* Next.js stopped with exit code {code}. Restarting in {delay}s.")
            time.sleep(delay)
            delay = min(delay * 2, MAX_RESTART_DELAY)
            with self._lock:
                if self.process is not process:
                    return
                self.process = process = self._start_process(node, script)

    def _find_next(self, node: str) -> str | None:
        """Asks Node, so that hoisted and linked packages are found too."""
        result = subprocess.run(
            [node, "-p", "require.resolve('next/dist/bin/next')"],
            cwd=self.project_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    def _npm(self, *args: str) -> None:
        npm = shutil.which("npm")
        command = f"npm {' '.join(args)}"
        if npm is None:
            raise RuntimeError(f"Can't run `{command}`: npm was not found.")
        print(f"* Running `{command}` in {self.project_dir}")
        if subprocess.run([npm, *args], cwd=self.project_dir, check=False).returncode:
            raise RuntimeError(f"`{command}` failed in {self.project_dir}. See above.")

    def _wait_until_ready(self) -> None:
        assert self.process and self.port  # noqa: S101
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    "The Next.js server stopped while starting. See its output above. "
                    "If the Next.js config has an `output` option, remove it."
                )
            with contextlib.suppress(OSError):
                socket.create_connection((HOST, self.port), timeout=1).close()
                return
            time.sleep(0.05)
        self.stop()
        raise RuntimeError(f"Next.js did not start within {STARTUP_TIMEOUT} seconds.")

    def stop(self) -> None:
        atexit.unregister(self.stop)
        with self._lock:
            process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()

    def lifespan(
        self, user_lifespan: Callable[[App], AbstractAsyncContextManager] | None
    ) -> Callable[[App], AbstractAsyncContextManager]:
        """Stops Next.js when the Python server stops."""

        @contextlib.asynccontextmanager
        async def _lifespan(app: App):
            user = user_lifespan(app) if user_lifespan else contextlib.nullcontext()
            try:
                async with user as state:
                    yield state
            finally:
                self.stop()

        return _lifespan

    # Requests

    def _is_for_gradio(self, scope: Scope) -> bool:
        path = f"{get_route_path(scope).rstrip('/')}/"
        if path.startswith(GRADIO_PREFIXES) or path in GRADIO_PATHS:
            return True
        # The login of launch(auth=...). A Next.js page can also be at /login, and
        # its Server Actions are POST requests to the page.
        return (
            path == "/login/"
            and scope["method"] == "POST"
            and self.app.auth is not None
            and "next-action" not in Headers(scope=scope)
        )

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        if scope["type"] != "http" or self._is_for_gradio(scope):
            return Match.NONE, {}
        return Match.FULL, {}

    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        request = Request(scope, receive)
        # One connection per request. They are cheap on localhost, and Node can't close
        # one that is about to be used again. It is a plain socket, because asyncio's
        # streams drop an answer that has arrived if sending fails after that.
        with socket.socket() as sock:
            sock.setblocking(False)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            await self._forward(request, sock, send)

    async def _forward(self, request: Request, sock: socket.socket, send: Send) -> None:
        scope, receive = request.scope, request.receive
        loop = asyncio.get_running_loop()
        connection = h11.Connection(h11.CLIENT, max_incomplete_event_size=2**20)
        sending = None
        answered = False
        port = self.port  # A restart changes it
        try:
            await loop.sock_connect(sock, (HOST, port))
            head = connection.send(self._request_head(request))
            await loop.sock_sendall(sock, head or b"")
            # In the background, because Next.js can start to answer, and expect
            # the answer to be read, before it has read the whole body.
            sending = asyncio.create_task(_send_body(connection, sock, request))

            head = await _next_event(connection, sock)
            while isinstance(head, h11.InformationalResponse):
                head = await _next_event(connection, sock)
            if not isinstance(head, h11.Response):
                raise ConnectionError("the connection was closed")

            async def receive_after_body():
                # The response only waits for a disconnect. Until the body is
                # sent, it must not take parts of it.
                await asyncio.wait([sending])
                return await receive()

            response = StreamingResponse(
                _read_body(connection, sock), status_code=head.status_code
            )
            response.raw_headers = [
                (name, _public_location(value, port) if name == b"location" else value)
                for name, value in head.headers
                if name not in CONNECTION_HEADERS
            ]
            answered = True
            await response(scope, receive_after_body, send)
        except (OSError, h11.ProtocolError) as err:
            # If the answer has started already, the server has to cut it off, so
            # that the visitor doesn't take it for a complete one.
            if answered:
                raise
            if sending is not None:
                sending.cancel()
            if await request.is_disconnected():
                return
            print(f"Next.js did not answer {request.url.path}: {err!r}")
            if request.method == "GET" and "text/html" in request.headers.get(
                "accept", ""
            ):
                response = HTMLResponse(UNAVAILABLE_PAGE, status_code=502)
            else:
                response = PlainTextResponse("Next.js did not answer.", status_code=502)
            await response(scope, receive, send)
        finally:
            if sending is not None:
                sending.cancel()
                await asyncio.wait([sending])  # The socket is closed after this

    def _request_head(self, request: Request) -> h11.Request:
        scope = request.scope
        chunked = "transfer-encoding" in request.headers
        headers = [
            (name, value)
            for name, value in scope["headers"]
            if name not in CONNECTION_HEADERS
            and not (chunked and name == b"content-length")
        ]
        headers.append((b"connection", b"close"))
        if chunked:
            headers.append((b"transfer-encoding", b"chunked"))
        # Next.js would otherwise see this proxy as the visitor.
        if "x-forwarded-proto" not in request.headers:
            headers.append((b"x-forwarded-proto", scope["scheme"].encode()))
        if "x-forwarded-for" not in request.headers and request.client:
            headers.append((b"x-forwarded-for", request.client.host.encode()))
        target = scope["raw_path"]
        if scope["query_string"]:
            target += b"?" + scope["query_string"]
        return h11.Request(method=scope["method"], target=target, headers=headers)

    def url_path_for(self, name: str, /, **path_params):
        raise NoMatchFound(name, path_params)


def _public_location(location: bytes, port: int | None) -> bytes:
    """
    In a route handler, `new URL("/login", request.url)` has the private address of
    Next.js. The visitor can't open that, so keep only the path.
    """
    private = rb"https?://(?:localhost|127\.0\.0\.1):%d(?=[/?#]|$)" % (port or 0)
    match = re.match(private, location, re.IGNORECASE)
    if match is None:
        return location
    # Browsers take //example.com for another website.
    return b"/" + location[match.end() :].lstrip(b"/\\")


async def _send_body(
    connection: h11.Connection, sock: socket.socket, request: Request
) -> None:
    loop = asyncio.get_running_loop()
    try:
        async for chunk in request.stream():
            await loop.sock_sendall(sock, connection.send(h11.Data(data=chunk)) or b"")
        await loop.sock_sendall(sock, connection.send(h11.EndOfMessage()) or b"")
    except ClientDisconnect:
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)  # Also ends the wait for an answer
    except OSError:
        # Next.js can answer and close without reading everything, e.g. if the
        # body is too large. The answer still counts.
        pass


async def _next_event(connection: h11.Connection, sock: socket.socket):
    loop = asyncio.get_running_loop()
    while (event := connection.next_event()) is h11.NEED_DATA:
        connection.receive_data(await loop.sock_recv(sock, 2**16))
    return event


async def _read_body(
    connection: h11.Connection, sock: socket.socket
) -> AsyncIterator[bytes]:
    while isinstance(event := await _next_event(connection, sock), h11.Data):
        yield bytes(event.data)
