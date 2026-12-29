"""Runs the real Next.js. This needs a minute and the internet, so set REAL_NEXTJS=1 for it."""

import os
import shutil
from pathlib import Path

import gradio as gr
import httpx
import pytest
from gradio_client import Client

from nextjs_gradio import mount_nextjs

pytestmark = pytest.mark.skipif(
    os.getenv("REAL_NEXTJS") != "1", reason="needs REAL_NEXTJS=1"
)

EXAMPLE = Path(__file__).parent.parent / "example" / "frontend"
FILES = {
    "app/layout.jsx": "export default ({ children }) => <html><body>{children}</body></html>;",
    "app/page.jsx": "export default () => <h1>Home</h1>;",
    "app/docs/page.jsx": "export default () => <h1>My docs</h1>;",
    "app/go/route.js": """
        export const GET = (request) => Response.redirect(new URL("/docs?a=1", request.url));
    """,
    "app/broken/page.jsx": """
        export default () => { throw new Error("This page is broken"); };
    """,
    "proxy.js": """
        import { NextResponse } from "next/server";
        export const proxy = (request) => NextResponse.redirect(new URL("/docs", request.url));
        export const config = { matcher: "/private" };
    """,
}


def test_real_nextjs(tmp_path):
    project = tmp_path / "frontend"
    project.mkdir()
    for name in ("package.json", "package-lock.json", "next.config.js"):
        shutil.copy(EXAMPLE / name, project)
    for name, text in FILES.items():
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text(text)
    server = gr.Server()
    server.api(name="double")(double)
    mount_nextjs(server, project)

    with pytest.raises(RuntimeError, match="`npm run build` failed"):
        server.launch(prevent_thread_lock=True, quiet=True)
    # The failed build must not be used once the page is repaired.
    shutil.rmtree(project / "app" / "broken")
    try:
        _, url, _ = server.launch(prevent_thread_lock=True, quiet=True)
        url = url.rstrip("/")
        assert "Home" in httpx.get(url).text
        assert "My docs" in httpx.get(url + "/docs").text
        assert httpx.get(url + "/go").headers["location"] == "/docs?a=1"
        assert httpx.get(url + "/private").headers["location"] == "/docs"
        assert Client(url, verbose=False).predict(4, api_name="/double") == 8
    finally:
        gr.close_all()


def double(number: int) -> int:
    return number * 2
