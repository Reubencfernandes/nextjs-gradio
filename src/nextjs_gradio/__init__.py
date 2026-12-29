"""Runs a Next.js app and a Gradio API on one URL, also in a ZeroGPU Space."""

from __future__ import annotations

import functools
import inspect
import os
from pathlib import Path

import gradio as gr

from nextjs_gradio._route import NextjsRoute

__all__ = ["mount_nextjs"]
__version__ = "0.1.3"


def mount_nextjs(app: gr.Server, project_dir: str | Path) -> None:
    """
    Shows a Next.js app at the root URL of a `gr.Server`, in place of Gradio's own UI.

    `app.launch()` then starts the real Next.js production server next to the Python
    server and forwards page requests to it. Server components, route handlers, Server
    Actions and streaming all work. If the project has no build yet, `launch()` first runs
    `npm ci` and `npm run build`. An existing build is used as it is.

    In the browser, call the Python functions with `@gradio/client`. That keeps queueing
    and streaming, and on ZeroGPU it charges the GPU time to the visitor's quota.

    In a Space with `hf_oauth: true`, visitors can sign in at /login/huggingface.

    Args:
        app: The server. Routes that you add to it win over pages of the Next.js app.
        project_dir: The folder of the Next.js project, which contains its package.json.
    """
    if not isinstance(app, gr.Server):
        raise TypeError(
            f"mount_nextjs() needs a gr.Server(), not {type(app).__name__}. gr.Blocks and "
            "gr.Interface have their own UI."
        )
    if "nextjs_route" in vars(app):
        raise ValueError("This server already has a Next.js app.")
    route = NextjsRoute(app, project_dir)
    route.attach()
    launch = app.launch

    @functools.wraps(launch)
    def launch_with_nextjs(*args, **kwargs):
        # Move Next.js after routes that were added since mount_nextjs(). If the server has
        # blocks, an earlier launch() already added Gradio's routes.
        if getattr(app, "blocks", None) is None:
            route.attach()
        _add_hugging_face_login(app)
        app_kwargs = dict(kwargs.get("app_kwargs") or {})
        app_kwargs["lifespan"] = route.lifespan(app_kwargs.get("lifespan"))
        kwargs["app_kwargs"] = app_kwargs
        # Next.js renders the pages, so Gradio's own Node server has no use.
        kwargs["ssr_mode"] = False
        # Otherwise launch() fails if the homepage takes more than 3 seconds, or has an
        # error. Gradio checks separately that the Python server can be reached.
        if "_frontend" in inspect.signature(launch).parameters:
            kwargs["_frontend"] = False
        route.start(quiet=kwargs.get("quiet", False))
        try:
            return launch(*args, **kwargs)
        except BaseException:
            route.stop()
            raise

    app.nextjs_route = route
    app.launch = launch_with_nextjs


def _add_hugging_face_login(app: gr.Server) -> None:
    """
    Adds /login/huggingface, /login/callback and /logout if the Space has `hf_oauth: true`.

    Gradio only does this for apps with a gr.LoginButton, which a gr.Server can't have.
    """
    if not os.getenv("OAUTH_CLIENT_ID"):
        return
    if any(getattr(r, "path", "") == "/login/huggingface" for r in app.router.routes):
        return  # The user added them, or launch() was called before
    try:
        from gradio.oauth import attach_oauth

        attach_oauth(app)
    except ImportError as err:
        # Spaces with the Gradio SDK have what is missing here. Others may use the
        # client ID for a login of their own, so the app must still start.
        print(f"* No login at /login/huggingface: {err}")
