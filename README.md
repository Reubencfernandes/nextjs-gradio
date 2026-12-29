# nextjs-gradio

Use a real Next.js app as the frontend of your Python functions, on one URL. It also works in a Hugging Face Space with ZeroGPU.

```python
import spaces
import gradio as gr
from nextjs_gradio import mount_nextjs

app = gr.Server()

@app.api(name="generate")
@spaces.GPU
def generate(prompt: str) -> str:
    return my_model(prompt)

mount_nextjs(app, "frontend")  # The folder with the package.json
app.launch()
```

It works with the official `gradio` package, version 6.33 or newer, and needs Node.js 20.9 or newer. There is a small [example](https://github.com/Reubencfernandes/nextjs-gradio/tree/main/example), and a [chat app on ZeroGPU](https://huggingface.co/spaces/Reubencf/nextjs-gradio) that uses this package.

**New to this?** The [tutorial](https://github.com/Reubencfernandes/nextjs-gradio/blob/main/docs/zerogpu-tutorial.md) builds a ZeroGPU Space with a chat, a chart and a 3D scene, step by step.

## Use it with an AI agent

[AGENTS.md](https://github.com/Reubencfernandes/nextjs-gradio/blob/main/AGENTS.md) has instructions for AI coding agents such as Claude Code, Codex or Cursor: working code, the rules for ZeroGPU, and how to check the result. Paste this into your agent, and change the last line:

```
Read https://raw.githubusercontent.com/Reubencfernandes/nextjs-gradio/main/AGENTS.md
and follow "Use the package". Build this with nextjs-gradio:
a page where visitors type a prompt and see the answer appear word by word.
```

## How it works

```
Browser ──> Gradio's Python server (one URL)
              ├─ /gradio_api/...  ──> your Python functions ──> GPU
              └─ everything else  ──> Next.js server, on a private port
```

`app.launch()` runs `npm ci` and `npm run build` if there is no build yet, and starts the Next.js production server next to the Python server. Python answers the API calls and forwards all other requests to Next.js. It is not a static export, so server components, route handlers, Server Actions and streaming work. If Next.js crashes, or doesn't react for 30 seconds, it is started again.

## Call Python from the page

Run `npm install @gradio/client` in `frontend`. Then, in a client component:

```js
import { Client } from "@gradio/client";

const app = await Client.connect(window.location.origin);
const result = await app.predict("/generate", { prompt: "Hello" });
console.log(result.data[0]);
```

If the Python function uses `yield`, you can show each value as it arrives:

```js
const events = app.submit("/generate", { prompt: "Hello" }, undefined, null, true);
for await (const event of events) {
  if (event.type === "data") console.log(event.data[0]);
  if (event.type === "status" && event.stage === "error") throw new Error(event.message);
}
```

Call GPU functions from the browser, not from a server component or a Server Action. On ZeroGPU each visitor has their own quota, and only the Gradio client in the browser can tell who the visitor is.

## Sign in with Hugging Face

Add `hf_oauth: true` to the settings at the top of your Space's `README.md`. Visitors can then sign in at `/login/huggingface` and sign out at `/logout`. A Python function gets their profile if it asks for it:

```python
@app.api(name="members")
def members(profile: gr.OAuthProfile) -> str:
    return f"Hello {profile.username}"
```

[AGENTS.md](https://github.com/Reubencfernandes/nextjs-gradio/blob/main/AGENTS.md#sign-in-with-hugging-face) has a login button that also works inside the huggingface.co page, and shows the visitor's name on every page. Use Gradio 6.33 or newer for apps with a login.

## Put it on a ZeroGPU Space

1. Create a Space with the **Gradio** SDK and **ZeroGPU** hardware.
2. Add `nextjs-gradio` and `spaces` to `requirements.txt`, and set `sdk_version` in the Space's `README.md` to 6.33.0 or newer.
3. Upload your folder without `frontend/node_modules` and `frontend/.next`. Do upload `frontend/package-lock.json`.

The Space builds the frontend each time it starts. Share the `huggingface.co/spaces/...` link: on the direct `hf.space` link, every visitor counts as anonymous and gets only a small quota.

## Good to know

- **After you change the frontend**, run `npm run build` in it and restart Python. An existing build is used as it is.
- **For hot reload**, keep Python running, start `npm run dev` in `frontend`, and connect the client to `http://127.0.0.1:7860` instead of `window.location.origin`.
- **Your Python routes win over Next.js pages.** You can add them with `@app.get(...)`, but not for `/`.
- **Gradio keeps some paths**: `/gradio_api/*`, `/monitoring/*`, `/config`, `/logout`, `/login/huggingface` and `/login/callback`.
- **`launch(auth=...)` protects the `@app.api()` functions**, not the pages and not your own `@app.get(...)` routes. Protect pages in Next.js.
- **If the build uses files from a parent folder**, there is another lockfile above your project. Set `turbopack: { root: import.meta.dirname }` in the Next.js config.
- **Don't set `output`** in the Next.js config. `next start` needs the normal build.
- **Only one visitor at a time can run a function**, which is Gradio's default. Others wait. For more at once, use `@app.api(name="generate", concurrency_limit=8)`.
- **Start the app with `app.launch()`**, not with `uvicorn app:app`. Only `launch()` starts Next.js.
- **FastAPI's `/docs`, `/redoc` and `/openapi.json` are off.** If you want them, use other paths: `gr.Server(docs_url="/py/docs", openapi_url="/py/openapi.json")`.
- **`request.url` in Next.js has a private address.** Redirects to it are corrected. For links to your app, use the `host` header. For Auth.js, `NEXTAUTH_URL` is set on a Space. Anywhere else, set `AUTH_URL` to your public address.

## Tests

```bash
pip install -e ".[test]"
pytest
REAL_NEXTJS=1 pytest tests/test_real_nextjs.py  # With the real Next.js
```
