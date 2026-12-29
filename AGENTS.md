# Instructions for AI agents

`nextjs-gradio` runs a real Next.js app as the frontend of Python functions, on one URL. It works with the official `gradio` package and in Hugging Face Spaces, also with ZeroGPU.

- To build or change an app that **uses** the package, read [Use the package](#use-the-package).
- To change the package itself, read [Work on this repository](#work-on-this-repository).

## Use the package

Use it if the user wants their own Next.js or React page for Python or AI functions. Don't use it if they want a normal Gradio UI: it replaces the UI of `gr.Blocks` and `gr.Interface`, and doesn't work with them.

It needs Python 3.10 or newer, Gradio 6.10 or newer (but not 7), and Node.js 20.9 or newer.

### Files

```
my-app/
├── app.py              Python functions, and the server
├── requirements.txt    nextjs-gradio, spaces, and what the functions need
├── README.md           Settings of the Space
└── frontend/           A normal Next.js project
    ├── package.json    With @gradio/client
    ├── package-lock.json
    ├── lib/gradio.ts   Calls the Python functions
    └── app/
```

If there is no Next.js project yet, create one:

```bash
npx create-next-app@latest frontend --ts --tailwind --app --no-src-dir --no-eslint --import-alias "@/*" --use-npm --disable-git --yes
npm install @gradio/client --prefix frontend
```

**`app.py`**

```python
import time
from pathlib import Path

import spaces  # Import it before torch

import gradio as gr
from nextjs_gradio import mount_nextjs

app = gr.Server()


@app.api(name="count")
@spaces.GPU(duration=30)
def count(to: int) -> str:
    """Streams: the page gets each value that is yielded."""
    if to > 20:
        raise gr.Error("The number can be at most 20.")  # The visitor sees this text
    for number in range(1, to + 1):
        time.sleep(0.2)
        yield f"{number} of {to}"


mount_nextjs(app, Path(__file__).parent / "frontend")

if __name__ == "__main__":
    app.launch()
```

**`frontend/lib/gradio.ts`**

```ts
import { Client } from "@gradio/client";

let client: ReturnType<typeof Client.connect> | undefined;

function connect() {
  client ??= Client.connect(
    process.env.NEXT_PUBLIC_GRADIO_URL ?? window.location.origin,
  ).catch((error) => {
    client = undefined; // Try again on the next call
    throw error;
  });
  return client;
}

/** Calls a Python function and returns its result. */
export async function call<T>(endpoint: string, inputs: Record<string, unknown> = {}) {
  const result = await (await connect()).predict(endpoint, inputs);
  return (result.data as T[])[0];
}

/** Calls a Python function that uses `yield`, and gives you each value. */
export async function* stream<T>(endpoint: string, inputs: Record<string, unknown> = {}) {
  const events = (await connect()).submit(endpoint, inputs, undefined, null, true);
  for await (const event of events) {
    if (event.type === "data") yield (event.data as T[])[0];
    if (event.type === "status" && event.stage === "error") {
      throw new Error(errorText(event));
    }
  }
}

export function errorText(error: unknown) {
  const { message } = (error ?? {}) as { message?: unknown };
  return typeof message === "string" && message ? message : "The request failed.";
}
```

**`frontend/app/page.tsx`**

```tsx
"use client";
import { useState } from "react";
import { errorText, stream } from "@/lib/gradio";

export default function Page() {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);

  async function run() {
    setBusy(true);
    try {
      for await (const value of stream<string>("/count", { to: 5 })) setText(value);
    } catch (error) {
      setText(`Error: ${errorText(error)}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main>
      <button disabled={busy} onClick={run}>Count</button>
      <p aria-live="polite">{text}</p>
    </main>
  );
}
```

### Sign in with Hugging Face

Only if the user wants a login. Add `hf_oauth: true` to the settings at the top of the Space's `README.md`. `nextjs-gradio` then adds `/login/huggingface` and `/logout`. Don't build these yourself, and don't use Auth.js for this.

In a Python function, a parameter with the type `gr.OAuthProfile` gets the visitor's profile. It is not an input that the page sends. Visitors who are not logged in get an error, or `None` if the type is `gr.OAuthProfile | None`:

```python
@app.api(name="members")
def members(profile: gr.OAuthProfile) -> str:
    return f"Hello {profile.username}"
```

For the page, add this route to `app.py`. It needs `import time` and `from fastapi import Request`:

```python
@app.get("/py/me")
def me(request: Request):
    """Who is logged in. Only public data: never return the access token."""
    login = request.scope.get("session", {}).get("oauth_info")
    if not login or login.get("expires_at", 0) < time.time():
        return {"user": None}
    user = login["userinfo"]
    return {"user": {"username": user["preferred_username"], "name": user["name"], "picture": user["picture"]}}
```

**`frontend/components/user.tsx`**

```tsx
"use client";
import { createContext, useCallback, useContext, useEffect, useState } from "react";

type User = { username: string; name: string; picture: string };
type Login = { user: User | null | undefined; login: () => void; waiting: boolean; blocked: boolean };
const UserContext = createContext<Login>({ user: undefined, login: () => {}, waiting: false, blocked: false });

/** `user` is undefined while loading, and null if nobody is logged in. */
export const useUser = () => useContext(UserContext);

export function UserProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>();
  const [waiting, setWaiting] = useState(false);
  const [blocked, setBlocked] = useState(false);

  const refresh = useCallback(async () => {
    const response = await fetch("/py/me", { cache: "no-store" }).catch(() => null);
    if (!response?.ok) return;
    const { user } = await response.json();
    setUser(user);
    if (user) setWaiting(false);
  }, []);

  useEffect(() => {
    void refresh();
    window.addEventListener("focus", refresh); // Also notices a logout, or a login that ran out
    return () => window.removeEventListener("focus", refresh);
  }, [refresh]);

  useEffect(() => {
    if (!waiting) return;
    const timer = setInterval(refresh, 1500); // The login happens in another tab
    const end = setTimeout(() => setWaiting(false), 300_000);
    return () => {
      clearInterval(timer);
      clearTimeout(end);
    };
  }, [waiting, refresh]);

  function login() {
    if (window.self === window.top) {
      const page = encodeURIComponent(window.location.pathname);
      window.location.href = `/login/huggingface?_target_url=${page}`;
      return;
    }
    // On huggingface.co the app is in an iframe, where the login page can't be shown.
    const tab = window.open("/login/huggingface?_target_url=/signed-in", "_blank");
    setBlocked(!tab);
    setWaiting(!!tab);
  }

  return <UserContext value={{ user, login, waiting, blocked }}>{children}</UserContext>;
}

export function UserMenu() {
  const { user, login, waiting, blocked } = useUser();
  if (user === undefined) return null;
  if (user) {
    return (
      <span>
        <img src={user.picture} alt="" width={32} height={32} /> {user.name} <a href="/logout">Log out</a>
      </span>
    );
  }
  return (
    <span>
      <button onClick={login}>{waiting ? "Finish the login in the new tab" : "Sign in with Hugging Face"}</button>
      {blocked && <a href="/" target="_blank">The new tab was blocked. Open the app in its own tab</a>}
    </span>
  );
}
```

**`frontend/app/signed-in/page.tsx`**

```tsx
"use client";
import { useEffect } from "react";

export default function Page() {
  useEffect(() => window.close(), []);
  return <p>You are logged in. You can close this tab.</p>;
}
```

In `frontend/app/layout.tsx`, put `<UserProvider>` around everything in `<body>`, with `<UserMenu />` in it. Then every page shows who is logged in, and any client component can use `useUser()`.

- The page only shows or hides things. Check the login in Python for everything that matters.
- Don't name a cookie of your own `session`. Gradio's login uses that name.
- Use Gradio 6.33 or newer. With older versions, other websites can make requests with the visitor's login.
- Browsers that block third-party cookies can lose the login on huggingface.co. It works there if the app is opened in its own tab.
- To try it on your computer, run `pip install "gradio[oauth]"` and `hf auth login`, and set the environment variable `OAUTH_CLIENT_ID` to any text. Every login is then you.

### Rules

1. **Call `@spaces.GPU` functions only from the browser**: in a `"use client"` component, when the visitor does something. Never call them from a server component, a Server Action (`"use server"`) or a route handler. Only the browser can tell ZeroGPU who the visitor is. Calls from the server count as anonymous and share one small quota.
2. **Never put a Hugging Face token in the frontend, or in server code that calls the GPU functions.** In the frontend everybody can read it, also in `NEXT_PUBLIC_` variables. In server code, all visitors use up the GPU time of the token's owner.
3. **Call Python with `@gradio/client`, not with `fetch`.** It handles the queue, streaming, errors and the visitor's GPU quota.
4. **`@app.api()` goes above `@spaces.GPU`.** Give every parameter a type hint. The keys of the inputs in the page are the names of the Python parameters.
5. **Set `duration` in `@spaces.GPU(duration=...)` as low as is safe.** It is in seconds. A visitor needs that much quota left to start a call, even if the call is faster. By default only one visitor at a time can run a function, so set `@app.api(name="...", concurrency_limit=8)` if more should.
6. **Show errors to visitors with `raise gr.Error("...")`.** They don't see the text of other errors. Don't use `launch(show_error=True)` on a public Space.
7. **Don't set `output` in the Next.js config**, neither `"export"` nor `"standalone"`.
8. **Don't add a Python route for `/`.** Next.js serves it. Other routes, such as `@app.get("/py/info")`, are fine and win over Next.js pages. Start the app with `app.launch()`, not with `uvicorn`.
9. **Don't use these paths for pages:** `/gradio_api/*`, `/monitoring/*`, `/config`, `/logout`, `/login/huggingface` and `/login/callback`.
10. **Don't use WebSockets to Next.js.** They are not passed on. For live results, use `yield` in Python.
11. **`launch(auth=...)` protects the `@app.api()` functions, not the pages and not your own routes** such as `@app.get(...)`.

### Run and check

```bash
pip install nextjs-gradio spaces
python app.py
```

`app.launch()` runs `npm ci` and `npm run build` if there is no build yet, then serves everything on http://127.0.0.1:7860. It keeps running, so start it in the background. Set `GRADIO_SERVER_PORT` for another port. Without ZeroGPU, `@spaces.GPU` does nothing, so the same code runs on any computer.

**An existing build is used as it is.** After each change in `frontend`, run `npm run build` there and restart `app.py`. For hot reload, keep `app.py` running, put `NEXT_PUBLIC_GRADIO_URL=http://127.0.0.1:7860` in `frontend/.env.development`, and run `npm run dev` in `frontend`.

Check all of these before you say that it works:

```bash
curl -f http://127.0.0.1:7860/                 # The Next.js page
curl -f http://127.0.0.1:7860/gradio_api/info  # The Python functions and their parameters
python -c "from gradio_client import Client; print(Client('http://127.0.0.1:7860').predict(to=3, api_name='/count'))"
```

Then try the page in a browser, if you can.

### Put it on a Space

**`README.md`** starts with the settings. `sdk_version` is the version of Gradio.

```
---
title: My app
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
---
```

**`requirements.txt`** needs `nextjs-gradio` and `spaces`. If you use PyTorch, pick a version from the [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu).

Ask the user before you create a Space or upload to one. Then:

```bash
hf upload <user>/<space> . --type space --exclude "frontend/node_modules/**" --exclude "frontend/.next/**"
```

Do upload `frontend/package-lock.json`. The user picks the ZeroGPU hardware in the settings of the Space. Tell them to share the `huggingface.co/spaces/<user>/<space>` link: on the `hf.space` link, all visitors count as anonymous.

### If something goes wrong

| What you see | What to do |
| --- | --- |
| `module 'gradio' has no attribute 'Server'` | Use Gradio 6.10 or newer. On a Space, that is `sdk_version`. |
| `mount_nextjs() needs a gr.Server()` | Replace `gr.Blocks` or `gr.Interface` with `gr.Server()` and `@app.api()` functions. |
| `Another route already serves GET /` | Remove the Python route for `/`. |
| `The Next.js server stopped while starting` | Read its output above the error. Remove `output` from the Next.js config. |
| A change in the frontend doesn't show up | Run `npm run build` in `frontend` and restart `app.py`. |
| A link or a login goes to `localhost` and a random port | `request.url` has the private address of Next.js. Use the `host` header. For Auth.js outside a Space, set `AUTH_URL`. |
| The build uses files from a parent folder | Set `turbopack: { root: import.meta.dirname }` in the Next.js config. |
| `/login/huggingface` gives a 404 | Add `hf_oauth: true` to the `README.md` of the Space. |
| `window is not defined` | The code ran on the server. Call Python in an event handler. Load libraries that need a browser with `dynamic(..., { ssr: false })`. |
| "Space app has reached its GPU limit" or "ZeroGPU runs limit" | The call was anonymous. See rule 1, and open the Space on huggingface.co. |

### More

- [Tutorial](docs/zerogpu-tutorial.md): a ZeroGPU Space with a chat, a chart and a 3D scene
- [Example](example): a small app with a language model
- [Chat Space](https://huggingface.co/spaces/Reubencf/nextjs-gradio/tree/main): a full app with several models, pictures and speech

## Work on this repository

- `src/nextjs_gradio/__init__.py` has `mount_nextjs()`, which wraps `app.launch()`. `_route.py` starts Next.js, restarts it after a crash, and forwards requests to it.
- It must work with every Gradio version from 6.10.0 on, without changes to Gradio.
- Run the tests with `pip install -e ".[test]"` and `pytest`. They need Node.js, but use a small fake Next.js server. If you change how Next.js is built or started, or how requests are forwarded, also run `REAL_NEXTJS=1 pytest tests/test_real_nextjs.py`.
- If you change how the package behaves, update `README.md`, `docs/zerogpu-tutorial.md` and this file.
- A tag such as `v0.1.2` publishes that version to PyPI, and it can't be undone. Only push one if the user asks for a release. `__version__` must have the same number.
