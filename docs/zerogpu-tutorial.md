# Tutorial: Next.js in a ZeroGPU Space

In this tutorial you build a Next.js app with a chat, a chart and a 3D scene. All three get their data from Python functions that run on a GPU, and everything lives in one Hugging Face Space.

The Space runs two servers in one container:

```
browser ──> Gradio server (Python, port 7860)
              ├── /gradio_api/*   your GPU functions, with queueing and streaming
              ├── your own Python routes
              └── everything else ──> Next.js server (Node.js, internal port)
```

`mount_nextjs(app, "frontend")` sets this up. It runs the real Next.js server, not a static export, so server components, route handlers, Server Actions and middleware work. Your page is not put in an iframe.

**You need**

- Python 3.10 or later and Node.js 20.9 or later on your computer. Spaces already have both.
- A Hugging Face account that can create ZeroGPU Spaces, such as a PRO account. The same code also runs on a free CPU Space, and on your computer without a GPU.

## Step 1: Create the project

Make a folder for your Space, with a Next.js project in it:

```bash
mkdir my-space
cd my-space
npx create-next-app@latest frontend --ts --tailwind --app --no-src-dir --no-eslint --import-alias "@/*" --use-npm --disable-git --yes
cd frontend
npx shadcn@latest init -d
npx shadcn@latest add button card chart
npm install @gradio/client three @react-three/fiber @react-three/drei
npm install -D @types/three
cd ..
```

This adds Tailwind CSS, shadcn/ui, Recharts (which the shadcn `chart` component uses) and three.js. You only need `@gradio/client` to call your Python functions. Leave out the rest if you don't use it.

## Step 2: Write the Python server

**`app.py`**

```python
import time
from pathlib import Path
from threading import Thread

import spaces  # Import it before torch
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

import gradio as gr
from nextjs_gradio import mount_nextjs

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
# On ZeroGPU this is "cuda", and @spaces.GPU attaches a GPU during each call.
# Anywhere else @spaces.GPU does nothing, so the same code also runs on a CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL).to(DEVICE)

app = gr.Server()


@app.api(name="generate")
@spaces.GPU(duration=30)
def generate(prompt: str) -> str:
    """Streams the reply: each value is the text so far."""
    if len(prompt) > 4000:
        raise gr.Error("The prompt can have at most 4000 characters.")
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(DEVICE)
    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=60
    )
    errors = []

    def run_model():
        try:
            model.generate(**inputs, streamer=streamer, max_new_tokens=256)
        except Exception as error:
            errors.append(error)
            streamer.end()  # Otherwise the loop below keeps waiting

    Thread(target=run_model).start()
    reply = ""
    for token in streamer:
        reply += token
        yield reply
    if errors:
        raise gr.Error(f"The model failed: {errors[0]}")


@app.api(name="benchmark")
@spaces.GPU(duration=15)
def benchmark() -> list:
    """Times matrix multiplications, for the chart."""
    results = []
    for size in (256, 512, 1024, 2048):
        a = torch.randn(size, size, device=DEVICE)
        (a @ a).sum().item()  # The first run is slower, so don't count it
        start = time.perf_counter()
        (a @ a).sum().item()  # .item() waits until the GPU is done
        results.append({"size": size, "ms": round((time.perf_counter() - start) * 1000, 2)})
    return results


@app.api(name="terrain")
@spaces.GPU(duration=10)
def terrain(seed: int) -> dict:
    """Makes a height map, for the 3D scene."""
    torch.manual_seed(seed)
    size = 96
    heights = torch.zeros(1, 1, size, size, device=DEVICE)
    for octave in range(5):
        noise = torch.randn(1, 1, 3 * 2**octave, 3 * 2**octave, device=DEVICE)
        heights += torch.nn.functional.interpolate(
            noise, size=(size, size), mode="bicubic", align_corners=True
        ) / 2.2**octave
    heights /= heights.abs().max()
    return {"size": size, "heights": heights.flatten().cpu().tolist()}


mount_nextjs(app, Path(__file__).parent / "frontend")

if __name__ == "__main__":
    app.launch()
```

- `@app.api()` makes a function callable from the browser. Its parameters need type hints. A function that uses `yield` streams.
- `@spaces.GPU` goes below `@app.api()`. `duration` is the longest time in seconds that a call may take. A visitor needs at least that much quota left to start a call, so keep it low.
- `raise gr.Error("...")` shows your message to the visitor. So do ZeroGPU's own errors, such as a used-up quota or a call that took too long. For all other errors, the visitor only sees that the request failed, and the Space's log has the details. While you develop, `app.launch(show_error=True)` shows every error on the page. Don't use it on a public Space, because error texts can contain things that visitors shouldn't see.

## Step 3: Call Python from the page

Put the connection in one place:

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

**Call GPU functions from the browser, as here, and not from a server component, route handler or Server Action.** On ZeroGPU each visitor has their own GPU quota. The Gradio client in the browser identifies the visitor. The Next.js server can't.

Now the chat. It is a client component, because it reacts to clicks:

**`frontend/components/chat.tsx`**

```tsx
"use client";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { errorText, stream } from "@/lib/gradio";

export function Chat() {
  const [prompt, setPrompt] = useState("What is the capital of France?");
  const [reply, setReply] = useState("");
  const [busy, setBusy] = useState(false);

  async function send() {
    setBusy(true);
    setReply("");
    try {
      for await (const text of stream<string>("/generate", { prompt })) setReply(text);
    } catch (error) {
      setReply(`Error: ${errorText(error)}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex flex-col gap-3">
      <textarea aria-label="Prompt" className="rounded-md border p-2" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
      <Button className="self-start" disabled={busy} onClick={send}>Send</Button>
      <p id="reply" aria-live="polite" className="min-h-12 whitespace-pre-wrap">{reply || (busy ? "Waiting for the GPU…" : "")}</p>
    </div>
  );
}
```

## Step 4: Add a chart and a 3D scene

The chart shows the numbers that `benchmark()` returns:

**`frontend/components/benchmark.tsx`**

```tsx
"use client";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, LabelList, XAxis, YAxis } from "recharts";
import { Button } from "@/components/ui/button";
import { ChartContainer } from "@/components/ui/chart";
import { call, errorText } from "@/lib/gradio";

type Result = { size: number; ms: number };
const config = { ms: { label: "Milliseconds", theme: { light: "#257de0", dark: "#338ced" } } };

export function Benchmark() {
  const [data, setData] = useState<Result[]>([]);
  const [status, setStatus] = useState("");

  async function run() {
    setStatus("Measuring…");
    try {
      setData(await call<Result[]>("/benchmark"));
      setStatus("Milliseconds by matrix size");
    } catch (error) {
      setStatus(`Error: ${errorText(error)}`);
    }
  }

  return (
    <div className="flex flex-col gap-3">
      <Button className="self-start" onClick={run}>Run benchmark</Button>
      <p id="benchmark" className="text-sm">{status}</p>
      {data.length > 0 && (
        <ChartContainer config={config} className="h-56 w-full">
          <BarChart accessibilityLayer data={data} margin={{ top: 20 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="size" tickLine={false} axisLine={false} />
            <YAxis tickLine={false} axisLine={false} width={40} />
            <Bar dataKey="ms" fill="var(--color-ms)" barSize={24} radius={[4, 4, 0, 0]}>
              <LabelList dataKey="ms" position="top" className="fill-foreground" />
            </Bar>
          </BarChart>
        </ChartContainer>
      )}
    </div>
  );
}
```

The 3D scene turns the height map from `terrain()` into a three.js mesh:

**`frontend/components/scene.tsx`**

```tsx
"use client";
import { OrbitControls } from "@react-three/drei";
import { Canvas } from "@react-three/fiber";
import { useMemo, useState } from "react";
import * as THREE from "three";
import { Button } from "@/components/ui/button";
import { call, errorText } from "@/lib/gradio";

type Terrain = { size: number; heights: number[] };

function Land({ size, heights }: Terrain) {
  const geometry = useMemo(() => {
    const plane = new THREE.PlaneGeometry(4, 4, size - 1, size - 1);
    heights.forEach((height, i) => plane.attributes.position.setZ(i, height * 0.8));
    plane.computeVertexNormals();
    return plane;
  }, [size, heights]);
  return (
    <mesh geometry={geometry} rotation-x={-Math.PI / 2}>
      <meshStandardMaterial color="#519ced" side={THREE.DoubleSide} />
    </mesh>
  );
}

export default function Scene() {
  const [terrain, setTerrain] = useState<Terrain>();
  const [status, setStatus] = useState("");

  async function run() {
    setStatus("Generating…");
    try {
      const result = await call<Terrain>("/terrain", { seed: Math.floor(Math.random() * 1000) });
      setTerrain(result);
      setStatus(`${result.heights.length} points`);
    } catch (error) {
      setStatus(`Error: ${errorText(error)}`);
    }
  }

  return (
    <div className="flex flex-col gap-3">
      <Button className="self-start" onClick={run}>Generate terrain</Button>
      <p id="terrain" className="text-sm">{status}</p>
      <div className="h-80 rounded-md bg-muted">
        <Canvas camera={{ position: [3, 2.5, 3], fov: 50 }}>
          <ambientLight intensity={0.6} />
          <directionalLight position={[4, 6, 3]} intensity={2.5} />
          {terrain && <Land {...terrain} />}
          <OrbitControls />
        </Canvas>
      </div>
    </div>
  );
}
```

three.js needs a browser, so load the scene with `ssr: false`. Next.js allows that only in a client component:

**`frontend/components/scene-loader.tsx`**

```tsx
"use client";
import dynamic from "next/dynamic";

export const SceneLoader = dynamic(() => import("./scene"), {
  ssr: false,
  loading: () => <p>Loading 3D…</p>,
});
```

Then put everything on the page:

**`frontend/app/page.tsx`**

```tsx
import { Benchmark } from "@/components/benchmark";
import { Chat } from "@/components/chat";
import { SceneLoader } from "@/components/scene-loader";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

// Render on the server for every request, instead of once at build time.
export const dynamic = "force-dynamic";

export default function Page() {
  return (
    <main className="mx-auto flex w-full max-w-3xl flex-col gap-6 p-6">
      <h1 className="text-2xl font-semibold">Next.js on ZeroGPU</h1>
      <p className="text-sm">Rendered on the server at {new Date().toISOString()}</p>
      <Card>
        <CardHeader><CardTitle>Chat</CardTitle></CardHeader>
        <CardContent><Chat /></CardContent>
      </Card>
      <Card>
        <CardHeader><CardTitle>Benchmark</CardTitle></CardHeader>
        <CardContent><Benchmark /></CardContent>
      </Card>
      <Card>
        <CardHeader><CardTitle>3D terrain</CardTitle></CardHeader>
        <CardContent><SceneLoader /></CardContent>
      </Card>
    </main>
  );
}
```

Finally, replace the layout. shadcn/ui expects the font in a variable called `--font-sans`, but the file from `create-next-app` uses another name, and the page would fall back to the browser's default font:

**`frontend/app/layout.tsx`**

```tsx
import type { Metadata } from "next";
import { Geist } from "next/font/google";
import "./globals.css";

const sans = Geist({ variable: "--font-sans", subsets: ["latin"] });

export const metadata: Metadata = { title: "Next.js on ZeroGPU" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${sans.variable} antialiased`}>
      <body className="min-h-screen font-sans">{children}</body>
    </html>
  );
}
```

Errors from Python functions already appear next to the button that called them. For errors in the page itself, for example if a browser has no WebGL for the 3D scene, add an error page:

**`frontend/app/error.tsx`**

```tsx
"use client";
import { Button } from "@/components/ui/button";

export default function ErrorPage() {
  return (
    <main className="mx-auto flex max-w-3xl flex-col items-start gap-3 p-6">
      <h1 className="text-2xl font-semibold">Something went wrong</h1>
      <p>The page could not be shown. Please try again.</p>
      <Button onClick={() => window.location.reload()}>Reload the page</Button>
    </main>
  );
}
```

## Step 5: Run it on your computer

```bash
pip install nextjs-gradio spaces torch transformers
python app.py
```

The first start builds the Next.js app. Then open http://127.0.0.1:7860. Without a GPU, the model runs on the CPU.

**After you change the frontend, run `npm run build` in `frontend` and restart `app.py`.** An existing build is used as it is.

For hot reload while you work, keep `app.py` running and start the Next.js development server in a second terminal. Tell it where the Python server is:

**`frontend/.env.development`**

```
NEXT_PUBLIC_GRADIO_URL=http://127.0.0.1:7860
```

```bash
cd frontend
npm run dev
```

Then open http://localhost:3000. Only `npm run dev` reads this file, so it doesn't affect the Space.

## Step 6: Put it on a Space

**`README.md`**

```
---
title: Next.js on ZeroGPU
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: app.py
---
```

`sdk_version` is the version of Gradio. It must be 6.33.0 or newer.

**`requirements.txt`**

```
nextjs-gradio
spaces
torch==2.13.0
transformers
```

ZeroGPU supports only some versions of PyTorch. The [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu) lists them.

On huggingface.co, create a new Space, choose **Gradio** as the SDK and **ZeroGPU** as the hardware. Then upload the folder, without the installed packages and the local build:

```bash
hf auth login
hf upload <user>/<space> . --type space --exclude "frontend/node_modules/**" --exclude "frontend/.next/**"
```

Upload `frontend/package-lock.json` too: the Space uses it to install the same package versions. When the Space starts, it runs `npm ci` and `npm run build` for you. It does this after every restart, which adds some time to each cold start.

## Who pays for the GPU time

| How the page is opened | Whose quota is used |
| --- | --- |
| `huggingface.co/spaces/<user>/<space>`, signed in | The visitor's own quota |
| `huggingface.co/spaces/<user>/<space>`, not signed in | A small quota for anonymous visitors |
| `https://<user>-<space>.hf.space` | A small quota for anonymous visitors, even if you are signed in to Hugging Face |

So share the huggingface.co link. It shows your app below the Hugging Face header. Hugging Face displays every Space in its own iframe there, which is also how the visitor's identity gets to your app.

## Good to know

- **Your Python routes win over Next.js pages.** Add them with `@app.get("/py/info")` and so on. If your app also has a route for `/`, you get an error, because the Next.js homepage could never be shown.
- **Some paths belong to Gradio**: `/gradio_api/*`, `/monitoring/*`, `/config`, `/logout`, `/login/huggingface` and `/login/callback`. Don't use them for pages.
- **If the build uses files from a parent folder**, there is another lockfile above your project. Set `root: import.meta.dirname` in the `turbopack` part of `next.config.ts`.
- **Visitors can sign in with Hugging Face** if you add `hf_oauth: true` to the Space's `README.md`. [AGENTS.md](../AGENTS.md#sign-in-with-hugging-face) has the code for a login button.
- **`launch(auth=...)` protects your `@app.api()` functions, not your pages or your own `@app.get(...)` routes.** Use Next.js middleware, called `proxy` since Next.js 16, to protect pages.
- **Return files with `FileData`.** `return FileData(path="model.glb")`, with `from gradio.data_classes import FileData`, gives the page an object with a `url`. You can use that in an `<img>`, or in drei's `useGLTF()` for 3D models. Show a loading message, because large files take some seconds.
- **Give calls that can be stopped their own connection.** `events.cancel()` stops a running call, but in `@gradio/client` 2.9.0 it can also break other calls on the same connection. The [chat Space](https://huggingface.co/spaces/Reubencf/nextjs-gradio/blob/main/frontend/lib/gradio.ts) has a version of `stream()` that avoids this.
- **Let more visitors in at once.** By default only one visitor at a time can run a function, and the others wait. `@app.api(name="generate", concurrency_limit=8)` allows eight.
- **Run large language models with llama.cpp.** On ZeroGPU, it wrote about 130 to 155 tokens (words or parts of words) per second in our tests with Gemma 4 12B and Qwen4 35B. With `transformers`, the same models wrote 7 to 15. The [chat Space](https://huggingface.co/spaces/Reubencf/nextjs-gradio/blob/main/run.py) shows how to start its server inside a `@spaces.GPU` function.

## What happens if something fails

- **A Python function fails:** the page shows the message, and everything else keeps working.
- **A page fails:** Next.js shows your `error.tsx`. The Space's log has the details.
- **The Next.js server crashes, or doesn't react for 30 seconds:** it is started again within seconds. Meanwhile, visitors see "This page is restarting", and the page reloads by itself. The Python functions keep running.
- **`npm ci` or `npm run build` fails:** the Space doesn't start and shows "Runtime error" on huggingface.co. The log has the output of the command, such as the file and line of a TypeScript error.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| "You have exceeded your ZeroGPU runs limit" | You opened the `hf.space` link, so you count as an anonymous visitor. Open the Space on huggingface.co. |
| `module 'gradio' has no attribute 'Server'` | Gradio is too old. Set `sdk_version` in `README.md` to 6.33.0 or newer. |
| "ZeroGPU Spaces are currently limited to 10 per user" | Pick other hardware for one of your ZeroGPU Spaces, or reuse one. |
| Your frontend change doesn't show up on your computer | Run `npm run build` in `frontend` and restart `app.py`. |
| `window is not defined` during the build | A library needs a browser. Load that component with `ssr: false`, as in step 4. |
| The first reply takes several seconds | ZeroGPU has to attach a GPU first. The next calls are faster. |
