"use client";

import { Client } from "@gradio/client";
import { useState } from "react";

export function Generate() {
	const [prompt, setPrompt] = useState("Say hello in French.");
	const [output, setOutput] = useState("");
	const [busy, setBusy] = useState(false);

	async function run(endpoint, inputs) {
		setBusy(true);
		setOutput("");
		try {
			// Call GPU endpoints from the browser and with the Gradio client. On ZeroGPU
			// it sends the headers that charge the GPU time to the visitor.
			const app = await Client.connect(
				process.env.NEXT_PUBLIC_GRADIO_URL ?? window.location.origin
			);
			const events = app.submit(endpoint, inputs, undefined, null, true);
			for await (const event of events) {
				if (event.type === "data") setOutput(event.data[0]);
				if (event.type === "status" && event.stage === "error") {
					throw new Error(event.message || "The request failed.");
				}
			}
		} catch (error) {
			setOutput(`Error: ${error.message || "The request failed."}`);
		} finally {
			setBusy(false);
		}
	}

	return (
		<>
			<textarea
				rows={3}
				aria-label="Prompt"
				value={prompt}
				onChange={(event) => setPrompt(event.target.value)}
			/>
			<button disabled={busy} onClick={() => run("/generate", { prompt })}>
				Generate
			</button>
			<button disabled={busy} onClick={() => run("/echo", { message: prompt })}>
				Echo
			</button>
			<pre aria-live="polite">{output || (busy ? "Working…" : "")}</pre>
		</>
	);
}
