import { Generate } from "./generate";

// Renders the page on the server for each request, instead of once at build time.
export const dynamic = "force-dynamic";

export default function Page() {
	return (
		<main>
			<h1>Next.js on ZeroGPU</h1>
			<p>
				The Next.js server rendered this page at {new Date().toISOString()}. The
				buttons call the Gradio API on the same URL.
			</p>
			<Generate />
		</main>
	);
}
