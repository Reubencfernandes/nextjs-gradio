import "./globals.css";

export const metadata = { title: "Next.js on ZeroGPU" };

export default function Layout({ children }) {
	return (
		<html lang="en">
			<body>{children}</body>
		</html>
	);
}
