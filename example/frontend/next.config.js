/** @type {import('next').NextConfig} */
export default {
	// Otherwise Next.js may take a parent folder with another lockfile for the project.
	turbopack: { root: import.meta.dirname }
};
