import { defineConfig } from "vite";
export default defineConfig({
  server: {
    host: "127.0.0.1",
    fs: {
      deny: [
        ".env",
        ".env.*",
        "**/*.{crt,pem}",
        "**/.git/**",
        "**/.data/**",
        "**/.runtime/**",
        "**/.venv/**",
      ],
    },
    proxy: { "/api": "http://127.0.0.1:8137" },
  },
});
