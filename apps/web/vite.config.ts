import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://localhost:4000',
      // Only the click redirect /r/:id; a bare '/r' prefix would also catch /results.
      '^/r/': 'http://localhost:4000',
    },
  },
  test: {
    environment: 'jsdom',
    // e2e/ holds the Playwright tests, which run with `pnpm e2e`.
    include: ['test/**/*.test.{ts,tsx}'],
    setupFiles: ['./test/setup.ts'],
  },
});
