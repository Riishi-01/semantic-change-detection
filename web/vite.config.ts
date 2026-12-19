import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const root = fileURLToPath(new URL('.', import.meta.url));

export default defineConfig({
  plugins: [react()],
  // Relative base keeps the static build portable across localhost and project Pages.
  base: './',
  build: {
    rollupOptions: {
      input: {
        main: `${root}index.html`,
        architecture: `${root}architecture.html`,
      },
    },
  },
});
