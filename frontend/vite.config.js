import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// The app only calls /api/... The prefix is removed here in development and by nginx in Docker.
const proxy = {
  '/api': {
    target: process.env.API_TARGET ?? 'http://127.0.0.1:8000',
    changeOrigin: true,
    rewrite: (path) => path.replace(/^\/api/, ''),
  },
};

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true, proxy },
  preview: { port: 4173, strictPort: true, proxy },
});
