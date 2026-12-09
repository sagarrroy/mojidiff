import path from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { '@': path.resolve(__dirname, './src') } },
  // In dev, forward API + WebSocket calls to the Python server.
  server: { proxy: { '/api': { target: 'http://127.0.0.1:8000', ws: true } } },
})
