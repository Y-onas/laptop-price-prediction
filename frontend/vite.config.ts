import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { readFileSync } from 'node:fs'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  define: {
    __REPORT__: readFileSync(new URL('../backend/metrics.json', import.meta.url), 'utf8')
  },
  base: './',
})
