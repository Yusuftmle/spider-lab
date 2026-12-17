import { defineConfig } from 'vite';
import path from 'path';
import fs from 'fs';

function telemetryPlugin() {
  return {
    name: 'telemetry-sink',
    configureServer(server: any) {
      server.middlewares.use('/api/telemetry', (req: any, res: any) => {
        if (req.method === 'POST') {
          let data = '';
          req.on('data', (chunk: any) => { data += chunk; });
          req.on('end', () => {
            const livePath = path.resolve(__dirname, 'telemetry_live.json');
            res.statusCode = 200;
            res.setHeader('Content-Type', 'application/json');
            res.end('{"status":"ok"}');
            fs.promises.writeFile(livePath, data, 'utf8').catch(() => {});
          });
        } else {
          res.statusCode = 404;
          res.end();
        }
      });
    },
  };
}

export default defineConfig({
  plugins: [telemetryPlugin()],
  server: {
    port: 5173,
    watch: {
      ignored: ['**/telemetry_live.json', '**/telemetry_stream.log'],
    },
    fs: {
      allow: ['..'],
    },
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  resolve: {
    alias: {
      '@core': path.resolve(__dirname, '../../packages/web'),
    },
  },
  optimizeDeps: {
    exclude: ['@mujoco/mujoco'],
  },
  build: {
    rollupOptions: {
      input: {
        main: path.resolve(__dirname, 'index.html'),
        presentation: path.resolve(__dirname, 'presentation.html'),
        webinar: path.resolve(__dirname, 'webinar.html'),
        walle_sim: path.resolve(__dirname, 'walle_sim.html'),
      },
    },
  },
});
