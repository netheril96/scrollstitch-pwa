import fs from 'node:fs/promises';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import path from 'node:path';

const MIME_BY_EXT: Readonly<Record<string, string>> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.wasm': 'application/wasm',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.json': 'application/json; charset=utf-8',
};

export interface ExtraRouteResponse {
  readonly contentType: string;
  readonly body: Buffer | string;
}

export interface StaticTestServer {
  readonly baseUrl: string;
  readonly close: () => Promise<void>;
}

export async function startStaticDistServer(
  distDir: string,
  extraRoutes: ReadonlyMap<string, ExtraRouteResponse> = new Map(),
): Promise<StaticTestServer> {
  const resolvedRoot = path.resolve(distDir);

  const server = http.createServer((req, res) => {
    void (async () => {
      try {
        const reqUrl = new URL(req.url ?? '/', 'http://localhost');
        const pathname = decodeURIComponent(reqUrl.pathname);

        const extra = extraRoutes.get(pathname);
        if (extra) {
          res.statusCode = 200;
          res.setHeader('Content-Type', extra.contentType);
          res.setHeader('Cache-Control', 'no-store');
          res.end(extra.body);
          return;
        }

        const relPath = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/u, '');
        const fullPath = path.resolve(resolvedRoot, relPath);
        if (fullPath !== resolvedRoot && !fullPath.startsWith(`${resolvedRoot}${path.sep}`)) {
          res.statusCode = 403;
          res.end('Forbidden');
          return;
        }

        try {
          const stat = await fs.stat(fullPath);
          const target = stat.isDirectory() ? path.join(fullPath, 'index.html') : fullPath;
          const body = await fs.readFile(target);
          const ext = path.extname(target).toLowerCase();
          res.statusCode = 200;
          res.setHeader('Content-Type', MIME_BY_EXT[ext] ?? 'application/octet-stream');
          res.setHeader('Cache-Control', 'no-store');
          res.end(body);
        } catch {
          res.statusCode = 404;
          res.end('Not Found');
        }
      } catch (err) {
        if (!res.headersSent) {
          res.statusCode = err instanceof URIError ? 400 : 500;
          res.end(err instanceof URIError ? 'Bad Request' : 'Internal Server Error');
        }
      }
    })();
  });

  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => resolve());
  });

  const addr = server.address() as AddressInfo;
  // Use `localhost` (not `127.0.0.1`) so WebKit treats the origin as a Secure Context for Service Workers & OPFS.
  const baseUrl = `http://localhost:${addr.port}`;

  return {
    baseUrl,
    close: async () => {
      server.closeAllConnections?.();
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}
