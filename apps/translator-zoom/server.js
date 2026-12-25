import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseEnv } from 'node:util';
import { WebSocket, WebSocketServer } from 'ws';
import { translate } from './gemini.js';
import { Room } from './room.js';
import { createVadObserver } from './vad.js';
import { capture, sources } from './zoom.js';

const files = new Map(['index.html', 'player.js', 'room.js', 'style.css'].map(name => [
  name === 'index.html' ? '/' : '/' + name, {
    body: readFileSync(new URL(name, import.meta.url)),
    type: name.endsWith('.js') ? 'text/javascript' : name.endsWith('.css') ? 'text/css' : 'text/html',
  },
]));

export async function createPlayer(key, { list = sources, record = capture, geminiUrl, observe = createVadObserver } = {}) {
  if (!key) throw new Error('Set GEMINI_API_KEY in the Translator .env file');
  const capability = randomBytes(32).toString('hex');
  const sockets = new WebSocketServer({ noServer: true, maxPayload: 4096 });
  const server = createServer(async (req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('Referrer-Policy', 'no-referrer');
    res.setHeader('Content-Security-Policy',
      "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; connect-src 'self' ws://" + host);
    if (req.method !== 'GET' || req.headers.host !== host) return res.writeHead(403).end();
    if (req.url === '/streams') {
      if (req.headers.authorization !== 'Bearer ' + capability) return res.writeHead(403).end();
      try {
        const items = (await list()).map(({ id, name }) => ({ id, name }));
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(items));
      } catch { res.writeHead(503).end(); }
      return;
    }
    const file = files.get(req.url);
    if (!file) return res.writeHead(404).end();
    res.writeHead(200, { 'Content-Type': file.type + '; charset=utf-8' }).end(file.body);
  });
  server.on('upgrade', (req, tcp, head) => {
    if (req.headers.host !== host || req.headers.origin !== origin || req.url !== '/listen'
        || req.headers['sec-websocket-protocol']?.split(/, */).join(',') !== 'translator,' + capability
        || sockets.clients.size) return tcp.destroy();
    sockets.handleUpgrade(req, tcp, head, socket => {
      let room, stop, starting = false;
      const fail = () => socket.terminate();
      const timer = setTimeout(fail, 10000);
      socket.on('error', fail);
      socket.on('close', () => {
        clearTimeout(timer);
        stop?.();
        room?.close();
      });
      function send(message) {
        if (socket.readyState !== WebSocket.OPEN || socket.bufferedAmount > 512 * 1024) return fail();
        socket.send(JSON.stringify(message));
      }
      socket.on('message', async data => {
        try {
          const command = JSON.parse(data);
          if (room) return room.select(command);
          if (starting) return fail();
          starting = true;
          const source = (await list()).find(s => s.id === command.source);
          if (!source || socket.readyState !== WebSocket.OPEN) return fail();
          room = new Room(command.target, (target, emit, id) => {
            let observer;
            try { observer = observe?.(id); } catch {}
            return translate(key, target, emit, geminiUrl, observer);
          }, send);
          stop = record(source, (id, pcm, early) => room.audio(id, pcm, early), fail, () => room.prepare());
          clearTimeout(timer);
          send({ type: 'listening' });
        } catch { fail(); }
      });
    });
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const host = '127.0.0.1:' + server.address().port;
  const origin = 'http://' + host;
  return {
    origin, capability,
    close() {
      for (const socket of sockets.clients) socket.terminate();
      server.close();
      server.closeAllConnections();
    },
  };
}

if (import.meta.main) {
  let key = process.env.GEMINI_API_KEY;
  delete process.env.GEMINI_API_KEY;
  if (!key) {
    try {
      key = parseEnv(readFileSync(new URL('../../.env', import.meta.url), 'utf8')).GEMINI_API_KEY;
    } catch (error) { if (error.code !== 'ENOENT') throw error; }
  }
  const player = await createPlayer(key);
  // Only the owner can open the launcher. No credentials in argv or console output.
  const dir = mkdtempSync(join(process.env.XDG_RUNTIME_DIR || tmpdir(), 'translator-zoom-'));
  const path = join(dir, 'start.html');
  process.on('exit', () => rmSync(dir, { recursive: true, force: true }));
  // Let socket close handlers release parec, provider connections and timers before exit.
  for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(signal, player.close);
  writeFileSync(path, '<meta http-equiv="refresh" content="0;url=' + player.origin + '/#' + player.capability + '">',
    { mode: 0o600 });
  console.log('Translator · Zoom — ' + pathToFileURL(path).href + ' · Ctrl+C to quit');
  spawn('xdg-open', [pathToFileURL(path).href], { stdio: 'ignore' }).on('error', () => {}).unref();
}
