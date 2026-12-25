import { spawn } from 'node:child_process';
import { accessSync, constants, statSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const SIDECAR_DIR = fileURLToPath(new URL('../../sidecar', import.meta.url));
const DEFAULT_PYTHON = join(SIDECAR_DIR, '.venv', 'bin', 'python');
const MODEL_FILE = 'silero_vad_v6.onnx';
const DIRECTIONS = new Map([[1, 'zoom-1'], [2, 'zoom-2'], [3, 'zoom-3']]);

const ENV_ALLOWLIST = [
  'HOME',
  'USER',
  'LOGNAME',
  'PATH',
  'LANG',
  'LC_ALL',
  'LC_CTYPE',
  'TMPDIR',
  'TEMP',
  'TMP',
  'XDG_CACHE_HOME',
  'XDG_RUNTIME_DIR',
  'XDG_STATE_HOME',
  'XDG_DATA_HOME',
  'TRANSLATOR_VAD_DIR',
  'TRANSLATOR_VAD_SHADOW',
  'TZ',
];

const liveChildren = new Set();
let exitHookRegistered = false;

function ensureExitHook() {
  if (exitHookRegistered) return;
  exitHookRegistered = true;
  process.on('exit', () => {
    for (const child of liveChildren) {
      try { child.kill('SIGKILL'); } catch {}
    }
    liveChildren.clear();
  });
}

function isFileWithAccess(path, mode) {
  if (!path) return false;
  try {
    accessSync(path, mode);
    return statSync(path).isFile();
  } catch {
    return false;
  }
}

export function resolveModelPath(env = process.env) {
  const dir = env.TRANSLATOR_VAD_DIR || (env.HOME ? join(env.HOME, '.cache', 'translator', 'vad') : '');
  return dir ? join(dir, MODEL_FILE) : '';
}

export function buildChildEnv(env = process.env) {
  const clean = {};
  for (const key of ENV_ALLOWLIST) {
    if (typeof env[key] === 'string' && env[key].length > 0) clean[key] = env[key];
  }
  return clean;
}

export function createVadFactory({
  env = process.env,
  sidecarDir = SIDECAR_DIR,
  pythonPath = DEFAULT_PYTHON,
  args = direction => ['-m', 'translator_sidecar.zoom_vad', direction],
  spawnImpl = spawn,
  now = () => Date.now(),
  maxBufferedBytes = 256 * 1024,
  reapGraceMs = 2000,
  forceKillMs = 1000,
  maxSpawnsPerWindow = 3,
  spawnWindowMs = 30_000,
  failureCooldownMs = 30_000,
} = {}) {
  // Check local files once at player startup, never from a captured audio callback.
  if (env.TRANSLATOR_VAD_SHADOW === '0' || !isFileWithAccess(resolveModelPath(env), constants.R_OK)
      || !isFileWithAccess(pythonPath, constants.X_OK)) return () => null;
  const writers = new Map();
  const spawnsByDirection = new Map();
  let failureCooldownUntil = 0;

  function canSpawn(direction) {
    const t = now();
    if (t < failureCooldownUntil) return false;
    const recent = (spawnsByDirection.get(direction) ?? []).filter(ts => t - ts < spawnWindowMs);
    if (recent.length >= maxSpawnsPerWindow) {
      spawnsByDirection.set(direction, recent);
      return false;
    }
    recent.push(t);
    spawnsByDirection.set(direction, recent);
    return true;
  }

  function recordFailure() {
    failureCooldownUntil = Math.max(failureCooldownUntil, now() + failureCooldownMs);
  }

  return function createObserver(id) {
    const direction = DIRECTIONS.get(id);
    if (!direction) return null;

    let child = null;
    let spawnHandle = null;
    let waiting = false;
    let termTimer = null;
    let killTimer = null;
    let closed = false;
    let disabled = false;
    let exited = false;
    let started = false;
    let earlyMarkers = 0;
    let gracefulClose = false;
    let finalLoss;
    const pending = [];
    let pendingBytes = 0;

    function clearTimers() {
      if (termTimer) { clearTimeout(termTimer); termTimer = null; }
      if (killTimer) { clearTimeout(killTimer); killTimer = null; }
    }

    function scheduleForceKill(delayMs) {
      if (killTimer || exited || !child) return;
      killTimer = setTimeout(() => {
        killTimer = null;
        if (!exited && child) {
          try { child.kill('SIGKILL'); } catch {}
        }
      }, delayMs);
      killTimer.unref?.();
    }

    function disable(abortChild) {
      if (disabled) return;
      disabled = true;
      if (spawnHandle) { clearImmediate(spawnHandle); spawnHandle = null; }
      pending.length = 0;
      pendingBytes = 0;
      if (abortChild && child && !exited) {
        try { child.stdin?.destroy(); } catch {}
        try { child.kill('SIGTERM'); } catch {}
        scheduleForceKill(forceKillMs);
      }
    }

    function writeLine(line) {
      if (disabled) return;
      const bytes = Buffer.byteLength(line);
      if (!child) {
        if (pendingBytes + bytes > maxBufferedBytes) {
          recordFailure();
          disable(false);
          return;
        }
        pending.push(line);
        pendingBytes += bytes;
        if (!spawnHandle && !waiting) {
          spawnHandle = setImmediate(start);
        }
        return;
      }
      const stdin = child.stdin;
      if (!stdin || stdin.destroyed || !stdin.writable || stdin.writableLength + bytes > maxBufferedBytes) {
        recordFailure();
        disable(true);
        return;
      }
      try {
        stdin.write(line);
      } catch {
        recordFailure();
        disable(true);
      }
    }

    function start() {
      spawnHandle = null;
      waiting = false;
      if (disabled || !pending.length) return;
      // Language changes replace a slot while the previous process flushes its
      // last report. Only the bounded analysis queue waits for that writer.
      const previous = writers.get(direction);
      if (previous) {
        // Bound deferred batches too, even if the writer is slow to exit.
        if (previous.listenerCount('exit') > maxSpawnsPerWindow) return disable(false);
        waiting = true;
        previous.once('exit', start);
        return;
      }
      if (!canSpawn(direction)) {
        disable(false);
        return;
      }
      ensureExitHook();
      let spawned;
      try {
        spawned = spawnImpl(pythonPath, args(direction), {
          cwd: sidecarDir,
          env: buildChildEnv(env),
          stdio: ['pipe', 'ignore', 'ignore'],
          windowsHide: true,
        });
      } catch {
        recordFailure();
        disable(false);
        return;
      }
      child = spawned;
      writers.set(direction, child);
      liveChildren.add(child);

      child.on('error', () => {
        if (writers.get(direction) === child) writers.delete(direction);
        exited = true;
        liveChildren.delete(child);
        clearTimers();
        if (!gracefulClose) recordFailure();
        disable(false);
      });

      child.on('exit', (code, signal) => {
        if (writers.get(direction) === child) writers.delete(direction);
        exited = true;
        liveChildren.delete(child);
        clearTimers();
        if (!gracefulClose && (code !== 0 || signal)) recordFailure();
        disable(false);
      });

      child.stdin?.on('error', () => {
        if (!gracefulClose) recordFailure();
        disable(true);
      });

      const batch = pending.splice(0);
      pendingBytes = 0;
      for (const line of batch) {
        writeLine(line);
        if (disabled) break;
      }
      if (closed) finish();
    }

    function finish() {
      if (disabled || !child || exited) return;
      gracefulClose = true;
      try { child.stdin?.end(finalLoss); } catch {}
      termTimer = setTimeout(() => {
        termTimer = null;
        if (!exited && child) {
          try { child.kill('SIGTERM'); } catch {}
        }
      }, reapGraceMs);
      termTimer.unref?.();
      scheduleForceKill(reapGraceMs + forceKillMs);
    }

    return {
      audio(pcm) {
        if (closed || disabled || !pcm) return;
        const data = typeof pcm === 'string' ? pcm : Buffer.from(pcm).toString('base64');
        if (!data) return;
        if (earlyMarkers) {
          writeLine('u ' + earlyMarkers + '\n');
          earlyMarkers = 0;
        }
        started = true;
        writeLine('a ' + data + '\n');
      },
      transcript(eligible = true) {
        if (closed || disabled) return;
        if (!started) {
          earlyMarkers = Math.min(Number.MAX_SAFE_INTEGER, earlyMarkers + 1);
          return;
        }
        writeLine(eligible ? 't\n' : 'u 1\n');
      },
      reset() {
        if (closed || disabled || !started) return;
        writeLine('r\n');
      },
      close(loss) {
        if (closed) return;
        closed = true;
        if (loss) finalLoss = 'x ' + loss.samples + ' ' + loss.markers + '\n';
        // A scheduled writer must drain its accepted batch before EOF.
        if (child) finish();
      },
    };
  };
}

export const createVadObserver = createVadFactory();
