import assert from 'node:assert/strict';
import { spawn as realSpawn } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PassThrough } from 'node:stream';
import { setTimeout as delay } from 'node:timers/promises';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { buildChildEnv, createVadFactory, resolveModelPath } from './vad.js';

const SIDECAR_DIR = fileURLToPath(new URL('../../sidecar', import.meta.url));
const SIDECAR_PYTHON = join(SIDECAR_DIR, '.venv', 'bin', 'python');

async function until(check, limit = 300) {
  for (let i = 0; i < limit; i++) {
    if (check()) return;
    await delay(10);
  }
  assert.fail('Condition was not met in time');
}

function makeFixtureDir(t) {
  const dir = mkdtempSync(join(tmpdir(), 'translator-zoom-vad-test-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const modelDir = join(dir, 'vad');
  const modelPath = join(modelDir, 'silero_vad_v6.onnx');
  const pyPath = join(dir, 'fake-python');
  writeFileSync(pyPath, '#!/bin/sh\nexit 0\n');
  chmodSync(pyPath, 0o755);
  return { dir, modelDir, modelPath, pyPath };
}

function createFakeChild() {
  const child = new EventEmitter();
  child.stdin = new PassThrough();
  child.kills = [];
  child.kill = signal => { child.kills.push(signal); };
  return child;
}

test('activation checks shadow flag, model path resolution, python executable and voice id', t => {
  const { dir, modelDir, modelPath, pyPath } = makeFixtureDir(t);
  const homeCacheModel = join(dir, '.cache', 'translator', 'vad', 'silero_vad_v6.onnx');

  assert.equal(resolveModelPath({ TRANSLATOR_VAD_DIR: modelDir, HOME: dir }), modelPath);
  assert.equal(resolveModelPath({ HOME: dir }), homeCacheModel);
  assert.equal(resolveModelPath({}), '');

  // Missing model file -> disabled.
  let factory = createVadFactory({ env: { TRANSLATOR_VAD_DIR: modelDir }, pythonPath: pyPath });
  assert.equal(factory(1), null);

  // Create model file, check non-executable python -> disabled.
  mkdtempSync(join(dir, 'unused-'));
  const vadDir = mkdtempSync(join(dir, 'models-'));
  writeFileSync(join(vadDir, 'silero_vad_v6.onnx'), 'stub');
  const nonExecPy = join(dir, 'noexec-python');
  writeFileSync(nonExecPy, '#!/bin/sh\nexit 0\n');
  chmodSync(nonExecPy, 0o644);
  factory = createVadFactory({ env: { TRANSLATOR_VAD_DIR: vadDir }, pythonPath: nonExecPy });
  assert.equal(factory(1), null);

  // Disabled explicitly via TRANSLATOR_VAD_SHADOW=0.
  factory = createVadFactory({ env: { TRANSLATOR_VAD_DIR: vadDir, TRANSLATOR_VAD_SHADOW: '0' }, pythonPath: pyPath });
  assert.equal(factory(1), null);

  // Valid activation only for voice slots 1, 2, 3.
  factory = createVadFactory({ env: { TRANSLATOR_VAD_DIR: vadDir }, pythonPath: pyPath });
  assert.equal(factory(0), null);
  assert.equal(factory(4), null);
  assert.equal(factory('1'), null);
  assert.equal(factory(undefined), null);
  for (const id of [1, 2, 3]) {
    const obs = factory(id);
    assert.ok(obs);
    obs.close();
  }
});

test('buildChildEnv keeps only minimal allowlisted variables and drops secrets', () => {
  const env = buildChildEnv({
    HOME: '/home/user',
    XDG_RUNTIME_DIR: '/run/user/1000',
    TRANSLATOR_VAD_DIR: '/tmp/vad',
    PATH: '/usr/bin',
    GEMINI_API_KEY: 'super-secret-key',
    OPENAI_API_KEY: 'sk-secret',
    HTTPS_PROXY: 'http://user:pass@proxy',
    CUSTOM_TOKEN: 'leaked',
  });
  assert.deepEqual(env, {
    HOME: '/home/user',
    PATH: '/usr/bin',
    XDG_RUNTIME_DIR: '/run/user/1000',
    TRANSLATOR_VAD_DIR: '/tmp/vad',
  });
});

test('no child spawns while idle or synchronously on audio path; flush preserves order and env', async t => {
  const { dir, pyPath } = makeFixtureDir(t);
  writeFileSync(join(dir, 'silero_vad_v6.onnx'), 'stub');
  const spawned = [];
  const factory = createVadFactory({
    env: {
      HOME: dir,
      TRANSLATOR_VAD_DIR: dir,
      XDG_RUNTIME_DIR: '/run/user/1000',
      GEMINI_API_KEY: 'must-not-leak',
    },
    sidecarDir: '/tmp/fake-sidecar',
    pythonPath: pyPath,
    spawnImpl(cmd, args, opts) {
      const child = createFakeChild();
      const chunks = [];
      child.stdin.on('data', chunk => chunks.push(chunk.toString('utf8')));
      spawned.push({ cmd, args, opts, child, chunks });
      return child;
    },
  });

  // Idle observer: transcript/reset/close without audio must never spawn.
  const idle = factory(1);
  idle.transcript();
  idle.reset();
  idle.close();
  await delay(20);
  assert.equal(spawned.length, 0);

  // Active observer: audio does NOT spawn synchronously on transport callback path.
  const obs = factory(2);
  for (let i = 0; i < 1000; i++) obs.transcript();
  await delay(20);
  assert.equal(spawned.length, 0);
  obs.audio('AQIDBA==');
  obs.transcript();
  obs.reset();
  assert.equal(spawned.length, 0);

  await until(() => spawned.length === 1);
  const { cmd, args, opts, child, chunks } = spawned[0];
  assert.equal(cmd, pyPath);
  assert.deepEqual(args, ['-m', 'translator_sidecar.zoom_vad', 'zoom-2']);
  assert.equal(opts.cwd, '/tmp/fake-sidecar');
  assert.deepEqual(opts.stdio, ['pipe', 'ignore', 'ignore']);
  assert.equal(opts.env.GEMINI_API_KEY, undefined);
  assert.equal(opts.env.TRANSLATOR_VAD_DIR, dir);
  assert.equal(opts.env.XDG_RUNTIME_DIR, '/run/user/1000');

  obs.audio(Buffer.from([5, 6, 7, 8]));
  await until(() => chunks.join('').includes('a BQYHCA==\n'));
  assert.equal(chunks.join(''), 'u 1000\na AQIDBA==\nt\nr\na BQYHCA==\n');

  let ended = false;
  child.stdin.on('end', () => { ended = true; });
  obs.close();
  await until(() => ended);
  child.emit('exit', 0, null);
  assert.deepEqual(child.kills, []);
});

test('backpressure on stalled child disables observation and reaps child without blocking', async t => {
  const { dir } = makeFixtureDir(t);
  writeFileSync(join(dir, 'silero_vad_v6.onnx'), 'stub');
  let childRef;
  let exited = false;
  let exitSignal = null;
  let spawns = 0;
  const liveFactory = createVadFactory({
    env: { TRANSLATOR_VAD_DIR: dir },
    sidecarDir: dir,
    pythonPath: process.execPath,
    args: () => ['-e', 'process.stdin.pause(); setInterval(() => {}, 1000);'],
    maxBufferedBytes: 512,
    reapGraceMs: 50,
    forceKillMs: 80,
    spawnImpl: (...spawnArgs) => {
      spawns++;
      childRef = realSpawn(...spawnArgs);
      childRef.on('exit', (_code, signal) => { exited = true; exitSignal = signal; });
      return childRef;
    },
  });
  const obs = liveFactory(1);
  t.after(() => obs.close());
  obs.audio('A'.repeat(200));
  await until(() => childRef != null);
  // Flood stdin beyond maxBufferedBytes (512) while child is paused; must disable and reap.
  const big = 'B'.repeat(400);
  for (let i = 0; i < 400 && !exited; i++) {
    obs.audio(big);
  }
  await until(() => exited);
  assert.ok(exitSignal === 'SIGTERM' || exitSignal === 'SIGKILL');
  assert.equal(spawns, 1);
  // Further calls are safe no-ops and do not respawn.
  obs.audio('CCCC');
  obs.reset();
  obs.transcript();
  obs.close();
  await delay(20);
  assert.equal(spawns, 1);
});

test('startup churn limits rapid respawns per voice and cools down after child failure', async t => {
  const { dir, pyPath } = makeFixtureDir(t);
  writeFileSync(join(dir, 'silero_vad_v6.onnx'), 'stub');
  let clock = 10_000;
  const spawns = [];
  const factory = createVadFactory({
    env: { TRANSLATOR_VAD_DIR: dir },
    pythonPath: pyPath,
    now: () => clock,
    maxSpawnsPerWindow: 2,
    spawnWindowMs: 5_000,
    failureCooldownMs: 10_000,
    spawnImpl(cmd, args) {
      const child = createFakeChild();
      spawns.push({ direction: args.at(-1), child });
      return child;
    },
  });

  // Two clean spawns on zoom-1 allowed; third within window is suppressed.
  for (let i = 0; i < 3; i++) {
    const obs = factory(1);
    obs.audio('AQIDBA==');
    await delay(15);
    if (spawns[i]) spawns[i].child.emit('exit', 0, null);
    obs.close();
  }
  assert.deepEqual(spawns.map(s => s.direction), ['zoom-1', 'zoom-1']);

  // Voice 2 is independent and still spawns.
  const v2 = factory(2);
  v2.audio('AQIDBA==');
  await until(() => spawns.length === 3);
  assert.equal(spawns[2].direction, 'zoom-2');

  // Unexpected non-zero exit triggers global failure cooldown.
  spawns[2].child.emit('exit', 1, null);
  const v3Blocked = factory(3);
  v3Blocked.audio('AQIDBA==');
  await delay(20);
  assert.equal(spawns.length, 3);

  // After cooldown + window elapse, spawns resume.
  clock += 15_000;
  const v3Allowed = factory(3);
  v3Allowed.audio('AQIDBA==');
  await until(() => spawns.length === 4);
  assert.equal(spawns[3].direction, 'zoom-3');
  v3Allowed.close();
  spawns[3].child.emit('exit', 0, null);
});

test('hung child ignoring stdin EOF and SIGTERM is force-reaped on close', async t => {
  const { dir } = makeFixtureDir(t);
  writeFileSync(join(dir, 'silero_vad_v6.onnx'), 'stub');
  let childRef;
  let exitSignal = null;
  const factory = createVadFactory({
    env: { TRANSLATOR_VAD_DIR: dir },
    sidecarDir: dir,
    pythonPath: process.execPath,
    args: () => ['-e', 'process.on("SIGTERM", () => {}); process.stdin.resume(); setInterval(() => {}, 1000);'],
    reapGraceMs: 40,
    forceKillMs: 60,
    spawnImpl(cmd, args, opts) {
      childRef = realSpawn(cmd, args, opts);
      childRef.on('exit', (_code, signal) => { exitSignal = signal; });
      return childRef;
    },
  });

  const obs = factory(1);
  obs.audio('AQIDBA==');
  await until(() => childRef != null);
  // Give child a moment to install SIGTERM handler.
  await delay(80);
  obs.close();
  await until(() => exitSignal !== null);
  assert.equal(exitSignal, 'SIGKILL');
});

test('python zoom_vad shim decodes audio, transcript, reset and flushes close+join on EOF', {
  skip: !existsSync(SIDECAR_PYTHON),
}, async t => {
  const { dir } = makeFixtureDir(t);
  writeFileSync(join(dir, 'silero_vad_v6.onnx'), 'stub');
  const outPath = join(dir, 'events.json');
  const harness = [
    'import json, sys, types',
    'events = []',
    'class FakeVadObserver:',
    '    def __init__(self, direction): events.append(["init", direction])',
    '    def audio(self, pcm): events.append(["audio", list(pcm)])',
    '    def transcript(self): events.append(["transcript"])',
    '    def unclassified_transcripts(self, count): events.append(["unknown", count])',
    '    def reset(self): events.append(["reset"])',
    '    def close(self): events.append(["close"])',
    '    def join(self, timeout=None):',
    '        events.append(["join", timeout])',
    `        open(${JSON.stringify(outPath)}, "w").write(json.dumps(events))`,
    'mod = types.ModuleType("translator_sidecar.vad")',
    'mod.VadObserver = FakeVadObserver',
    'sys.modules["translator_sidecar.vad"] = mod',
    'from translator_sidecar.zoom_vad import main',
    'raise SystemExit(main(sys.argv[1:]))',
  ].join('\n');

  let exitCode = null;
  const factory = createVadFactory({
    env: { TRANSLATOR_VAD_DIR: dir, HOME: dir },
    sidecarDir: SIDECAR_DIR,
    pythonPath: SIDECAR_PYTHON,
    args: direction => ['-c', harness, direction],
    spawnImpl(cmd, args, opts) {
      const child = realSpawn(cmd, args, opts);
      child.on('exit', code => { exitCode = code; });
      return child;
    },
  });

  const obs = factory(3);
  obs.transcript();
  obs.transcript();
  obs.audio(Buffer.from([1, 2, 3, 4]));
  obs.audio(Buffer.from([7, 8, 9])); // odd byte length must be ignored by shim
  obs.transcript(false);
  obs.transcript();
  obs.reset();
  obs.audio(Buffer.from([9, 10]));
  await delay(80);
  obs.close();
  await until(() => exitCode !== null);
  assert.equal(exitCode, 0);

  const recorded = JSON.parse(readFileSync(outPath, 'utf8'));
  assert.deepEqual(recorded, [
    ['init', 'zoom-3'],
    ['unknown', 2],
    ['audio', [1, 2, 3, 4]],
    ['unknown', 1],
    ['transcript'],
    ['reset'],
    ['audio', [9, 10]],
    ['close'],
    ['join', 2.0],
  ]);

  // Verify invalid base64 exits 1 after calling close + join, with zero output.
  const badB64Out = join(dir, 'bad-b64.json');
  const badB64Harness = harness.replace(JSON.stringify(outPath), JSON.stringify(badB64Out));
  const badB64 = realSpawn(SIDECAR_PYTHON, ['-c', badB64Harness, 'zoom-1'], {
    cwd: SIDECAR_DIR,
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  let badB64OutText = '', badB64ErrText = '', badB64Code = null;
  badB64.stdout.on('data', d => { badB64OutText += d; });
  badB64.stderr.on('data', d => { badB64ErrText += d; });
  badB64.on('exit', code => { badB64Code = code; });
  badB64.stdin.end('a !!!not-base64!!!\n');
  await until(() => badB64Code !== null);
  assert.equal(badB64Code, 1);
  assert.equal(badB64OutText, '');
  assert.equal(badB64ErrText, '');
  assert.deepEqual(JSON.parse(readFileSync(badB64Out, 'utf8')), [
    ['init', 'zoom-1'],
    ['close'],
    ['join', 2.0],
  ]);

  // Verify invalid direction exits 2 with zero output on stdout/stderr.
  const bad = realSpawn(SIDECAR_PYTHON, ['-m', 'translator_sidecar.zoom_vad', 'zoom-9'], {
    cwd: SIDECAR_DIR,
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  let stdout = '', stderr = '', badCode = null;
  bad.stdout.on('data', d => { stdout += d; });
  bad.stderr.on('data', d => { stderr += d; });
  bad.on('exit', code => { badCode = code; });
  bad.stdin.end();
  await until(() => badCode !== null);
  assert.equal(badCode, 2);
  assert.equal(stdout, '');
  assert.equal(stderr, '');
});

test('closing before deferred start still finalizes accepted audio off the audio path', async t => {
  const { dir, pyPath } = makeFixtureDir(t);
  writeFileSync(join(dir, 'silero_vad_v6.onnx'), 'stub');
  let worker;
  const observer = createVadFactory({
    env: { TRANSLATOR_VAD_DIR: dir }, pythonPath: pyPath,
    spawnImpl() { worker = createFakeChild(); return worker; },
  })(1);
  observer.audio('AQIDBA==');
  observer.transcript();
  observer.close({ samples: 16, markers: 1 });
  observer.audio('AAAA');
  observer.close();
  assert.equal(worker, undefined);
  await until(() => worker?.stdin.writableEnded);
  assert.equal(worker.stdin.read().toString(), 'a AQIDBA==\nt\nx 16 1\n');
  worker.emit('exit', 0, null);
});

test('replacing a Zoom slot waits for the old metrics writer off the audio path', async t => {
  const { dir, pyPath } = makeFixtureDir(t);
  writeFileSync(join(dir, 'silero_vad_v6.onnx'), 'stub');
  const workers = [];
  const factory = createVadFactory({
    env: { TRANSLATOR_VAD_DIR: dir }, pythonPath: pyPath,
    spawnImpl() {
      const child = createFakeChild();
      workers.push(child);
      return child;
    },
  });
  const old = factory(1);
  old.audio('AAAA');
  await until(() => workers.length === 1);
  old.close();
  const next = factory(1);
  next.audio('AQIDBA==');
  await delay(20);
  next.close();
  assert.equal(workers.length, 1);
  workers[0].emit('exit', 0, null);
  await until(() => workers.length === 2);
  assert.equal(workers[1].stdin.read().toString(), 'a AQIDBA==\n');
  assert.equal(workers[1].stdin.writableEnded, true);
  workers[1].emit('exit', 0, null);
});
