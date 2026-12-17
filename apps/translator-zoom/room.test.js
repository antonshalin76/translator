import assert from 'node:assert/strict';
import { EventEmitter, on, once } from 'node:events';
import { test } from 'node:test';
import { Worker } from 'node:worker_threads';
import sherpa from 'sherpa-onnx-node';
import { classifier, voiceWindows, WINDOW } from './zoom.js';
import { Room } from './room.js';

const names = ['fangjun', 'leijun', 'liudehua'];
function windows(name) {
  const { samples, sampleRate } = sherpa.readWave('.model-cache/samples/' + name + '-sr-1.wav');
  assert.equal(sampleRate, 16000);
  const pcm = Buffer.from(Int16Array.from(samples, x => x * 32768).buffer);
  return Array.from({ length: Math.floor(pcm.length / WINDOW) }, (_, i) => pcm.subarray(i * WINDOW, (i + 1) * WINDOW));
}

test('native classification exits cleanly on stop during startup or queued audio', { timeout: 10000 }, async () => {
  const pcm = windows(names[0])[0];
  for (const active of [false, true]) {
    const worker = new Worker(new URL('./zoom.js', import.meta.url));
    const result = once(worker, 'exit');
    const ids = [];
    worker.on('message', id => ids.push(id));
    if (active) worker.postMessage(pcm);
    worker.postMessage(null);
    assert.deepEqual(await result, [0]);
    assert.deepEqual(ids, active ? [1] : []);
  }
});

test('full windows enroll three voices and reject ambiguous or unmatched signals', () => {
  const classify = classifier();
  assert.equal(classify(Buffer.alloc(WINDOW)), 0);
  const first = names.map(name => windows(name)[0]);
  assert.equal(classify(first[0].subarray(0, WINDOW / 2)), 0);
  assert.deepEqual(first.map(classify), [1, 2, 3]);
  const overlap = Buffer.alloc(WINDOW), tone = Buffer.alloc(WINDOW);
  for (let i = 0; i < WINDOW; i += 2) {
    overlap.writeInt16LE(first[1].readInt16LE(i) * 0.3 + first[2].readInt16LE(i) * 0.7, i);
    tone.writeInt16LE(Math.sin(i * 0.05) * 4000, i);
  }
  assert.equal(classify(overlap), 0);
  assert.equal(classify(tone), 0);
  assert.equal(classify(Buffer.alloc(WINDOW / 2)), 0);
  assert.deepEqual(names.map(name => windows(name + '-test').map(classify)), [[1, 1, 1], [2, 2, 2, 2, 2], [3, 3]]);
  assert.equal(classifier()(first[2]), 1);
});

test('native probes preserve PCM, window alignment and clear speaker changes', { timeout: 10000 }, async t => {
  const events = new EventEmitter();
  const results = on(events, 'voice');
  const input = voiceWindows((...args) => events.emit('voice', ...args),
    () => events.emit('error', new Error('Classifier failed')));
  t.after(() => input.close());
  const first = names.map(name => windows(name)[0]);
  const half = WINDOW / 2;
  for (const [i, pcm] of first.entries()) {
    input.write(pcm);
    assert.deepEqual((await results.next()).value, [i + 1, pcm]);
  }
  let samples = 0, accelerated = 0;
  for (const [i, name] of names.entries()) {
    for (const [j, pcm] of windows(name + '-test').entries()) {
      // Odd capture boundaries must neither split nor duplicate a sample.
      const step = [641, 1920, 4101][i];
      for (let k = 0; k < pcm.length; k += step) input.write(pcm.subarray(k, k + step));
      const [id, head, early] = (await results.next()).value;
      assert.equal(id, i + 1);
      let audio = head;
      if (early) {
        assert.equal(head.length, half);
        const [speaker, tail] = (await results.next()).value;
        assert.equal(speaker, id);
        audio = Buffer.concat([head, tail]);
        accelerated++;
      }
      assert.ok(audio.equals(pcm), name + ' window ' + j);
      samples += audio.length / 2;
    }
  }
  assert.equal(samples, 245760);
  assert.equal(accelerated, 2);
  t.diagnostic('10/10 held-out windows, ' + accelerated + ' eligible at 768 ms, ' + samples + ' samples unchanged');
  const head = first[0].subarray(0, half), tail = first[1].subarray(half);
  input.write(head);
  assert.deepEqual((await results.next()).value, [1, head, true]);
  input.write(tail);
  assert.deepEqual((await results.next()).value, [2, tail]);
  const quietOther = Buffer.alloc(half);
  for (let i = 0; i < half; i += 2) quietOther.writeInt16LE(tail.readInt16LE(i) * 0.02, i);
  for (const rejected of [quietOther, Buffer.alloc(half), Buffer.alloc(half, 45)]) {
    input.write(Buffer.concat([head, rejected]));
    assert.deepEqual((await results.next()).value, [1, head, true]);
    assert.deepEqual((await results.next()).value, [0, rejected]);
  }
});

test('backlog preserves the active window and two latest aligned windows', { timeout: 10000 }, async t => {
  const events = new EventEmitter(), results = on(events, 'result');
  const input = voiceWindows((id, pcm) => events.emit('result', id, pcm[0]),
    () => events.emit('error', new Error('Classifier failed')), () => events.emit('result', 'prepare'));
  t.after(() => input.close());
  const speech = windows(names[0])[0];
  input.write(Buffer.concat([Buffer.alloc(WINDOW), speech.subarray(0, WINDOW / 2)]));
  assert.deepEqual((await results.next()).value, [0, 0]);
  assert.deepEqual((await results.next()).value, ['prepare']);
  input.write(speech.subarray(WINDOW / 2));
  for (const marker of [1, 2, 3, 4]) {
    const quiet = Buffer.alloc(WINDOW);
    quiet[0] = marker;
    input.write(quiet);
  }
  assert.deepEqual((await results.next()).value, [1, speech[0]]);
  assert.deepEqual((await results.next()).value, [0, 3]);
  assert.deepEqual((await results.next()).value, [0, 4]);
});

test('preparation never sends unclassified audio, flushes another voice or survives cancellation', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const streams = [], messages = [];
  const room = new Room('de', (target, emit) => {
    const stream = { emit, push: t.mock.fn(), end: t.mock.fn(), close: t.mock.fn() };
    streams.push(stream);
    return stream;
  }, e => messages.push(e));
  room.prepare();
  room.prepare();
  assert.equal(streams.length, 1);
  streams[0].emit({ type: 'audio', pcm: -1 });
  assert.deepEqual(messages, []);
  room.audio(0, Buffer.alloc(WINDOW));
  assert.equal(streams[0].close.mock.callCount(), 1);
  assert.equal(streams[0].push.mock.callCount(), 0);
  room.prepare();
  t.mock.timers.tick(2186);
  assert.equal(streams[1].close.mock.callCount(), 1);
  room.prepare();
  streams[2].emit({ type: 'status', state: 'error' });
  room.audio(1, 1);
  assert.equal(messages.at(-1).state, 'connecting');
  assert.equal(streams[2].push.mock.callCount(), 0);
  assert.deepEqual(streams[3].push.mock.calls[0].arguments, [1, false]);
  room.audio(2, 2);
  room.prepare();
  assert.equal(streams.length, 5);
  assert.equal(streams[4].end.mock.callCount(), 0);
  const count = messages.length;
  for (const s of streams.slice(0, 3)) s.emit({ type: 'audio', pcm: -1 });
  assert.equal(messages.length, count);
  room.close();
  room.prepare();
  assert.equal(streams.length, 5);
});

test('routing stays isolated over switches, silence, stale events and opt-out', () => {
  const streams = [], messages = [];
  const room = new Room('ru', (target, emit) => {
    const stream = {
      target, emit, closed: false,
      close() { this.closed = true; },
      push(pcm) { assert.ok(!this.closed); emit({ type: 'audio', pcm }); },
      end() { assert.ok(!this.closed); },
    };
    streams.push(stream);
    return stream;
  }, event => messages.push(event));
  let seed = 781;
  const state = new Map();
  for (let i = 1; i <= 500; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const id = seed % 5;
    if ((seed & 16) && state.has(id)) {
      const target = seed & 32 ? 'fr' : '';
      room.select({ id, generation: i, target });
      room.select({ id, generation: i - 1, target: 'de' });
      state.set(id, { generation: i, target });
    }
    if (id > 0 && id <= 3 && !state.has(id)) state.set(id, { generation: 0, target: 'ru' });
    messages.length = 0;
    room.audio(id, i);
    for (const stream of streams) if (stream.closed) stream.emit({ type: 'audio', pcm: -1 });
    const current = state.get(id);
    assert.deepEqual(messages.filter(m => m.type === 'audio'), current?.target
      ? [{ type: 'audio', id, generation: current.generation, pcm: i }] : []);
    assert.deepEqual(streams.filter(s => !s.closed).map(s => s.target).sort(),
      [...state.values()].map(s => s.target).filter(Boolean).sort());
  }
  room.close();
  room.audio(1, 10);
  assert.ok(streams.every(s => s.closed));
});
