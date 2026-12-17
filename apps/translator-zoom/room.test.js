import assert from 'node:assert/strict';
import { once } from 'node:events';
import { test } from 'node:test';
import { Worker } from 'node:worker_threads';
import sherpa from 'sherpa-onnx-node';
import { classifier, WINDOW } from './zoom.js';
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

test('three anonymous voices, held-out speech, one channel on overlap, reset on a new call', () => {
  const classify = classifier();
  assert.equal(classify(Buffer.alloc(WINDOW)), 0);
  const first = names.map(name => windows(name)[0]);
  assert.deepEqual(first.map(classify), [1, 2, 3]);
  assert.deepEqual(names.map(name => windows(name + '-test').map(classify)), [[1, 1, 1], [2, 2, 2, 2, 2], [3, 3]]);
  const overlap = Buffer.alloc(WINDOW);
  for (let i = 0; i < WINDOW; i += 2) {
    overlap.writeInt16LE((first[0].readInt16LE(i) + first[1].readInt16LE(i)) / 2, i);
  }
  assert.ok([1, 2, 3].includes(classify(overlap)));
  assert.equal(classifier()(first[2]), 1);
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
