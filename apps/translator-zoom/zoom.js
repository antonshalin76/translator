import { execFile, spawn } from 'node:child_process';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';
import { isMainThread, parentPort, Worker } from 'node:worker_threads';
import sherpa from 'sherpa-onnx-node';

const run = promisify(execFile);
export const WINDOW = 48 * 512 * 2;
const HALF = WINDOW / 2;

async function list(type) {
  const { stdout } = await run('pactl', ['-f', 'json', 'list', type], {
    timeout: 3000, env: { ...process.env, LC_ALL: 'C.UTF-8' },
  });
  return JSON.parse(stdout);
}

export async function sources() {
  const [inputs, sinks] = await Promise.all([list('sink-inputs'), list('sinks')]);
  const result = [];
  for (const { index, sink, client, properties } of inputs) {
    const output = sinks.find(item => item.index === sink);
    const name = properties['application.name'];
    if (!name || client == null || !Number.isInteger(index) || !output?.monitor_source
        || output.monitor_source !== output.name + '.monitor') continue;
    const id = JSON.stringify([index, client, properties['object.serial'], name, output.monitor_source]);
    result.push({ id, name: name + ' · ' + index, index, monitor: output.monitor_source });
  }
  return result;
}

// Never substitute a whole output device or the default microphone for a lost stream.
export function capture(source, receive, fail, prepare) {
  const windows = voiceWindows(receive, lost, prepare);
  const child = spawn('parec', ['--monitor-stream=' + source.index, '--device=' + source.monitor,
    '--raw', '--format=s16le', '--channels=1', '--rate=16000', '--latency-msec=60'],
  { stdio: ['ignore', 'pipe', 'ignore'] });
  let closed = false;
  let timer;
  function close() {
    if (closed) return;
    closed = true;
    clearTimeout(timer);
    windows.close();
    child.kill();
  }
  function lost() {
    if (closed) return;
    close();
    fail();
  }
  async function check() {
    try {
      if (!(await sources()).some(s => s.id === source.id)) return lost();
      if (!closed) timer = setTimeout(check, 1500);
    } catch { lost(); }
  }
  child.on('error', lost).on('exit', lost);
  child.stdout.on('data', windows.write);
  timer = setTimeout(check, 1500);
  return close;
}

export function voiceWindows(receive, fail, prepare) {
  const worker = new Worker(new URL(import.meta.url));
  let closed = false, active = false, enrolled = false, early = 0;
  let buffer = Buffer.alloc(0);
  function close() {
    if (closed) return;
    closed = true;
    buffer = Buffer.alloc(0);
    // Forcing termination during a native ONNX call can abort the Node process.
    worker.postMessage(null);
  }
  function lost() {
    if (closed) return;
    close();
    fail();
  }
  function drain() {
    if (closed || active) return;
    // Earlier silent windows must finish before their end events can cancel preparation.
    if (prepare && audible(buffer.subarray(0, WINDOW))) {
      prepare();
      prepare = undefined;
    }
    const size = early === undefined ? HALF : WINDOW;
    if (buffer.length < size) return;
    active = true;
    worker.postMessage(buffer.subarray(0, size));
  }
  worker.on('error', lost).on('exit', lost);
  worker.on('message', id => {
    if (closed) return;
    try {
      if (early === undefined) {
        early = id;
        if (id) receive(id, buffer.subarray(0, HALF), true);
      } else {
        // Keep the original window boundaries even after an early match.
        const pcm = buffer.subarray(early ? HALF : 0, WINDOW);
        buffer = buffer.subarray(WINDOW);
        receive(id, pcm);
        if (id) enrolled = true;
        early = enrolled ? undefined : 0;
      }
      active = false;
      drain();
    } catch { lost(); }
  });
  function write(chunk) {
    if (closed) return;
    buffer = Buffer.concat([buffer, chunk]);
    // Keep the active pair and two latest complete windows under overload.
    const count = Math.floor(buffer.length / WINDOW);
    if (count > 3) buffer = Buffer.concat([
      buffer.subarray(0, WINDOW), buffer.subarray((count - 2) * WINDOW),
    ]);
    drain();
  }
  return { write, close };
}

if (!isMainThread) {
  const classify = classifier();
  let early = 0;
  parentPort.on('message', pcm => {
    if (pcm === null) return parentPort.close();
    const id = classify(Buffer.from(pcm), { early });
    early = pcm.length === HALF ? id : 0;
    parentPort.postMessage(id);
  });
}

function unit(vector) {
  const norm = Math.hypot(...vector);
  if (!norm || !Number.isFinite(norm)) throw new Error('Invalid speaker embedding');
  return vector.map(x => x / norm);
}

function audible(pcm) {
  const samples = Math.floor(pcm.length / 2);
  let energy = 0;
  for (let i = 0; i < samples; i++) energy += pcm.readInt16LE(i * 2) ** 2;
  return samples > 0 && energy >= samples * (32768 * 0.003) ** 2;
}

// Keep thresholds and window size in sync with Android ZoomClassifier.
export function classifier() {
  const extractor = new sherpa.SpeakerEmbeddingExtractor({
    model: fileURLToPath(new URL('./.model-cache/model/wespeaker_en_voxceleb_resnet34_LM.onnx', import.meta.url)),
    numThreads: 2, provider: 'cpu', debug: false,
  });
  const profiles = [];
  return function classify(pcm, { early = 0, continuation = 0 } = {}) {
    const probe = pcm.length === HALF;
    if (!probe && pcm.length !== WINDOW) throw new Error('Expected one audio window');
    if (early && !probe) {
      // A clear mid-window switch must not update either speaker with mixed speech.
      const tail = classify(pcm.subarray(HALF), { continuation: early });
      if (tail !== early) return tail;
    }
    if ((probe && !profiles.length) || !audible(pcm)) return 0;
    const samples = new Float32Array(pcm.length / 2);
    for (let i = 0; i < samples.length; i++) samples[i] = pcm.readInt16LE(i * 2) / 32768;
    const stream = extractor.createStream();
    stream.acceptWaveform({ samples, sampleRate: 16000 });
    stream.inputFinished();
    const voice = unit(extractor.compute(stream, false));
    const scores = profiles.map(p => p.reduce((sum, x, i) => sum + x * voice[i], 0));
    const best = Math.max(...scores);
    if (best < 0.28) return !probe && !early && profiles.length < 3 ? profiles.push(voice) : 0;
    const match = scores.indexOf(best);
    if (early && early !== match + 1) return 0;
    if (scores.some((score, i) => i !== match && best - score < 0.12)) return 0;
    // A continuation must independently clear the profile update threshold and
    // still match the full window. A speaker change needs a fresh strong match.
    if (probe) return (continuation === match + 1 ? best > 0.32 : best >= 0.50) ? match + 1 : 0;
    if (best > 0.32) profiles[match] = unit(profiles[match].map((x, i) => 0.8 * x + 0.2 * voice[i]));
    return match + 1;
  };
}
