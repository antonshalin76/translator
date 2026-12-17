import { execFile, spawn } from 'node:child_process';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';
import { isMainThread, parentPort, Worker } from 'node:worker_threads';
import sherpa from 'sherpa-onnx-node';

const run = promisify(execFile);
export const WINDOW = 48 * 512 * 2;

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
export function capture(source, receive, fail) {
  const worker = new Worker(new URL(import.meta.url));
  const child = spawn('parec', ['--monitor-stream=' + source.index, '--device=' + source.monitor,
    '--raw', '--format=s16le', '--channels=1', '--rate=16000', '--latency-msec=60'],
  { stdio: ['ignore', 'pipe', 'ignore'] });
  let closed = false;
  let timer, active, waiting, buffer = Buffer.alloc(0);
  function close() {
    if (closed) return;
    closed = true;
    clearTimeout(timer);
    active = waiting = undefined;
    buffer = Buffer.alloc(0);
    // Forcing termination during a native ONNX call can abort the Node process.
    worker.postMessage(null);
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
  worker.on('error', lost).on('exit', lost);
  worker.on('message', id => {
    if (closed) return;
    try {
      receive(id, active);
      if (closed) return;
      active = waiting;
      waiting = undefined;
      if (active) worker.postMessage(active);
    } catch { lost(); }
  });
  child.stdout.on('data', chunk => {
    if (closed) return;
    buffer = Buffer.concat([buffer, chunk]);
    while (!closed && buffer.length >= WINDOW) {
      const pcm = buffer.subarray(0, WINDOW);
      buffer = buffer.subarray(WINDOW);
      // Keep only the latest waiting window during CPU overload.
      if (active) waiting = pcm;
      else {
        active = pcm;
        worker.postMessage(active);
      }
    }
  });
  timer = setTimeout(check, 1500);
  return close;
}

if (!isMainThread) {
  const classify = classifier();
  parentPort.on('message', pcm => {
    if (pcm === null) parentPort.close();
    else parentPort.postMessage(classify(Buffer.from(pcm)));
  });
}

function unit(vector) {
  const norm = Math.hypot(...vector);
  if (!norm || !Number.isFinite(norm)) throw new Error('Invalid speaker embedding');
  return vector.map(x => x / norm);
}

// Keep thresholds and window size in sync with Android ZoomClassifier.
export function classifier() {
  const extractor = new sherpa.SpeakerEmbeddingExtractor({
    model: fileURLToPath(new URL('./.model-cache/model/wespeaker_en_voxceleb_resnet34_LM.onnx', import.meta.url)),
    numThreads: 2, provider: 'cpu', debug: false,
  });
  const profiles = [];
  return pcm => {
    if (pcm.length !== WINDOW) throw new Error('Expected one audio window');
    const samples = new Float32Array(WINDOW / 2);
    let energy = 0;
    for (let i = 0; i < samples.length; i++) {
      samples[i] = pcm.readInt16LE(i * 2) / 32768;
      energy += samples[i] ** 2;
    }
    if (energy < samples.length * 0.003 ** 2) return 0;
    const stream = extractor.createStream();
    stream.acceptWaveform({ samples, sampleRate: 16000 });
    stream.inputFinished();
    const voice = unit(extractor.compute(stream, false));
    const scores = profiles.map(p => p.reduce((sum, x, i) => sum + x * voice[i], 0));
    const best = Math.max(...scores);
    if (best < 0.28 && profiles.length < 3) return profiles.push(voice);
    const match = scores.indexOf(best);
    if (best > 0.32) profiles[match] = unit(profiles[match].map((x, i) => 0.8 * x + 0.2 * voice[i]));
    return match + 1;
  };
}
