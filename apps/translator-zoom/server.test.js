import assert from 'node:assert/strict';
import { once } from 'node:events';
import { setTimeout as delay } from 'node:timers/promises';
import { test } from 'node:test';
import sherpa from 'sherpa-onnx-node';
import { WebSocket, WebSocketServer } from 'ws';
import { createPlayer } from './server.js';
import { voiceWindows, WINDOW } from './zoom.js';
import { translate } from './gemini.js';

async function until(check) {
  for (let i = 0; i < 300; i++) {
    if (check()) return;
    await delay(10);
  }
  assert.fail('Expected event did not arrive');
}

test('only the authorized local browser can capture a currently available source', async t => {
  let calls = 0;
  const player = await createPlayer('fixture', {
    list: async () => [{ id: 'audio', name: 'Zoom' }],
    record() { calls++; },
  });
  t.after(() => player.close());
  const { origin, capability } = player;
  const ws = (site, token) => new WebSocket(origin + '/listen', ['translator', token], { origin: site });
  assert.equal((await fetch(origin + '/streams')).status, 403);
  const options = { headers: { Authorization: 'Bearer ' + capability } };
  assert.deepEqual(await (await fetch(origin + '/streams', options)).json(), [{ id: 'audio', name: 'Zoom' }]);
  await assert.rejects(once(ws('https://example.com', capability), 'open'));
  await assert.rejects(once(ws(origin, 'wrong'), 'open'));
  const socket = ws(origin, capability);
  await once(socket, 'open');
  socket.send(JSON.stringify({ target: 'ru', source: 'gone' }));
  await once(socket, 'close');
  assert.equal(calls, 0);
});

test('capture → native model → separate Gemini sockets → labeled playout and independent errors', async t => {
  const provider = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  await once(provider, 'listening');
  const peers = [];
  provider.on('connection', socket => {
    const peer = { socket, audio: [] };
    peers.push(peer);
    socket.on('message', raw => {
      const { setup, realtimeInput } = JSON.parse(raw);
      if (setup) {
        assert.deepEqual(setup.generationConfig.speechConfig, {
          voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Kore' } },
        });
        peer.target = setup.generationConfig.translationConfig.targetLanguageCode;
        socket.send('{"setupComplete":{}}');
      } else if (realtimeInput.audio) peer.audio.push(realtimeInput.audio.data);
      else peer.ended = realtimeInput.audioStreamEnd;
    });
  });
  let receive, lost, stopped = false, classified = 0;
  const player = await createPlayer('fixture', {
    list: async () => [{ id: 'zoom' }],
    record(source, audio, fail, prepare) {
      assert.equal(source.id, 'zoom');
      const input = voiceWindows((...args) => { classified++; audio(...args); }, fail, prepare);
      receive = input.write;
      lost = fail;
      return () => { input.close(); stopped = true; };
    },
    geminiUrl: 'ws://127.0.0.1:' + provider.address().port,
  });
  t.after(() => { player.close(); provider.close(); });
  const { origin, capability } = player;
  const socket = new WebSocket(origin + '/listen', ['translator', capability], { origin });
  const messages = [];
  socket.on('message', raw => messages.push(JSON.parse(raw)));
  await once(socket, 'open');
  socket.send(JSON.stringify({ target: 'ru', source: 'zoom' }));
  await until(() => receive);
  receive(Buffer.alloc(WINDOW));
  await until(() => classified === 1);
  assert.equal(peers.length, 0);
  const windows = ['fangjun', 'leijun'].map(name => {
    const { samples } = sherpa.readWave('.model-cache/samples/' + name + '-sr-1.wav');
    return Buffer.from(Int16Array.from(samples.slice(0, WINDOW / 2), x => x * 32768).buffer);
  });
  const half = WINDOW / 2;
  receive(windows[0].subarray(0, half));
  await until(() => peers[0]?.target === 'ru');
  assert.deepEqual(peers[0].audio, []);
  assert.ok(!messages.some(m => m.type === 'person'));
  receive(windows[0].subarray(half));
  receive(windows[1]);
  await until(() => peers.length === 2 && peers.every(p => p.audio.length));
  for (const [i, p] of peers.entries()) {
    assert.deepEqual(p.audio, [windows[i].toString('base64')]);
    p.socket.send(JSON.stringify({ serverContent: {
      inputTranscription: { languageCode: i ? 'fr' : 'en', text: 'private' },
      modelTurn: { parts: [{ inlineData: { mimeType: 'audio/pcm;rate=24000', data: i ? 'AgA=' : 'AQA=' } }] },
    } }));
  }
  await until(() => messages.filter(m => m.kind === 'translation').length === 2);
  assert.equal(peers[0].ended, true);
  assert.ok(!JSON.stringify(messages).includes('private'));
  for (const id of [1, 2]) {
    assert.ok(messages.some(m => m.id === id && m.code === (id === 1 ? 'en' : 'fr')));
    assert.ok(messages.some(m => m.id === id && m.kind === 'translation' && m.pcm === (id === 1 ? 'AQA=' : 'AgA=')));
  }
  receive(windows[1].subarray(0, half));
  await until(() => peers[1].audio.length === 2);
  assert.equal(messages.filter(m => m.kind === 'original' && m.id === 2).length, 1);
  receive(windows[1].subarray(half));
  await until(() => peers[1].audio.length === 3 &&
    messages.filter(m => m.kind === 'original' && m.id === 2).length === 2);
  assert.ok(Buffer.concat(peers[1].audio.slice(1).map(data => Buffer.from(data, 'base64'))).equals(windows[1]));
  assert.deepEqual(messages.filter(m => m.kind === 'original' && m.id === 2).map(m => m.pcm),
    [windows[1].toString('base64'), windows[1].toString('base64')]);
  socket.send(JSON.stringify({ id: 1, generation: 1, target: 'es' }));
  await until(() => peers[2]?.target === 'es' && peers[0].socket.readyState === WebSocket.CLOSED);
  peers[2].socket.send('{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm","data":"A"}}]}}}');
  await until(() => messages.some(m => m.id === 1 && m.state === 'error'));
  receive(windows[1]);
  await until(() => peers[1].audio.length === 5);
  lost();
  await until(() => stopped && peers.every(p => p.socket.readyState === WebSocket.CLOSED));
});

test('slow setup drains all three windows and keeps the turn boundary', async t => {
  const provider = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  await once(provider, 'listening');
  const messages = [], events = [];
  const stream = translate('fixture', 'ru', event => events.push(event), 'ws://127.0.0.1:' + provider.address().port);
  t.after(() => { stream.close(); provider.close(); });
  stream.push(Buffer.alloc(WINDOW, 1));
  stream.push(Buffer.alloc(WINDOW / 2, 2), true);
  stream.push(Buffer.alloc(WINDOW / 2, 2));
  stream.end();
  stream.push(Buffer.alloc(WINDOW, 3));
  const [socket] = await once(provider, 'connection');
  socket.on('message', raw => {
    const { setup, realtimeInput } = JSON.parse(raw);
    if (setup) socket.send('{"setupComplete":{}}');
    else messages.push(realtimeInput.audioStreamEnd ? 'end' : Buffer.from(realtimeInput.audio.data, 'base64')[0]);
  });
  await until(() => messages.length === 4);
  assert.deepEqual(messages, [1, 2, 'end', 3]);
  assert.ok(events.filter(e => e.kind === 'original').every(e => Buffer.from(e.pcm, 'base64').length === WINDOW));
  assert.deepEqual(events.filter(e => e.kind === 'original').map(e => Buffer.from(e.pcm, 'base64')[0]), [1, 2, 3]);
});

async function blockedWrite(t, early = false) {
  const provider = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  await once(provider, 'listening');
  const messages = [];
  let release;
  const send = WebSocket.prototype.send;
  t.mock.method(WebSocket.prototype, 'send', function (data, done) {
    if (!release && JSON.parse(data).realtimeInput?.audio) {
      release = done;
      return send.call(this, data);
    }
    return send.call(this, data, done);
  });
  let ready = false;
  const originals = [];
  const stream = translate('fixture', 'en', event => {
    if (event.state === 'ready') ready = true;
    if (event.kind === 'original') originals.push(Buffer.from(event.pcm, 'base64'));
  },
    'ws://127.0.0.1:' + provider.address().port);
  t.after(() => { stream.close(); provider.close(); });
  const [socket] = await once(provider, 'connection');
  socket.on('message', raw => {
    const { setup, realtimeInput } = JSON.parse(raw);
    if (setup) socket.send('{"setupComplete":{}}');
    else messages.push(realtimeInput.audioStreamEnd ? 'end' : Buffer.from(realtimeInput.audio.data, 'base64')[0]);
  });
  await until(() => ready);
  stream.push(Buffer.alloc(early ? WINDOW / 2 : WINDOW, 1), early);
  await until(() => messages.length === 1);
  return { stream, release, messages, originals };
}

for (const overload of [false, true]) {
  test('a stalled early write preserves its tail and turn boundary, overload=' + overload, async t => {
    const { stream, release, messages, originals } = await blockedWrite(t, true);
    stream.push(Buffer.alloc(WINDOW / 2, 2));
    if (overload) stream.push(Buffer.alloc(WINDOW, 6));
    stream.end();
    for (const id of [3, 4, 5]) stream.push(Buffer.alloc(WINDOW, id));
    stream.end();
    release();
    await until(() => messages.at(-1) === 'end' && messages.includes(5));
    assert.deepEqual(messages, [1, 2, 'end', 3, 4, 5, 'end']);
    assert.equal(originals[0].length, WINDOW);
    assert.equal(originals[0][WINDOW / 2], 2);
  });
}

test('a blocked write cannot split continuous speech ahead of a queued window', async t => {
  const { stream, release, messages } = await blockedWrite(t);
  await delay(1400);
  stream.push(Buffer.alloc(WINDOW, 2));
  await delay(1000);
  assert.deepEqual(messages, [1]);
  release();
  await until(() => messages.length === 3);
  assert.deepEqual(messages, [1, 2, 'end']);
});

test('evicting old audio retains a single boundary after the last transmitted window', async t => {
  const { stream, release, messages } = await blockedWrite(t);
  stream.push(Buffer.alloc(WINDOW, 2));
  stream.end();
  for (const id of [3, 4, 5]) stream.push(Buffer.alloc(WINDOW, id));
  stream.end();
  release();
  await until(() => messages.length === 6);
  assert.deepEqual(messages, [1, 'end', 3, 4, 5, 'end']);
});
