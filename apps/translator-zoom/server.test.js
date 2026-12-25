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

async function blockedWrite(t, early = false, observer) {
  const provider = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  await once(provider, 'listening');
  const messages = [];
  let release, client;
  const send = WebSocket.prototype.send;
  t.mock.method(WebSocket.prototype, 'send', function (data, done) {
    if (!release && JSON.parse(data).realtimeInput?.audio) {
      client = this;
      release = done;
      return send.call(this, data);
    }
    return send.call(this, data, done);
  });
  let ready = false;
  const originals = [];
  const errors = [];
  const stream = translate('fixture', 'en', event => {
    if (event.state === 'ready') ready = true;
    if (event.state === 'error') errors.push(event);
    if (event.kind === 'original') originals.push(Buffer.from(event.pcm, 'base64'));
  },
    'ws://127.0.0.1:' + provider.address().port, observer);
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
  return { stream, release, messages, originals, client, errors };
}

test('a closing socket during eviction ends once without observing the pending write', async t => {
  const observed = [];
  const { stream, release, client, errors } = await blockedWrite(t, false, {
    audio() { observed.push('pcm'); },
    reset() { observed.push('gap'); },
    close() { observed.push('closed'); },
  });
  stream.push(Buffer.alloc(WINDOW, 2));
  stream.end();
  for (const i of [3, 4]) stream.push(Buffer.alloc(WINDOW, i));
  client.close();
  assert.equal(client.readyState, WebSocket.CLOSING);
  assert.doesNotThrow(() => stream.push(Buffer.alloc(WINDOW, 5)));
  release();
  assert.equal(errors.length, 1);
  assert.deepEqual(observed, ['closed']);
});

test('analysis resets at an evicted Zoom window after an in-flight write', async t => {
  const observed = [];
  const { stream, release, messages } = await blockedWrite(t, false, {
    audio(data) { observed.push(Buffer.from(data, 'base64')[0]); },
    reset() { observed.push('gap'); },
    close() {},
  });
  for (const i of [2, 3, 4, 5]) stream.push(Buffer.alloc(WINDOW, i));
  release();
  await until(() => messages.includes(5));
  assert.deepEqual(messages, [1, 3, 4, 5]);
  assert.deepEqual(observed, [1, 'gap', 3, 4, 5]);
});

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

test('translate observes PCM and deferred END in exact ws order across early, pending END and following turn', async t => {
  const provider = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  await once(provider, 'listening');
  const wire = [];
  const heldAudio = [];
  const rawSend = WebSocket.prototype.send;
  t.mock.method(WebSocket.prototype, 'send', function (data, done) {
    const parsed = JSON.parse(data);
    if (parsed.realtimeInput?.audio && heldAudio.length < 2) {
      heldAudio.push(done);
      return rawSend.call(this, data);
    }
    return rawSend.call(this, data, done);
  });

  const obsEvents = [];
  let closes = 0;
  const observer = {
    audio(b64) { obsEvents.push(['audio', Buffer.from(b64, 'base64')[0], wire.length]); },
    transcript(eligible) { obsEvents.push(['transcript', eligible]); },
    reset() { obsEvents.push(['reset']); },
    close() { closes++; },
  };
  let ready = false;
  const originals = [];
  const stream = translate('fixture', 'en', event => {
    if (event.state === 'ready') ready = true;
    if (event.kind === 'original') originals.push(Buffer.from(event.pcm, 'base64'));
  }, 'ws://127.0.0.1:' + provider.address().port, observer);
  t.after(() => { stream.close(); provider.close(); });

  const [socket] = await once(provider, 'connection');
  socket.on('message', raw => {
    const { setup, realtimeInput } = JSON.parse(raw);
    if (setup) socket.send('{"setupComplete":{}}');
    else wire.push(realtimeInput.audioStreamEnd ? 'end' : Buffer.from(realtimeInput.audio.data, 'base64')[0]);
  });
  await until(() => ready);

  // Early half 1 sent with delayed callback; nothing observed yet (not on enqueue).
  stream.push(Buffer.alloc(WINDOW / 2, 1), true);
  await until(() => wire.length === 1 && heldAudio.length === 1);
  assert.deepEqual(obsEvents, []);
  assert.equal(originals.length, 0);

  // Queue matching tail 2, end turn, and queue following turn 3 + end while write 1 is still pending.
  stream.push(Buffer.alloc(WINDOW / 2, 2));
  stream.end();
  stream.push(Buffer.alloc(WINDOW, 3));
  stream.end();
  assert.deepEqual(obsEvents, []);

  // Release write 1: observes 1 immediately before draining 2; 2 and END1 hit wire immediately,
  // END1 callback completes BEFORE held write 2 callback, and original [1, 2] plays without waiting.
  heldAudio[0]();
  await until(() => wire.length === 3 && heldAudio.length === 2);
  assert.deepEqual(wire, [1, 2, 'end']);
  assert.equal(originals.length, 1);
  assert.equal(originals[0].length, WINDOW);
  assert.equal(originals[0][0], 1);
  assert.equal(originals[0][WINDOW / 2], 2);
  // END1 callback already fired, but reset MUST wait for PCM 2 callback.
  await delay(20);
  assert.deepEqual(obsEvents, [['audio', 1, 1]]);

  // Release write 2: observes 2, then deferred reset, then drains and observes turn 3 + reset.
  heldAudio[1]();
  await until(() => wire.length === 5 && obsEvents.length === 5);
  assert.deepEqual(wire, [1, 2, 'end', 3, 'end']);
  assert.equal(originals.length, 2);
  assert.equal(originals[1][0], 3);
  assert.deepEqual(obsEvents.map(([k, v]) => (v === undefined ? [k] : [k, v])), [
    ['audio', 1],
    ['audio', 2],
    ['reset'],
    ['audio', 3],
    ['reset'],
  ]);
  // Verify audio 1 was observed strictly before draining 2 (wire length was still 1),
  // and audio 2 before draining 3 (wire length was still 3).
  assert.equal(obsEvents[0][2], 1);
  assert.equal(obsEvents[1][2], 3);

  // Empty/whitespace inputTranscription ignored; nonempty counted via boolean only.
  socket.send(JSON.stringify({ serverContent: { inputTranscription: { text: '' } } }));
  socket.send(JSON.stringify({ serverContent: { inputTranscription: { text: '   ' } } }));
  socket.send(JSON.stringify({ serverContent: { inputTranscription: { languageCode: 'en', text: 'private text' } } }));
  await until(() => obsEvents.length === 6);
  assert.deepEqual(obsEvents.at(-1), ['transcript', true]);

  stream.close();
  stream.close();
  assert.equal(closes, 1);
});

for (const hold of [false, true]) for (const outcome of ['success', 'failure', 'close', 'limit']) {
  test('translate keeps ws reset order when END lags, outcome=' + outcome + ', hold=' + hold, async t => {
    const provider = new WebSocketServer({ host: '127.0.0.1', port: 0 });
    await once(provider, 'listening');
    const wire = [];
    let releaseEnd, releaseAudio, confirmed = 0;
    const rawSend = WebSocket.prototype.send;
    t.mock.method(WebSocket.prototype, 'send', function (data, done) {
      const parsed = JSON.parse(data);
      if (!releaseEnd && parsed.realtimeInput?.audioStreamEnd) {
        releaseEnd = done;
        return rawSend.call(this, data);
      }
      if (parsed.realtimeInput?.audio) {
        if (hold && releaseEnd && !releaseAudio) {
          releaseAudio = done;
          return rawSend.call(this, data);
        }
        return rawSend.call(this, data, error => { if (!error) confirmed++; done(error); });
      }
      return rawSend.call(this, data, done);
    });

    const obsEvents = [];
    const observer = {
      audio(b64) { obsEvents.push(['audio', Buffer.from(b64, 'base64')[0]]); },
      transcript(eligible) { obsEvents.push(['transcript', eligible]); },
      reset() { obsEvents.push(['reset']); },
      close(loss) { obsEvents.push(['close', loss]); },
    };
    let ready = false, markerReceived = false, originals = 0;
    const stream = translate('fixture', 'en', e => {
      if (e.state === 'ready') ready = true;
      if (e.type === 'language') markerReceived = true;
      if (e.kind === 'original') originals++;
    },
      'ws://127.0.0.1:' + provider.address().port, observer);
    t.after(() => { stream.close(); provider.close(); });
    const [socket] = await once(provider, 'connection');
    socket.on('message', raw => {
      const { setup, realtimeInput } = JSON.parse(raw);
      if (setup) socket.send('{"setupComplete":{}}');
      else wire.push(realtimeInput.audioStreamEnd ? 'end' : Buffer.from(realtimeInput.audio.data, 'base64')[0]);
    });
    await until(() => ready);

    stream.push(Buffer.alloc(WINDOW, 0));
    await until(() => obsEvents.length === 1);
    stream.end();
    await until(() => releaseEnd != null);
    // Push next turn while END1 callback is still pending; wire MUST NOT wait for END1 callback.
    stream.push(Buffer.alloc(WINDOW, 2));
    await until(() => wire.length === 3 && (hold ? releaseAudio != null : confirmed === 2));
    assert.deepEqual(wire, [0, 'end', 2]);
    const markers = outcome === 'limit' ? 15 : 1;
    for (let i = 1; i <= markers; i++) {
      const data = { text: 'test', languageCode: i === markers ? 'en' : undefined };
      socket.send(JSON.stringify({ serverContent: { inputTranscription: data } }));
    }
    await until(() => markerReceived);
    assert.equal(originals, 2);
    if (outcome !== 'limit') assert.deepEqual(obsEvents, [['audio', 0]]);
    if (outcome === 'success') {
      releaseEnd();
      if (hold) {
        assert.deepEqual(obsEvents, [['audio', 0], ['reset']]);
        releaseAudio();
      }
      assert.deepEqual(obsEvents, [['audio', 0], ['reset'], ['audio', 2], ['transcript', false]]);
      return;
    }
    if (outcome === 'close') stream.close();
    releaseEnd(outcome === 'failure' ? new Error('send failure') : undefined);
    if (hold) releaseAudio(); // Late completion cannot alter a detached report.
    if (outcome === 'limit') {
      stream.push(Buffer.alloc(WINDOW, 3));
      stream.end();
      await until(() => wire.length === 5);
      assert.deepEqual(wire, [0, 'end', 2, 3, 'end']);
      assert.equal(originals, 3);
    }
    stream.close();
    assert.deepEqual(obsEvents, [['audio', 0], ['close', { samples: hold ? 0 : WINDOW / 2, markers }]]);
  });
}

test('translate skips rejected PCM observation on send failure and tolerates unavailable or failing observers', async t => {
  const provider = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  await once(provider, 'listening');
  let failNextAudio = false;
  const rawSend = WebSocket.prototype.send;
  t.mock.method(WebSocket.prototype, 'send', function (data, done) {
    const parsed = JSON.parse(data);
    if (failNextAudio && parsed.realtimeInput?.audio) {
      failNextAudio = false;
      queueMicrotask(() => done?.(new Error('send failed')));
      return;
    }
    return rawSend.call(this, data, done);
  });

  const peers = [];
  provider.on('connection', socket => {
    const wire = [];
    peers.push({ socket, wire });
    socket.on('message', raw => {
      const { setup, realtimeInput } = JSON.parse(raw);
      if (setup) socket.send('{"setupComplete":{}}');
      else wire.push(realtimeInput.audioStreamEnd ? 'end' : Buffer.from(realtimeInput.audio.data, 'base64')[0]);
    });
  });

  // 1) Failed send never observes rejected PCM and closes observer on error.
  const observed = [];
  let closedCount = 0;
  const statuses = [];
  const failing = translate('fixture', 'en', e => { if (e.type === 'status') statuses.push(e.state); },
    'ws://127.0.0.1:' + provider.address().port, {
      audio(b64) { observed.push(Buffer.from(b64, 'base64')[0]); },
      transcript() {},
      reset() { observed.push('reset'); },
      close() { closedCount++; },
    });
  t.after(() => { failing.close(); provider.close(); });
  await until(() => statuses.includes('ready'));
  failing.push(Buffer.alloc(WINDOW, 7));
  await until(() => observed.length === 1);
  failNextAudio = true;
  failing.push(Buffer.alloc(WINDOW, 8));
  await until(() => statuses.includes('error'));
  assert.deepEqual(observed, [7]);
  assert.equal(closedCount, 1);

  // 2) Unavailable (null) and throwing/backpressured observers keep exact provider wire & originals.
  const brokenObserver = {
    audio() { throw new Error('saturated'); },
    transcript() { throw new Error('saturated'); },
    reset() { throw new Error('saturated'); },
    close() { throw new Error('saturated'); },
  };
  for (const obs of [null, brokenObserver]) {
    const idx = peers.length;
    let ready = false;
    const originals = [];
    const stream = translate('fixture', 'en', e => {
      if (e.state === 'ready') ready = true;
      if (e.kind === 'original') originals.push(Buffer.from(e.pcm, 'base64')[0]);
    }, 'ws://127.0.0.1:' + provider.address().port, obs);
    t.after(() => stream.close());
    await until(() => ready);
    stream.push(Buffer.alloc(WINDOW, 4));
    stream.end();
    stream.push(Buffer.alloc(WINDOW, 5));
    stream.end();
    await until(() => peers[idx]?.wire.length === 4);
    assert.deepEqual(peers[idx].wire, [4, 'end', 5, 'end']);
    assert.deepEqual(originals, [4, 5]);
    stream.close();
  }
});

test('Room passes isolated voice slot ids through server.js translate factory and cleans up on select/close', async t => {
  const provider = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  await once(provider, 'listening');
  provider.on('connection', socket => {
    socket.on('message', raw => {
      if (JSON.parse(raw).setup) socket.send('{"setupComplete":{}}');
    });
  });

  const created = [];
  let emitAudio, triggerPrepare;
  const player = await createPlayer('fixture', {
    list: async () => [{ id: 'zoom' }],
    record(_source, audio, _fail, prepare) {
      emitAudio = audio;
      triggerPrepare = prepare;
      return () => {};
    },
    geminiUrl: 'ws://127.0.0.1:' + provider.address().port,
    observe(id) {
      const entry = { id, audio: [], resets: 0, closed: 0 };
      created.push(entry);
      return {
        audio(b64) { entry.audio.push(Buffer.from(b64, 'base64')[0]); },
        transcript() {},
        reset() { entry.resets++; },
        close() { entry.closed++; },
      };
    },
  });
  t.after(() => { player.close(); provider.close(); });

  const socket = new WebSocket(player.origin + '/listen', ['translator', player.capability], { origin: player.origin });
  await once(socket, 'open');
  socket.send(JSON.stringify({ target: 'ru', source: 'zoom' }));
  await until(() => emitAudio);

  triggerPrepare();
  assert.deepEqual(created.map(c => c.id), [1]);
  emitAudio(1, Buffer.alloc(WINDOW, 11));
  emitAudio(2, Buffer.alloc(WINDOW, 22));
  await until(() => created.length === 2 && created[0].audio.length === 1 && created[1].audio.length === 1);
  assert.deepEqual(created.map(c => c.id), [1, 2]);
  assert.deepEqual(created[0].audio, [11]);
  assert.deepEqual(created[1].audio, [22]);

  // Changing target for voice 1 closes old voice-1 observer and creates a fresh voice-1 observer.
  socket.send(JSON.stringify({ id: 1, generation: 1, target: 'es' }));
  await until(() => created.length === 3 && created[0].closed === 1);
  assert.equal(created[2].id, 1);
  assert.equal(created[1].closed, 0);

  socket.close();
  await until(() => created.every(c => c.closed === 1));
});
