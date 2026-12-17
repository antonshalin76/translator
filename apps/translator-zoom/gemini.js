import WebSocket from 'ws';

const endpoint = 'wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent';

export function translate(key, target, emit, url = endpoint) {
  const socket = new WebSocket(url, {
    headers: { 'x-goog-api-key': key }, handshakeTimeout: 8000,
    maxPayload: 1024 * 1024, perMessageDeflate: false,
  });
  const setupTimer = setTimeout(fail, 12000);
  let ready = false, closed = false, gap, language, writing, turnOpen = false;
  const queued = [];

  function close() {
    closed = true;
    clearTimeout(setupTimer);
    clearTimeout(writing);
    clearTimeout(gap);
    queued.length = 0;
    socket.terminate();
  }

  function fail() {
    if (closed) return;
    close();
    emit({ type: 'status', state: 'error' });
  }

  function send(payload, done) {
    if (closed) return;
    if (socket.readyState !== WebSocket.OPEN) return fail();
    socket.send(JSON.stringify(payload), error => {
      if (error) fail();
      else if (!closed) done?.();
    });
  }

  function push(pcm) {
    if (closed) return;
    // A dropped window can still end the last turn already written to Gemini.
    if (queued.length === 3 && queued.shift().ended) finishTurn();
    if (closed) return;
    queued.push({ pcm, ended: false });
    // Track speech arrival, even while a previous write is outstanding.
    clearTimeout(gap);
    gap = setTimeout(end, 2186);
    drain();
  }

  // One outstanding PCM write, including when setup completes after several windows.
  function drain() {
    if (!ready || closed || writing || !queued.length) return;
    const { pcm, ended } = queued.shift();
    const data = pcm.toString('base64');
    writing = setTimeout(fail, 8000);
    send({ realtimeInput: { audio: { mimeType: 'audio/pcm;rate=16000', data } } }, () => {
      clearTimeout(writing);
      writing = undefined;
      drain();
    });
    if (closed) return;
    turnOpen = true;
    emit({ type: 'audio', kind: 'original', pcm: data });
    if (ended) finishTurn();
  }

  function end() {
    if (!gap) return;
    clearTimeout(gap);
    gap = undefined;
    if (queued.length) queued.at(-1).ended = true;
    else finishTurn();
  }

  function finishTurn() {
    if (!turnOpen) return;
    turnOpen = false;
    send({ realtimeInput: { audioStreamEnd: true } });
  }

  socket.on('error', fail).on('close', fail);
  socket.on('open', () => send({ setup: {
    model: 'models/gemini-4-live-translate',
    inputAudioTranscription: {},
    generationConfig: {
      responseModalities: ['AUDIO'],
      translationConfig: { targetLanguageCode: target, echoTargetLanguage: false },
    },
  } }));
  socket.on('message', raw => {
    if (closed) return;
    try {
      const event = JSON.parse(raw);
      if (event.error) return fail();
      if (event.setupComplete && !ready) {
        ready = true;
        clearTimeout(setupTimer);
        emit({ type: 'status', state: 'ready' });
        drain();
      }
      const content = event.serverContent;
      if (!ready || !content) return;
      const code = content.inputTranscription?.languageCode;
      if (typeof code === 'string' && code.length <= 63 && code !== language) {
        try {
          const tag = new Intl.Locale(code).language;
          if (tag && !['und', 'mul', 'zxx'].includes(tag)
              && new Intl.DisplayNames('en', { type: 'language', fallback: 'none' }).of(tag)) {
            language = code;
            emit({ type: 'language', code: tag });
          }
        } catch { /* Ignore invalid language metadata without losing speech. */ }
      }
      for (const { inlineData } of content.modelTurn?.parts ?? []) {
        if (!inlineData) continue;
        const { mimeType, data } = inlineData;
        if (!/^audio\/pcm(?:; *rate=24000)?$/.test(mimeType) || typeof data !== 'string'
            || data.length > 192000 || !data.length || data.length % 4 || Buffer.byteLength(data, 'base64') % 2
            || !/^[A-Za-z0-9+/]+={0,2}$/.test(data)) return fail();
        emit({ type: 'audio', kind: 'translation', pcm: data });
      }
    } catch {
      fail();
    }
  });
  return { push, end, close };
}
