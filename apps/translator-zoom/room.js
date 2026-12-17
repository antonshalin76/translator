export const targets = ['en', 'ru', 'de', 'es', 'fr', 'it', 'pt-BR', 'pl', 'uk', 'tr',
  'zh-Hans', 'ja', 'ko', 'ar', 'hi', 'nl', 'sv', 'cs', 'he', 'vi'];

export class Room {
  voices = new Map();
  closed = false;

  constructor(target, translate, send) {
    if (!targets.includes(target)) throw new Error('Invalid target');
    this.target = target;
    this.translate = translate;
    this.send = send;
  }

  audio(id, pcm) {
    if (this.closed) return;
    for (const [other, voice] of this.voices) {
      if (other !== id) voice.stream?.end();
    }
    if (![1, 2, 3].includes(id)) return;
    if (!this.voices.has(id)) {
      this.voices.set(id, { generation: -1 });
      this.send({ type: 'person', id, target: this.target });
      this.select({ id, generation: 0, target: this.target });
    }
    this.voices.get(id)?.stream?.push(pcm);
  }

  select({ id, generation, target }) {
    const voice = this.voices.get(id);
    if (this.closed || !voice || !Number.isSafeInteger(generation) || generation <= voice.generation) return;
    voice.generation = generation;
    voice.stream?.close();
    voice.stream = null;
    const status = state => this.send({ type: 'status', id, generation, state });
    if (target === '') return status('off');
    if (!targets.includes(target)) return status('error');
    status('connecting');
    try {
      voice.stream = this.translate(target, message => {
        if (this.closed || generation !== voice.generation || !voice.stream) return;
        if (message.type === 'status' && message.state === 'error') voice.stream = null;
        this.send({ ...message, id, generation });
      });
    } catch { status('error'); }
  }

  close() {
    this.closed = true;
    for (const { stream } of this.voices.values()) stream?.close();
    this.voices.clear();
  }
}
