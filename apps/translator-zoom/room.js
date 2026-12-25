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

  prepare() {
    if (this.closed || this.pending || this.voices.size) return;
    this.pending = { generation: 0 };
    this.expiry = setTimeout(() => this.discard(), 2186);
    this.open(1, this.pending, this.target);
  }

  discard() {
    clearTimeout(this.expiry);
    this.pending?.stream?.close();
    this.pending = null;
  }

  audio(id, pcm, early = false) {
    if (this.closed) return;
    if (this.pending && id !== 1) this.discard();
    for (const [other, voice] of this.voices) {
      if (other !== id) voice.stream?.end();
    }
    if (![1, 2, 3].includes(id)) return;
    if (!this.voices.has(id)) {
      const voice = this.pending ?? { generation: 0 };
      this.voices.set(id, voice);
      this.send({ type: 'person', id, target: this.target });
      if (this.pending) {
        clearTimeout(this.expiry);
        this.pending = null;
        this.send({ type: 'status', id, generation: 0, state: voice.state });
      } else this.open(id, voice, this.target);
    }
    this.voices.get(id)?.stream?.push(pcm, early);
  }

  select({ id, generation, target }) {
    const voice = this.voices.get(id);
    if (this.closed || !voice || !Number.isSafeInteger(generation) || generation <= voice.generation) return;
    voice.generation = generation;
    voice.stream?.close();
    voice.stream = null;
    this.open(id, voice, target);
  }

  open(id, voice, target) {
    const { generation } = voice;
    const status = state => {
      if (this.pending === voice && state === 'error') return this.discard();
      if (this.pending === voice) voice.state = state;
      else this.send({ type: 'status', id, generation, state });
    };
    if (target === '') return status('off');
    if (!targets.includes(target)) return status('error');
    status('connecting');
    try {
      voice.stream = this.translate(target, message => {
        if (this.closed || generation !== voice.generation || !voice.stream) return;
        if (this.pending !== voice && this.voices.get(id) !== voice) return;
        if (message.type === 'status' && message.state === 'error') voice.stream = null;
        if (message.type === 'status') status(message.state);
        else if (this.pending !== voice) this.send({ ...message, id, generation });
      }, id);
    } catch { status('error'); }
  }

  close() {
    this.closed = true;
    this.discard();
    for (const { stream } of this.voices.values()) stream?.close();
    this.voices.clear();
  }
}
