import { targets } from './room.js';

const labels = {
  title: ['Individual voices', 'Голоса участников'],
  help: ['Audio and privacy', 'Звук и конфиденциальность'],
  notice: ['Get consent first. Start sends speech from the selected app to Gemini in up to three billable sessions. Voice matching runs locally and can confuse overlapping speakers.',
    'Получите согласие участников. После старта речь выбранного приложения передаётся в Gemini. Возможна оплата до трёх сессий. Устройство может перепутать голоса, особенно при перебивании.'],
  instructions: ['Disable mixed incoming translation. Choose only the Zoom playback stream. The original slider adds a delayed copy. Zoom keeps playing its own audio.',
    'Отключите обычный входящий перевод. Выберите только поток воспроизведения Zoom. Ползунок «Оригинал» добавит копию с задержкой. Сам Zoom продолжит воспроизводить звук.'],
  connect: ['Start translation', 'Начать перевод'], stop: ['Stop', 'Остановить'],
  playback: ['Playback', 'Источник'], refresh: ['Refresh streams', 'Обновить список'],
  choose: ['Choose a stream', 'Выберите поток'], voice: ['Voice', 'Голос'],
  resume: ['Audio paused · Resume', 'Звук приостановлен · Возобновить'],
  translate: ['Translate', 'Переводить'], target: ['Translate into', 'Переводить на'],
  original: ['Original', 'Оригинал'], translation: ['Translation', 'Перевод'],
  live: ['Listening · Speech goes to Gemini', 'Слушаю · Речь передаётся в Gemini'],
  connecting: ['Connecting…', 'Подключение…'], ready: ['Listening', 'Слушаю'],
  error: ['Connection failed. Try again.', 'Нет связи. Попробуйте снова.'],
  off: ['', ''], source: ['Speaking', 'Язык речи'],
};
const capability = location.hash.slice(1) || sessionStorage.getItem('access');
if (location.hash) {
  sessionStorage.setItem('access', capability);
  history.replaceState(null, '', '/');
}
const setup = document.querySelector('#setup');
const streams = document.querySelector('#streams');
const initial = document.querySelector('#target');
const refresh = document.querySelector('#refresh');
const connect = document.querySelector('#connect');
const resume = document.querySelector('#resume');
const locale = document.querySelector('#locale');
const status = document.querySelector('#status');
const people = document.querySelector('#people');
const rows = new Map();
let russian = navigator.language.startsWith('ru');
let audio, socket, languages;

function label(node, key) {
  node.dataset.label = key;
  node.textContent = labels[key][Number(russian)];
}

function options(select, selected) {
  select.replaceChildren(...targets.map(tag => new Option(languages.of(tag), tag)));
  select.value = selected;
}

function localize() {
  document.documentElement.lang = russian ? 'ru' : 'en';
  locale.textContent = russian ? 'EN' : 'RU';
  locale.lang = russian ? 'en' : 'ru';
  languages = new Intl.DisplayNames(document.documentElement.lang, { type: 'language' });
  options(initial, initial.value || 'ru');
  for (const node of document.querySelectorAll('[data-label]')) label(node, node.dataset.label);
  for (const row of rows.values()) row.refresh();
}
locale.onclick = () => { russian = !russian; localize(); };
resume.onclick = () => audio?.resume().catch(() => {});

// A separate clock and gain for each voice and each of its two tracks.
function track(node, kind, rate) {
  const slider = node.querySelector('input.' + kind);
  const gain = audio.createGain();
  gain.connect(audio.destination);
  slider.oninput = () => {
    gain.gain.value = slider.valueAsNumber / 100;
    slider.closest('label').querySelector('.level').textContent = slider.value + '%';
  };
  slider.oninput();
  let next = 0;
  const pending = new Set();
  function clear() {
    for (const source of pending) source.stop();
    pending.clear();
    next = 0;
  }
  return {
    clear,
    dispose() { clear(); gain.disconnect(); },
    play(pcm) {
      if (audio.state !== 'running') return;
      const raw = atob(pcm);
      const samples = raw.length / 2;
      if (!samples || samples > 3 * rate || !Number.isInteger(samples)) return;
      // Allow several complete windows after setup without interrupting active playback.
      if (next + samples / rate > audio.currentTime + 12 || pending.size >= 600) clear();
      const buffer = audio.createBuffer(1, samples, rate);
      const data = buffer.getChannelData(0);
      for (let i = 0; i < samples; i++) {
        const value = raw.charCodeAt(2 * i) | raw.charCodeAt(2 * i + 1) << 8;
        data[i] = (value << 16 >> 16) / 32768;
      }
      const source = audio.createBufferSource();
      source.buffer = buffer;
      source.connect(gain);
      pending.add(source);
      source.onended = () => pending.delete(source);
      if (next <= audio.currentTime) next = audio.currentTime + 0.08;
      source.start(next);
      next += buffer.duration;
    },
  };
}

function addPerson({ id, target: start }) {
  if (rows.has(id)) return;
  const node = document.querySelector('#person').content.firstElementChild.cloneNode(true);
  node.dataset.id = id;
  const enabled = node.querySelector('input[type=checkbox]');
  enabled.checked = true;
  const target = node.querySelector('select');
  const state = node.querySelector('.state');
  const original = track(node, 'original', 16000);
  const translation = track(node, 'translation', 24000);
  let generation = 0, code;
  function refresh() {
    node.querySelector('.name').textContent = labels.voice[Number(russian)] + ' ' + id;
    options(target, target.value || start);
    node.querySelector('.source').textContent = code
      ? labels.source[Number(russian)] + ' · ' + languages.of(code) : '';
  }
  function clear() {
    original.clear();
    translation.clear();
    code = '';
    node.querySelector('.source').textContent = '';
  }
  enabled.onchange = () => {
    clear();
    label(state, enabled.checked ? 'connecting' : 'off');
    socket.send(JSON.stringify({ id, generation: ++generation, target: enabled.checked ? target.value : '' }));
  };
  target.onchange = () => { if (enabled.checked) enabled.onchange(); };
  rows.set(id, {
    refresh,
    silence() { original.clear(); translation.clear(); },
    remove() { original.dispose(); translation.dispose(); node.remove(); rows.delete(id); },
    receive(event) {
      if (event.generation !== generation || !enabled.checked) return;
      if (event.type === 'audio') {
        (event.kind === 'original' ? original : translation).play(event.pcm);
      } else if (event.type === 'language') {
        code = event.code;
        refresh();
      } else if (event.type === 'status') {
        label(state, event.state);
        if (['error', 'off'].includes(event.state)) {
          enabled.checked = false;
          clear();
        }
      }
    },
  });
  for (const child of node.querySelectorAll('[data-label]')) label(child, child.dataset.label);
  refresh();
  people.append(node);
}

streams.onchange = () => { connect.disabled = !streams.value; };
refresh.onclick = async () => {
  refresh.disabled = true;
  connect.disabled = true;
  label(status, 'off');
  const placeholder = new Option('', '');
  label(placeholder, 'choose');
  streams.replaceChildren(placeholder);
  try {
    const response = await fetch('/streams', { headers: { Authorization: 'Bearer ' + capability } });
    if (!response.ok) throw new Error();
    for (const { name, id } of await response.json()) streams.add(new Option(name, id));
  } catch { label(status, 'error'); }
  refresh.disabled = false;
};

function disconnect(reason) {
  for (const row of rows.values()) row.remove();
  setup.hidden = false;
  socket?.close();
  socket = undefined;
  audio?.close();
  audio = undefined;
  resume.hidden = true;
  document.querySelector('details').open = true;
  label(connect, 'connect');
  label(status, reason);
}

connect.onclick = async () => {
  if (audio) return disconnect('off');
  let context;
  try {
    context = audio = new AudioContext();
    setup.hidden = true;
    context.onstatechange = () => {
      if (context !== audio) return;
      resume.hidden = context.state === 'running';
      if (!resume.hidden) for (const row of rows.values()) row.silence();
    };
    label(connect, 'stop');
    label(status, 'connecting');
    await context.resume();
    if (context !== audio) return;
    document.querySelector('details').open = false;
    const ws = socket = new WebSocket('ws://' + location.host + '/listen', ['translator', capability]);
    ws.onopen = () => {
      if (ws === socket) ws.send(JSON.stringify({ source: streams.value, target: initial.value }));
    };
    ws.onmessage = ({ data }) => {
      if (ws !== socket) return;
      const message = JSON.parse(data);
      if (message.type === 'listening') label(status, 'live');
      else if (message.type === 'person') addPerson(message);
      else rows.get(message.id)?.receive(message);
    };
    ws.onerror = ws.onclose = () => { if (socket === ws) disconnect('error'); };
  } catch { if (context === audio) disconnect('error'); }
};
window.addEventListener('pagehide', () => disconnect('off'));
localize();
refresh.onclick();
