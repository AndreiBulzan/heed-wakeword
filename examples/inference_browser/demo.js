import { WakeWordDetector } from './wakeword.js';
import { preview, trace } from './wave.js';

const byId = id => document.getElementById(id);
const listen = byId('listen');
const picker = byId('model-picker');
const importer = byId('importer');
const details = byId('details');
const dropZone = byId('drop-zone');
const filesInput = byId('model-files');
const events = byId('events');
const status = byId('status');
const message = byId('message');
const activation = byId('activation');
const probability = byId('probability');
const meterFill = byId('level');
const pct = x => (x * 100).toFixed(1) + '%';
const privacy = 'Audio stays on this device.';
const words = new Map([
  ['hey doc', '.'],
  ['activate x', './models/activate-x'],
  ['hey jarvis', './models/hey-jarvis'],
  ['hey scout', './models/hey-scout']
]);

let model;
let imported;
let capture;
let switching = false;
let hitTimer;
let hits = 0;
let reading;
const latency = [];

// Keep the runtime and model weights off the initial load.
const distribution = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/';
let runtime;
function loadRuntime() {
  if (!runtime) {
    runtime = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = distribution + 'ort.wasm.min.js';
      script.onload = () => {
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.wasmPaths = distribution;
        resolve();
      };
      script.onerror = () => {
        runtime = null;
        script.remove();
        reject(new Error('Could not load the audio engine. Check your connection and try again.'));
      };
      document.head.append(script);
    });
  }
  return runtime;
}

async function createDetector(next) {
  await loadRuntime();
  const source = next.file ? new Uint8Array(await next.file.arrayBuffer()) : next.source;
  const session = await ort.InferenceSession.create(source, { executionProviders: ['wasm'] });
  try {
    if (!session.inputNames.includes('mel') || !session.outputNames.includes('logit')) {
      throw new Error('Expected a Heed model.');
    }
    return new WakeWordDetector(session, next.meta);
  } catch (error) {
    await session.release();
    throw error;
  }
}

// A restart during the first download should reuse the pending session.
async function prepare(next) {
  if (next.detector) return;
  next.pending ??= createDetector(next);
  try {
    next.detector = await next.pending;
  } finally {
    next.pending = null;
  }
}

function release(previous) {
  if (previous?.pending) {
    previous.pending.then(detector => detector.session.release(), () => {});
  } else {
    previous?.detector?.session.release();
  }
}

function controls() {
  const running = Boolean(capture);
  document.body.dataset.state = running ? 'listening' : 'idle';
  listen.querySelector('span').textContent = running ? 'Stop listening' : 'Start listening';
  listen.disabled = switching && !running;
  picker.disabled = byId('load').disabled = switching || (running && !capture.node);
  dropZone.disabled = switching;
}

function notice(text = privacy, error = false) {
  message.textContent = text;
  message.classList.toggle('error', error);
  activation.hidden = !capture?.node;
  message.hidden = !activation.hidden && !error;
}

// Use the same raw probability and strict comparison as the detector.
// Only a confirmed detection changes the status above the phrase.
function showProbability(value) {
  const label = pct(value);
  if (probability.textContent !== label) probability.textContent = label;
  meterFill.style.transform = 'scaleX(' + value + ')';
  activation.classList.toggle('above', value > model.meta.threshold);
}

function clearHit() {
  clearTimeout(hitTimer);
  document.body.removeAttribute('data-match');
  status.textContent = capture ? 'Listening for' : 'Wake word';
}

function renderDetails() {
  if (!details.open) return;
  byId('current-model').textContent = model?.file
    ? model.label + ' · ' + model.file.name : (model?.label ?? picker.selectedOptions[0].text);
  byId('raw').textContent = reading ? pct(reading.prob) : '—';
  byId('fill').style.transform = 'scaleX(' + (reading?.prob ?? 0) + ')';
  byId('threshold').textContent = model ? pct(model.meta.threshold) : '—';
  byId('marker').hidden = !model;
  if (model) byId('marker').style.left = pct(model.meta.threshold);
  byId('smoothed').textContent = reading ? pct(reading.ema) : '—';
  const median = latency.slice().sort((a, b) => a - b)[Math.floor(latency.length / 2)];
  byId('latency').textContent = median == null ? '—' : median.toFixed(2) + ' ms';
  const gate = byId('gate');
  if (reading) {
    const level = Number.isFinite(reading.rmsDbfs) ? Math.round(reading.rmsDbfs) : '−∞';
    gate.textContent = (reading.gated ? 'Skipped' : 'Passed') + ' · ' + level + ' dBFS · ' + pct(reading.bandFrac) + ' in band';
  } else gate.textContent = '—';
}

function updateCount() {
  byId('count').textContent = hits;
  byId('inspect').querySelector('span').textContent = hits
    ? hits + (hits === 1 ? ' detection' : ' detections') : 'Details';
}

function recordHit() {
  clearHit();
  document.body.setAttribute('data-match', '');
  status.textContent = 'Detected · ' + pct(reading.prob);
  hitTimer = setTimeout(clearHit, 1400);
  hits++;
  updateCount();
  const line = document.createElement('li');
  const phrase = document.createElement('span');
  const time = document.createElement('time');
  const score = document.createElement('small');
  time.textContent = new Date().toLocaleTimeString();
  phrase.textContent = model.label;
  score.textContent = Math.round(reading.prob * 100) + '% · EMA ' + reading.ema.toFixed(2);
  line.append(time, phrase, score);
  events.prepend(line);
  if (events.childElementCount > 100) events.lastChild.remove();
}

function applyModel(next) {
  const previous = model;
  model = next;
  if (next.key === 'custom') {
    imported = { key: next.key, file: next.file, meta: next.meta, label: next.label };
    picker.querySelector('[value=custom]')?.remove();
    picker.add(new Option(next.label + ' (local)', 'custom'));
  }
  picker.value = next.key;
  const phrase = byId('phrase');
  phrase.textContent = next.label;
  phrase.classList.toggle('custom', next.key === 'custom');
  phrase.classList.toggle('long', next.label.length > 10);
  if (!capture) preview(next.key);
  byId('limit').textContent = pct(next.meta.threshold);
  byId('tick').style.left = (next.meta.threshold * 100) + '%';
  showProbability(0);
  clearHit();
  notice();
  reading = null;
  latency.length = 0;
  renderDetails();
  release(previous);
}

async function bundledWord(key) {
  const dir = words.get(key);
  const response = await fetch(dir + '/wake.json');
  if (!response.ok) throw new Error('Model unavailable.');
  const meta = await response.json();
  const label = meta.phrase === key ? picker.selectedOptions[0].text : meta.phrase;
  return { key, label, meta, source: dir + '/wake.onnx' };
}

async function chooseWord() {
  const key = picker.value;
  switching = true;
  controls();
  try {
    const next = key === 'custom' ? { ...imported } : await bundledWord(key);
    if (capture) await prepare(next);
    applyModel(next);
  } catch {
    if (model) picker.value = model.key;
    notice('Could not load this word. Try again.', true);
  } finally {
    switching = false;
    controls();
  }
}

async function processChunk(current, chunk) {
  if (current !== capture) return;
  if (current.busy) return;
  current.busy = true;
  const selected = model;
  try {
    const started = performance.now();
    const result = await selected.detector.step(chunk);
    if (current !== capture || model !== selected) return;
    reading = result;
    showProbability(reading.prob);
    if (!reading.gated) {
      latency.push(performance.now() - started);
      if (latency.length > 50) latency.shift();
    }
    if (reading.triggered) recordHit();
    renderDetails();
  } catch {
    if (capture === current && selected === model) stop('Could not run this model. Choose another word.');
  } finally {
    current.busy = false;
  }
}

function stop(error) {
  const current = capture;
  if (!current) return;
  capture = null;
  if (current.node) {
    current.node.port.close();
    current.node.disconnect();
  }
  current.stream?.getTracks().forEach(track => track.stop());
  current.context?.close();
  model.detector?.reset();
  preview(model.key);
  controls();
  clearHit();
  notice(error || privacy, Boolean(error));
}

async function start() {
  if (!model) await chooseWord();
  if (!model) return;
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
    notice('Microphone access needs HTTPS or localhost in a supported browser.', true);
    return;
  }
  const current = capture = {};
  controls();
  notice();
  status.textContent = 'Waiting for microphone';
  try {
    const context = current.context = new AudioContext({ sampleRate: 16000 });
    const stream = await navigator.mediaDevices.getUserMedia({ audio: {
      channelCount: 1, sampleRate: 16000, echoCancellation: false,
      noiseSuppression: false, autoGainControl: false
    }});
    if (current !== capture) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    current.stream = stream;
    stream.getAudioTracks()[0].addEventListener('ended', () => {
      if (current === capture) stop('Microphone disconnected. Reconnect it to try again.');
    });
    status.textContent = 'Loading model';
    await Promise.all([prepare(model), context.resume(), context.audioWorklet.addModule('./audio-worklet.js')]);
    if (current !== capture) return;
    const node = current.node = new AudioWorkletNode(context, 'wake-word-capture', { numberOfOutputs: 0 });
    node.port.onmessage = event => processChunk(current, event.data);
    node.onprocessorerror = () => { if (capture === current) stop('Audio stopped. Try again.'); };
    const source = context.createMediaStreamSource(stream);
    source.connect(node);
    model.detector.reset();
    trace(source);
    showProbability(0);
    notice();
    hits = 0;
    reading = null;
    events.replaceChildren();
    latency.length = 0;
    updateCount();
    renderDetails();
    controls();
    clearHit();
  } catch (error) {
    if (current !== capture) return;
    const failures = {
      NotAllowedError: 'Microphone blocked. Allow access in your browser and try again.',
      NotFoundError: 'No microphone found. Connect one and try again.',
      NotReadableError: 'Microphone unavailable. Check your input device and try again.'
    };
    stop(failures[error.name] ?? (current.stream
      ? 'Could not load the audio engine. Check your connection and try again.'
      : 'Could not start the microphone. Check your browser settings.'));
  }
}

function openImport() {
  if (byId('load').disabled) return;
  byId('model-status').textContent = 'Both files stay in your browser.';
  byId('model-status').classList.remove('error');
  importer.showModal();
}

async function importFiles(list) {
  if (switching || list.length === 0) return;
  const files = Array.from(list);
  const onnx = files.find(file => /\.onnx$/i.test(file.name));
  const json = files.find(file => /\.json$/i.test(file.name));
  const info = byId('model-status');
  info.classList.add('error');
  if (files.length !== 2 || !onnx || !json) {
    info.textContent = 'Choose one .onnx and one .json file together.';
    return;
  }
  switching = true;
  controls();
  info.classList.remove('error');
  info.textContent = 'Checking model…';
  try {
    const meta = JSON.parse(await json.text());
    if (typeof meta.phrase !== 'string' || !meta.phrase.trim() ||
        !Number.isFinite(meta.threshold) || meta.threshold < 0 || meta.threshold > 1 ||
        (meta.sample_rate != null && meta.sample_rate !== 16000)) {
      throw new Error('Invalid metadata');
    }
    const next = { key: 'custom', label: meta.phrase.trim(), meta, file: onnx };
    await prepare(next);
    if (!importer.open) {
      next.detector.session.release();
      return;
    }
    applyModel(next);
    importer.close();
  } catch {
    info.classList.add('error');
    info.textContent = 'Could not load this pair. Choose matching files from a Heed export.';
  } finally {
    switching = false;
    controls();
  }
}

listen.addEventListener('click', () => capture ? stop() : start());
picker.addEventListener('change', chooseWord);
byId('load').addEventListener('click', openImport);
dropZone.addEventListener('click', () => filesInput.click());
filesInput.addEventListener('change', () => {
  importFiles(filesInput.files);
  filesInput.value = '';
});
document.addEventListener('dragover', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  if (!details.open && !importer.open) openImport();
  dropZone.classList.add('over');
});
document.addEventListener('dragleave', event => {
  if (!event.relatedTarget) dropZone.classList.remove('over');
});
document.addEventListener('drop', event => {
  event.preventDefault();
  dropZone.classList.remove('over');
  if (!details.open && !importer.open) openImport();
  if (importer.open) importFiles(event.dataTransfer.files);
});
byId('inspect').addEventListener('click', () => {
  details.showModal();
  renderDetails();
});
for (const dialog of [details, importer]) {
  dialog.addEventListener('click', event => {
    if (event.target !== dialog) return;
    const box = dialog.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right ||
        event.clientY < box.top || event.clientY > box.bottom) dialog.close();
  });
}
window.addEventListener('pagehide', () => stop());
preview(picker.value);
chooseWord();
