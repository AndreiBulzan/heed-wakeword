// Static amplitude profiles sampled from synthetic readings of the four phrases.
// The live trace uses only the incoming PCM, with no background animation.
const examples = {
  'hey doc': [5, 5, 7, 8, 11, 10, 13, 13, 12, 15, 15, 14, 35, 24, 46, 55, 36, 66, 74, 44, 74, 56, 34, 58, 53, 44, 57, 39, 48, 51, 27, 47, 43, 30, 44, 35, 36, 39, 17, 29, 12, 10, 12, 8, 11, 10, 8, 11, 8, 12, 19, 19, 24, 12, 23, 16, 28, 32, 34, 45, 38, 67, 54, 80, 59, 90, 60, 80, 59, 89, 57, 70, 49, 56, 51, 31, 37, 18, 23, 10, 2, 1, 0, 0, 0, 1, 1, 8, 9, 7, 7, 7, 6, 6, 7, 6],
  'activate x': [43, 62, 77, 90, 90, 74, 60, 45, 23, 5, 2, 1, 7, 9, 8, 7, 6, 4, 1, 0, 1, 1, 8, 9, 16, 15, 15, 41, 65, 77, 67, 60, 42, 17, 13, 13, 16, 15, 15, 23, 34, 43, 61, 66, 47, 49, 56, 44, 41, 43, 40, 33, 25, 4, 2, 1, 1, 2, 9, 14, 16, 13, 30, 36, 48, 53, 68, 65, 69, 61, 63, 54, 49, 36, 31, 22, 9, 2, 1, 1, 8, 7, 8, 7, 7, 11, 13, 13, 13, 13, 13, 13, 13, 11, 12, 12],
  'hey jarvis': [6, 9, 12, 15, 16, 19, 18, 36, 47, 54, 61, 70, 81, 90, 86, 78, 74, 72, 70, 67, 62, 57, 48, 42, 39, 37, 32, 26, 18, 18, 18, 19, 18, 20, 24, 28, 27, 30, 45, 51, 65, 71, 89, 83, 87, 78, 80, 74, 74, 63, 61, 56, 46, 45, 38, 42, 39, 41, 32, 31, 37, 33, 31, 22, 13, 16, 13, 12, 11, 11, 15, 15, 17, 26, 29, 49, 69, 90, 68, 63, 71, 56, 34, 22, 16, 16, 16, 16, 16, 16, 16, 16, 14, 14, 14, 14],
  'hey scout': [5, 7, 8, 12, 13, 16, 14, 19, 17, 34, 42, 51, 59, 69, 76, 73, 73, 76, 76, 75, 69, 66, 63, 54, 43, 39, 41, 39, 33, 28, 8, 8, 12, 13, 17, 19, 18, 19, 19, 18, 15, 15, 5, 5, 14, 22, 16, 16, 17, 15, 15, 24, 36, 45, 53, 61, 78, 89, 79, 90, 86, 82, 79, 81, 81, 69, 75, 69, 68, 64, 51, 54, 48, 44, 43, 37, 42, 37, 43, 34, 29, 25, 19, 10, 6, 4, 4, 4, 5, 10, 11, 14, 14, 14, 10, 10],
};

const path = document.querySelector('#samples');
const small = matchMedia('(max-width: 680px)');
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const bars = 144;
const barMs = 12.5; // Keep 1.8 seconds of sound in view at any screen width.
const history = new Float32Array(bars + 1);
let positions = [];
let frame;
let last = '';

function paint(phase = 0) {
  // Keep the bar positions fixed and slide the sound between them.
  const height = i => history[i] + (history[i + 1] - history[i]) * phase;
  // On narrow screens combine adjacent samples to keep the fine bars legible.
  const stride = small.matches ? 2 : 1;
  if (positions.length !== bars / stride) {
    path.setAttribute('stroke-width', stride === 2 ? 6.3 : 3.9);
    positions = Array.from({ length: bars / stride }, (_, i) =>
      'M' + ((i + .5) * stride * 960 / bars).toFixed(1) + ' ');
  }
  let d = '';
  for (let i = 0; i < bars; i += stride) {
    const h = Math.round(stride === 1 ? height(i) : Math.max(height(i), height(i + 1)));
    d += positions[i / stride] + (96 - h) + 'v' + (2 * h || .1);
  }
  if (d === last) return;
  last = d;
  path.setAttribute('d', d);
}

export function preview(phrase) {
  cancelAnimationFrame(frame);
  history.fill(0);
  if (Object.hasOwn(examples, phrase)) history.set(examples[phrase], 24);
  paint();
}

function amplitude(pcm, end, size) {
  if (end < size) return 0; // A background tab may have missed more than the buffer holds.
  let energy = 0;
  for (let i = end - size; i < end; i++) energy += pcm[i] * pcm[i];
  const rms = Math.sqrt(energy / size);
  return Math.min(90, 195 * Math.sqrt(Math.max(0, rms - .002)));
}

// Read the microphone directly so the waveform never waits for a detection batch.
export function trace(source) {
  preview();
  const analyser = source.context.createAnalyser();
  analyser.fftSize = 2048;
  source.connect(analyser);
  const pcm = new Float32Array(analyser.fftSize);
  const step = Math.round(source.context.sampleRate * barMs / 1000);
  const windowSize = step * 2; // Overlap adjacent bars to soften short spikes.
  let time = performance.now();
  let barsUntilQuiet = 0;

  function draw(now) {
    frame = requestAnimationFrame(draw);
    if (document.hidden || now < time || (reduced.matches && now - time < 100)) return;

    // Advance on elapsed time, including on high-refresh screens and after dropped frames.
    const count = Math.floor((now - time) / barMs);
    time += count * barMs;
    const phase = (now - time) / barMs;
    const wasActive = barsUntilQuiet > 0;
    if (count) {
      analyser.getFloatTimeDomainData(pcm);
      history.copyWithin(0, count);
      for (let i = Math.min(count, history.length) - 1; i >= 0; i--) {
        const end = pcm.length - Math.round((i + phase) * step);
        const level = amplitude(pcm, end, windowSize);
        history[bars - i] = level;
        barsUntilQuiet = level ? history.length : Math.max(0, barsUntilQuiet - 1);
      }
    }
    if (barsUntilQuiet || wasActive) paint(phase);
  }
  frame = requestAnimationFrame(draw);
}

small.addEventListener('change', () => paint());
