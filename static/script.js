const recordBtn = document.getElementById('recordBtn');
const recordLabel = document.getElementById('recordLabel');
const audioFile = document.getElementById('audioFile');
const analyzeBtn = document.getElementById('analyzeBtn');
const statusText = document.getElementById('statusText');
const ready = document.querySelector('.ready');
const message = document.getElementById('message');
const audioPreview = document.getElementById('audioPreview');
const audioName = document.getElementById('audioName');
const audioMeta = document.getElementById('audioMeta');
const audioPlayer = document.getElementById('audioPlayer');
const clearAudio = document.getElementById('clearAudio');
const results = document.getElementById('results');
const machineSelect = document.getElementById('machineSelect');
let selectedAudio = null;
let mediaRecorder = null;
let recordedChunks = [];
let recordingStream = null;
let startedAt = 0;

// Decorative waveform similar to the reference mock-up.
const wave = document.querySelector('.decorative-wave');
for (let i = 0; i < 115; i++) {
  const bar = document.createElement('span');
  const noise = Math.abs(Math.sin(i * 1.71) * Math.cos(i * .23));
  const height = 5 + Math.pow(noise, 1.6) * 20;
  bar.style.setProperty('--h', `${height}px`);
  wave.appendChild(bar);
}

function setStatus(label, recording = false) {
  statusText.textContent = label;
  ready.classList.toggle('recording', recording);
}
function setMessage(text, isError = false) {
  message.textContent = text;
  message.style.color = isError ? '#ff7777' : 'var(--color-accent)';
}
function humanSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
function showAudio(file, url, duration = null) {
  selectedAudio = file;
  audioName.textContent = file.name;
  audioMeta.textContent = `${humanSize(file.size)} · Ready for analysis`;
  audioPreview.hidden = false;
  audioPlayer.src = url;
  audioPlayer.hidden = false;
  analyzeBtn.disabled = false;
  analyzeBtn.innerHTML = 'Analyze sound <span>↗</span>';
  results.hidden = true;
  setStatus('AUDIO LOADED');
  setMessage(duration ? `Recording captured (${duration.toFixed(1)} seconds). Ready to analyze.` : 'Audio loaded. Select “Analyze sound” to continue.');
}

recordBtn.addEventListener('click', async () => {
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    mediaRecorder.stop();
    recordBtn.disabled = true;
    recordLabel.textContent = 'Finishing recording…';
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
    setMessage('Audio recording is not supported by this browser. Try a current version of Chrome or upload an audio file.', true);
    return;
  }
  try {
    recordingStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(recordingStream);
    mediaRecorder.addEventListener('dataavailable', event => {
      if (event.data.size) recordedChunks.push(event.data);
    });
    mediaRecorder.addEventListener('stop', () => {
      const type = mediaRecorder.mimeType || 'audio/webm';
      const blob = new Blob(recordedChunks, { type });
      const extension = type.includes('ogg') ? 'ogg' : type.includes('mp4') ? 'm4a' : 'webm';
      const file = new File([blob], `machine-recording-${Date.now()}.${extension}`, { type });
      const duration = (Date.now() - startedAt) / 1000;
      const url = URL.createObjectURL(blob);
      showAudio(file, url, duration);
      recordingStream?.getTracks().forEach(track => track.stop());
      recordingStream = null;
      mediaRecorder = null;
      recordBtn.disabled = false;
      recordLabel.textContent = 'Record machine sound';
    });
    mediaRecorder.start();
    startedAt = Date.now();
    recordBtn.classList.add('is-recording');
    recordLabel.textContent = 'Stop recording';
    setStatus('RECORDING', true);
    setMessage('Recording from your microphone. Stop when you have captured 3–8 seconds.');
  } catch (error) {
    setMessage('Microphone access was denied or unavailable. Allow microphone permission, or upload an audio file instead.', true);
  }
});

audioFile.addEventListener('change', () => {
  const file = audioFile.files?.[0];
  if (!file) return;
  if (!file.type.startsWith('audio/') && !/\.(wav|mp3|m4a|ogg|webm|aac|flac)$/i.test(file.name)) {
    setMessage('Please choose an audio file such as WAV, MP3, M4A, OGG, or WebM.', true);
    audioFile.value = '';
    return;
  }
  const url = URL.createObjectURL(file);
  showAudio(file, url);
});

clearAudio.addEventListener('click', () => {
  selectedAudio = null;
  audioFile.value = '';
  audioPlayer.pause();
  audioPlayer.removeAttribute('src');
  audioPlayer.load();
  audioPlayer.hidden = true;
  audioPreview.hidden = true;
  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = 'Analyze sound <span>↗</span>';
  results.hidden = true;
  setStatus('READY');
  setMessage('Audio removed. Record or upload a new clip.');
});

// Encode an AudioBuffer as a 16-bit PCM WAV blob.
function encodeWav(audioBuffer) {
  const channels = audioBuffer.numberOfChannels;
  const sampleRate = audioBuffer.sampleRate;
  const length = audioBuffer.length;
  const bytesPerSample = 2;
  const blockAlign = channels * bytesPerSample;
  const dataSize = length * blockAlign;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  function writeString(offset, text) {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
  }

  writeString(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < length; i++) {
    for (let channel = 0; channel < channels; channel++) {
      const sample = Math.max(-1, Math.min(1, audioBuffer.getChannelData(channel)[i]));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += 2;
    }
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

// The backend accepts WAV only, so convert browser recordings (WebM/M4A) first.
async function toWavFile(file) {
  const header = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  const isWav = header.length === 12 &&
    header[0] === 0x52 && header[1] === 0x49 && header[2] === 0x46 && header[3] === 0x46 &&
    header[8] === 0x57 && header[9] === 0x41 && header[10] === 0x56 && header[11] === 0x45;

  if (isWav) {
    return file.name.toLowerCase().endsWith('.wav')
      ? file
      : new File([file], file.name.replace(/\.[^.]+$/, '') + '.wav', { type: 'audio/wav' });
  }

  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) {
    throw new Error('This browser cannot convert the recording to WAV. Please upload a WAV file instead.');
  }

  const context = new AudioContextClass();
  try {
    let audioBuffer;
    try {
      audioBuffer = await context.decodeAudioData(await file.arrayBuffer());
    } catch {
      throw new Error('Could not read this audio file. Please upload a valid WAV file (or a standard MP3/M4A/OGG/WebM clip).');
    }
    const blob = encodeWav(audioBuffer);
    return new File([blob], file.name.replace(/\.[^.]+$/, '') + '.wav', { type: 'audio/wav' });
  } finally {
    await context.close();
  }
}

function formatDbfs(rms) {
  if (!Number.isFinite(rms) || rms <= 0) return '—';
  return `${(20 * Math.log10(rms)).toFixed(1)} dBFS`;
}

const STATUS_LABELS = {
  normal: 'Normal',
  unusual: 'Unusual',
  healthy: 'Healthy',
  watch: 'Monitor',
  abnormal: 'Abnormal',
  unknown: 'Unknown'
};

function statusKey(value) {
  return String(value || 'unknown').trim().toLowerCase();
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, character => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
  }[character]));
}

function renderAnalysis(data) {
  const features = data.features;
  const analysis = data.analysis || {};
  const available = analysis.available === true;

  document.getElementById('durationValue').textContent = `${features.duration_seconds.toFixed(2)} sec`;
  document.getElementById('sampleRateValue').textContent = `${Math.round(features.sample_rate).toLocaleString()} Hz`;
  document.getElementById('sizeValue').textContent = humanSize(data.size_bytes);
  document.getElementById('rmsValue').textContent = formatDbfs(features.rms_mean);
  document.getElementById('centroidValue').textContent = `${Math.round(features.spectral_centroid_mean).toLocaleString()} Hz`;
  document.getElementById('zcrValue').textContent = `${(features.zero_crossing_rate_mean * 100).toFixed(1)}%`;

  const card = document.getElementById('verdictCard');
  const verdict = document.getElementById('healthVerdict');
  const healthText = document.getElementById('healthText');
  const tag = document.getElementById('analysisTag');
  const disclaimer = document.getElementById('analysisDisclaimer');
  const anomalyValue = document.getElementById('anomalyValue');
  const thresholdValue = document.getElementById('thresholdValue');
  const modelValue = document.getElementById('modelValue');

  if (available) {
    const verdictText = analysis.verdict || analysis.status || 'Unknown';
    const key = statusKey(verdictText);
    const anomalyScore = Number(analysis.anomaly_score);
    const threshold = Number(analysis.threshold);

    verdict.textContent = verdictText;
    verdict.className = `verdict ${key}`;
    card.className = `health-card is-${key}`;
    healthText.textContent = analysis.note || `This clip was compared with normal ${analysis.machine_type || 'machine'} sounds. This is not a certified diagnosis.`;
    anomalyValue.textContent = Number.isFinite(anomalyScore) ? anomalyScore.toFixed(3) : '—';
    thresholdValue.textContent = Number.isFinite(threshold) ? threshold.toFixed(3) : '—';
    tag.textContent = `MODEL: ${(analysis.model || 'ISOLATION FOREST').toUpperCase()}`;
    disclaimer.textContent = 'Experimental prototype: this verdict comes from a model trained only on normal sounds and is not a certified diagnosis.';
    modelValue.textContent = analysis.model || 'Isolation Forest';
  } else {
    verdict.textContent = 'Measurements only';
    verdict.className = 'verdict unknown';
    card.className = 'health-card';
    healthText.textContent = 'The backend extracted acoustic measurements. No trained model is installed, so no Normal / Unusual verdict is available.';
    anomalyValue.textContent = '—';
    thresholdValue.textContent = '—';
    tag.textContent = 'NO MODEL';
    disclaimer.textContent = 'Experimental prototype: acoustic measurements only. No trained screening model is connected yet.';
    modelValue.textContent = 'Not loaded';
  }

  results.hidden = false;
  results.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

async function loadHistory() {
  const list = document.getElementById('historyList');
  try {
    const response = await fetch('/api/history?limit=10');
    if (!response.ok) return;
    const data = await response.json();
    const items = data.items || [];

    if (!items.length) {
      list.innerHTML = '<p class="empty-state">No analyses yet. Run your first check above.</p>';
      return;
    }

    list.innerHTML = items.map(item => {
      const status = item.status || 'Unknown';
      const statusClass = statusKey(status);
      const label = STATUS_LABELS[statusClass] || status;
      const scoreValue = Number(item.anomaly_score);
      const score = item.anomaly_score == null || !Number.isFinite(scoreValue)
        ? '—'
        : scoreValue.toFixed(3);
      const when = new Date(item.created_at).toLocaleString();
      return `<div class="history-item">
        <div><strong>${escapeHtml(item.filename)}</strong><span>${escapeHtml(when)} · ${escapeHtml(item.machine_type || 'unknown')}</span></div>
        <span class="history-status ${escapeHtml(statusClass)}">${escapeHtml(label)}</span>
        <span class="history-score" title="Anomaly score (higher = more unusual)">${score}</span>
      </div>`;
    }).join('');
  } catch {
    /* History is optional; keep the main analysis usable. */
  }
}

async function loadAlerts() {
  const panel = document.getElementById('alertsPanel');
  const list = document.getElementById('alertList');
  try {
    const response = await fetch('/api/alerts?limit=5&unacknowledged_only=true');
    if (!response.ok) return;
    const data = await response.json();
    const items = data.items || [];

    panel.hidden = items.length === 0;
    if (!items.length) {
      list.innerHTML = '';
      return;
    }

    list.innerHTML = items.map(item => `
      <div class="alert-item">
        <div><strong>${escapeHtml(item.filename)}</strong><span>${escapeHtml(item.message)}</span></div>
        <button class="clear-btn" data-alert-id="${item.id}" aria-label="Acknowledge alert">✓</button>
      </div>
    `).join('');

    list.querySelectorAll('[data-alert-id]').forEach(button => {
      button.addEventListener('click', () => acknowledgeAlert(button.dataset.alertId));
    });
  } catch {
    /* Alerts are optional. */
  }
}

async function acknowledgeAlert(alertId) {
  try {
    const response = await fetch(`/api/alerts/${alertId}/acknowledge`, { method: 'POST' });
    if (response.ok) {
      await loadAlerts();
      await loadHistory();
    }
  } catch {
    /* Ignore a failed acknowledgement and keep the page usable. */
  }
}

analyzeBtn.addEventListener('click', async () => {
  if (!selectedAudio) return;
  analyzeBtn.disabled = true;
  analyzeBtn.textContent = 'Analyzing…';
  setStatus('ANALYZING');
  setMessage('Uploading audio to the Stethos backend for analysis…');

  try {
    const wavFile = await toWavFile(selectedAudio);
    const formData = new FormData();
    formData.append('file', wavFile);
    if (machineSelect && machineSelect.value) {
      formData.append('machine', machineSelect.value);
    }

    const response = await fetch('/api/analyze', { method: 'POST', body: formData });
    let payload = null;
    try { payload = await response.json(); } catch { /* non-JSON error page */ }

    if (!response.ok) {
      throw new Error(payload?.detail || `Analysis failed (HTTP ${response.status}).`);
    }

    renderAnalysis(payload);
    await loadHistory();
    await loadAlerts();
    setStatus('ANALYSIS COMPLETE');
    setMessage('Analysis complete. The Normal / Unusual verdict and anomaly score are relative to normal training sounds, not a certified diagnosis.');
  } catch (error) {
    setStatus('ANALYSIS FAILED');
    setMessage(error.message || 'Could not analyze this audio. Please try again.', true);
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.innerHTML = 'Analyze again <span>↗</span>';
  }
});

loadHistory();
loadAlerts();

async function loadMachines() {
  if (!machineSelect) return;
  try {
    const response = await fetch('/api/health');
    if (!response.ok) return;
    const data = await response.json();
    const machines = data.machines || [];
    if (!machines.length) return;

    machineSelect.innerHTML = machines
      .map(machine => `<option value="${escapeHtml(machine)}">${escapeHtml(machine)}</option>`)
      .join('');
    if (machines.includes('fan')) machineSelect.value = 'fan';
  } catch {
    /* Keep the default option if health is unavailable. */
  }
}

loadMachines();
