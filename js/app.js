import {
  HandLandmarker,
  FilesetResolver,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

/* ── DOM refs ────────────────────────────────────────────── */
const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const drawingUtils = new DrawingUtils(ctx);
const output = $("output");
const cameraButton = $("btnCamera");
const statusEl = $("status");
const letterDisplay = $("letterDisplay");
const confidenceDisplay = $("confidenceDisplay");
const detectedLetterEl = $("detectedLetter");
const dwellBar = $("dwellBar");

/* ── Config ──────────────────────────────────────────────── */
const config = {
  dwellMs: 700,
  minProbability: 0.75,
  voteWindow: 7,
  sampleIntervalMs: 100,
  recordDurationMs: 3000, // Record samples for 3 seconds per click
};

/* ── State ───────────────────────────────────────────────── */
let landmarker;
let model = null;
let stream = null;
let recording = false;
let recordTimeout = null;
let lastFrameTime = -1;
let history = [];
let candidate = { letter: null, since: 0 };
let lockedLetter = null;
let collectedSamples = []; // { label, features[] }
let currentProgress = 0;
let previousFeatures = null;
let studyTrials = [];

const wordDictionary = [
  "a", "and", "are", "back", "because", "book", "can", "come", "day", "deaf",
  "do", "does", "done", "hello", "help", "how", "i", "is", "learn", "like",
  "me", "my", "name", "nice", "no", "please", "see", "sign", "sorry", "thank",
  "thanks", "that", "the", "there", "this", "to", "today", "want", "we", "what",
  "when", "where", "who", "world", "yes", "you", "your"
];

/* ── Model loading ───────────────────────────────────────── */
async function loadModel() {
  try {
    const response = await fetch("model.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    model = await response.json();
    console.log(
      `Model loaded: ${model.classes.length} classes (${model.classes.join(", ")})`,
    );
    statusEl.textContent = "Model loaded — start camera to begin";
  } catch (error) {
    console.warn("No model.json found — running in data-collection mode.", error);
    statusEl.textContent = "No model — data collection mode";
  }
}

/* ── MediaPipe setup ─────────────────────────────────────── */
async function setupLandmarker() {
  if (landmarker) return;
  statusEl.textContent = "Loading hand tracker…";
  const fileset = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm",
  );
  const options = {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numHands: 1,
  };

  try {
    landmarker = await HandLandmarker.createFromOptions(fileset, options);
  } catch (gpuError) {
    console.warn("MediaPipe GPU setup failed; retrying with CPU.", gpuError);
    landmarker = await HandLandmarker.createFromOptions(fileset, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: "CPU" },
    });
  }
  statusEl.textContent = "Hand tracker ready";
}

/* ── Camera ──────────────────────────────────────────────── */
async function startCamera() {
  cameraButton.disabled = true;
  try {
    await setupLandmarker();
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await new Promise((resolve) => {
      video.addEventListener("loadedmetadata", resolve, { once: true });
    });
    await video.play();
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    cameraButton.textContent = "Stop camera";
    statusEl.textContent = "Camera active — show your hand";
    requestAnimationFrame(loop);
  } catch (error) {
    const message =
      error.name === "NotAllowedError"
        ? "Camera access was denied. Allow camera access and try again."
        : `Unable to start camera: ${error.message}`;
    statusEl.textContent = message;
    console.error(error);
  } finally {
    cameraButton.disabled = false;
  }
}

function stopCamera() {
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  cameraButton.textContent = "Start camera";
  detectedLetterEl.style.display = "none";
  dwellBar.style.width = "0%";
  statusEl.textContent = model ? "Camera stopped" : "No model — data collection mode";
  history = [];
  candidate = { letter: null, since: 0 };
  lockedLetter = null;
  previousFeatures = null;
}

/* ── Feature extraction ──────────────────────────────────── */
function toFeatures(landmarks) {
  const [wristX, wristY, wristZ] = [
    landmarks[0].x,
    landmarks[0].y,
    landmarks[0].z,
  ];
  const relative = landmarks.map((point) => [
    point.x - wristX,
    point.y - wristY,
    point.z - wristZ,
  ]);
  const scale =
    Math.max(
      ...relative.map(([x, y, z]) => Math.hypot(x, y, z)),
    ) || 1;
  const features = relative.flat().map((value) => +(value / scale).toFixed(5));

  if (!previousFeatures) {
    previousFeatures = features;
    return features;
  }

  const alpha = 0.65;
  const smoothed = features.map((value, index) =>
    +(alpha * previousFeatures[index] + (1 - alpha) * value).toFixed(5),
  );
  previousFeatures = smoothed;
  return smoothed;
}

/* ── Prediction (logistic regression) ────────────────────── */
function predict(features) {
  if (!model) return null;
  const logits = model.coef.map((weights, index) =>
    weights.reduce(
      (sum, weight, featureIndex) => sum + weight * features[featureIndex],
      model.intercept[index],
    ),
  );
  const maxLogit = Math.max(...logits);
  const exponentials = logits.map((logit) => Math.exp(logit - maxLogit));
  const sum = exponentials.reduce((total, value) => total + value, 0);
  const probabilities = exponentials.map((value) => value / sum);
  const bestIndex = probabilities.indexOf(Math.max(...probabilities));
  return {
    letter: model.classes[bestIndex],
    probability: probabilities[bestIndex],
  };
}

/* ── Data collection ─────────────────────────────────────── */
function collectSample(features) {
  const label = $("letterSelect").value;
  collectedSamples.push({ label, features });
  updateSampleCounts();
}

function updateSampleCounts() {
  const counts = {};
  for (const sample of collectedSamples) {
    counts[sample.label] = (counts[sample.label] || 0) + 1;
  }
  const countsEl = $("counts");
  if (collectedSamples.length === 0) {
    countsEl.textContent = "No samples collected yet.";
    return;
  }
  const entries = Object.entries(counts)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([letter, count]) => `${letter}: ${count}`)
    .join("  ·  ");
  countsEl.textContent = `${collectedSamples.length} total — ${entries}`;
}

function exportCSV() {
  if (collectedSamples.length === 0) {
    alert("No samples collected yet.");
    return;
  }
  const header =
    "label," + Array.from({ length: 63 }, (_, i) => `f${i}`).join(",");
  const rows = collectedSamples.map(
    (s) => `${s.label},${s.features.join(",")}`,
  );
  const csv = [header, ...rows].join("\n");
  const blob = new Blob([csv], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "asl_landmarks.csv";
  a.click();
  URL.revokeObjectURL(url);
}

function clearData() {
  if (
    collectedSamples.length > 0 &&
    !confirm(`Delete all ${collectedSamples.length} collected samples?`)
  )
    return;
  collectedSamples = [];
  updateSampleCounts();
}

function updateWordSuggestions() {
  const text = output.value;
  const match = text.match(/[A-Za-z]+$/);
  const prefix = (match?.[0] ?? "").toLowerCase();
  const container = $("suggestions");
  container.replaceChildren();

  if (!prefix) {
    container.textContent = "Suggestions appear as you spell.";
    return;
  }

  const suggestions = wordDictionary
    .filter((word) => word.startsWith(prefix) && word !== prefix)
    .slice(0, 6);

  if (suggestions.length === 0) {
    container.textContent = "No word suggestions.";
    return;
  }

  for (const word of suggestions) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "suggestion";
    button.textContent = word;
    button.addEventListener("click", () => applySuggestion(word));
    container.appendChild(button);
  }
}

function applySuggestion(word) {
  const text = output.value;
  const replaced = text.replace(/[A-Za-z]+$/, word);
  output.value = replaced;
  updateWordSuggestions();
  output.scrollTop = output.scrollHeight;
}

function speakOutput() {
  const text = output.value.trim();
  if (!text) {
    $("studyStatus").textContent = "Enter or sign text before using speech.";
    return;
  }
  if (!("speechSynthesis" in window)) {
    alert("Text-to-speech is not supported by this browser.");
    return;
  }

  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "en-US";
  utterance.rate = 0.95;
  window.speechSynthesis.speak(utterance);
}

function calculateMetrics() {
  const participantId = $("participantId").value.trim();
  const targetPhrase = $("targetPhrase").value.trim();
  const minutes = Number($("trialMinutes").value);
  const charactersEntered = Number($("charactersEntered").value);
  const characterErrors = Number($("characterErrors").value);
  const susScore = $("susScore").value === "" ? null : Number($("susScore").value);
  const nasaScore = $("nasaScore").value === "" ? null : Number($("nasaScore").value);

  if (!participantId) {
    $("studyStatus").textContent = "Participant ID is required.";
    $("participantId").focus();
    return;
  }
  if (!minutes || minutes <= 0) {
    $("studyStatus").textContent = "Trial minutes must be greater than zero.";
    return;
  }

  const wpm = minutes > 0 ? (charactersEntered / 5) / minutes : 0;
  const targetLength = targetPhrase.length;
  const cer = targetLength > 0
    ? (characterErrors / targetLength) * 100
    : (charactersEntered > 0 ? (characterErrors / charactersEntered) * 100 : 0);

  const trial = {
    participantId,
    targetPhrase,
    trialMinutes: minutes,
    charactersEntered,
    characterErrors,
    wpm: Number(wpm.toFixed(2)),
    cerPercent: Number(cer.toFixed(2)),
    susScore,
    nasaScore,
  };
  studyTrials.push(trial);
  localStorage.setItem("aslToTextStudyTrials", JSON.stringify(studyTrials));

  $("studyStatus").textContent =
    `Saved trial ${studyTrials.length}: WPM ${trial.wpm}, CER ${trial.cerPercent}%, ` +
    `SUS ${susScore ?? "not entered"}, NASA-TLX ${nasaScore ?? "not entered"}.`;
}

function exportStudyCSV() {
  if (studyTrials.length === 0) {
    $("studyStatus").textContent = "Save at least one trial before exporting.";
    return;
  }

  const columns = [
    "participantId", "targetPhrase", "trialMinutes", "charactersEntered",
    "characterErrors", "wpm", "cerPercent", "susScore", "nasaScore",
  ];
  const escape = (value) => {
    const text = value == null ? "" : String(value);
    return `"${text.replaceAll('"', '""')}"`;
  };
  const rows = [
    columns.join(","),
    ...studyTrials.map((trial) => columns.map((column) => escape(trial[column])).join(",")),
  ];
  const blob = new Blob([rows.join("\n")], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "asl_to_text_user_study.csv";
  anchor.click();
  URL.revokeObjectURL(url);
  $("studyStatus").textContent = `Exported ${studyTrials.length} saved trials.`;
}

/* ── Frame processing ────────────────────────────────────── */
function handleFrame(letter, prediction) {
  const now = performance.now();
  history.push(letter);
  if (history.length > config.voteWindow) history.shift();

  const counts = new Map();
  for (const item of history) {
    counts.set(item, (counts.get(item) ?? 0) + 1);
  }
  const vote =
    [...counts.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? null;

  if (vote !== lockedLetter) lockedLetter = null;
  if (vote !== candidate.letter) candidate = { letter: vote, since: now };

  let progress = 0;
  if (vote) {
    progress = lockedLetter
      ? 1
      : Math.min(1, (now - candidate.since) / config.dwellMs);
    if (progress >= 1 && !lockedLetter) {
      output.value += vote;
      lockedLetter = vote;
      updateWordSuggestions();
    }
  }

  // Update visual feedback
  currentProgress = progress;
  dwellBar.style.width = `${(progress * 100).toFixed(0)}%`;

  if (prediction && prediction.probability >= config.minProbability) {
    detectedLetterEl.style.display = "block";
    letterDisplay.textContent = prediction.letter;
    confidenceDisplay.textContent = `${(prediction.probability * 100).toFixed(0)}%`;
    statusEl.textContent = `Detected: ${prediction.letter} (${(prediction.probability * 100).toFixed(0)}%)`;
  } else if (letter === null && prediction) {
    detectedLetterEl.style.display = "block";
    letterDisplay.textContent = prediction.letter;
    letterDisplay.style.opacity = "0.4";
    confidenceDisplay.textContent = `${(prediction.probability * 100).toFixed(0)}% (low)`;
    statusEl.textContent = "Low confidence";
    setTimeout(() => (letterDisplay.style.opacity = "1"), 50);
  } else {
    previousFeatures = null;
    detectedLetterEl.style.display = "none";
    statusEl.textContent = stream ? "No hand detected" : "Camera stopped";
  }
}

/* ── Render loop ─────────────────────────────────────────── */
function loop() {
  if (!stream) return;

  if (video.readyState >= 2 && video.currentTime !== lastFrameTime) {
    lastFrameTime = video.currentTime;
    const result = landmarker.detectForVideo(video, performance.now());
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (result.landmarks.length) {
      const landmarks = result.landmarks[0];
      drawingUtils.drawConnectors(
        landmarks,
        HandLandmarker.HAND_CONNECTIONS,
        { color: "#1683a5", lineWidth: 3 },
      );
      drawingUtils.drawLandmarks(landmarks, {
        color: "#d84b58",
        radius: 3,
      });
      const features = toFeatures(landmarks);
      if (recording) collectSample(features);
      const prediction = predict(features);
      handleFrame(
        prediction && prediction.probability >= config.minProbability
          ? prediction.letter
          : null,
        prediction,
      );
    } else {
      handleFrame(null, null);
    }
  }
  requestAnimationFrame(loop);
}

/* ── Event listeners ─────────────────────────────────────── */
cameraButton.addEventListener("click", () => {
  if (stream) {
    stopCamera();
  } else {
    void startCamera();
  }
});

// Text controls
$("btnClearText").addEventListener("click", () => {
  output.value = "";
  updateWordSuggestions();
});

$("btnAddSpace").addEventListener("click", () => {
  output.value += " ";
  updateWordSuggestions();
});

$("btnBackspace").addEventListener("click", () => {
  output.value = output.value.slice(0, -1);
  updateWordSuggestions();
});

$("btnSpeak").addEventListener("click", speakOutput);

$("dwellSetting").addEventListener("input", (event) => {
  config.dwellMs = Number(event.target.value);
  $("dwellValue").textContent = `${config.dwellMs} ms`;
  candidate = { letter: null, since: 0 };
});

$("btnCalculateMetrics").addEventListener("click", calculateMetrics);
$("btnExportStudy").addEventListener("click", exportStudyCSV);

// Data collection controls
$("btnRecord").addEventListener("click", () => {
  if (!stream) {
    alert("Start the camera first.");
    return;
  }
  const btn = $("btnRecord");
  if (recording) {
    recording = false;
    clearTimeout(recordTimeout);
    btn.textContent = "Record samples";
    btn.style.background = "";
    statusEl.textContent = "Recording stopped";
  } else {
    recording = true;
    btn.textContent = `Recording ${$("letterSelect").value}…`;
    btn.style.background = "#ef4444";
    btn.style.color = "white";
    statusEl.textContent = `Recording letter ${$("letterSelect").value}…`;
    recordTimeout = setTimeout(() => {
      recording = false;
      btn.textContent = "Record samples";
      btn.style.background = "";
      btn.style.color = "";
      statusEl.textContent = "Recording complete";
    }, config.recordDurationMs);
  }
});

$("btnExport").addEventListener("click", exportCSV);
$("btnClearData").addEventListener("click", clearData);

/* ── Init ────────────────────────────────────────────────── */
try {
  const savedTrials = JSON.parse(localStorage.getItem("aslToTextStudyTrials") ?? "[]");
  if (Array.isArray(savedTrials)) studyTrials = savedTrials;
} catch (error) {
  console.warn("Could not restore saved study trials.", error);
}
updateWordSuggestions();
loadModel();
