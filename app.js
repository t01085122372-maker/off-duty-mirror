// 퇴근 거울 (Off-Duty Mirror)
// 표정(MediaPipe Face Landmarker) + 말(Gemini) 멀티모달 감정 인식 웹앱
// - 얼굴 영상/랜드마크는 브라우저 메모리에서만 처리하고 어디에도 저장하지 않는다.
// - API 키는 코드에 넣지 않고 사용자가 화면에서 입력한다.

import {
  FaceLandmarker,
  FilesetResolver,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs";

const WASM_BASE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

const $ = (id) => document.getElementById(id);
const clamp = (x, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x));
const mean = (arr) => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0);
const std = (arr) => {
  const m = mean(arr);
  return Math.sqrt(mean(arr.map((x) => (x - m) ** 2)));
};

/* ------------------------------------------------------------------ *
 * 1. 상태
 * ------------------------------------------------------------------ */
const EMOTIONS = [
  { key: "happy", label: "행복", color: "#7fd1a3" },
  { key: "neutral", label: "무표정", color: "#8b93a8" },
  { key: "sad", label: "슬픔", color: "#7aa2f7" },
  { key: "angry", label: "화남", color: "#ef7f7f" },
  { key: "fear", label: "불안", color: "#b09cf0" },
  { key: "surprise", label: "놀람", color: "#f5c76b" },
];

// 개발·테스트용 가상 표정 (화면에는 없음. 콘솔에서 __odm.setPreset("office") 처럼 사용)
const PRESETS = {
  genuine: { label: "진짜 웃음", emoji: "😄", b: { mouthSmileLeft: .75, mouthSmileRight: .75, cheekSquintLeft: .55, cheekSquintRight: .55, eyeSquintLeft: .5, eyeSquintRight: .5 } },
  office: { label: "업무용 미소", emoji: "🙂", fixed: true, b: { mouthSmileLeft: .6, mouthSmileRight: .6, cheekSquintLeft: .04, cheekSquintRight: .04, eyeSquintLeft: .05, eyeSquintRight: .05 } },
  tired: { label: "지침·우울", emoji: "😞", b: { mouthFrownLeft: .5, mouthFrownRight: .5, browInnerUp: .55, eyeBlinkLeft: .4, eyeBlinkRight: .4 } },
  angry: { label: "짜증·분노", emoji: "😠", b: { browDownLeft: .7, browDownRight: .7, noseSneerLeft: .4, noseSneerRight: .4, mouthPressLeft: .5, mouthPressRight: .5 } },
  anxious: { label: "불안·긴장", emoji: "😰", b: { browInnerUp: .6, eyeWideLeft: .5, eyeWideRight: .5, mouthStretchLeft: .5, mouthStretchRight: .5, mouthPressLeft: .3, mouthPressRight: .3 } },
  surprise: { label: "놀람", emoji: "😲", b: { jawOpen: .7, eyeWideLeft: .6, eyeWideRight: .6, browOuterUpLeft: .6, browOuterUpRight: .6 } },
  neutral: { label: "무표정", emoji: "😐", b: {} },
};

const state = {
  landmarker: null,
  running: false,
  lastVideoTime: -1,
  showMesh: true,
  baseline: null,          // 무표정 기준 블렌드셰이프
  calibrating: null,       // { until, samples: [] }
  face: { v: 0, a: 0, probs: null, detected: false },
  recent: [],              // 최근 10초 프레임 특징 { t, smile, duchenne, v, a }
  timeline: [],            // 1초 간격 { t, v, a }
  startTime: performance.now(),
  firstMessageAt: null,
  sim: null,               // 프리셋 시뮬레이션 { key, b }
  lastB: null,             // 최근 블렌드셰이프 (보정 후)
  lastFeat: null,
  events: [],              // CSV용 이벤트 로그
  tone: "공감형",
  beforeVA: null,          // 첫 메시지 전 20초 평균
  officeSmile: false,
  lastText: null,          // { v, a }
  messages: [],            // { role, text, analysis }
  history: [],             // Gemini 대화 기록
  apiKey: "",
  model: "gemini-flash-latest",
  balance: { face: { pos: 0, neu: 0, neg: 0 }, text: { pos: 0, neu: 0, neg: 0 } },
};

/* ------------------------------------------------------------------ *
 * 2. 표정 → 감정 확률 / Valence-Arousal
 *    MediaPipe가 주는 52개 블렌드셰이프(얼굴 근육 움직임 0~1)를
 *    FACS 행동 단위(AU) 조합에 가깝게 묶어 기본 감정 점수를 만든다.
 * ------------------------------------------------------------------ */
function blendMap(categories) {
  const m = {};
  for (const c of categories) m[c.categoryName] = c.score;
  return m;
}

function applyBaseline(b) {
  if (!state.baseline) return b;
  const out = {};
  for (const k in b) out[k] = clamp(b[k] - (state.baseline[k] || 0) * 0.9);
  return out;
}

export function faceFeatures(b) {
  const g = (k) => b[k] || 0;
  const pair = (k) => (g(k + "Left") + g(k + "Right")) / 2;
  const smile = pair("mouthSmile");
  const frown = pair("mouthFrown");
  const browDown = pair("browDown");
  const browInnerUp = g("browInnerUp");
  const browOuterUp = pair("browOuterUp");
  const eyeWide = pair("eyeWide");
  const eyeSquint = pair("eyeSquint");
  const cheekSquint = pair("cheekSquint");
  const jawOpen = g("jawOpen");
  const mouthPress = pair("mouthPress");
  const noseSneer = pair("noseSneer");
  const mouthStretch = pair("mouthStretch");

  // 기본 감정 점수 (AU 조합 근사)
  const raw = {
    happy: clamp(smile * 1.1 + cheekSquint * 0.2),                           // AU6 + AU12
    sad: clamp(frown * 0.9 + browInnerUp * 0.7 - smile * 0.6),                // AU1 + AU15
    angry: clamp(browDown * 0.9 + noseSneer * 0.6 + mouthPress * 0.4 - smile * 0.5), // AU4 + AU9 + AU24
    surprise: clamp(jawOpen * 0.6 + eyeWide * 0.7 + browOuterUp * 0.5 - browDown * 0.3), // AU1+2 + AU5 + AU26
    fear: clamp(browInnerUp * 0.5 + eyeWide * 0.5 + mouthStretch * 0.6 - smile * 0.5 - jawOpen * 0.3), // AU1 + AU5 + AU20
  };
  const peak = Math.max(...Object.values(raw));
  raw.neutral = clamp(0.55 - peak);
  const sum = Object.values(raw).reduce((a, x) => a + x, 0) || 1;
  const probs = {};
  for (const k in raw) probs[k] = raw[k] / sum;

  // 러셀 원형 모델 좌표 (-1 ~ 1)
  const v = clamp(
    probs.happy * 1.0 + probs.surprise * 0.15 - probs.sad * 0.9 - probs.angry * 0.9 - probs.fear * 0.7,
    -1, 1
  );
  const a = clamp(
    probs.surprise * 1.0 + probs.angry * 0.75 + probs.fear * 0.8 + probs.happy * 0.35 - probs.sad * 0.45 - probs.neutral * 0.25 +
      (eyeWide + jawOpen) * 0.25,
    -1, 1
  );

  // 뒤센 미소(진짜 웃음) 지표: 입꼬리(AU12) 대비 눈가 주름(AU6) 비율
  const duchenne = smile > 0.05 ? (eyeSquint + cheekSquint) / 2 / smile : 0;
  return { probs, v, a, smile, duchenne };
}

// 업무용(고정된) 미소: 최근 8초 이상 입꼬리가 올라가 있는데
// 눈가 움직임이 적고, 미소 크기가 거의 변하지 않을 때
export function detectOfficeSmile(recent, now) {
  const win = recent.filter((r) => now - r.t < 10000);
  if (win.length < 30 || now - win[0].t < 8000) return false;
  const smiles = win.map((r) => r.smile);
  const smiling = smiles.filter((s) => s > 0.35).length / win.length;
  const avgDuchenne = mean(win.map((r) => r.duchenne));
  return smiling > 0.85 && std(smiles) < 0.08 && avgDuchenne < 0.45;
}

/* ------------------------------------------------------------------ *
 * 3. 카메라 + MediaPipe
 * ------------------------------------------------------------------ */
const video = $("video");
const overlay = $("overlay");
const octx = overlay.getContext("2d");
let drawer = null;

async function createLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks(WASM_BASE);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFaceBlendshapes: true,
  });
  try {
    return await FaceLandmarker.createFromOptions(fileset, opts("GPU"));
  } catch (e) {
    console.warn("GPU 초기화 실패, CPU로 전환", e);
    return await FaceLandmarker.createFromOptions(fileset, opts("CPU"));
  }
}

async function startCamera() {
  const btn = $("camBtn");
  btn.disabled = true;
  setFaceStatus("모델 불러오는 중…");
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("이 브라우저(또는 http 주소)에서는 카메라를 쓸 수 없어요. https 주소나 최신 Chrome에서 열어 주세요.");
    }
    if (!state.landmarker) state.landmarker = await createLandmarker();
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    drawer = new DrawingUtils(octx);
    $("stageMsg").classList.add("hidden");
    $("calibBtn").disabled = false;
    state.running = true;
    setFaceStatus("얼굴 찾는 중…");
    requestAnimationFrame(loop);
  } catch (e) {
    console.error(e);
    btn.disabled = false;
    const msg =
      e.name === "NotAllowedError"
        ? "카메라 권한이 거부되었어요. 주소창의 카메라 아이콘에서 허용해 주세요."
        : e.name === "NotFoundError"
        ? "카메라를 찾을 수 없어요."
        : "카메라 또는 모델을 시작하지 못했어요: " + (e.message || e);
    setFaceStatus(msg);
  }
}

function setFaceStatus(text, ok = false) {
  const el = $("faceStatus");
  el.textContent = text;
  el.classList.toggle("ok", ok);
}

const EMA = 0.25; // 화면 떨림을 줄이는 지수이동평균 계수

function loop() {
  if (!state.running) return;
  const now = performance.now();
  if (video.currentTime !== state.lastVideoTime && video.readyState >= 2) {
    state.lastVideoTime = video.currentTime;
    const res = state.landmarker.detectForVideo(video, now);
    octx.clearRect(0, 0, overlay.width, overlay.height);

    if (res.faceLandmarks && res.faceLandmarks.length) {
      const lm = res.faceLandmarks[0];
      if (state.showMesh) drawMesh(lm);

      if (!state.sim) {
        const rawB = blendMap(res.faceBlendshapes[0].categories);
        if (state.calibrating) collectCalibration(rawB, now);
        processBlend(applyBaseline(rawB), now);
        if (!state.calibrating) setFaceStatus("얼굴 인식 중", true);
      }
    } else if (!state.sim) {
      state.face.detected = false;
      if (!state.calibrating) setFaceStatus("얼굴이 보이지 않아요");
    }
  }
  requestAnimationFrame(loop);
}

// 카메라와 프리셋 시뮬레이션이 함께 쓰는 공통 처리
function processBlend(b, now) {
  const f = faceFeatures(b);
  state.lastB = b;
  state.lastFeat = f;
  const F = state.face;
  if (!F.probs) F.probs = { ...f.probs };
  for (const k in f.probs) F.probs[k] += EMA * (f.probs[k] - F.probs[k]);
  F.v += EMA * (f.v - F.v);
  F.a += EMA * (f.a - F.a);
  F.detected = true;
  state.recent.push({ t: now, smile: f.smile, duchenne: f.duchenne, v: F.v, a: F.a });
  while (state.recent.length && now - state.recent[0].t > 10000) state.recent.shift();
  state.officeSmile = detectOfficeSmile(state.recent, now);
}

// 프리셋 시뮬레이션: 약 30fps로 가상 블렌드셰이프를 흘려 보낸다 (업무용 미소는 거의 고정)
setInterval(() => {
  if (!state.sim) return;
  const p = PRESETS[state.sim.key];
  const noise = p.fixed ? 0.01 : 0.06;
  const b = {};
  for (const k in p.b) b[k] = clamp(p.b[k] + (Math.random() - 0.5) * noise);
  processBlend(b, performance.now());
}, 33);

function setPreset(key) {
  if (!key || state.sim?.key === key) {
    state.sim = null;
    if (!state.running) state.face.detected = false;
    setFaceStatus(state.running ? "카메라로 복귀" : "시뮬레이션 꺼짐", state.running);
  } else {
    state.sim = { key };
    state.recent = [];
    setFaceStatus(`시뮬레이션: ${PRESETS[key].label}`, true);
    logEvent("preset", PRESETS[key].label);
  }
}

function drawMesh(lm) {
  const C = FaceLandmarker;
  drawer.drawConnectors(lm, C.FACE_LANDMARKS_TESSELATION, { color: "#e9e7f022", lineWidth: 0.6 });
  drawer.drawConnectors(lm, C.FACE_LANDMARKS_FACE_OVAL, { color: "#f2a65aaa", lineWidth: 1.5 });
  drawer.drawConnectors(lm, C.FACE_LANDMARKS_LIPS, { color: "#ef7f7fdd", lineWidth: 1.5 });
  for (const part of ["LEFT_EYE", "RIGHT_EYE", "LEFT_EYEBROW", "RIGHT_EYEBROW"]) {
    drawer.drawConnectors(lm, C["FACE_LANDMARKS_" + part], { color: "#7cc3c9dd", lineWidth: 1.2 });
  }
}

// 무표정 기준 잡기: 사람마다 평소 얼굴(입꼬리 모양 등)이 달라 생기는 치우침을 줄인다
function collectCalibration(rawB, now) {
  const c = state.calibrating;
  c.samples.push(rawB);
  const left = Math.ceil((c.until - now) / 1000);
  setFaceStatus(`무표정 유지… ${Math.max(left, 0)}초`);
  if (now >= c.until) {
    const base = {};
    for (const k in c.samples[0]) base[k] = mean(c.samples.map((s) => s[k] || 0));
    state.baseline = base;
    state.calibrating = null;
    state.recent = [];
    $("calibBtn").textContent = "기준 다시 잡기";
    $("calibBtn").disabled = false;
    setFaceStatus("기준 저장 완료 (메모리에만)", true);
  }
}

/* ------------------------------------------------------------------ *
 * 4. 화면 갱신 (감정 막대, 러셀 원형 모델)
 * ------------------------------------------------------------------ */
const barsEl = $("emoBars");
barsEl.innerHTML = EMOTIONS.map(
  (e) => `<div class="emo-row" data-k="${e.key}">
      <span class="emo-label">${e.label}</span>
      <div class="emo-track"><div class="emo-fill" style="background:${e.color}"></div></div>
      <span class="emo-val">0%</span>
    </div>`
).join("");

// 미소 진정성 게이지: 입꼬리(AU12)와 눈가(AU6) 움직임을 나란히 보여 준다 (뒤센 미소 개념)
function renderGauge() {
  const d = state.lastFeat;
  if (!d) return;
  const b = state.lastB;
  const eye = (((b.eyeSquintLeft || 0) + (b.eyeSquintRight || 0) + (b.cheekSquintLeft || 0) + (b.cheekSquintRight || 0)) / 4);
  $("gMouth").style.width = Math.round(clamp(d.smile) * 100) + "%";
  $("gEye").style.width = Math.round(clamp(eye) * 100) + "%";
  $("duchenne").textContent = d.smile < 0.2 ? "지금은 미소가 거의 없어요."
    : d.duchenne < 0.45 ? "입만 웃고 있어요. 혹시 아직 업무 중인 얼굴인가요?"
    : "눈까지 함께 웃고 있어요. 진짜 웃음에 가까워요.";
}

function renderBars() {
  const p = state.face.probs;
  if (!p) return;
  const top = Object.entries(p).sort((a, b) => b[1] - a[1])[0][0];
  for (const row of barsEl.children) {
    const k = row.dataset.k;
    const pct = Math.round(p[k] * 100);
    row.querySelector(".emo-fill").style.width = pct + "%";
    row.querySelector(".emo-val").textContent = pct + "%";
    row.classList.toggle("lead", k === top);
  }
  $("smileFlag").classList.toggle("hidden", !state.officeSmile);
  renderGauge();
}

// 러셀(1980) 원형 모델 위 감정 단어 배치 (각도: 쾌 0°, 각성 90°)
const RUSSELL_WORDS = [
  ["흥분", 70], ["기쁨", 25], ["만족", -20], ["평온", -45], ["이완", -70],
  ["피곤", -105], ["지침", -130], ["우울", -155], ["슬픔", 180], ["짜증", 145],
  ["긴장", 110], ["놀람", 88],
];

const rCanvas = $("russell");
const rctx = rCanvas.getContext("2d");
function setupRussellCanvas() {
  const dpr = window.devicePixelRatio || 1;
  const size = rCanvas.clientWidth || 320;
  rCanvas.width = size * dpr;
  rCanvas.height = size * dpr;
  rctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener("resize", setupRussellCanvas);

function drawRussell() {
  const S = rCanvas.clientWidth || 320;
  const c = S / 2, R = S * 0.36;
  const toXY = (v, a) => [c + v * R, c - a * R];
  rctx.clearRect(0, 0, S, S);

  // 사분면 배경
  const quads = [
    [1, 1, "#f5c76b18"], [-1, 1, "#ef7f7f18"], [-1, -1, "#7aa2f718"], [1, -1, "#7fd1a318"],
  ];
  for (const [sx, sy, col] of quads) {
    rctx.beginPath();
    rctx.moveTo(c, c);
    rctx.arc(c, c, R, sx > 0 ? (sy > 0 ? -Math.PI / 2 : 0) : sy > 0 ? Math.PI : Math.PI / 2,
      sx > 0 ? (sy > 0 ? 0 : Math.PI / 2) : sy > 0 ? Math.PI * 1.5 : Math.PI);
    rctx.closePath();
    rctx.fillStyle = col;
    rctx.fill();
  }
  rctx.strokeStyle = "#4a5170";
  rctx.lineWidth = 1;
  rctx.beginPath(); rctx.arc(c, c, R, 0, Math.PI * 2); rctx.stroke();
  rctx.beginPath(); rctx.moveTo(c - R - 8, c); rctx.lineTo(c + R + 8, c);
  rctx.moveTo(c, c - R - 8); rctx.lineTo(c, c + R + 8); rctx.stroke();

  rctx.fillStyle = "#9aa0b5";
  rctx.font = `${Math.max(10, S * 0.034)}px "Noto Sans KR", sans-serif`;
  rctx.textAlign = "center"; rctx.textBaseline = "middle";
  rctx.fillText("각성", c, c - R - 16);
  rctx.fillText("이완", c, c + R + 16);
  rctx.textAlign = "left"; rctx.fillText("쾌", c + R + 10, c - 8);
  rctx.textAlign = "right"; rctx.fillText("불쾌", c - R - 6, c - 8);

  rctx.textAlign = "center";
  rctx.fillStyle = "#c9c6d6";
  for (const [w, deg] of RUSSELL_WORDS) {
    const rad = (deg * Math.PI) / 180;
    rctx.fillText(w, c + Math.cos(rad) * R * 0.78, c - Math.sin(rad) * R * 0.78);
  }

  // 최근 궤적 (10초)
  const trail = state.recent.filter((_, i) => i % 6 === 0);
  rctx.strokeStyle = "#f2a65a55"; rctx.lineWidth = 2;
  rctx.beginPath();
  trail.forEach((p, i) => { const [x, y] = toXY(p.v, p.a); i ? rctx.lineTo(x, y) : rctx.moveTo(x, y); });
  rctx.stroke();

  // 대화 전 위치
  if (state.beforeVA) {
    const [x, y] = toXY(state.beforeVA.v, state.beforeVA.a);
    rctx.setLineDash([3, 3]); rctx.strokeStyle = "#9aa0b5"; rctx.lineWidth = 2;
    rctx.beginPath(); rctx.arc(x, y, 7, 0, Math.PI * 2); rctx.stroke(); rctx.setLineDash([]);
  }
  // 최근 텍스트 위치
  if (state.lastText) {
    const [x, y] = toXY(state.lastText.v, state.lastText.a);
    rctx.fillStyle = "#7cc3c9";
    rctx.save(); rctx.translate(x, y); rctx.rotate(Math.PI / 4); rctx.fillRect(-6, -6, 12, 12); rctx.restore();
  }
  // 현재 표정 위치
  if (state.face.probs) {
    const [x, y] = toXY(state.face.v, state.face.a);
    rctx.fillStyle = state.face.detected ? "#f2a65a" : "#f2a65a66";
    rctx.beginPath(); rctx.arc(x, y, 8, 0, Math.PI * 2); rctx.fill();
    rctx.strokeStyle = "#14161f"; rctx.lineWidth = 2; rctx.stroke();
  }
  $("vaReadout").textContent =
    `쾌-불쾌 ${state.face.v.toFixed(2)} · 각성 ${state.face.a.toFixed(2)} · ${zoneOf(state.face.v, state.face.a).name}`;
}

/* 사분면(영역) 정의 — 추천과 전후 비교에 공통 사용 */
const ZONES = {
  tense: { name: "긴장·분노", emoji: "⚡" },
  down: { name: "지침·우울", emoji: "🌧️" },
  calm: { name: "평온·이완", emoji: "🌙" },
  happy: { name: "즐거움·활기", emoji: "☀️" },
  neutral: { name: "담담함", emoji: "🫥" },
};
export function zoneOf(v, a) {
  if (Math.hypot(v, a) < 0.15) return { key: "neutral", ...ZONES.neutral };
  if (v < 0 && a >= 0) return { key: "tense", ...ZONES.tense };
  if (v < 0) return { key: "down", ...ZONES.down };
  if (a < 0) return { key: "calm", ...ZONES.calm };
  return { key: "happy", ...ZONES.happy };
}

function uiTick() {
  renderBars();
  drawRussell();
  requestAnimationFrame(uiTick);
}

/* ------------------------------------------------------------------ *
 * 5. 시계열 차트 + 밸런스 (Chart.js)
 * ------------------------------------------------------------------ */
Chart.defaults.color = "#9aa0b5";
Chart.defaults.font.family = '"Noto Sans KR", sans-serif';
Chart.defaults.borderColor = "#333a4f";

const timelineChart = new Chart($("timeline"), {
  type: "line",
  data: {
    datasets: [
      { label: "표정 쾌-불쾌 (Valence)", data: [], borderColor: "#f2a65a", backgroundColor: "#f2a65a22", fill: "origin", pointRadius: 0, tension: 0.3, borderWidth: 2 },
      { label: "표정 각성 (Arousal)", data: [], borderColor: "#b09cf0", pointRadius: 0, tension: 0.3, borderWidth: 1.5, borderDash: [4, 3] },
      { label: "말(텍스트) 쾌-불쾌", type: "scatter", data: [], backgroundColor: "#7cc3c9", pointRadius: 6, pointStyle: "rectRot" },
      { label: "퇴근 처방 사용", type: "scatter", data: [], backgroundColor: "#f5c76b", pointRadius: 7, pointStyle: "triangle" },
    ],
  },
  options: {
    animation: false,
    maintainAspectRatio: false,
    interaction: { mode: "nearest", intersect: false },
    scales: {
      x: { type: "linear", title: { display: true, text: "경과 시간 (초)" }, ticks: { precision: 0 } },
      y: { min: -1, max: 1, title: { display: true, text: "값 (-1 ~ 1)" } },
    },
    plugins: { legend: { labels: { boxWidth: 12 } } },
  },
});

const balanceChart = new Chart($("balance"), {
  type: "bar",
  data: {
    labels: ["표정", "말"],
    datasets: [
      { label: "긍정", data: [0, 0], backgroundColor: "#7fd1a3" },
      { label: "중립", data: [0, 0], backgroundColor: "#8b93a8" },
      { label: "부정", data: [0, 0], backgroundColor: "#ef7f7f" },
    ],
  },
  options: {
    indexAxis: "y",
    animation: false,
    maintainAspectRatio: false,
    scales: {
      x: { stacked: true, min: 0, max: 100, ticks: { callback: (v) => v + "%" } },
      y: { stacked: true },
    },
    plugins: {
      legend: { position: "bottom", labels: { boxWidth: 12 } },
      tooltip: { callbacks: { label: (c) => `${c.dataset.label} ${c.raw.toFixed(0)}%` } },
    },
  },
});

const polarity = (v) => (v > 0.15 ? "pos" : v < -0.15 ? "neg" : "neu");

function renderBalance() {
  const pct = (o) => {
    const n = o.pos + o.neu + o.neg || 1;
    return [o.pos / n * 100, o.neu / n * 100, o.neg / n * 100];
  };
  const f = pct(state.balance.face), t = pct(state.balance.text);
  balanceChart.data.datasets.forEach((ds, i) => (ds.data = [f[i], t[i]]));
  balanceChart.update();
}

function avgVA(fromMs, toMs) {
  const s = state.timeline.filter((p) => p.ms >= fromMs && p.ms <= toMs);
  if (!s.length) return null;
  return { v: mean(s.map((p) => p.v)), a: mean(s.map((p) => p.a)) };
}

function renderLoop() {
  if (!state.beforeVA) return;
  const now = performance.now();
  const nowVA = avgVA(now - 20000, now);
  const b = zoneOf(state.beforeVA.v, state.beforeVA.a);
  $("beforeZone").textContent = `${b.emoji} ${b.name} (${state.beforeVA.v.toFixed(2)})`;
  if (nowVA) {
    const n = zoneOf(nowVA.v, nowVA.a);
    $("nowZone").textContent = `${n.emoji} ${n.name} (${nowVA.v.toFixed(2)})`;
  }
}

// 1초마다 시계열 샘플링
setInterval(() => {
  if ((!state.running && !state.sim) || !state.face.detected) return;
  const ms = performance.now();
  const t = Math.round((ms - state.startTime) / 1000);
  const { v, a } = state.face;
  state.timeline.push({
    t, ms, v, a,
    probs: { ...state.face.probs },
    smile: state.lastFeat?.smile ?? 0,
    duchenne: state.lastFeat?.duchenne ?? 0,
    officeSmile: state.officeSmile,
    source: state.sim ? "preset:" + PRESETS[state.sim.key].label : "camera",
  });
  if (state.timeline.length > 900) state.timeline.shift();
  state.balance.face[polarity(v)]++;

  const ds = timelineChart.data.datasets;
  ds[0].data.push({ x: t, y: v });
  ds[1].data.push({ x: t, y: a });
  const cut = t - 300; // 최근 5분만 표시
  for (const d of ds) while (d.data.length && d.data[0].x < cut) d.data.shift();
  timelineChart.update();
  renderBalance();
  renderLoop();
}, 1000);

/* ------------------------------------------------------------------ *
 * 6. 멀티모달 불일치 감지
 * ------------------------------------------------------------------ */
function faceSnapshot() {
  const now = performance.now();
  const win = state.recent.filter((r) => now - r.t < 5000);
  if ((!state.running && !state.sim) || !win.length || !state.face.probs) return null;
  const probs = state.face.probs;
  const top = Object.entries(probs).sort((a, b) => b[1] - a[1])[0];
  return {
    v: mean(win.map((r) => r.v)),
    a: mean(win.map((r) => r.a)),
    smile: mean(win.map((r) => r.smile)),
    dominant: EMOTIONS.find((e) => e.key === top[0]).label,
    dominantPct: Math.round(top[1] * 100),
    probs: Object.fromEntries(EMOTIONS.map((e) => [e.label, Math.round(probs[e.key] * 100)])),
    officeSmile: state.officeSmile,
  };
}

// 표정과 말의 정서가(Valence)가 반대 방향이면 "불일치"
export function detectMismatch(face, text) {
  if (!face || !text) return null;
  const faceUp = face.v > 0.15 || face.smile > 0.4;
  if ((faceUp || face.officeSmile) && text.v < -0.2) {
    return {
      type: "masked_smile",
      title: "업무용 미소 감지",
      desc: `표정은 '${face.dominant}'(${face.dominantPct}%)인데, 말에서는 부정적인 감정이 느껴져요.` +
        (face.officeSmile ? " 미소가 오래 고정되어 있고 눈가 움직임이 적어요." : ""),
      tone: "위로형",
    };
  }
  if (text.v > 0.2 && face.v < -0.15) {
    return {
      type: "fake_fine",
      title: "괜찮은 척 감지",
      desc: `말은 괜찮다고 하지만, 표정은 '${face.dominant}'(${face.dominantPct}%)에 가까워요.`,
      tone: "확인형",
    };
  }
  return null;
}

// 두 신호를 합친 최종 감정 좌표: 불일치 시 억눌린 쪽(말 또는 표정)에 더 무게를 둔다
function fuse(face, text, mismatch) {
  if (!face) return { v: text.v, a: text.a };
  let wText = 0.5;
  if (mismatch?.type === "masked_smile") wText = 0.75;
  if (mismatch?.type === "fake_fine") wText = 0.25;
  return { v: wText * text.v + (1 - wText) * face.v, a: wText * text.a + (1 - wText) * face.a };
}

// 언어(말)-비언어(표정) 일치 상태 배너
function renderCongruence(m, face, text) {
  const el = $("congruence");
  let cls, title, desc;
  if (!face) {
    cls = "idle"; title = "얼굴이 비치지 않아요";
    desc = "카메라를 켜면 얼굴과 말을 함께 비춰 볼게요. 지금은 말만 보고 답해요.";
  } else if (m) {
    cls = "bad"; title = `얼굴과 말이 엇갈려요 · ${m.title}`; desc = m.desc;
  } else {
    cls = "good"; title = "얼굴과 말이 같은 이야기를 해요"; desc = "표정과 말의 감정 방향이 같아요. 말한 감정을 그대로 받아 줄게요.";
  }
  state.tone = m ? m.tone : "공감형";
  el.className = "congruence " + cls;
  $("congTitle").textContent = title;
  $("congDesc").textContent = desc;
  $("toneTag").textContent = `대화 톤: ${state.tone}`;
  const icon = (v) => (v > 0.15 ? "😊" : v < -0.15 ? "😞" : "😐");
  $("cFace").textContent = face ? icon(face.v) : "📷";
  $("cText").textContent = text ? icon(text.v) : "💬";
}

/* ------------------------------------------------------------------ *
 * 7. Gemini API (키는 사용자가 입력, 브라우저에서 직접 호출)
 * ------------------------------------------------------------------ */
const SYSTEM_PROMPT = `너는 "퇴근 거울"이라는 감정 정리 도우미야. 사용자는 콜센터·매장 등에서 하루 종일 웃는 얼굴로 일하는 감정노동 직장인이고, 퇴근 후 10분 동안 오늘의 감정을 내려놓으려고 이 앱을 쓴다.

매 메시지마다 [표정 분석]이 함께 들어온다(웹캠 표정을 수치로 요약한 것, 이미지는 없음). 사용자의 말과 표정을 함께 보고 다음 JSON만 출력해.
{
 "text_emotion": "말에서 느껴지는 감정 한 단어 (예: 지침, 억울함, 분노, 안도, 기쁨, 담담함)",
 "text_valence": -1.0~1.0 (말의 쾌-불쾌),
 "text_arousal": -1.0~1.0 (말의 각성: 흥분·긴장은 +, 피곤·무기력은 -),
 "reply": "사용자에게 할 답장 (한국어, 2~4문장)",
 "music": { "title": "지금 감정에 맞는 플레이리스트 주제나 곡 분위기 (짧게)", "query": "유튜브 검색어" },
 "tip": "지금 바로 할 수 있는 1분짜리 휴식 행동 한 가지"
}

답장 규칙:
- 반말 대신 부드러운 존댓말. 훈계·진단·과장된 긍정 금지. 상담사처럼 "고객님" 같은 업무 말투도 쓰지 마.
- [불일치]가 "업무용 미소"면: 웃는 얼굴 뒤의 힘든 마음을 먼저 알아봐 주고, 이제 퇴근했으니 미소를 내려놔도 된다는 위로형 톤으로.
- [불일치]가 "괜찮은 척"이면: 말을 부정하지 말고 "표정이 조금 지쳐 보이는데"처럼 조심스럽게 한 번 더 물어보는 확인형 톤으로.
- 불일치가 없으면 말한 감정을 그대로 받아 주는 공감형 톤으로.
- 자해·자살 위험이 보이면 공감한 뒤 정신건강 위기상담전화 109 같은 전문 도움을 안내해.
- 표정 수치는 참고용 추정치라는 점을 기억하고 단정하지 마.`;

async function callGemini(contents, system, json = true) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(state.model)}:generateContent`;
  const body = {
    systemInstruction: { parts: [{ text: system }] },
    contents,
    generationConfig: json ? { responseMimeType: "application/json" } : {},
  };
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-goog-api-key": state.apiKey },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = "";
    try { detail = (await res.json()).error?.message || ""; } catch {}
    const hint =
      res.status === 400 || res.status === 403 ? "API 키가 올바른지 확인해 주세요."
      : res.status === 404 ? "모델 이름을 찾을 수 없어요. 설정에서 다른 모델을 골라 주세요."
      : res.status === 429 ? "무료 사용량을 잠시 초과했어요. 1분 뒤 다시 시도해 주세요."
      : "";
    throw new Error(`Gemini 오류 ${res.status}. ${hint} ${detail}`.trim());
  }
  const data = await res.json();
  const text = data.candidates?.[0]?.content?.parts?.map((p) => p.text || "").join("") || "";
  if (!text) throw new Error("Gemini가 빈 응답을 보냈어요 (안전 필터일 수 있어요).");
  return text;
}

function parseJSON(text) {
  try { return JSON.parse(text); } catch {}
  const m = text.match(/\{[\s\S]*\}/);
  if (m) try { return JSON.parse(m[0]); } catch {}
  return null;
}

function describeFace(face, mismatchHint) {
  if (!face) return "[표정 분석] 카메라 꺼짐 (말만 보고 판단)";
  return `[표정 분석] 주요 표정: ${face.dominant} ${face.dominantPct}% | 감정 분포: ${
    Object.entries(face.probs).map(([k, v]) => `${k} ${v}%`).join(", ")
  } | 쾌-불쾌 ${face.v.toFixed(2)}, 각성 ${face.a.toFixed(2)} | 미소 강도 ${face.smile.toFixed(2)}` +
    (face.officeSmile ? " | 고정된 미소(눈가 움직임 적음) 감지됨" : "") +
    `\n[불일치] ${mismatchHint || "판단은 너에게 맡김: 말의 감정과 표정이 반대 방향이면 해당 톤 규칙을 따를 것"}`;
}

/* ------------------------------------------------------------------ *
 * 8. 데모 모드 (API 키가 없을 때의 간단한 규칙 기반 대체)
 * ------------------------------------------------------------------ */
const LEX = {
  neg: ["힘들", "짜증", "우울", "슬프", "슬펐", "지쳤", "지친", "지침", "피곤", "화나", "화났", "소리", "진상", "스트레스", "싫", "울었", "울고", "답답", "외롭", "불안", "무섭", "최악", "망했", "서럽", "서러", "억울", "욕", "혼났", "짜증나", "그만두", "죽겠", "아프", "눈물", "괴롭", "귀찮"],
  pos: ["좋았", "좋아", "행복", "기쁘", "기뻤", "신나", "괜찮", "재밌", "재미있", "고마", "다행", "뿌듯", "편안", "즐거", "최고", "설레", "칭찬", "웃겼", "맛있"],
  hi: ["화나", "화났", "짜증", "소리", "불안", "신나", "설레", "억울", "무섭", "진상", "욕"],
  lo: ["피곤", "지쳤", "지친", "지침", "우울", "졸려", "무기력", "멍", "귀찮", "죽겠"],
};
export function lexiconScore(text) {
  const count = (arr) => arr.reduce((n, w) => n + (text.includes(w) ? 1 : 0), 0);
  const pos = count(LEX.pos), neg = count(LEX.neg), hi = count(LEX.hi), lo = count(LEX.lo);
  const v = pos + neg ? clamp((pos - neg * 1.2) / (pos + neg), -1, 1) * Math.min(1, 0.5 + 0.25 * (pos + neg)) : 0;
  const a = hi + lo ? clamp((hi - lo) / (hi + lo), -1, 1) * 0.7 : 0;
  return { v, a, emotion: v < -0.2 ? (a > 0 ? "분노·긴장" : "지침") : v > 0.2 ? "안도·기쁨" : "담담함" };
}

function demoReply(text, mismatch, fused) {
  const z = zoneOf(fused.v, fused.a).key;
  let reply;
  if (mismatch?.type === "masked_smile") {
    reply = "얼굴은 웃고 계신데, 하신 말에는 많이 지친 마음이 묻어나요. 오늘 하루 종일 그 미소로 버티셨죠. 이제 퇴근했으니 그 미소는 내려놔도 돼요. 제일 마음에 남은 장면이 있다면 조금 더 들려주실래요?";
  } else if (mismatch?.type === "fake_fine") {
    reply = "괜찮다고 해 주셔서 다행이에요. 그런데 표정은 조금 지쳐 보이기도 해요. 혹시 말하지 않은 피곤함이 남아 있다면 여기서는 편하게 꺼내 놓아도 괜찮아요.";
  } else if (z === "tense") {
    reply = "그런 일을 웃으면서 받아내셨다니, 속으로 많이 참으셨겠어요. 그 화는 당연한 감정이에요. 잠깐 숨을 길게 내쉬고, 무슨 일이 있었는지 조금 더 말해 주셔도 좋아요.";
  } else if (z === "down") {
    reply = "오늘 정말 고생 많으셨어요. 지친 게 느껴져요. 지금은 잘 해내야 할 사람이 아무도 없으니, 그냥 쉬어도 괜찮아요.";
  } else if (z === "happy" || z === "calm") {
    reply = "좋은 순간이 있었다니 저도 반가워요. 오늘의 그 기분을 조금 더 오래 붙잡아 두면 좋겠어요. 어떤 점이 제일 좋았어요?";
  } else {
    reply = "말씀 잘 들었어요. 오늘 하루를 한 단어로 표현하면 어떤 단어일까요? 천천히 떠올려 보셔도 돼요.";
  }
  return reply;
}

/* ------------------------------------------------------------------ *
 * 9. 감정 기반 추천
 * ------------------------------------------------------------------ */
const REC = {
  tense: {
    music: { title: "심박을 낮추는 느린 템포 로파이·피아노", query: "lofi piano calm down after work" },
    color: ["#7cc3c9", "차분한 청록", "긴장을 가라앉히는 차가운 계열"],
    tip: "의자에 등을 기대고 손에 쥔 것을 모두 내려놓은 채, 숨을 길게 세 번 내쉬어 보세요.",
  },
  down: {
    music: { title: "따뜻한 어쿠스틱·잔잔한 위로곡", query: "따뜻한 위로 어쿠스틱 플레이리스트" },
    color: ["#f2c98a", "따뜻한 살구색", "에너지를 조금 채워 주는 따뜻한 계열"],
    tip: "따뜻한 물 한 잔을 천천히 마시며 어깨를 크게 세 번 돌려 보세요.",
  },
  calm: {
    music: { title: "편안한 재즈·보사노바", query: "relaxing jazz bossa nova evening" },
    color: ["#a7c7a1", "세이지 그린", "지금의 안정감을 유지하는 자연 계열"],
    tip: "오늘 좋았던 순간 하나를 한 줄로 적어 두세요.",
  },
  happy: {
    music: { title: "기분 좋은 시티팝·인디 팝", query: "city pop happy playlist" },
    color: ["#f5c76b", "햇살 노랑", "좋은 기분을 이어 가는 밝은 계열"],
    tip: "이 기분을 나눌 사람에게 짧은 메시지를 보내 보세요.",
  },
  neutral: {
    music: { title: "가사 없는 앰비언트", query: "ambient music unwind" },
    color: ["#b7b2d6", "라벤더", "생각을 정리하기 좋은 중간 톤"],
    tip: "눈을 감고 1분 동안 들리는 소리 세 가지를 찾아보세요.",
  },
};

function renderRec(fused, ai) {
  const z = zoneOf(fused.v, fused.a);
  const r = REC[z.key];
  const music = ai?.music?.query ? ai.music : r.music;
  const tip = ai?.tip || r.tip;
  const yt = "https://www.youtube.com/results?search_query=" + encodeURIComponent(music.query);
  $("rec").innerHTML = `
    <p class="zone-title">${z.emoji} 지금은 '${z.name}' 영역이에요</p>
    <div class="rec-item"><h4>🎧 음악</h4><p>${escapeHTML(music.title)}<br/><a href="${yt}" target="_blank" rel="noopener">유튜브에서 듣기 ↗</a></p></div>
    <div class="rec-item"><h4>🎨 컬러 테라피</h4><p><span class="swatch" style="background:${r.color[0]}"></span>${r.color[1]} · ${r.color[2]}</p></div>
    <div class="rec-item"><h4>🫁 1분 휴식</h4><p>${escapeHTML(tip)}</p></div>`;
}

/* ------------------------------------------------------------------ *
 * 10. 채팅 흐름
 * ------------------------------------------------------------------ */
const messagesEl = $("messages");
function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function addMsg(role, text, metaHTML = "") {
  const div = document.createElement("div");
  div.className = "msg " + role;
  div.innerHTML = `<div class="bubble">${escapeHTML(text)}</div>${metaHTML ? `<div class="meta">${metaHTML}</div>` : ""}`;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

async function onSend(e) {
  e.preventDefault();
  const input = $("chatInput");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  $("sendBtn").disabled = true;

  // 첫 메시지 순간: '대화 전' 표정 기준 저장 (정서 피드백 루프의 출발점)
  const now = performance.now();
  if (!state.firstMessageAt) {
    state.firstMessageAt = now;
    state.beforeVA = avgVA(now - 20000, now) || (state.face.probs ? { v: state.face.v, a: state.face.a } : null);
  }

  const face = faceSnapshot();
  const t = Math.round((now - state.startTime) / 1000);
  const userDiv = addMsg("user", text);
  const typing = addMsg("bot typing", "표정과 말을 함께 읽는 중…");

  try {
    let analysis, reply, ai = null;
    if (state.apiKey) {
      const userTurn = `${describeFace(face)}\n[사용자 말] ${text}`;
      state.history.push({ role: "user", parts: [{ text: userTurn }] });
      const raw = await callGemini(state.history.slice(-16), SYSTEM_PROMPT);
      ai = parseJSON(raw);
      if (!ai || typeof ai.reply !== "string") throw new Error("Gemini 응답 형식을 읽지 못했어요.");
      state.history.push({ role: "model", parts: [{ text: raw }] });
      analysis = {
        v: clamp(Number(ai.text_valence) || 0, -1, 1),
        a: clamp(Number(ai.text_arousal) || 0, -1, 1),
        emotion: ai.text_emotion || "",
      };
      reply = ai.reply;
    } else {
      analysis = lexiconScore(text);
    }

    const mismatch = detectMismatch(face, analysis);
    const fused = fuse(face, analysis, mismatch);
    if (!state.apiKey) reply = demoReply(text, mismatch, fused);

    // 화면 갱신
    state.lastText = { v: analysis.v, a: analysis.a };
    state.balance.text[polarity(analysis.v)]++;
    timelineChart.data.datasets[2].data.push({ x: t, y: analysis.v });
    timelineChart.update();
    renderBalance();
    renderCongruence(mismatch, face, analysis);
    renderRec(fused, ai);

    const faceTag = face ? `<span class="tag">표정: ${face.dominant} ${face.dominantPct}%</span>` : `<span class="tag">카메라 꺼짐</span>`;
    userDiv.insertAdjacentHTML("beforeend",
      `<div class="meta">${faceTag}<span class="tag">말: ${escapeHTML(analysis.emotion)} (${analysis.v.toFixed(2)})</span>${
        mismatch ? `<span class="tag mis">${mismatch.title}</span>` : ""}</div>`);
    typing.remove();
    addMsg("bot", reply, state.apiKey ? "" : `<span class="tag">데모 응답</span>`);
    state.messages.push({ role: "user", text, face, analysis, mismatch }, { role: "bot", text: reply });
    logEvent("chat", text, { textV: analysis.v, textA: analysis.a, textEmotion: analysis.emotion, mismatch: mismatch?.title || "일치", tone: state.tone });
    if (!state.apiKey) state.history.push({ role: "user", parts: [{ text }] }, { role: "model", parts: [{ text: reply }] });
    $("diaryBtn").disabled = false;
  } catch (err) {
    console.error(err);
    if (state.history.at(-1)?.role === "user") state.history.pop();
    typing.remove();
    addMsg("bot", "⚠️ " + err.message);
  } finally {
    $("sendBtn").disabled = false;
    input.focus();
  }
}

// 퇴근 일기: 대화 내용과 감정 변화를 3~4줄로 정리 (저장하지 않고 화면에만 표시)
async function writeDiary() {
  const btn = $("diaryBtn");
  btn.disabled = true;
  const now = performance.now();
  const nowVA = avgVA(now - 20000, now);
  const before = state.beforeVA ? zoneOf(state.beforeVA.v, state.beforeVA.a).name : "기록 없음";
  const after = nowVA ? zoneOf(nowVA.v, nowVA.a).name : "기록 없음";
  const userLines = state.messages.filter((m) => m.role === "user");
  try {
    let diary;
    if (state.apiKey) {
      const log = userLines.map((m) => `- ${m.text} (말 감정: ${m.analysis.emotion}${m.mismatch ? ", " + m.mismatch.title : ""})`).join("\n");
      diary = await callGemini(
        [{ role: "user", parts: [{ text: `오늘 대화:\n${log}\n표정 변화: 대화 전 '${before}' → 지금 '${after}'` }] }],
        "사용자의 오늘 대화를 바탕으로 1인칭 '퇴근 일기'를 3~4문장으로 써 줘. 있었던 일, 그때의 진짜 감정, 대화 후 달라진 점, 내일을 위한 한 마디 순서로. 담백하게, JSON 말고 평문으로.",
        false
      );
    } else {
      const mis = userLines.filter((m) => m.mismatch).length;
      diary = `오늘 나는 ${userLines.length}번 내 마음을 꺼내 놓았다. ` +
        (mis ? `그중 ${mis}번은 얼굴과 마음이 따로 놀고 있었다. ` : "") +
        `대화를 시작할 때 내 표정은 '${before}'에 가까웠고, 지금은 '${after}'에 가깝다. 오늘 일은 오늘에 두고, 내일은 조금 더 가볍게 출근하자.`;
    }
    addMsg("bot", "📝 오늘의 퇴근 일기\n\n" + diary.trim(), `<span class="tag">저장되지 않아요 · 필요하면 복사해 두세요</span>`);
    markTool("퇴근 일기");
  } catch (err) {
    addMsg("bot", "⚠️ " + err.message);
  } finally {
    btn.disabled = false;
  }
}

/* ------------------------------------------------------------------ *
 * 11. 설정 / 이벤트 연결
 * ------------------------------------------------------------------ */
function applySettings() {
  state.apiKey = $("apiKey").value.trim();
  state.model = $("model").value;
  try {
    if ($("rememberKey").checked && state.apiKey) {
      sessionStorage.setItem("odm_key", state.apiKey);
      sessionStorage.setItem("odm_model", state.model);
    } else {
      sessionStorage.removeItem("odm_key");
      sessionStorage.removeItem("odm_model");
    }
  } catch {}
  const badge = $("modeBadge");
  badge.textContent = state.apiKey ? "Gemini 연결" : "데모 모드";
  badge.className = "badge " + (state.apiKey ? "live" : "demo");
  state.history = [];
  if (state.apiKey) $("settings").open = false;
}

try {
  const k = sessionStorage.getItem("odm_key");
  if (k) {
    $("apiKey").value = k;
    $("model").value = sessionStorage.getItem("odm_model") || state.model;
    $("rememberKey").checked = true;
    applySettings();
  }
} catch {}

$("saveKey").addEventListener("click", applySettings);
$("camBtn").addEventListener("click", startCamera);
$("meshToggle").addEventListener("change", (e) => (state.showMesh = e.target.checked));
$("calibBtn").addEventListener("click", () => {
  state.baseline = null;
  state.calibrating = { until: performance.now() + 3000, samples: [] };
  $("calibBtn").disabled = true;
});
$("chatForm").addEventListener("submit", onSend);
$("chatInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("chatForm").requestSubmit();
  }
});
$("diaryBtn").addEventListener("click", writeDiary);
$("releaseBtn").addEventListener("click", () => (release.timer ? stopRelease() : startRelease()));

setupRussellCanvas();
uiTick();

/* ------------------------------------------------------------------ *
 * 12. 퇴근 처방 도구
 * ------------------------------------------------------------------ */
function logEvent(type, detail, extra = {}) {
  state.events.push({ t: Math.round((performance.now() - state.startTime) / 1000), type, detail, ...extra });
}

// 처방을 쓴 순간을 시계열 그래프에 표시 (사용 전후 변화 확인용)
function markTool(name) {
  const t = Math.round((performance.now() - state.startTime) / 1000);
  timelineChart.data.datasets[3].data.push({ x: t, y: state.face.probs ? state.face.v : 0 });
  timelineChart.update();
  logEvent("tool", name);
}

// 미소 내려놓기 30초: 하루 종일 붙잡고 있던 입꼬리 힘을 의식적으로 푸는 퇴근 의식.
// 카메라가 켜져 있으면 시작과 끝의 입꼬리 수치를 비교해 실제로 풀렸는지 알려 준다.
const release = { timer: null };
const STEPS = [
  ["입꼬리에 들어간 힘을 천천히 빼 보세요", 10, "soft"],
  ["어금니를 떼고 턱과 어깨를 툭 내려놓아요", 10, "soft"],
  ["코로 들이쉬고, 입으로 길게 내쉬어요", 10, "out"],
];
const smileNow = () => {
  const now = performance.now();
  const w = state.recent.filter((r) => now - r.t < 2000);
  return w.length ? mean(w.map((r) => r.smile)) : null;
};
function startRelease() {
  $("releasePanel").classList.remove("hidden");
  $("releaseBtn").textContent = "그만하기";
  const startSmile = smileNow();
  markTool("미소 내려놓기 시작");
  let step = 0, left = STEPS[0][1];
  const paint = () => {
    $("releaseCircle").className = "release-circle " + STEPS[step][2];
    $("releaseLabel").textContent = `${STEPS[step][0]} · ${left}`;
  };
  paint();
  release.timer = setInterval(() => {
    left--;
    if (left <= 0) {
      step++;
      if (step >= STEPS.length) {
        stopRelease();
        const endSmile = smileNow();
        let msg = "30초 동안 수고했어요. 이제 진짜 퇴근이에요.";
        if (startSmile !== null && endSmile !== null) {
          msg = endSmile < startSmile - 0.05
            ? `입꼬리 힘이 ${startSmile.toFixed(2)} → ${endSmile.toFixed(2)}로 풀렸어요. 얼굴도 퇴근했네요.`
            : `입꼬리 수치가 ${startSmile.toFixed(2)} → ${endSmile.toFixed(2)}예요. 아직 얼굴이 긴장을 기억하고 있나 봐요. 한 번 더 해도 좋아요.`;
        }
        addMsg("bot", "😮‍💨 " + msg);
        markTool("미소 내려놓기 완료");
        return;
      }
      left = STEPS[step][1];
    }
    paint();
  }, 1000);
}
function stopRelease() {
  clearInterval(release.timer);
  release.timer = null;
  $("releasePanel").classList.add("hidden");
  $("releaseBtn").textContent = "😮‍💨 미소 내려놓기 30초";
}

// 테스트/디버깅용 (콘솔에서 확인 가능)
window.__odm = { state, faceFeatures, detectMismatch, lexiconScore, zoneOf, detectOfficeSmile, setPreset };
