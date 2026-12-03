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

// Gemini API 키: 모듈 내부 변수에만 보관. 화면·콘솔·URL·로그 어디에도 출력하지 않는다.
let apiKey = "";
const hideKey = (msg) => {
  let out = String(msg).replace(/AIza[0-9A-Za-z_\-]{10,}/g, "[키 숨김]");
  if (apiKey) out = out.split(apiKey).join("[키 숨김]");
  return out;
};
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
  closed: { label: "눈 감음", emoji: "😌", b: { eyeBlinkLeft: .85, eyeBlinkRight: .85, eyeSquintLeft: .45, eyeSquintRight: .45, browDownLeft: .3, browDownRight: .3 } },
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
  hasKey: false,           // 키 자체는 state에 두지 않음 (콘솔 디버그 객체로 노출되지 않게)
  model: "gemini-3.8-flash",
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

export function faceFeatures(b, geo = null) {
  const g = (k) => b[k] || 0;
  const pair = (k) => (g(k + "Left") + g(k + "Right")) / 2;
  const smile = pair("mouthSmile");
  const frown = pair("mouthFrown");
  const browDownRaw = pair("browDown");
  const browInnerUp = g("browInnerUp");
  const browOuterUp = pair("browOuterUp");
  const eyeWide = pair("eyeWide");
  const eyeSquintRaw = pair("eyeSquint");
  const cheekSquint = pair("cheekSquint");
  const jawOpen = g("jawOpen");
  const mouthPress = pair("mouthPress");
  const noseSneer = pair("noseSneer");
  const mouthStretch = pair("mouthStretch");
  const eyeBlink = pair("eyeBlink");
  // 눈을 감으면 눈가·눈썹 블렌드셰이프가 같이 올라가 화남으로 오인되므로 따로 판별.
  // 카메라에서는 보정 전 eyeBlink + 랜드마크 눈 열림(EAR)으로 판단한 값(geo.eyesClosed)을 쓴다
  const eyesClosed = geo && geo.eyesClosed !== undefined ? geo.eyesClosed : eyeBlink > 0.5;
  // 눈이 반쯤 감길수록(졸림·아래를 봄) browDown·eyeSquint 블렌드셰이프를 덜 믿는다
  const lidTrust = 1 - (geo && geo.lidHalf !== undefined ? geo.lidHalf : clamp((eyeBlink - 0.2) / 0.3));
  const asym = (k) => {
    const L = g(k + "Left"), R = g(k + "Right");
    return L + R > 0.15 ? Math.abs(L - R) / (L + R) : 0;
  };
  // 랜드마크 기하 특징(기준 얼굴 대비): 눈썹-눈 거리 감소(눈썹 내림), 양 눈썹 안쪽 거리 감소(미간 좁힘)
  const browDown = browDownRaw * lidTrust;
  const eyeSquint = eyeSquintRaw * lidTrust;
  const browLower = geo ? geo.browLower : 0;
  const browKnit = geo ? geo.browKnit : 0;
  // 놀람용 기하 특징: 눈 열림(EAR)이 기준보다 커진 정도, 눈썹이 올라간 정도, 최근 0.3초 사이 급격한 눈 커짐
  const eyeWidenRaw = geo?.eyeWiden || 0;
  const browRaise = geo?.browRaise || 0;
  const browUpAny = browRaise > 0.2 || pair("browOuterUp") > 0.15 || g("browInnerUp") > 0.2;
  const eyeWiden = eyeWidenRaw * (browUpAny ? 1 : 0.3);
  const suddenWiden = geo?.suddenWiden || 0;

  // 기본 감정 점수 (AU 조합 근사)
  const raw = {
    happy: clamp(smile * 1.1 + cheekSquint * 0.2),                           // AU6 + AU12
    sad: clamp(frown * 0.9 + browInnerUp * 0.7 - smile * 0.6),                // AU1 + AU15
    // 화남: 블렌드셰이프 browDown은 실제 찡그림에서도 값이 작게 나오는 편이라
    // 랜드마크로 잰 눈썹 내림·미간 좁힘(AU4), 눈꺼풀 긴장(AU7), 입술 압착(AU24)을 함께 본다
    angry: clamp(
      (browDown * 1.3 + browLower * 0.7 + browKnit * 0.7 + noseSneer * 0.8 + mouthPress * 0.5 +
        (browDown + browLower + browKnit > 0.25 ? eyeSquint * 0.4 : 0) - smile * 0.7 - browInnerUp * 0.3) *
        // 화남은 눈썹 내림·미간 좁힘(AU4)이 있어야 한다. 눈썹 신호가 약하면 점수를 크게 깎는다
        (Math.max(browDown, browLower, browKnit) >= 0.15 ? 1 : 0.3)
    ), // AU4 + AU7 + AU9 + AU24
    // 놀람: 블렌드셰이프 eyeWide는 실제로 눈을 크게 떠도 작게 나오는 편이라
    // 랜드마크로 잰 눈 커짐·눈썹 올림과 '갑자기' 커진 정도를 함께 본다
    // 눈 커짐 단독으로는 놀람이 되지 않게: 눈썹 올림(블렌드셰이프 또는 랜드마크)이 함께 있어야 전부 반영
    // 마지막에 0.1을 빼서 작은 흔들림은 0으로 (데드존)
    surprise: clamp(
      jawOpen * 0.6 + eyeWide * 0.6 + browOuterUp * 0.5 + eyeWiden * 0.6 + browRaise * 0.5 + suddenWiden * 0.2 - browDown * 0.3 - smile * 0.2 - 0.1
    ), // AU1+2 + AU5 + AU26
    fear: clamp(browInnerUp * 0.5 + eyeWide * 0.5 + mouthStretch * 0.6 - smile * 0.5 - jawOpen * 0.3), // AU1 + AU5 + AU20
  };
  const peak = Math.max(...Object.values(raw));
  raw.neutral = clamp(0.45 - peak);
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

  // 꾸민 표정 판단용: 감정별 '흉내 내기 어려운 근육'(Ekman의 reliable muscles)이 함께 움직였는지와 좌우 비대칭
  const markers = {
    happy: { ok: duchenne >= 0.45, name: "눈가 주름(AU6) 동반" },
    angry: { ok: eyeSquint > 0.15 || mouthPress > 0.15 || browKnit > 0.25, name: "눈꺼풀 긴장·입술 압착·미간 좁힘 동반" },
    sad: { ok: browInnerUp > 0.2, name: "눈썹 안쪽 올림(AU1) 동반" },
    fear: { ok: browInnerUp > 0.2 && eyeWide > 0.2, name: "눈썹 안쪽 올림 + 눈 크게 뜸 동반" },
    surprise: { ok: (browOuterUp > 0.15 || browInnerUp > 0.15 || browRaise > 0.2) && (eyeWide > 0.15 || eyeWiden > 0.2), name: "눈썹 올림 + 눈 크게 뜸 동반" },
  };
  const asymmetry = {
    happy: asym("mouthSmile"), angry: asym("browDown"), sad: asym("mouthFrown"),
    fear: asym("eyeWide"), surprise: asym("eyeWide"),
  };
  return { probs, raw, v, a, smile, duchenne, markers, asymmetry, eyesClosed };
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
    outputFacialTransformationMatrixes: true, // 고개 각도(피치·요) 확인용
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
    state.camStartedAt = performance.now();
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
        const g = faceGeometry(lm);
        if (state.calibrating) collectCalibration(rawB, now, g);
        const rawBlink = ((rawB.eyeBlinkLeft || 0) + (rawB.eyeBlinkRight || 0)) / 2;
        if (!state.calibrating) autoGeomBase(g, rawBlink);
        // 눈 감음 판정 (실제 얼굴에서는 값이 흔들리므로 엄격하게):
        //  - 기준 EAR = 최근 5초 동안 눈 뜬 프레임 EAR의 '이동 중앙값' (사람·조명·자세에 따라 자동 보정)
        //  - 감김 후보 = (보정 전 eyeBlink > 0.55 그리고 눈 열림 < 75%) 또는 눈 열림 < 40%
        //  - 후보가 0.25초 이상 이어질 때만 '눈 감음'으로 판정 보류, 그보다 짧은 깜빡임·흔들림은 그 프레임만 건너뜀
        //  - 눈을 뜬 상태가 0.15초 이어져야 보류 해제 (경계에서 깜빡거리지 않게)
        const baseEar = updateBaseEar(g.ear, rawBlink);
        const earRatio = g.ear / baseEar;
        const candidate = (rawBlink > 0.55 && earRatio < 0.75) || earRatio < 0.4;
        const E = (state.eyeSM ||= { closedSince: null, openSince: null, closed: false });
        if (candidate) { E.closedSince ??= now; E.openSince = null; if (now - E.closedSince >= 250) E.closed = true; }
        else { E.openSince ??= now; E.closedSince = null; if (now - E.openSince >= 150) E.closed = false; }
        const closed = E.closed;
        const half = clamp(Math.max((rawBlink - 0.3) / 0.3, (0.8 - earRatio) / 0.4)); // 반쯤 감김 정도 0~1 (눈가 값 신뢰도에만 사용)
        const pose = headPose(res.facialTransformationMatrixes?.[0]?.data);
        state.eyeDebug = { blink: rawBlink, ear: g.ear, baseEar, earRatio, closed, candidate, pose };
        // 판정 보류 조건: 눈 감음(0.25초 이상), 고개를 크게 젖히거나 돌림
        let hold = null;
        if (closed) hold = "eyes";
        else if (pose && (Math.abs(pose.pitch) > 25 || Math.abs(pose.yaw) > 30)) hold = "pose";
        const geoD = geoDelta(g) || { browLower: 0, browKnit: 0 };
        // 고개가 조금 기울어도(피치 12° 이상) 2D 눈썹 거리가 왜곡되므로 기하 특징은 덜 믿는다
        const poseTrust = pose ? 1 - clamp((Math.max(Math.abs(pose.pitch) - 12, Math.abs(pose.yaw) - 15, 0)) / 13) : 1;
        processBlend(applyBaseline(rawB), now, {
          browLower: geoD.browLower * poseTrust, browKnit: geoD.browKnit * poseTrust,
          ...surpriseGeo(g, earRatio, now, poseTrust),
          eyesClosed: closed, lidHalf: half, hold, skip: candidate && !closed,
        });
        if (!state.calibrating && !state.holdReason) setFaceStatus("얼굴 인식 중", true);
      }
    } else if (!state.sim) {
      state.face.detected = false;
      if (!state.calibrating) setFaceStatus("얼굴이 보이지 않아요");
    }
  }
  requestAnimationFrame(loop);
}

// 랜드마크 기하 특징: 눈 사이 거리(IOD)로 나눠 얼굴 크기·거리와 무관하게 만든다
const P = (lm, i) => ({ x: lm[i].x * (overlay.width / overlay.height || 1), y: lm[i].y });
const dist = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);
function faceGeometry(lm) {
  const iod = dist(P(lm, 33), P(lm, 263)) || 1;               // 양 눈 바깥 끝
  // 눈썹 중간 ~ 눈 양끝의 중점 거리: 눈꺼풀 대신 움직이지 않는 눈꼬리를 기준으로 해서 눈을 감아도 값이 변하지 않게
  const mid = (a, b) => ({ x: (P(lm, a).x + P(lm, b).x) / 2, y: (P(lm, a).y + P(lm, b).y) / 2 });
  const browEye = (dist(P(lm, 105), mid(33, 133)) + dist(P(lm, 334), mid(362, 263))) / 2 / iod;
  const innerBrow = dist(P(lm, 55), P(lm, 285)) / iod;          // 양 눈썹 안쪽 끝 (미간)
  // 눈 열림 정도 EAR(Eye Aspect Ratio) = 눈꺼풀 위아래 거리 / 눈 가로 길이 (뜨면 약 0.25~0.35, 감으면 0.1 이하)
  const ear1 = (dist(P(lm, 159), P(lm, 145)) + dist(P(lm, 158), P(lm, 153))) / 2 / (dist(P(lm, 33), P(lm, 133)) || 1);
  const ear2 = (dist(P(lm, 386), P(lm, 374)) + dist(P(lm, 385), P(lm, 380))) / 2 / (dist(P(lm, 362), P(lm, 263)) || 1);
  return { browEye, innerBrow, ear: (ear1 + ear2) / 2 };
}
// 기준 얼굴: '무표정 기준 잡기'를 하면 그 값을, 안 하면 얼굴이 처음 잡힌 1.5초 평균을 자동으로 쓴다
function autoGeomBase(g, rawBlink = 0) {
  if (state.geomBase || rawBlink > 0.35 || g.ear < 0.15) return; // 눈 감은 프레임은 기준에서 제외
  const buf = (state.geomBuf ||= []);
  buf.push(g);
  if (buf.length >= 45) {
    state.geomBase = { browEye: mean(buf.map((x) => x.browEye)), innerBrow: mean(buf.map((x) => x.innerBrow)), ear: mean(buf.map((x) => x.ear)), auto: true };
    state.geomBuf = [];
  }
}
function geoDelta(g) {
  const B = state.geomBase;
  if (!B) return null;
  return {
    browLower: clamp(((B.browEye - g.browEye) / B.browEye) * 6),   // 약 15% 내려가면 ≈ 0.9
    browKnit: clamp(((B.innerBrow - g.innerBrow) / B.innerBrow) * 8), // 약 10% 좁아지면 ≈ 0.8
  };
}

// 기준 EAR: 최근 5초 눈 뜬 프레임의 이동 중앙값
function updateBaseEar(ear, rawBlink) {
  const W = (state.earWin ||= []);
  const prev = state.baseEar || state.geomBase?.ear || 0.28;
  if (rawBlink < 0.3 && ear > prev * 0.7 && ear < prev * 1.3) {
    W.push(ear);
    if (W.length > 150) W.shift();
  }
  if (W.length >= 30) {
    const sorted = [...W].sort((a, b) => a - b);
    state.baseEar = sorted[Math.floor(sorted.length / 2)];
  }
  return state.baseEar || prev;
}

// 놀람용 기하 특징 계산
const earHist = []; // 최근 0.5초 눈 열림 비율
function surpriseGeo(g, earRatio, now, poseTrust) {
  const B = state.geomBase;
  // 눈썹 올림: 기준보다 4% 이하 변화는 흔들림으로 보고 무시, 약 19% 올라가면 ≈ 0.9
  const browRaise = B ? clamp((((g.browEye - B.browEye) / B.browEye) - 0.04) * 6) * poseTrust : 0;
  // 눈 커짐: 기준보다 15% 이하는 무시, 50% 더 열리면 ≈ 1
  let eyeWiden = clamp((earRatio - 1.15) / 0.35) * poseTrust;
  earHist.push({ t: now, r: earRatio });
  while (earHist.length && now - earHist[0].t > 500) earHist.shift();
  const past = earHist.find((e) => now - e.t >= 250) || earHist[0];
  const jump = earRatio - past.r; // 0.25초 이상 전 대비 상승폭
  if (jump > 0.3) state.suddenUntil = now + 800; // 갑자기 크게 커지면 0.8초 동안 가산점
  const browUp = browRaise > 0.2;
  const suddenWiden = now < (state.suddenUntil || 0) && eyeWiden > 0.2 && browUp ? 1 : 0;
  return { eyeWiden, browRaise, suddenWiden };
}

// 고개 각도: 얼굴 변환 행렬(4x4, 열 우선)에서 피치(위아래)·요(좌우) 각도를 구한다
function headPose(m) {
  if (!m || m.length < 16) return null;
  const deg = 180 / Math.PI;
  return { pitch: Math.atan2(m[6], m[10]) * deg, yaw: Math.asin(clamp(-m[2], -1, 1)) * deg };
}

/* 판정 보류(hold) ------------------------------------------------------
 * 눈을 감거나 감는 중, 고개를 크게 젖히거나 돌린 동안은 감정 판정을 멈춘다.
 * 보류가 시작되면 '눈이 감기기 시작하기 0.6초 전' 상태로 되돌려 고정한다
 * (감기는 도중 프레임이 화남 등으로 잘못 계산된 것을 지우기 위해).
 * 보류 중과 끝난 뒤 3초 동안은 먼저 말 걸기·표정 급변 판정도 하지 않는다.
 * ------------------------------------------------------------------ */
const snapshots = []; // 최근 2초 표정 상태 기록 (되돌리기용)
function saveSnapshot(now) {
  snapshots.push({
    t: now, probs: state.face.probs ? { ...state.face.probs } : null, v: state.face.v, a: state.face.a,
    officeSmile: state.officeSmile, verdict: state.lastVerdict, episode: state.episode ? { ...state.episode, levels: [...state.episode.levels] } : null,
    lastB: state.lastB, lastFeat: state.lastFeat,
  });
  while (snapshots.length && now - snapshots[0].t > 2000) snapshots.shift();
}
function rollbackTo(target) {
  let snap = null;
  for (const sn of snapshots) if (sn.t <= target) snap = sn;
  if (!snap) snap = snapshots[0];
  if (snap) {
    if (snap.probs) state.face.probs = { ...snap.probs };
    state.face.v = snap.v; state.face.a = snap.a;
    state.officeSmile = snap.officeSmile;
    state.lastVerdict = snap.verdict;
    state.episode = snap.episode;
    state.lastB = snap.lastB; state.lastFeat = snap.lastFeat;
  }
  state.recent = state.recent.filter((r) => r.t <= target);
  // 그래프에 이미 찍힌 보류 구간 점도 지운다
  while (state.timeline.length && state.timeline.at(-1).ms > target) {
    const p = state.timeline.pop();
    for (const ds of timelineChart.data.datasets.slice(0, 2)) if (ds.data.length && ds.data.at(-1).x === p.t) ds.data.pop();
  }
}
const HOLD_LABEL = { eyes: "눈을 감고 있어요 · 판정 잠시 멈춤", pose: "고개를 정면으로 해 주세요 · 판정 잠시 멈춤" };
function setHold(reason, now) {
  if (reason) {
    if (!state.holdReason) {
      state.holdSince = now;
      rollbackTo(now - 600);
      state.episode = null;
      state.riseAt = null;
    }
    state.holdReason = reason;
    state.eyesClosed = true; // 기존 코드와의 호환: '판정 멈춤' 상태
    if (now - state.holdSince > 300 && !state.calibrating) setFaceStatus(HOLD_LABEL[reason], true);
  } else if (state.holdReason) {
    state.holdReason = null;
    state.eyesClosed = false;
    state.holdEndedAt = now;
  }
}

// 카메라와 프리셋 시뮬레이션이 함께 쓰는 공통 처리
function processBlend(b, now, geo = null) {
  const f = faceFeatures(b, geo);
  const hold = geo ? geo.hold || null : f.eyesClosed ? "eyes" : null;
  if (geo?.skip && !hold) return; // 짧은 깜빡임·흔들림: 이 프레임만 건너뜀 (판정 보류 표시는 안 함)
  setHold(hold, now);
  if (hold) return;
  saveSnapshot(now);
  trackEpisode(f, now);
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

/* 꾸민 표정 판정 ------------------------------------------------------
 * 한 번의 표정(에피소드)을 '시작 → 유지 → 끝'으로 추적하며 4가지 기준을 본다.
 *  ① 핵심 근육 동반: 의도적으로 움직이기 어려운 근육이 함께 움직였는가 (예: 미소의 눈가 주름)
 *  ② 좌우 대칭: 꾸민 표정은 한쪽만 더 움직이는 경우가 많다 (비대칭 지수 0.3 이상이면 의심)
 *  ③ 시작 속도: 스위치 켜듯 0.15초 안에 확 올라오면 의도적인 표정일 가능성
 *  ④ 지속 시간: 같은 세기로 6초 넘게 굳어 있으면 '붙여 놓은' 표정일 가능성
 * 4개 중 통과 비율로 진정성 점수(0~1)를 매기고, 0.55 미만이면 '꾸민 표정 가능성'으로 표시한다.
 * ------------------------------------------------------------------ */
const EP_ON = 0.35, EP_OFF = 0.2, EP_RISE = 0.1;
export function judgeEpisode(ep, now) {
  const dur = (ep.end || now) - ep.start;
  const checks = [
    { key: "marker", label: ep.markerName, ok: ep.markerHits / ep.frames >= 0.5, w: 0.4 },
    { key: "sym", label: "좌우 대칭", ok: ep.asymSum / ep.frames < 0.3, w: 0.2 },
    // 놀람은 원래 빠르게 나타나고 1~2초 안에 사라지는 게 자연스럽다 → 빠른 시작은 통과, 오래 유지되면 의심
    ep.emotion === "surprise"
      ? { key: "onset", label: "놀람다운 빠른 시작", ok: true, w: 0.2 }
      : { key: "onset", label: "자연스러운 시작 속도", ok: ep.onsetMs === null || ep.onsetMs >= 150, w: 0.2 },
    ep.emotion === "surprise"
      ? { key: "hold", label: "짧게 지나감 (3초 이내)", ok: dur <= 3000, w: 0.2 }
      : { key: "hold", label: "자연스러운 지속 시간", ok: !(dur > 6000 && std(ep.levels.slice(-150)) < 0.05), w: 0.2 },
  ];
  const score = checks.reduce((n, c) => n + (c.ok ? c.w : 0), 0);
  return { emotion: ep.emotion, label: EMOTIONS.find((e) => e.key === ep.emotion).label, checks, score, posed: score < 0.55, dur, live: !ep.end };
}
function trackEpisode(f, now) {
  const keys = ["happy", "angry", "sad", "fear", "surprise"];
  const top = keys.reduce((m, k) => (f.raw[k] > f.raw[m] ? k : m), keys[0]);
  const lvl = f.raw[top];
  let ep = state.episode;
  // 표정이 올라오기 시작한 시점(0.1 이상)을 기억해 두었다가 시작 속도를 잰다
  if (!ep && lvl >= EP_RISE && !state.riseAt?.[top]) state.riseAt = { [top]: now };
  if (!ep && lvl < EP_RISE) state.riseAt = null;
  if (!ep && lvl >= EP_ON) {
    const riseAt = state.riseAt?.[top];
    ep = state.episode = {
      emotion: top, start: now, end: null, frames: 0, markerHits: 0, asymSum: 0, levels: [],
      onsetMs: riseAt ? now - riseAt : null, markerName: f.markers[top].name,
    };
  }
  if (!ep) return;
  const L = f.raw[ep.emotion];
  if (L < EP_OFF || (ep.emotion !== top && f.raw[top] > L + 0.2)) {
    ep.end = now;
    state.lastVerdict = judgeEpisode(ep, now);
    state.lastVerdictAt = now;
    state.episode = null;
    state.riseAt = null;
    return;
  }
  ep.frames++;
  ep.levels.push(L);
  if (ep.levels.length > 400) ep.levels.shift();
  if (f.markers[ep.emotion].ok) ep.markerHits++;
  ep.asymSum += f.asymmetry[ep.emotion];
  if (ep.frames >= 10) state.lastVerdict = judgeEpisode(ep, now);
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
function collectCalibration(rawB, now, g) {
  const c = state.calibrating;
  if (((rawB.eyeBlinkLeft || 0) + (rawB.eyeBlinkRight || 0)) / 2 > 0.5 && now < c.until) return; // 눈 감은 프레임은 기준에서 제외
  c.samples.push(rawB);
  (c.geo ||= []).push(g);
  const left = Math.ceil((c.until - now) / 1000);
  setFaceStatus(`무표정 유지… ${Math.max(left, 0)}초`);
  if (now >= c.until) {
    const base = {};
    if (!c.samples.length) {
      state.calibrating = null;
      $("calibBtn").disabled = false;
      setFaceStatus("눈을 뜬 채로 다시 기준을 잡아 주세요");
      return;
    }
    for (const k in c.samples[0]) base[k] = mean(c.samples.map((s) => s[k] || 0));
    state.baseline = base;
    state.geomBase = { browEye: mean(c.geo.map((x) => x.browEye)), innerBrow: mean(c.geo.map((x) => x.innerBrow)), ear: mean(c.geo.map((x) => x.ear)), auto: false };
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

// 표정 진정성 카드: 지금(또는 방금) 표정이 자연스러운지 4가지 기준으로 보여 준다
function renderEyeDebug() {
  const d = state.eyeDebug;
  const el = $("eyeDebug");
  if (!d || !el) return;
  const pose = d.pose ? ` · 고개 ${Math.round(d.pose.pitch)}°/${Math.round(d.pose.yaw)}°` : "";
  el.textContent = `눈 감김 ${d.blink.toFixed(2)} · 눈 열림 ${Math.round(d.earRatio * 100)}% (EAR ${d.ear.toFixed(3)}/기준 ${d.baseEar.toFixed(3)})${pose} → ${state.holdReason ? "판정 멈춤" : d.candidate ? "깜빡임 무시" : "판정 중"}`;
  el.classList.toggle("closed", !!state.holdReason);
}

function renderGauge() {
  renderEyeDebug();
  const v = recentVerdict();
  const el = $("authCard");
  if (!v) {
    el.className = "auth";
    $("authTitle").textContent = "표정이 나타나면 자연스러운 표정인지 함께 살펴볼게요";
    $("authChecks").innerHTML = "";
    $("authFill").style.width = "0%";
    return;
  }
  el.className = "auth " + (v.posed ? "posed" : "genuine");
  $("authTitle").textContent = `${v.label} · ${v.posed ? "꾸민 표정일 수 있어요" : "자연스러운 표정에 가까워요"} (${Math.round(v.score * 100)}점)${v.live ? "" : " · 방금 전"}`;
  $("authChecks").innerHTML = v.checks.map((c) => `<li class="${c.ok ? "ok" : "no"}">${c.ok ? "✓" : "✗"} ${c.label}</li>`).join("");
  $("authFill").style.width = Math.round(v.score * 100) + "%";
}

function renderBars() {
  const paused = !!state.holdReason;
  barsEl.classList.toggle("paused", paused);
  $("authCard").classList.toggle("paused", paused);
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
  if ((!state.running && !state.sim) || !state.face.detected || state.eyesClosed) return;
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
  const sorted = Object.entries(probs).sort((a, b) => b[1] - a[1]);
  const label = (k) => EMOTIONS.find((e) => e.key === k).label;
  const v = mean(win.map((r) => r.v)), a = mean(win.map((r) => r.a));
  const smile = mean(win.map((r) => r.smile));
  const smiling = win.filter((r) => r.smile > 0.2);
  // 퇴근 직후(첫 메시지 전) 대비 지금 표정이 어떻게 달라졌는지
  const startVA = state.beforeVA;
  return {
    v, a, smile,
    duchenne: smiling.length ? mean(smiling.map((r) => r.duchenne)) : null,
    dominant: label(sorted[0][0]),
    dominantPct: Math.round(sorted[0][1] * 100),
    second: label(sorted[1][0]),
    secondPct: Math.round(sorted[1][1] * 100),
    probs: Object.fromEntries(EMOTIONS.map((e) => [e.label, Math.round(probs[e.key] * 100)])),
    officeSmile: state.officeSmile,
    posed: recentVerdict(),
    zone: zoneOf(v, a).name,
    startZone: startVA ? zoneOf(startVA.v, startVA.a).name : null,
    dv: startVA ? v - startVA.v : null,
  };
}

// 최근 8초 안의 진정성 판정 (진행 중이거나 막 끝난 표정)
function recentVerdict() {
  const v = state.lastVerdict;
  if (!v) return null;
  if (!v.live && performance.now() - state.lastVerdictAt > 8000) return null;
  return v;
}

// 표정과 말의 정서가(Valence)가 반대 방향이면 "불일치"
export function detectMismatch(face, text) {
  if (!face || !text) return null;
  const faceUp = face.v > 0.15 || face.smile > 0.4;
  const posedSmile = face.posed?.emotion === "happy" && face.posed.posed;
  if ((faceUp || face.officeSmile || posedSmile) && text.v < -0.2) {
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

/* 말의 감정 강도·명확도 --------------------------------------------------
 * 강조 부사, 욕설, 느낌표·반복, 직접적인 감정 표현은 강도/명확도를 올리고
 * "좀, 그냥, 뭐, 모르겠다, 늘 있는 일" 같은 얼버무림·축소 표현은 명확도를 내린다.
 * ------------------------------------------------------------------ */
const CUES = {
  boost: ["너무", "진짜", "정말", "완전", "엄청", "되게", "겁나", "개빡", "개짜증", "미치겠", "미쳤", "죽겠", "죽을", "최악", "극혐", "진심", "제일", "절대", "도저히", "끔찍"],
  swear: ["씨발", "시발", "ㅅㅂ", "ㅆㅂ", "존나", "졸라", "ㅈㄴ", "개새", "미친놈", "미친년", "빡쳐", "빡친"],
  direct: ["화나", "화가 나", "짜증나", "짜증 나", "우울해", "슬퍼", "힘들어", "지쳤어", "불안해", "무서워", "행복해", "기뻐", "좋아", "싫어", "억울해", "서러워", "외로워"],
  hedge: ["좀", "조금", "약간", "그냥", "뭐", "그런가", "모르겠", "글쎄", "괜찮", "별로", "그럭저럭", "늘 있는", "원래 그", "다들 그", "어쩔 수"],
};
export function textCues(text) {
  const has = (w) => text.includes(w);
  const boost = CUES.boost.filter(has), swear = CUES.swear.filter(has), direct = CUES.direct.filter(has), hedge = CUES.hedge.filter(has);
  const bangs = (text.match(/!/g) || []).length;
  const repeats = (text.match(/(ㅠ|ㅜ|ㅡ|ㅋ|ㅎ|\.|\?){2,}|(.)\2{2,}/g) || []).length;
  const intensity = clamp(0.2 + 0.15 * boost.length + 0.3 * swear.length + 0.15 * direct.length + 0.08 * Math.min(bangs, 3) + 0.08 * Math.min(repeats, 2));
  const clarity = clamp(0.5 + 0.2 * direct.length + 0.1 * boost.length + 0.15 * swear.length - 0.15 * hedge.length);
  const cues = [
    ...swear.map((w) => `욕설 '${w}'`), ...boost.map((w) => `강조 '${w}'`), ...direct.map((w) => `직접 표현 '${w}'`),
    ...(bangs ? [`느낌표 ${bangs}개`] : []), ...(repeats ? ["반복 표현"] : []), ...hedge.map((w) => `얼버무림 '${w}'`),
  ];
  return { intensity, clarity, cues };
}

// 두 신호를 합친 최종 감정 좌표 ------------------------------------------
// 고정 비율이 아니라, 각 신호가 얼마나 '강하고 믿을 만한지'로 비중을 정한다.
//   말의 힘  = 0.2 + 0.8 × (말 강도 × 0.6 + 명확도 × 0.4)
//   표정의 힘 = 0.2 + 0.8 × (표정 감정 세기 × 진정성 점수)
//   말 비중  = 말의 힘 / (말의 힘 + 표정의 힘), 15~90% 사이로 제한
// 그 위에 불일치 규칙을 덧씌운다:
//   업무용 미소(표정은 웃는데 말은 부정) → 말 비중 최소 55% + 30% × 말 세기 (말이 셀수록 더 믿음)
//   괜찮은 척(말은 괜찮은데 표정은 부정) → 말 비중 최대 35% (단, 말이 아주 강하고 분명하면 예외)
export function textWeight(face, text, mismatch) {
  if (!face) return 1;
  const tc = text.cues || { intensity: 0.3, clarity: 0.5 };
  const textStrength = tc.intensity * 0.6 + tc.clarity * 0.4;
  const textPower = 0.2 + 0.8 * textStrength;
  const faceEmotional = 1 - (face.probs["무표정"] ?? 50) / 100;
  const authenticity = face.posed ? face.posed.score : 1;
  const facePower = 0.2 + 0.8 * faceEmotional * authenticity;
  let w = clamp(textPower / (textPower + facePower), 0.15, 0.9);
  if (mismatch?.type === "masked_smile") w = Math.max(w, 0.55 + 0.3 * textStrength);
  if (mismatch?.type === "fake_fine" && !(tc.intensity > 0.7 && tc.clarity > 0.7)) w = Math.min(w, 0.35);
  return w;
}
function fuse(face, text, mismatch) {
  const wText = textWeight(face, text, mismatch);
  if (!face) return { v: text.v, a: text.a, wText };
  return { v: wText * text.v + (1 - wText) * face.v, a: wText * text.a + (1 - wText) * face.a, wText };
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
  state.tone = !$("crisis").classList.contains("hidden") ? "안전 우선" : m ? m.tone : "공감형";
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

매 메시지마다 웹캠 표정을 수치로 요약한 [표정 분석], [미소 상태], [표정 변화], [시스템 1차 판정]이 함께 들어온다(이미지는 없음). 너의 핵심 역할은 '말'과 '표정' 두 신호를 함께 읽고, 그 사람이 지금 실제로 느끼는 감정을 구체적으로 알아봐 주는 것이다. 다음 JSON만 출력해.
{
 "text_emotion": "말에서 느껴지는 감정 한 단어 (예: 억울함, 분노, 체념, 지침, 불안, 서운함, 안도, 기쁨)",
 "hidden_emotion": "말과 표정을 합쳐 추정한, 겉으로 드러나지 않은 감정 한 단어 (없으면 text_emotion과 같게)",
 "text_valence": -1.0~1.0 (말의 쾌-불쾌. "늘 있는 일이지", "괜찮아요" 같은 축소·체념 표현 뒤의 부정적 사건도 반영),
 "text_arousal": -1.0~1.0 (말의 각성: 분노·긴장은 +, 피곤·무기력은 -),
 "text_intensity": 0.0~1.0 (말의 감정 세기: 욕설·강조·느낌표·직접적인 감정 표현이면 높게, 담담하면 낮게),
 "text_clarity": 0.0~1.0 (감정이 얼마나 분명히 드러났는지: "화나", "너무 힘들어"처럼 분명하면 높게, "그냥 뭐", "괜찮아요"처럼 얼버무리면 낮게),
 "reading": "표정과 말에서 읽은 것을 한 문장으로. 예: 표정은 ○○, 말에는 ○○, 그래서 실제로는 ○○에 가까워 보임",
 "crisis": 자살·자해 위험 표현이 있으면 true, 아니면 false,
 "reply": "사용자에게 할 답장 (한국어, 3~4문장)",
 "music": { "title": "지금 감정에 맞는 플레이리스트 주제 (짧게)", "query": "유튜브 검색어" },
 "tip": "지금 바로 할 수 있는 1분짜리 휴식 행동 한 가지"
}

답장(reply) 작성 순서:
1) 읽은 감정을 구체적으로 짚기: 사용자가 쓴 표현이나 사건(예: "소리 지르는 고객 세 명")을 그대로 짧게 인용하고, 거기서 느껴지는 감정을 이름 붙여 말해. 카메라가 켜져 있으면 표정에서 본 것도 관찰형으로 함께 말해 ("입은 웃고 있는데 눈가는 그대로예요"처럼). 숫자·퍼센트는 말하지 마.
2) 그 감정이 그럴 만하다고 인정해 주기 (왜 그런 감정이 드는지 상황과 연결).
3) 마지막에 짧은 열린 질문 하나 (이전 질문과 겹치지 않게, 대화 흐름을 이어서).

톤 규칙:
- 부드러운 존댓말. "힘내세요", "다 잘될 거예요" 같은 뻔한 말, 훈계, 진단, 과장된 긍정은 금지. "고객님" 같은 업무 말투도 쓰지 마.
- 업무용 미소(표정 긍정 + 말 부정, 또는 입만 웃는 고정 미소): 웃는 얼굴 뒤의 마음을 먼저 알아봐 주고, 이제 퇴근했으니 그 미소는 내려놔도 된다는 위로형 톤.
- 괜찮은 척(말 긍정 + 표정 부정): 말을 부정하지 말고, 표정에서 본 것을 조심스럽게 전하며 한 번 더 물어보는 확인형 톤.
- 일치: 말한 감정을 그대로 받아 주는 공감형 톤.
- [표정 변화]가 좋아지는 쪽이면 그 변화도 한마디 짚어 줘 (정서 피드백).
- 위기 대응(가장 우선): 자살·자해 생각, "사라지고 싶다", "다 끝내고 싶다"처럼 생명과 관련된 위험이 조금이라도 보이면 "crisis": true 로 표시하고, 표정 분석·추천·질문 순서는 무시해. 대신 ① 털어놓아 준 것에 고마움 ② 그 마음을 가볍게 여기지 않는다는 공감 ③ 자살예방상담전화 109(24시간), 위급하면 119·112 안내 ④ 지금 안전한지 묻는 질문, 이 순서로 짧게 답해. 방법·수단에 대한 이야기는 절대 하지 말고, 설득하거나 훈계하지 마.
- 표정 수치는 추정치라서 단정하지 말고 "~해 보여요", "~처럼 느껴져요"로 말해. 카메라가 꺼져 있으면 표정 이야기는 하지 마.`;

async function callGemini(contents, system, json = true) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(state.model)}:generateContent`;
  const body = {
    systemInstruction: { parts: [{ text: system }] },
    contents,
    generationConfig: json ? { responseMimeType: "application/json" } : {},
  };
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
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
    throw new Error(hideKey(`Gemini 오류 ${res.status}. ${hint} ${detail}`.trim()));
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
  if (!face) return "[표정 분석] 카메라 꺼짐 (말만 보고 판단할 것. 표정을 아는 척하지 말 것)";
  const smileNote = face.smile < 0.2 ? "미소 거의 없음"
    : face.duchenne !== null && face.duchenne < 0.45 ? `입꼬리만 올라감(미소 ${face.smile.toFixed(2)}), 눈가는 거의 안 움직임 → 진짜 웃음보다 습관적·업무용 미소에 가까움`
    : `눈가까지 함께 웃음(미소 ${face.smile.toFixed(2)}) → 비교적 자연스러운 웃음`;
  const trend = face.startZone
    ? `퇴근 직후 '${face.startZone}' → 지금 '${face.zone}' (쾌-불쾌 ${face.dv >= 0 ? "+" : ""}${face.dv.toFixed(2)})`
    : `지금 '${face.zone}' (첫 메시지)`;
  return `[표정 분석] 주요 표정: ${face.dominant} ${face.dominantPct}%, 다음: ${face.second} ${face.secondPct}% | 감정 분포: ${
    Object.entries(face.probs).map(([k, v]) => `${k} ${v}%`).join(", ")
  } | 쾌-불쾌 ${face.v.toFixed(2)}, 각성 ${face.a.toFixed(2)}\n[미소 상태] ${smileNote}` +
    (face.officeSmile ? " | 8초 이상 같은 미소로 고정됨" : "") +
    (face.posed ? `\n[표정 진정성] ${face.posed.label} 표정 ${Math.round(face.posed.score * 100)}점 → ${face.posed.posed ? "꾸민 표정 가능성 (" + face.posed.checks.filter((c) => !c.ok).map((c) => c.label + " 안 됨").join(", ") + ")" : "자연스러운 표정"}` : "") +
    `\n[표정 변화] ${trend}` +
    `\n[시스템 1차 판정] ${mismatchHint || "뚜렷한 불일치 신호 없음 (말의 감정은 네가 다시 판단해서, 표정과 반대 방향이면 해당 톤 규칙을 따를 것)"}`;
}

/* ------------------------------------------------------------------ *
 * 8. 데모 모드 (API 키가 없을 때의 간단한 규칙 기반 대체)
 * ------------------------------------------------------------------ */
// 감정 사전: 감정노동 상황에서 자주 나오는 표현을 감정별로 묶음 (데모 모드와 1차 판정에 사용)
const EMO_LEX = [
  { emo: "분노", v: -0.8, a: 0.7, words: ["화나", "화났", "열받", "짜증", "빡치", "소리 지", "소리를", "고함", "욕을", "욕하", "진상", "따지", "막말", "반말", "소리쳤", "윽박", "항의", "클레임", "컴플레인", "갑질", "빡쳐", "개빡", "씨발", "시발", "ㅅㅂ", "ㅆㅂ", "미치겠", "돌겠", "어이없"] },
  { emo: "억울함", v: -0.7, a: 0.4, words: ["억울", "내 잘못", "왜 나", "서럽", "서러", "혼났", "혼나", "혼내", "혼냈", "혼날", "깨졌", "갈궈", "갈구", "갈궜", "탓을", "탓해", "탓했", "무시당", "무시하", "무시했", "모욕", "망신", "꾸중", "야단"] },
  { emo: "지침", v: -0.6, a: -0.6, words: ["지쳤", "지친", "지침", "피곤", "힘들", "힘드", "녹초", "기운", "죽겠", "졸려", "무기력", "방전", "안 괜찮", "괜찮지 않", "버거", "벅차", "지긋지긋", "지겨"] },
  { emo: "슬픔", v: -0.7, a: -0.4, words: ["슬프", "슬펐", "우울", "울었", "울고", "눈물", "외롭", "서운", "속상", "허무", "공허", "비참", "괴로", "괴롭"] },
  { emo: "불안", v: -0.6, a: 0.6, words: ["불안", "걱정", "무섭", "긴장", "숨이 막", "숨막", "출근하기 싫", "내일 또", "떨려"] },
  { emo: "체념", v: -0.4, a: -0.3, words: ["늘 있는", "원래 그", "그러려니", "어쩔 수", "다들 그", "뭐 어때", "익숙", "그냥 그렇", "참았", "참아야"] },
  { emo: "안도", v: 0.5, a: -0.3, words: ["괜찮", "다행", "편안", "끝났", "퇴근했", "쉬고"] },
  { emo: "기쁨", v: 0.8, a: 0.5, words: ["좋았", "좋아", "행복", "기쁘", "기뻤", "신나", "재밌", "재미있", "뿌듯", "칭찬", "고마", "웃겼", "맛있", "최고"] },
];
export function lexiconScore(text) {
  const t = text.replace(/\s+/g, " ");
  const tn = t.replace(/ /g, ""); // 띄어쓰기 없이 쓴 표현도 잡기 위해 공백을 뺀 문장도 함께 본다
  const hits = [];
  for (const g of EMO_LEX) {
    for (const w of g.words) {
      if (!t.includes(w) && !tn.includes(w.replace(/ /g, ""))) continue;
      // "괜찮" 은 "안 괜찮", "괜찮지 않" 안에 들어 있으면 긍정으로 세지 않음
      if (w === "괜찮" && /안 ?괜찮|괜찮지 ?않/.test(t)) continue;
      hits.push({ ...g, word: w, at: Math.max(t.indexOf(w), 0) });
    }
  }
  if (!hits.length) return { v: 0, a: 0, emotion: "담담함", emotions: [], hits: [], cues: textCues(text) };
  const count = {};
  for (const h of hits) count[h.emo] = (count[h.emo] || 0) + 1;
  const emotions = Object.keys(count).sort((x, y) => count[y] - count[x]);
  const strength = Math.min(1, 0.6 + 0.15 * hits.length);
  const negShare = hits.filter((h) => h.v < 0).length / hits.length;
  // 부정 표현이 하나라도 섞이면 긍정 단어("괜찮", "늘 있는 일")보다 무게를 더 둔다 (축소·체념 화법)
  const w = (h) => (h.v < 0 ? 1.5 : 1);
  const sw = hits.reduce((n, h) => n + w(h), 0);
  const cues = textCues(text);
  const v = clamp((hits.reduce((n, h) => n + h.v * w(h), 0) / sw) * strength * (0.75 + 0.35 * cues.intensity), -1, 1);
  const a = clamp(mean(hits.map((h) => h.a)) * strength, -1, 1);
  return { v, a, emotion: emotions[0], emotions, hits, negShare, cues };
}

/* 위기 표현 감지 ------------------------------------------------------
 * 자살·자해를 떠올리는 표현이 나오면 표정·감정 분석과 상관없이 일반 대화를 멈추고 안전 응답으로 전환한다.
 * "배고파 죽겠다"처럼 관용적으로 쓰는 '죽겠다'는 위기 표현으로 보지 않는다.
 * ------------------------------------------------------------------ */
const CRISIS_PATTERNS = [
  /죽고\s*싶/, /죽어\s*버리/, /죽을\s*래/, /죽어야\s*(겠|할|하나)/, /자살/, /자해/, /극단\s*적\s*(인\s*)?선택/,
  /사라지고\s*싶/, /없어지고\s*싶/, /살기\s*싫/, /살고\s*싶지\s*않/, /그만\s*살/, /살\s*이유가?\s*없/, /사는\s*게\s*의미\s*없/,
  /끝내\s*(고\s*싶|버리|야겠)/, /뛰어\s*내리/, /목\s*(을\s*)?매/, /손목\s*(을\s*)?(긋|그)/, /유서/, /태어나지\s*말/, /세상에\s*없었으면/,
];
export function detectCrisis(text) {
  return CRISIS_PATTERNS.some((re) => re.test(text));
}
const CRISIS_REPLY =
  "그 말을 꺼내 주셔서 고마워요. 죽고 싶다는 생각이 들 만큼 힘든 마음, 가볍게 넘기지 않을게요. " +
  "저는 상담사가 아니라서 이 마음을 다 받아 드리기 어렵지만, 지금 이 마음은 혼자 견디지 않아도 돼요. " +
  "자살예방상담전화 109에 전화하면 24시간 언제든 이야기를 들어 줄 사람이 있어요. " +
  "지금 바로 위험하다고 느껴지면 119나 112에 연락해 주세요. 혹시 지금 안전한 곳에 있나요?";

function showCrisis(on) {
  $("crisis").classList.toggle("hidden", !on);
  if (!on) return;
  state.tone = "안전 우선";
  $("toneTag").textContent = "대화 톤: 안전 우선";
  $("rec").innerHTML = `
    <p class="zone-title">🤝 지금은 전문 도움이 먼저예요</p>
    <div class="rec-item"><h4>📞 자살예방상담전화 109</h4><p>24시간, 무료로 이야기를 들어 줘요. <a href="tel:109">전화 걸기</a></p></div>
    <div class="rec-item"><h4>🚨 지금 위험하다면</h4><p>119 또는 112에 바로 연락하세요. <a href="tel:119">119</a> · <a href="tel:112">112</a></p></div>
    <div class="rec-item"><h4>🫂 곁에 있는 사람</h4><p>믿을 수 있는 사람에게 "오늘 많이 힘들어"라고 한 줄만 보내 보세요.</p></div>`;
}

// 사용자 문장에서 감정 단어가 들어 있는 짧은 구절을 뽑아 인용 (예: "소리 지르는 고객 세 명")
function quoteAround(text, hit) {
  const clauses = text.split(/[.!?…\n,]|그리고|근데|그래서/).map((c) => c.trim()).filter(Boolean);
  const c = clauses.find((x) => x.includes(hit.word)) || clauses[0] || text;
  return c.length > 24 ? c.slice(0, 24) + "…" : c;
}

const EMPATHY = {
  분노: "그런 말을 듣고도 웃으며 응대해야 했다면, 화가 나는 게 당연해요.",
  억울함: "내 잘못이 아닌 일로 고개를 숙여야 했다면 억울한 마음이 남을 수밖에 없어요.",
  지침: "하루 종일 감정을 쓰고 나면 몸보다 마음이 먼저 방전돼요.",
  슬픔: "그 마음을 혼자 삼키느라 많이 외로웠을 것 같아요.",
  불안: "내일을 생각하면 벌써 숨이 막히는 그 느낌, 충분히 그럴 수 있어요.",
  체념: "'늘 있는 일'이라고 넘기는 것도, 사실은 매번 참아 내고 있다는 뜻이에요.",
  안도: "그래도 한숨 돌릴 수 있는 순간이 있었다니 다행이에요.",
  기쁨: "그런 순간이 있었다니 저도 반가워요.",
  담담함: "특별할 것 없어 보이는 하루도 사실은 많은 걸 견딘 하루예요.",
};
const QUESTIONS = {
  분노: ["그 순간 실제로 하고 싶었던 말이 있었다면 여기서 해 봐도 돼요. 뭐라고 하고 싶었어요?", "그중에서 지금까지 제일 마음에 걸리는 장면은 어떤 거예요?"],
  억울함: ["그때 누군가 내 편이 되어 줬다면 어떤 말을 듣고 싶었어요?", "그 일에서 제일 억울했던 한 가지를 꼽는다면요?"],
  지침: ["지금 몸에서 제일 무거운 곳은 어디예요?", "오늘 남은 저녁, 딱 하나만 나를 위해 한다면 뭘 하고 싶어요?"],
  슬픔: ["그 마음을 조금 더 이야기해 줄 수 있어요?", "오늘 그 이야기를 털어놓을 사람이 있었어요?"],
  불안: ["내일 일 중에서 가장 걱정되는 장면은 어떤 거예요?", "지금 이 순간만 놓고 보면, 몸은 얼마나 긴장해 있는 것 같아요?"],
  체념: ["정말 괜찮았던 걸까요, 아니면 괜찮아야 했던 걸까요?", "그 일이 '늘 있는 일'이 되기까지 얼마나 많이 참아 왔어요?"],
  안도: ["오늘 버틸 수 있게 해 준 건 뭐였어요?", "그 안도감이 든 순간을 조금 더 들려줄래요?"],
  기쁨: ["어떤 점이 제일 좋았어요?", "그 기분을 내일까지 조금 가져가려면 뭘 해 두면 좋을까요?"],
  담담함: ["오늘 하루를 한 단어로 표현하면 어떤 단어일까요?", "오늘 가장 오래 머릿속에 남아 있는 장면은 뭐예요?"],
};
let qTurn = 0;
// 받침 유무에 따라 조사 고르기 (분노가 / 억울함이, 분노와 / 억울함과)
function josa(word, withFinal, without) {
  const c = word.charCodeAt(word.length - 1);
  const hasFinal = c >= 0xac00 && c <= 0xd7a3 && (c - 0xac00) % 28 !== 0;
  return word + (hasFinal ? withFinal : without);
}

// 데모 모드 답장: 표정 관찰 + 말 인용 + 감정 이름 붙이기 + 공감 + 질문을 조합해 매번 달라지게 만든다
function demoReply(text, analysis, face, mismatch) {
  const top = analysis.emotion;
  const hit = analysis.hits.find((h) => h.emo === top) || analysis.hits[0];
  const parts = [];

  // 1) 읽은 것을 짚기
  let faceObs = "";
  if (face) {
    if (face.smile > 0.3 && face.duchenne !== null && face.duchenne < 0.45) faceObs = "입꼬리는 올라가 있는데 눈가는 거의 움직이지 않아요";
    else if (face.smile > 0.3) faceObs = mismatch ? "얼굴은 웃고 있어요" : "눈가까지 웃고 있어요";
    else faceObs = `얼굴은 '${face.dominant}'에 가까워 보여요`;
  }
  const others = analysis.emotions.filter((e) => e !== top && !["안도", "기쁨"].includes(e));
  const emoText = others.length ? `${josa(top, "과", "와")} ${josa(others[0], "이", "가")}` : josa(top, "이", "가");
  if (hit) {
    const q = quoteAround(text, hit);
    const link = mismatch ? "그런데" : "그리고";
    parts.push(face ? `${faceObs}. ${link} "${q}"라는 말에서는 ${emoText} 느껴져요.` : `"${q}"라는 말에서 ${emoText} 느껴져요.`);
  } else if (face) {
    parts.push(`${faceObs}. 말로는 담담하게 이야기하셨지만, 오늘 하루가 어땠는지 조금 더 듣고 싶어요.`);
  }

  // 2) 톤별 핵심 문장
  if (mismatch?.type === "masked_smile") {
    parts.push(EMPATHY[top] || EMPATHY.지침);
    parts.push("하루 종일 지켜 온 그 미소, 이제 퇴근했으니 내려놔도 돼요.");
  } else if (mismatch?.type === "fake_fine") {
    parts.push("괜찮다는 말도 진심일 수 있어요. 다만 얼굴은 조금 지친 이야기를 하고 있는 것 같아서요.");
  } else {
    parts.push(EMPATHY[top] || EMPATHY.담담함);
    if (face?.dv !== null && face?.dv > 0.25) parts.push(`처음보다 표정이 한결 풀렸어요.`);
  }

  // 3) 질문
  const qs = mismatch?.type === "fake_fine"
    ? ["정말 괜찮았던 걸까요, 아니면 괜찮아야 했던 걸까요?", "괜찮다는 말 뒤에 아직 꺼내지 않은 이야기가 있다면 뭘까요?"]
    : QUESTIONS[top] || QUESTIONS.담담함;
  parts.push(qs[qTurn++ % qs.length]);
  return parts.join(" ");
}

function demoReading(analysis, face, mismatch) {
  const f = face ? `표정 ${face.dominant}${face.smile > 0.3 && face.duchenne !== null && face.duchenne < 0.45 ? "(입만 웃음)" : ""}` : "표정 없음";
  const hidden = mismatch?.type === "masked_smile" ? `웃음 뒤의 ${analysis.emotion}` : mismatch?.type === "fake_fine" ? "숨긴 피로" : analysis.emotion;
  return `${f} · 말 ${analysis.emotion} → 실제로는 '${hidden}'에 가까워 보여요`;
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
  state.lastInputAt = performance.now();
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
    // 0) 위기 표현이면 표정·감정 분석보다 안전 응답이 먼저 (데모/Gemini 모두)
    if (detectCrisis(text)) {
      showCrisis(true);
      userDiv.insertAdjacentHTML("beforeend", `<div class="meta"><span class="tag mis">위기 표현 감지 · 안전 응답으로 전환</span></div>`);
      typing.remove();
      addMsg("bot crisis-msg", CRISIS_REPLY);
      state.messages.push({ role: "user", text, face, analysis: { v: -1, a: 0, emotion: "위기", cues: textCues(text) }, mismatch: null, crisis: true }, { role: "bot", text: CRISIS_REPLY });
      state.history.push({ role: "user", parts: [{ text: `[위기 표현 감지됨] ${text}` }] }, { role: "model", parts: [{ text: JSON.stringify({ reply: CRISIS_REPLY, crisis: true }) }] });
      state.lastText = { v: -1, a: 0 };
      timelineChart.data.datasets[2].data.push({ x: t, y: -1 });
      timelineChart.update();
      logEvent("crisis", "위기 표현 감지");
      return;
    }
    let analysis, reply, reading, ai = null;
    // 사전 기반 1차 분석으로 불일치를 먼저 짐작해 Gemini에 알려 준다 (최종 판정은 Gemini 분석 후 다시)
    const lex = lexiconScore(text);
    const pre = detectMismatch(face, lex);
    if (state.hasKey) {
      const hint = pre
        ? `${pre.title} 의심 (${pre.desc}) → ${pre.tone} 톤 권장. 말에서 잡힌 감정 단어: ${lex.hits.map((h) => h.word).join(", ")}`
        : lex.hits.length ? `뚜렷한 불일치 없음. 말에서 잡힌 감정 단어: ${lex.hits.map((h) => h.word).join(", ")} (참고용)` : "";
      const userTurn = `${describeFace(face, hint)}\n[사용자 말] ${text}`;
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
      // 강도·명확도: Gemini 판단과 규칙 기반 단서의 평균 (한쪽이 빠지면 다른 쪽 사용)
      const lc = lex.cues;
      const gi = Number(ai.text_intensity), gc = Number(ai.text_clarity);
      analysis.cues = {
        intensity: Number.isFinite(gi) ? (clamp(gi) + lc.intensity) / 2 : lc.intensity,
        clarity: Number.isFinite(gc) ? (clamp(gc) + lc.clarity) / 2 : lc.clarity,
        cues: lc.cues,
      };
      reply = ai.reply;
      reading = ai.reading || "";
      if (ai.crisis === true) showCrisis(true);
      if (ai.hidden_emotion && ai.hidden_emotion !== ai.text_emotion) reading += ` (숨은 감정: ${ai.hidden_emotion})`;
    } else {
      analysis = lex;
    }

    const mismatch = detectMismatch(face, analysis);
    const fused = fuse(face, analysis, mismatch);
    if (!state.hasKey) {
      reply = demoReply(text, analysis, face, mismatch);
      reading = demoReading(analysis, face, mismatch);
    }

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
        mismatch ? `<span class="tag mis">${mismatch.title}</span>` : ""}<span class="tag weight" title="강도 ${analysis.cues.intensity.toFixed(2)} · 명확도 ${analysis.cues.clarity.toFixed(2)}${
        analysis.cues.cues.length ? " · " + escapeHTML(analysis.cues.cues.join(", ")) : ""}">반영 비율 말 ${Math.round(fused.wText * 100)}% · 표정 ${100 - Math.round(fused.wText * 100)}%</span></div>`);
    typing.remove();
    addMsg("bot", reply,
      (reading ? `<span class="tag read">🪞 ${escapeHTML(reading)}</span>` : "") +
      (state.hasKey ? "" : `<span class="tag">데모 모드 (Gemini 키 없음)</span>`));
    state.messages.push({ role: "user", text, face, analysis, mismatch }, { role: "bot", text: reply });
    logEvent("chat", text, { textV: analysis.v, textA: analysis.a, textEmotion: analysis.emotion, mismatch: mismatch?.title || "일치", tone: state.tone });
    if (!state.hasKey) state.history.push({ role: "user", parts: [{ text }] }, { role: "model", parts: [{ text: reply }] });
    $("diaryBtn").disabled = false;
  } catch (err) {
    console.error(hideKey(err.message));
    if (state.history.at(-1)?.role === "user") state.history.pop();
    typing.remove();
    addMsg("bot", "⚠️ " + hideKey(err.message));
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
    if (state.hasKey) {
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
    addMsg("bot", "⚠️ " + hideKey(err.message));
  } finally {
    btn.disabled = false;
  }
}

/* ------------------------------------------------------------------ *
 * 11. 설정 / 이벤트 연결
 * ------------------------------------------------------------------ */
function applySettings() {
  const typed = $("apiKey").value.trim();
  if (typed) apiKey = typed;
  $("apiKey").value = ""; // 적용 후 입력창을 비워 화면·DOM에 키가 남지 않게
  state.model = $("model").value;
  state.hasKey = !!apiKey;
  try {
    if ($("rememberKey").checked && apiKey) {
      sessionStorage.setItem("odm_key", apiKey);
      sessionStorage.setItem("odm_model", state.model);
    } else {
      sessionStorage.removeItem("odm_key");
      sessionStorage.removeItem("odm_model");
    }
  } catch {}
  updateKeyUI();
  state.history = [];
  if (state.hasKey) {
    $("settings").open = false;
    addMsg("bot", `Gemini(${state.model})와 연결됐어요. 이제 표정과 말을 함께 보고 직접 답할게요.`);
  }
}

function clearKey() {
  apiKey = "";
  state.hasKey = false;
  $("apiKey").value = "";
  $("rememberKey").checked = false;
  try { sessionStorage.removeItem("odm_key"); sessionStorage.removeItem("odm_model"); } catch {}
  state.history = [];
  updateKeyUI();
  addMsg("bot", "API 키를 지웠어요. 이 브라우저에 남은 키가 없어요. 지금부터는 데모 모드로 답해요.");
}

function updateKeyUI() {
  const badge = $("modeBadge");
  badge.textContent = state.hasKey ? "Gemini 연결" : "데모 모드";
  badge.className = "badge " + (state.hasKey ? "live" : "demo");
  $("keyStatus").textContent = state.hasKey ? "✅ 키 적용됨 (내용은 표시하지 않아요)" : "키 없음";
  $("clearKey").disabled = !state.hasKey;
  $("demoNote").classList.toggle("hidden", state.hasKey);
}

try {
  const k = sessionStorage.getItem("odm_key");
  if (k) {
    apiKey = k;
    state.hasKey = true;
    $("model").value = sessionStorage.getItem("odm_model") || state.model;
    state.model = $("model").value;
    $("rememberKey").checked = true;
  }
} catch {}
updateKeyUI();

$("clearKey").addEventListener("click", clearKey);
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
$("crisisClose").addEventListener("click", () => $("crisis").classList.add("hidden"));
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

/* ------------------------------------------------------------------ *
 * 13. 먼저 말 걸기 (능동적 인터랙션)
 *  사용자가 말을 꺼내기 전에도 표정 변화를 보고 AI가 먼저 짧게 말을 건다.
 *  트리거(우선순위 순):
 *   ① 업무용 미소 지속: 입만 웃는 고정 미소가 8초 이상
 *   ② 부정 표정 지속: 표정 쾌-불쾌가 10초 내내 -0.3 미만
 *   ③ 표정 급변: 3초 사이 쾌-불쾌가 0.6 이상 떨어짐
 *   ④ 표정이 풀림: 첫 메시지 이후, 퇴근 직후보다 쾌-불쾌가 0.4 이상 오른 상태가 10초 유지 (긍정 피드백)
 *   ⑤ 입력 없음: 얼굴은 보이는데 45초 동안 아무 입력이 없음 (입력창에 쓰는 중이면 제외)
 *  쿨다운: 먼저 말 걸기끼리 최소 40초 간격, 같은 트리거는 2분에 한 번, 세션당 최대 8번.
 *  위기 안내가 떠 있거나 답장을 기다리는 중에는 말을 걸지 않는다. 토글로 끌 수 있다.
 * ------------------------------------------------------------------ */
const NUDGE = { lastAny: -Infinity, last: {}, count: 0, busy: false };
const NUDGE_TEXT = {
  office_smile: [
    "웃고 계신데 눈가는 쉬고 있는 것 같아요. 혹시 아직 업무 모드인가요? 여기서는 안 웃어도 괜찮아요.",
    "미소가 꽤 오래 그대로예요. 오늘 하루 종일 그 얼굴로 버티셨죠. 잠깐 입꼬리 힘을 풀어 볼까요?",
  ],
  neg_tense: ["미간에 힘이 꽤 들어가 있어요. 오늘 마음에 걸린 일이 있었나요?", "표정에 아직 긴장이 남아 있어 보여요. 무슨 일이 있었는지 한 줄만 적어 줄래요?"],
  neg_down: ["표정이 많이 지쳐 보여요. 오늘 어떤 하루였는지 편하게 들려주세요.", "얼굴에 피곤함이 묻어나요. 지금 제일 무거운 게 뭔지 말해 줄 수 있어요?"],
  sudden_drop: ["방금 표정이 확 바뀌었어요. 뭔가 떠올랐나요?", "방금 얼굴이 살짝 굳었어요. 생각난 장면이 있으면 말해 줘도 돼요."],
  improved: ["처음 앉았을 때보다 표정이 한결 풀렸어요. 지금 기분은 어때요?", "얼굴이 조금 편안해졌어요. 이야기한 게 도움이 됐다면 좋겠어요."],
  idle: ["편하게 한 단어만 적어도 괜찮아요. 오늘을 한 단어로 하면 뭘까요?", "말하기 어려우면 '미소 내려놓기 30초'부터 해 봐도 좋아요."],
};
const NUDGE_REASON = {
  office_smile: "업무용 미소 지속", neg_tense: "긴장된 표정 지속", neg_down: "지친 표정 지속",
  sudden_drop: "표정 급변", improved: "표정이 풀림", idle: "입력 없음",
};

export function pickNudge(ctx) {
  // ctx: { officeSmile, recentV: [최근 10초 쾌-불쾌, 1초 간격], recentA, beforeV, hasMessaged, idleMs, typing }
  const v = ctx.recentV;
  if (ctx.officeSmile) return "office_smile";
  if (v.length >= 10 && v.slice(-10).every((x) => x < -0.3)) return mean(ctx.recentA.slice(-10)) >= 0 ? "neg_tense" : "neg_down";
  if (v.length >= 4 && v.at(-4) - v.at(-1) > 0.6 && v.at(-1) < 0) return "sudden_drop";
  if (ctx.hasMessaged && ctx.beforeV !== null && v.length >= 10 && v.slice(-10).every((x) => x - ctx.beforeV > 0.4)) return "improved";
  if (ctx.idleMs > 45000 && !ctx.typing) return "idle";
  return null;
}

async function nudgeTick() {
  if (!$("nudgeToggle").checked || NUDGE.busy || !state.face.detected || state.eyesClosed) return;
  if (performance.now() - (state.holdEndedAt ?? -Infinity) < 3000) return; // 눈 감았다 뜬 직후는 급변 등으로 오인하기 쉬움
  if (!$("crisis").classList.contains("hidden") || $("sendBtn").disabled || release.timer) return;
  const now = performance.now();
  if (now - NUDGE.lastAny < 40000 || NUDGE.count >= 8) return;
  const tl = state.timeline.slice(-10);
  const key = pickNudge({
    officeSmile: state.officeSmile,
    recentV: tl.map((p) => p.v), recentA: tl.map((p) => p.a),
    beforeV: state.beforeVA ? state.beforeVA.v : null,
    hasMessaged: !!state.firstMessageAt,
    idleMs: now - (state.lastInputAt || state.camStartedAt || now),
    typing: $("chatInput").value.trim().length > 0,
  });
  if (!key || now - (NUDGE.last[key] ?? -Infinity) < 120000) return;
  NUDGE.busy = true;
  NUDGE.lastAny = now;
  NUDGE.last[key] = now;
  NUDGE.count++;
  let text = NUDGE_TEXT[key][(NUDGE.count + 1) % 2];
  if (state.hasKey) {
    try {
      const face = faceSnapshot();
      const out = await callGemini(
        [...state.history.slice(-6), { role: "user", parts: [{ text: `[먼저 말 걸기 상황] ${NUDGE_REASON[key]}\n${describeFace(face)}` }] }],
        "너는 '퇴근 거울'의 감정 정리 도우미야. 사용자가 아직 말을 하지 않았지만 표정 변화가 감지돼서 네가 먼저 말을 거는 상황이야. " +
          "감지된 상황을 관찰형으로 부드럽게 짚고, 부담 없는 질문이나 제안 하나로 끝내. 한국어 존댓말 1~2문장, 숫자·퍼센트 금지, 단정 금지. 평문만 출력.",
        false
      );
      if (out.trim()) text = out.trim();
    } catch (err) {
      console.warn("먼저 말 걸기 Gemini 실패, 기본 문구 사용:", hideKey(err.message));
    }
  }
  addMsg("bot nudge", text, `<span class="tag nudge">🔔 먼저 말 걸기 · ${NUDGE_REASON[key]}</span>`);
  state.history.push({ role: "model", parts: [{ text: JSON.stringify({ reply: text, nudge: NUDGE_REASON[key] }) }] });
  logEvent("nudge", NUDGE_REASON[key]);
  NUDGE.busy = false;
}
setInterval(nudgeTick, 1000);

// 테스트/디버깅용 (콘솔에서 확인 가능)
window.__odm = { state, pickNudge, NUDGE, textCues, textWeight, faceFeatures, judgeEpisode, detectMismatch, lexiconScore, zoneOf, detectOfficeSmile, setPreset };
