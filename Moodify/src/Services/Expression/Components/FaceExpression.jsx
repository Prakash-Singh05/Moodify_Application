import React, { useEffect, useRef, useState, useCallback } from "react";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

// ─── Blendshape Groups ────────────────────────────────────────────────────────
const EXPRESSION_GROUPS = {
  eyes: [
    { key: "eyeBlinkLeft", label: "Blink L" },
    { key: "eyeBlinkRight", label: "Blink R" },
    { key: "eyeWideLeft", label: "Wide L" },
    { key: "eyeWideRight", label: "Wide R" },
    { key: "eyeSquintLeft", label: "Squint L" },
    { key: "eyeSquintRight", label: "Squint R" },
  ],
  brows: [
    { key: "browDownLeft", label: "Down L" },
    { key: "browDownRight", label: "Down R" },
    { key: "browInnerUp", label: "Inner Up" },
    { key: "browOuterUpLeft", label: "Outer Up L" },
    { key: "browOuterUpRight", label: "Outer Up R" },
  ],
  nose: [
    { key: "noseSneerLeft", label: "Sneer L" },
    { key: "noseSneerRight", label: "Sneer R" },
  ],
  cheeks: [
    { key: "cheekPuff", label: "Puff" },
    { key: "cheekSquintLeft", label: "Squint L" },
    { key: "cheekSquintRight", label: "Squint R" },
  ],
  mouth: [
    { key: "jawOpen", label: "Jaw Open" },
    { key: "jawLeft", label: "Jaw L" },
    { key: "jawRight", label: "Jaw R" },
    { key: "jawForward", label: "Jaw Fwd" },
    { key: "mouthSmileLeft", label: "Smile L" },
    { key: "mouthSmileRight", label: "Smile R" },
    { key: "mouthFrownLeft", label: "Frown L" },
    { key: "mouthFrownRight", label: "Frown R" },
    { key: "mouthOpen", label: "Open" },
    { key: "mouthPucker", label: "Pucker" },
    { key: "mouthFunnel", label: "Funnel" },
    { key: "mouthRollLower", label: "Roll Low" },
    { key: "mouthRollUpper", label: "Roll Up" },
    { key: "mouthShrugLower", label: "Shrug Low" },
    { key: "mouthShrugUpper", label: "Shrug Up" },
    { key: "mouthUpperUpLeft", label: "Up L" },
    { key: "mouthUpperUpRight", label: "Up R" },
    { key: "mouthLowerDownLeft", label: "Down L" },
    { key: "mouthLowerDownRight", label: "Down R" },
    { key: "mouthLeft", label: "Mouth L" },
    { key: "mouthRight", label: "Mouth R" },
    { key: "mouthDimpleLeft", label: "Dimple L" },
    { key: "mouthDimpleRight", label: "Dimple R" },
    { key: "mouthStretchLeft", label: "Stretch L" },
    { key: "mouthStretchRight", label: "Stretch R" },
    { key: "mouthPressLeft", label: "Press L" },
    { key: "mouthPressRight", label: "Press R" },
    { key: "mouthClose", label: "Close" },
  ],
  tongue: [{ key: "tongueOut", label: "Out" }],
};

const EMOTIONS = [
  { label: "😊 Happy", color: "#f9c74f", test: (b) => b("mouthSmileLeft") + b("mouthSmileRight") > 0.5 },
  { label: "😂 Laughing", color: "#90be6d", test: (b) => b("mouthSmileLeft") + b("mouthSmileRight") > 0.5 && b("jawOpen") > 0.2 },
  { label: "😲 Surprised", color: "#f3722c", test: (b) => b("jawOpen") > 0.15 && b("browInnerUp") + b("browOuterUpLeft") + b("browOuterUpRight") > 0.3 },
  { label: "😢 Sad", color: "#577590", test: (b) => b("mouthFrownLeft") + b("mouthFrownRight") > 0.15 && b("browDownLeft") + b("browDownRight") > 0.1 },
  { label: "😠 Angry", color: "#e63946", test: (b) => b("browDownLeft") + b("browDownRight") > 0.3 && b("noseSneerLeft") + b("noseSneerRight") > 0.1 },
  { label: "😤 Disgusted", color: "#6a4c93", test: (b) => b("noseSneerLeft") + b("noseSneerRight") > 0.2 && b("mouthFrownLeft") + b("mouthFrownRight") > 0.1 },
  { label: "😉 Winking", color: "#f8961e", test: (b) => (b("eyeBlinkLeft") > 0.6) !== (b("eyeBlinkRight") > 0.6) && b("mouthSmileLeft") + b("mouthSmileRight") > 0.2 },
  { label: "😴 Sleepy", color: "#9b8ea0", test: (b) => b("eyeBlinkLeft") + b("eyeBlinkRight") > 1.2 },
  { label: "😏 Smirking", color: "#c77dff", test: (b) => Math.abs(b("mouthSmileLeft") - b("mouthSmileRight")) > 0.2 },
  { label: "😮 Mouth Open", color: "#48cae4", test: (b) => b("jawOpen") > 0.25 && b("browInnerUp") < 0.1 },
  { label: "🤨 Skeptical", color: "#ade8f4", test: (b) => Math.abs(b("browOuterUpLeft") - b("browOuterUpRight")) > 0.2 },
  { label: "😑 Neutral", color: "#adb5bd", test: () => true },
];

function classifyEmotions(blendMap) {
  const b = (k) => blendMap[k] ?? 0;
  return EMOTIONS.filter((e) => e.test(b));
}

function buildBlendMap(categories) {
  return Object.fromEntries(categories.map((c) => [c.categoryName, c.score]));
}

function computeSymmetry(blendMap) {
  const pairs = [
    ["eyeBlinkLeft", "eyeBlinkRight"],
    ["mouthSmileLeft", "mouthSmileRight"],
    ["mouthFrownLeft", "mouthFrownRight"],
    ["browDownLeft", "browDownRight"],
    ["cheekSquintLeft", "cheekSquintRight"],
  ];
  const diffs = pairs.map(([a, b]) => Math.abs((blendMap[a] ?? 0) - (blendMap[b] ?? 0)));
  const avg = diffs.reduce((s, d) => s + d, 0) / diffs.length;
  return Math.max(0, 100 - avg * 400);
}

function computeHeadPose(landmarks) {
  if (!landmarks || landmarks.length === 0) return { yaw: 0, pitch: 0 };
  const nose = landmarks[1];
  const yaw = parseFloat(((nose.x - 0.5) * 2 * 90).toFixed(1));
  const pitch = parseFloat(((nose.y - 0.45) * 2 * 60).toFixed(1));
  return { yaw, pitch };
}

// ─── Mini Bar ─────────────────────────────────────────────────────────────────
function MiniBar({ label, value, color = "#4cc9f0" }) {
  const pct = Math.round(value * 100);
  return (
    <div style={{ marginBottom: 3 }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "#94a3b8", marginBottom: 1 }}>
        <span>{label}</span>
        <span style={{ color: value > 0.3 ? "#f9c74f" : "#94a3b8" }}>{pct}%</span>
      </div>
      <div style={{ height: 4, background: "#1e293b", borderRadius: 2, overflow: "hidden" }}>
        <div style={{
          height: "100%", width: `${pct}%`,
          background: value > 0.6 ? "#f9c74f" : value > 0.3 ? color : "#334155",
          borderRadius: 2, transition: "width 80ms linear",
        }} />
      </div>
    </div>
  );
}

// ─── Panel ────────────────────────────────────────────────────────────────────
function Panel({ title, icon, children, defaultOpen = true }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, overflow: "hidden", marginBottom: 8 }}>
      <button onClick={() => setOpen(v => !v)} style={{
        width: "100%", display: "flex", alignItems: "center", gap: 6,
        background: "#111827", border: "none", cursor: "pointer",
        padding: "7px 10px", color: "#e2e8f0", fontSize: 11, fontWeight: 700,
        letterSpacing: "0.08em", textTransform: "uppercase",
      }}>
        <span>{icon}</span>
        <span style={{ flex: 1, textAlign: "left" }}>{title}</span>
        <span style={{ color: "#475569", fontSize: 9 }}>{open ? "▲" : "▼"}</span>
      </button>
      {open && <div style={{ padding: "8px 10px" }}>{children}</div>}
    </div>
  );
}

function EmotionBadge({ label, color }) {
  return (
    <span style={{
      display: "inline-block", padding: "2px 8px", borderRadius: 20,
      fontSize: 11, fontWeight: 600, marginRight: 4, marginBottom: 4,
      background: color + "22", border: `1px solid ${color}55`, color,
    }}>{label}</span>
  );
}

function EyeStatus({ blendMap }) {
  const eye = (blink, wide, squint, label) => {
    const closed = blink > 0.6, widened = wide > 0.3, squinted = squint > 0.3;
    const col = closed ? "#e63946" : widened ? "#f9c74f" : squinted ? "#c77dff" : "#0ea5e9";
    return (
      <div style={{ textAlign: "center", minWidth: 64 }}>
        <div style={{
          width: 40, height: 22, borderRadius: "50%",
          background: closed ? "#1e293b" : "#0ea5e9",
          margin: "0 auto 4px", display: "flex", alignItems: "center", justifyContent: "center",
          border: `2px solid ${col}`,
          transform: closed ? "scaleY(0.3)" : widened ? "scaleY(1.3)" : squinted ? "scaleY(0.6)" : "none",
          transition: "all 100ms",
        }}>
          {!closed && <div style={{ width: 12, height: 12, borderRadius: "50%", background: "#001f3f" }} />}
        </div>
        <div style={{ fontSize: 9, color: "#64748b" }}>{label}</div>
        <div style={{ fontSize: 9, color: col }}>
          {closed ? "CLOSED" : widened ? "WIDE" : squinted ? "SQUINT" : "OPEN"}
        </div>
      </div>
    );
  };
  return (
    <div style={{ display: "flex", gap: 16, justifyContent: "center", padding: "6px 0" }}>
      {eye(blendMap["eyeBlinkLeft"] ?? 0, blendMap["eyeWideLeft"] ?? 0, blendMap["eyeSquintLeft"] ?? 0, "LEFT")}
      {eye(blendMap["eyeBlinkRight"] ?? 0, blendMap["eyeWideRight"] ?? 0, blendMap["eyeSquintRight"] ?? 0, "RIGHT")}
    </div>
  );
}

function useFPS() {
  const frames = useRef([]);
  const [fps, setFps] = useState(0);
  const tick = useCallback(() => {
    const now = performance.now();
    frames.current.push(now);
    frames.current = frames.current.filter(t => now - t < 1000);
    setFps(frames.current.length);
  }, []);
  return [fps, tick];
}

// ─── Snapshot Report Modal ────────────────────────────────────────────────────
function SnapshotModal({ snap, onClose }) {
  if (!snap) return null;
  const { imageData, emotions, blendMap, landmarks, fps, timestamp } = snap;
  const pose = computeHeadPose(landmarks);
  const symmetry = computeSymmetry(blendMap);
  const topEmo = emotions[0] ?? { label: "😑 Neutral", color: "#adb5bd" };

  const eyeStateL = blendMap["eyeBlinkLeft"] > 0.6 ? "Closed" : blendMap["eyeWideLeft"] > 0.3 ? "Wide Open" : blendMap["eyeSquintLeft"] > 0.3 ? "Squinting" : "Open";
  const eyeStateR = blendMap["eyeBlinkRight"] > 0.6 ? "Closed" : blendMap["eyeWideRight"] > 0.3 ? "Wide Open" : blendMap["eyeSquintRight"] > 0.3 ? "Squinting" : "Open";
  const smileScore = Math.round(((blendMap["mouthSmileLeft"] ?? 0) + (blendMap["mouthSmileRight"] ?? 0)) / 2 * 100);
  const jawPct = Math.round((blendMap["jawOpen"] ?? 0) * 100);
  const browTension = Math.round(((blendMap["browDownLeft"] ?? 0) + (blendMap["browDownRight"] ?? 0)) / 2 * 100);

  const yawDir = pose.yaw > 10 ? "Turned Right" : pose.yaw < -10 ? "Turned Left" : "Facing Forward";
  const pitchDir = pose.pitch > 8 ? "Tilted Down" : pose.pitch < -8 ? "Tilted Up" : "Level";

  const activeBlend = Object.entries(blendMap)
    .filter(([, v]) => v > 0.15)
    .sort((a, b) => b[1] - a[1]);

  return (
    <div style={{
      position: "fixed", inset: 0, zIndex: 9999,
      background: "rgba(3,7,18,0.92)", backdropFilter: "blur(8px)",
      display: "flex", alignItems: "center", justifyContent: "center",
      padding: 16, boxSizing: "border-box",
    }} onClick={onClose}>
      <div onClick={e => e.stopPropagation()} style={{
        background: "#0f172a", border: "1px solid #1e293b", borderRadius: 16,
        maxWidth: 820, width: "100%", maxHeight: "92vh", overflowY: "auto",
        boxShadow: "0 0 60px rgba(0,212,255,0.15)",
      }}>
        {/* Header */}
        <div style={{
          display: "flex", alignItems: "center", justifyContent: "space-between",
          padding: "14px 20px", borderBottom: "1px solid #1e293b",
          background: "linear-gradient(90deg,#0f172a,#111827)",
        }}>
          <div>
            <div style={{ fontSize: 16, fontWeight: 800, color: "#e2e8f0", letterSpacing: "-0.02em" }}>
              📸 Face Analysis Report
            </div>
            <div style={{ fontSize: 10, color: "#475569", marginTop: 2 }}>
              Captured at {new Date(timestamp).toLocaleTimeString()} · {fps} FPS at capture
            </div>
          </div>
          <button onClick={onClose} style={{
            background: "#1e293b", border: "none", color: "#94a3b8", cursor: "pointer",
            borderRadius: 8, padding: "6px 12px", fontSize: 13, fontWeight: 600,
          }}>✕ Close</button>
        </div>

        <div style={{ padding: 20, display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
          {/* Snapshot Image */}
          <div style={{ gridColumn: "1 / -1" }}>
            <div style={{
              background: "#020617", border: "2px solid #1e293b", borderRadius: 12,
              overflow: "hidden", textAlign: "center", position: "relative",
            }}>
              <img src={imageData} alt="Face snapshot" style={{
                maxWidth: "100%", maxHeight: 300, objectFit: "contain",
                transform: "scaleX(-1)", display: "block", margin: "0 auto",
              }} />
              {/* emotion overlay */}
              <div style={{
                position: "absolute", bottom: 10, left: "50%", transform: "translateX(-50%)",
                background: topEmo.color + "cc", borderRadius: 20, padding: "4px 14px",
                fontSize: 13, fontWeight: 700, color: "#030712", whiteSpace: "nowrap",
              }}>
                {topEmo.label}
              </div>
              <a
                href={imageData}
                download={`face-snapshot-${Date.now()}.png`}
                style={{
                  position: "absolute", top: 10, right: 10,
                  background: "rgba(15,23,42,0.85)", border: "1px solid #334155",
                  color: "#94a3b8", borderRadius: 8, padding: "5px 10px",
                  fontSize: 10, textDecoration: "none", fontWeight: 600,
                }}
              >
                ⬇ Download
              </a>
            </div>
          </div>

          {/* Emotions detected */}
          <div style={{ background: "#020617", border: "1px solid #1e293b", borderRadius: 12, padding: 14 }}>
            <div style={{ fontSize: 10, fontWeight: 700, color: "#475569", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 10 }}>
              🎭 Detected Emotions
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
              {emotions.map(e => <EmotionBadge key={e.label} label={e.label} color={e.color} />)}
            </div>
          </div>

          {/* Head Pose */}
          <div style={{ background: "#020617", border: "1px solid #1e293b", borderRadius: 12, padding: 14 }}>
            <div style={{ fontSize: 10, fontWeight: 700, color: "#475569", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 10 }}>
              🧭 Head Position
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              {[
                { label: "Yaw", value: `${pose.yaw}°`, sub: yawDir, color: "#4cc9f0" },
                { label: "Pitch", value: `${pose.pitch}°`, sub: pitchDir, color: "#c77dff" },
                { label: "Orientation", value: yawDir, sub: "", color: "#f9c74f" },
                { label: "Tilt", value: pitchDir, sub: "", color: "#90be6d" },
              ].map(({ label, value, sub, color }) => (
                <div key={label} style={{ background: "#0f172a", borderRadius: 8, padding: "8px 10px" }}>
                  <div style={{ fontSize: 9, color: "#475569", textTransform: "uppercase" }}>{label}</div>
                  <div style={{ fontSize: 14, fontWeight: 700, color, marginTop: 2 }}>{value}</div>
                  {sub && <div style={{ fontSize: 9, color: "#64748b", marginTop: 1 }}>{sub}</div>}
                </div>
              ))}
            </div>
          </div>

          {/* Eyes summary */}
          <div style={{ background: "#020617", border: "1px solid #1e293b", borderRadius: 12, padding: 14 }}>
            <div style={{ fontSize: 10, fontWeight: 700, color: "#475569", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 10 }}>
              👁 Eyes
            </div>
            {[
              { side: "Left Eye", state: eyeStateL, blink: Math.round((blendMap["eyeBlinkLeft"] ?? 0) * 100), wide: Math.round((blendMap["eyeWideLeft"] ?? 0) * 100), squint: Math.round((blendMap["eyeSquintLeft"] ?? 0) * 100) },
              { side: "Right Eye", state: eyeStateR, blink: Math.round((blendMap["eyeBlinkRight"] ?? 0) * 100), wide: Math.round((blendMap["eyeWideRight"] ?? 0) * 100), squint: Math.round((blendMap["eyeSquintRight"] ?? 0) * 100) },
            ].map(({ side, state, blink, wide, squint }) => (
              <div key={side} style={{ background: "#0f172a", borderRadius: 8, padding: "8px 10px", marginBottom: 6 }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                  <span style={{ fontSize: 11, color: "#e2e8f0", fontWeight: 600 }}>{side}</span>
                  <span style={{ fontSize: 10, color: state === "Closed" ? "#e63946" : "#90be6d", fontWeight: 700 }}>{state}</span>
                </div>
                <div style={{ display: "flex", gap: 8, fontSize: 9, color: "#64748b" }}>
                  <span>Blink: <strong style={{ color: "#0ea5e9" }}>{blink}%</strong></span>
                  <span>Wide: <strong style={{ color: "#f9c74f" }}>{wide}%</strong></span>
                  <span>Squint: <strong style={{ color: "#c77dff" }}>{squint}%</strong></span>
                </div>
              </div>
            ))}
          </div>

          {/* Mouth summary */}
          <div style={{ background: "#020617", border: "1px solid #1e293b", borderRadius: 12, padding: 14 }}>
            <div style={{ fontSize: 10, fontWeight: 700, color: "#475569", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 10 }}>
              👄 Mouth & Jaw
            </div>
            {[
              { label: "Smile Level", value: smileScore, color: "#f9c74f" },
              { label: "Jaw Openness", value: jawPct, color: "#48cae4" },
              { label: "Frown Level", value: Math.round(((blendMap["mouthFrownLeft"] ?? 0) + (blendMap["mouthFrownRight"] ?? 0)) / 2 * 100), color: "#577590" },
              { label: "Pucker", value: Math.round((blendMap["mouthPucker"] ?? 0) * 100), color: "#f8961e" },
              { label: "Lip Roll (Lower)", value: Math.round((blendMap["mouthRollLower"] ?? 0) * 100), color: "#c77dff" },
              { label: "Mouth Left Shift", value: Math.round((blendMap["mouthLeft"] ?? 0) * 100), color: "#90be6d" },
            ].map(({ label, value, color }) => (
              <div key={label} style={{ marginBottom: 5 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "#94a3b8", marginBottom: 1 }}>
                  <span>{label}</span>
                  <span style={{ color: value > 30 ? color : "#475569", fontWeight: 600 }}>{value}%</span>
                </div>
                <div style={{ height: 4, background: "#1e293b", borderRadius: 2, overflow: "hidden" }}>
                  <div style={{ height: "100%", width: `${value}%`, background: value > 30 ? color : "#334155", borderRadius: 2 }} />
                </div>
              </div>
            ))}
          </div>

          {/* Brow & Face Tension */}
          <div style={{ background: "#020617", border: "1px solid #1e293b", borderRadius: 12, padding: 14 }}>
            <div style={{ fontSize: 10, fontWeight: 700, color: "#475569", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 10 }}>
              〰️ Brows & Tension
            </div>
            {[
              { label: "Brow Tension", value: browTension, color: "#e63946" },
              { label: "Inner Brow Up", value: Math.round((blendMap["browInnerUp"] ?? 0) * 100), color: "#f9c74f" },
              { label: "Outer Brow Up L", value: Math.round((blendMap["browOuterUpLeft"] ?? 0) * 100), color: "#c77dff" },
              { label: "Outer Brow Up R", value: Math.round((blendMap["browOuterUpRight"] ?? 0) * 100), color: "#c77dff" },
              { label: "Nose Sneer L", value: Math.round((blendMap["noseSneerLeft"] ?? 0) * 100), color: "#f8961e" },
              { label: "Nose Sneer R", value: Math.round((blendMap["noseSneerRight"] ?? 0) * 100), color: "#f8961e" },
              { label: "Cheek Puff", value: Math.round((blendMap["cheekPuff"] ?? 0) * 100), color: "#90be6d" },
            ].map(({ label, value, color }) => (
              <div key={label} style={{ marginBottom: 5 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "#94a3b8", marginBottom: 1 }}>
                  <span>{label}</span>
                  <span style={{ color: value > 20 ? color : "#475569", fontWeight: 600 }}>{value}%</span>
                </div>
                <div style={{ height: 4, background: "#1e293b", borderRadius: 2, overflow: "hidden" }}>
                  <div style={{ height: "100%", width: `${value}%`, background: value > 20 ? color : "#334155", borderRadius: 2 }} />
                </div>
              </div>
            ))}
          </div>

          {/* Symmetry & overall score */}
          <div style={{ background: "#020617", border: "1px solid #1e293b", borderRadius: 12, padding: 14 }}>
            <div style={{ fontSize: 10, fontWeight: 700, color: "#475569", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 10 }}>
              ⚖️ Face Symmetry & Score
            </div>
            <div style={{ textAlign: "center", marginBottom: 12 }}>
              <div style={{
                fontSize: 42, fontWeight: 900,
                color: symmetry > 80 ? "#90be6d" : symmetry > 50 ? "#f9c74f" : "#e63946",
              }}>
                {symmetry.toFixed(0)}%
              </div>
              <div style={{ fontSize: 11, color: "#64748b" }}>
                {symmetry > 80 ? "Highly Symmetric" : symmetry > 60 ? "Mostly Symmetric" : symmetry > 40 ? "Slightly Asymmetric" : "Asymmetric Expression"}
              </div>
            </div>
            <div style={{ height: 8, background: "#1e293b", borderRadius: 4, overflow: "hidden" }}>
              <div style={{
                height: "100%", borderRadius: 4,
                width: `${symmetry}%`,
                background: symmetry > 80 ? "#90be6d" : symmetry > 50 ? "#f9c74f" : "#e63946",
              }} />
            </div>
          </div>
          

          {/* All active blendshapes */}
          <div style={{ gridColumn: "1 / -1", background: "#020617", border: "1px solid #1e293b", borderRadius: 12, padding: 14 }}>
            <div style={{ fontSize: 10, fontWeight: 700, color: "#475569", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 10 }}>
              📊 All Active Blendshapes ({activeBlend.length} active)
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill,minmax(180px,1fr))", gap: 4 }}>
              {activeBlend.map(([k, v]) => (
                <div key={k} style={{ background: "#0f172a", borderRadius: 6, padding: "5px 8px" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 9, marginBottom: 2 }}>
                    <span style={{ color: "#94a3b8", maxWidth: 110, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{k}</span>
                    <span style={{ color: v > 0.5 ? "#f9c74f" : "#4cc9f0", fontWeight: 700 }}>{Math.round(v * 100)}%</span>
                  </div>
                  <div style={{ height: 3, background: "#1e293b", borderRadius: 2 }}>
                    <div style={{ height: "100%", width: `${v * 100}%`, background: v > 0.5 ? "#f9c74f" : "#4cc9f0", borderRadius: 2 }} />
                  </div>
                </div>
              ))}
              {activeBlend.length === 0 && (
                <div style={{ color: "#475569", fontSize: 11, padding: 8 }}>No significant blendshapes detected.</div>
              )}
            </div>
          </div>

          {/* Personality / Summary */}
          <div style={{ gridColumn: "1 / -1", background: "linear-gradient(135deg,#0f1f3d,#0f172a)", border: "1px solid #1e3a5f", borderRadius: 12, padding: 16 }}>
            <div style={{ fontSize: 10, fontWeight: 700, color: "#4cc9f0", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 10 }}>
              🤖 AI Summary
            </div>
            <div style={{ fontSize: 12, color: "#cbd5e1", lineHeight: 1.7 }}>
              At the moment of capture, your face is <strong style={{ color: "#e2e8f0" }}>{yawDir.toLowerCase()}</strong> and <strong style={{ color: "#e2e8f0" }}>{pitchDir.toLowerCase()}</strong>.
              Your primary expression is <strong style={{ color: topEmo.color }}>{topEmo.label}</strong>
              {emotions.length > 1 ? `, with hints of ${emotions.slice(1, 3).map(e => e.label).join(" and ")}.` : "."}
              {" "}Your left eye is <strong style={{ color: "#0ea5e9" }}>{eyeStateL.toLowerCase()}</strong> and right eye is <strong style={{ color: "#0ea5e9" }}>{eyeStateR.toLowerCase()}</strong>.
              {smileScore > 30 ? ` You're smiling at ${smileScore}% intensity.` : jawPct > 20 ? ` Your jaw is open at ${jawPct}%.` : " Your mouth is mostly relaxed."}
              {" "}Face symmetry is <strong style={{ color: symmetry > 70 ? "#90be6d" : "#f9c74f" }}>{symmetry.toFixed(0)}%</strong>
              {browTension > 20 ? ` with noticeable brow tension (${browTension}%).` : " with relaxed brows."}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// ─── Main ─────────────────────────────────────────────────────────────────────
export default function AdvancedFaceDetector() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const snapCanvasRef = useRef(null);
  const landmarkerRef = useRef(null);
  const animRef = useRef(null);

  const [ready, setReady] = useState(false);
  const [faceDetected, setFaceDetected] = useState(false);
  const [blendMap, setBlendMap] = useState({});
  const [emotions, setEmotions] = useState([]);
  const [landmarks, setLandmarks] = useState(null);
  const [status, setStatus] = useState("Initializing…");
  const [fps, tickFPS] = useFPS();
  const [camSize, setCamSize] = useState("normal"); // "mini" | "normal" | "max"
  const [snapshot, setSnapshot] = useState(null);
  const [flash, setFlash] = useState(false);

  // live refs for snapshot (avoid stale closure)
  const liveRef = useRef({ blendMap: {}, emotions: [], landmarks: null, fps: 0 });
  useEffect(() => { liveRef.current = { blendMap, emotions, landmarks, fps }; }, [blendMap, emotions, landmarks, fps]);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        setStatus("Starting camera…");
        const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" } });
        if (!active) return;
        videoRef.current.srcObject = stream;
        await new Promise(r => (videoRef.current.onloadedmetadata = r));
        videoRef.current.play();

        setStatus("Loading AI model…");
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
        );
        if (!active) return;

        landmarkerRef.current = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
          },
          runningMode: "VIDEO",
          numFaces: 1,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
        });

        setStatus("Ready");
        setReady(true);

        const detect = () => {
          if (!active) return;
          if (!videoRef.current || !landmarkerRef.current) {
            animRef.current = requestAnimationFrame(detect);
            return;
          }

          const result = landmarkerRef.current.detectForVideo(videoRef.current, performance.now());
          tickFPS();

          if (result.faceBlendshapes?.length > 0) {
            const cats = result.faceBlendshapes[0].categories;
            const map = buildBlendMap(cats);
            const lms = result.faceLandmarks?.[0] ?? null;
            setBlendMap(map);
            setEmotions(classifyEmotions(map));
            setLandmarks(lms);
            setFaceDetected(true);
            drawOverlay(lms);
          } else {
            setFaceDetected(false);
            setBlendMap({});
            setEmotions([]);
            setLandmarks(null);
            clearCanvas();
          }

          animRef.current = requestAnimationFrame(detect);
        };
        detect();
      } catch (e) {
        setStatus("Error: " + e.message);
      }
    })();

    return () => {
      active = false;
      cancelAnimationFrame(animRef.current);
      videoRef.current?.srcObject?.getTracks().forEach(t => t.stop());
    };
  }, []);

  const drawOverlay = (lms) => {
    const canvas = canvasRef.current;
    if (!canvas || !lms) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "rgba(0,212,255,0.55)";
    lms.forEach(p => {
      ctx.beginPath();
      ctx.arc(p.x * canvas.width, p.y * canvas.height, 1.2, 0, Math.PI * 2);
      ctx.fill();
    });
  };

  const clearCanvas = () => {
    const c = canvasRef.current;
    if (c) c.getContext("2d").clearRect(0, 0, c.width, c.height);
  };

  // Camera dimension configs
  const sizeCfg = {
    mini:   { w: 200, h: 150 },
    normal: { w: 320, h: 240 },
    max:    { w: 640, h: 480 },
  };
  const { w: VW, h: VH } = sizeCfg[camSize];

  // Capture snapshot
  const captureSnapshot = () => {
    const video = videoRef.current;
    if (!video || !faceDetected) return;
    const sc = snapCanvasRef.current;
    sc.width = video.videoWidth || 640;
    sc.height = video.videoHeight || 480;
    const ctx = sc.getContext("2d");
    // draw mirrored
    ctx.save();
    ctx.translate(sc.width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, sc.width, sc.height);
    ctx.restore();

    // draw landmark dots on snapshot
    const { landmarks: lms } = liveRef.current;
    if (lms) {
      ctx.fillStyle = "rgba(0,212,255,0.7)";
      lms.forEach(p => {
        ctx.beginPath();
        ctx.arc(p.x * sc.width, p.y * sc.height, 2, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    const imageData = sc.toDataURL("image/png");
    const { blendMap: bm, emotions: em, landmarks: lm, fps: f } = liveRef.current;
    setSnapshot({ imageData, blendMap: { ...bm }, emotions: [...em], landmarks: lm, fps: f, timestamp: Date.now() });
    setFlash(true);
    setTimeout(() => setFlash(false), 400);
  };

  const topEmotion = emotions[0] ?? { label: faceDetected ? "😐 Neutral" : "No Face", color: "#64748b" };
  const symmetry = computeSymmetry(blendMap);
  const pose = computeHeadPose(landmarks);

  const cycleCamSize = () => setCamSize(s => s === "mini" ? "normal" : s === "normal" ? "max" : "mini");
  const camLabel = camSize === "mini" ? "🔲 Expand" : camSize === "normal" ? "⛶ Maximize" : "🗗 Minimize";

  return (
    <div style={{
      display: "flex", gap: 14, padding: 14,
      background: "#030712", minHeight: "100vh",
      fontFamily: "'Inter','Segoe UI',sans-serif",
      color: "#e2e8f0", boxSizing: "border-box",
    }}>
      {/* hidden snap canvas */}
      <canvas ref={snapCanvasRef} style={{ display: "none" }} />

      {/* ── Left Column ── */}
      <div style={{ display: "flex", flexDirection: "column", gap: 10, width: VW + 2 }}>
        {/* Video Box */}
        <div style={{
          position: "relative", borderRadius: 14, overflow: "hidden",
          background: "#0f172a", width: VW, height: VH,
          boxShadow: faceDetected ? "0 0 24px rgba(0,212,255,0.2)" : "none",
          transition: "all 0.3s ease",
          flexShrink: 0,
        }}>
          {/* Flash overlay */}
          {flash && (
            <div style={{
              position: "absolute", inset: 0, background: "white",
              opacity: 0.7, zIndex: 10, borderRadius: 14,
              animation: "none", pointerEvents: "none",
            }} />
          )}
          <video
            ref={videoRef} autoPlay muted playsInline
            width={VW} height={VH}
            style={{ display: "block", width: VW, height: VH, objectFit: "cover", transform: "scaleX(-1)" }}
          />
          <canvas
            ref={canvasRef}
            width={VW} height={VH}
            style={{ position: "absolute", top: 0, left: 0, width: VW, height: VH, transform: "scaleX(-1)", pointerEvents: "none" }}
          />

          {/* Face status pill */}
          <div style={{
            position: "absolute", top: 8, left: 8,
            background: "rgba(3,7,18,0.8)", borderRadius: 20, padding: "3px 10px",
            fontSize: 10, color: faceDetected ? "#90be6d" : "#e63946",
            display: "flex", alignItems: "center", gap: 5, backdropFilter: "blur(4px)",
          }}>
            <div style={{
              width: 6, height: 6, borderRadius: "50%",
              background: faceDetected ? "#90be6d" : "#e63946",
              boxShadow: `0 0 5px ${faceDetected ? "#90be6d" : "#e63946"}`,
            }} />
            {faceDetected ? "FACE" : "NO FACE"}
          </div>

          {/* FPS */}
          <div style={{
            position: "absolute", top: 8, right: 8,
            background: "rgba(3,7,18,0.8)", borderRadius: 20, padding: "3px 10px",
            fontSize: 10, color: "#4cc9f0", backdropFilter: "blur(4px)",
          }}>
            {fps} FPS
          </div>

          {/* Emotion pill bottom */}
          {faceDetected && (
            <div style={{
              position: "absolute", bottom: 8, left: "50%", transform: "translateX(-50%)",
              background: topEmotion.color + "cc", borderRadius: 20, padding: "3px 12px",
              fontSize: 12, fontWeight: 700, color: "#030712", whiteSpace: "nowrap",
              boxShadow: `0 2px 12px ${topEmotion.color}66`,
            }}>
              {topEmotion.label}
            </div>
          )}
        </div>

        {/* Camera controls */}
        <div style={{ display: "flex", gap: 8 }}>
          <button onClick={cycleCamSize} style={{
            flex: 1, padding: "8px 0", borderRadius: 10, border: "1px solid #1e293b",
            background: "#0f172a", color: "#94a3b8", cursor: "pointer", fontSize: 11, fontWeight: 600,
          }}>
            {camLabel}
          </button>
          <button
            onClick={captureSnapshot}
            disabled={!faceDetected}
            style={{
              flex: 2, padding: "8px 0", borderRadius: 10,
              border: faceDetected ? "1px solid #4cc9f044" : "1px solid #1e293b",
              background: faceDetected
                ? "linear-gradient(135deg,#0ea5e9,#6366f1)"
                : "#0f172a",
              color: faceDetected ? "#fff" : "#334155",
              cursor: faceDetected ? "pointer" : "not-allowed",
              fontSize: 12, fontWeight: 700,
              boxShadow: faceDetected ? "0 0 16px rgba(99,102,241,0.4)" : "none",
              transition: "all 0.2s",
            }}
          >
            📸 Capture Face Report
          </button>
        </div>

        {/* Primary emotion card */}
        <div style={{
          background: "#0f172a", border: `1px solid ${topEmotion.color}33`,
          borderRadius: 12, padding: "10px 14px", textAlign: "center",
          boxShadow: `0 0 20px ${topEmotion.color}11`,
        }}>
          <div style={{ fontSize: 32, lineHeight: 1.2 }}>{topEmotion.label.split(" ")[0]}</div>
          <div style={{ fontSize: 13, fontWeight: 700, color: topEmotion.color, marginTop: 3 }}>
            {topEmotion.label.replace(/^\S+\s/, "")}
          </div>
        </div>

        {/* Active expressions */}
        {faceDetected && emotions.length > 0 && (
          <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: "8px 10px" }}>
            <div style={{ fontSize: 10, color: "#475569", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 6 }}>
              Active
            </div>
            <div>{emotions.slice(0, 6).map(e => <EmotionBadge key={e.label} label={e.label} color={e.color} />)}</div>
          </div>
        )}

        {/* Quick stats row */}
        {faceDetected && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
            {[
              { label: "Symmetry", value: `${symmetry.toFixed(0)}%`, color: symmetry > 70 ? "#90be6d" : "#f9c74f" },
              { label: "Yaw", value: `${pose.yaw}°`, color: "#4cc9f0" },
              { label: "Pitch", value: `${pose.pitch}°`, color: "#c77dff" },
              { label: "Smile", value: `${Math.round(((blendMap["mouthSmileLeft"] ?? 0) + (blendMap["mouthSmileRight"] ?? 0)) / 2 * 100)}%`, color: "#f9c74f" },
            ].map(({ label, value, color }) => (
              <div key={label} style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, padding: "6px 8px", textAlign: "center" }}>
                <div style={{ fontSize: 9, color: "#475569", textTransform: "uppercase" }}>{label}</div>
                <div style={{ fontSize: 15, fontWeight: 800, color, marginTop: 1 }}>{value}</div>
              </div>
            ))}
          </div>
        )}

        {!ready && (
          <div style={{ textAlign: "center", fontSize: 11, color: "#475569", padding: "8px 0" }}>{status}</div>
        )}
      </div>

      {/* ── Right Column: Blendshape panels ── */}
      <div style={{ flex: 1, overflowY: "auto", maxHeight: "100vh" }}>
        {faceDetected ? (
          <>
            <Panel title="Eyes" icon="👁️">
              <EyeStatus blendMap={blendMap} />
              <div style={{ marginTop: 8 }}>
                {EXPRESSION_GROUPS.eyes.map(({ key, label }) => (
                  <MiniBar key={key} label={label} value={blendMap[key] ?? 0} color="#0ea5e9" />
                ))}
              </div>
            </Panel>
            <Panel title="Eyebrows" icon="〰️">
              {EXPRESSION_GROUPS.brows.map(({ key, label }) => (
                <MiniBar key={key} label={label} value={blendMap[key] ?? 0} color="#c77dff" />
              ))}
            </Panel>
            <Panel title="Nose" icon="👃">
              {EXPRESSION_GROUPS.nose.map(({ key, label }) => (
                <MiniBar key={key} label={label} value={blendMap[key] ?? 0} color="#f8961e" />
              ))}
            </Panel>
            <Panel title="Cheeks" icon="🫦">
              {EXPRESSION_GROUPS.cheeks.map(({ key, label }) => (
                <MiniBar key={key} label={label} value={blendMap[key] ?? 0} color="#f9c74f" />
              ))}
            </Panel>
            <Panel title="Mouth & Jaw" icon="👄">
              {EXPRESSION_GROUPS.mouth.map(({ key, label }) => (
                <MiniBar key={key} label={label} value={blendMap[key] ?? 0} color="#f9c74f" />
              ))}
            </Panel>
            <Panel title="Tongue" icon="👅">
              {EXPRESSION_GROUPS.tongue.map(({ key, label }) => (
                <MiniBar key={key} label={label} value={blendMap[key] ?? 0} color="#90be6d" />
              ))}
            </Panel>
          </>
        ) : (
          <div style={{
            display: "flex", flexDirection: "column", alignItems: "center",
            justifyContent: "center", height: 300, color: "#334155", fontSize: 14, gap: 12,
          }}>
            <div style={{ fontSize: 48 }}>🎭</div>
            <div>{ready ? "Look at the camera to begin" : status}</div>
          </div>
        )}
      </div>

      {/* Snapshot Modal */}
      {snapshot && <SnapshotModal snap={snapshot} onClose={() => setSnapshot(null)} />}
    </div>
  );
}