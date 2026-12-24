import { useEffect, useMemo, useRef, useState } from "react";
import type { NoteTuple } from "../api/types";
import { fmtTime, isBlackKey, pitchName } from "../lib/format";
import type { TrackStyle } from "../lib/tracks";

const GUTTER = 36;

interface Props {
  notes: NoteTuple[];
  duration: number;
  position?: number;          // playhead seconds
  onSeek?: (t: number) => void;
  height?: number;
  markerTime?: number | null; // e.g. end of the prompt
  markerLabel?: string;
  styles?: Map<number, TrackStyle> | null;   // per-track colours (multi-track pieces)
}

export function PianoRoll({ notes, duration, position = 0, onSeek, height = 300, markerTime, markerLabel, styles }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(800);
  const [hover, setHover] = useState<{ x: number; y: number; n: NoteTuple } | null>(null);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(200, e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const [lo, hi] = useMemo(() => {
    if (!notes.length) return [48, 84];
    let a = 127, b = 0;
    for (const n of notes) { a = Math.min(a, n[2]); b = Math.max(b, n[2]); }
    a -= 2; b += 2;
    if (b - a < 24) { const c = (a + b) / 2; a = c - 12; b = c + 12; }
    return [Math.max(0, Math.floor(a)), Math.min(127, Math.ceil(b))];
  }, [notes]);

  const dur = Math.max(duration, 1e-3);
  const plotW = width - GUTTER;
  const rowH = height / (hi - lo + 1);
  const xOf = (t: number) => GUTTER + (t / dur) * plotW;
  const yOf = (p: number) => (hi - p) * rowH;

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(width * dpr);
    c.height = Math.round(height * dpr);
    const g = c.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, width, height);

    // key lanes
    for (let p = lo; p <= hi; p++) {
      if (isBlackKey(p)) { g.fillStyle = "rgba(255,255,255,0.025)"; g.fillRect(GUTTER, yOf(p), plotW, rowH); }
      if (p % 12 === 0) {
        g.fillStyle = "#262632"; g.fillRect(GUTTER, yOf(p) + rowH - 0.5, plotW, 1);
        g.fillStyle = "#6e6e80"; g.font = "10px 'Cascadia Code', ui-monospace, monospace";
        g.textBaseline = "middle"; g.fillText(pitchName(p), 4, yOf(p) + rowH / 2);
      }
    }
    // keyboard gutter
    g.fillStyle = "#101017"; g.fillRect(0, 0, GUTTER - 6, height);
    for (let p = lo; p <= hi; p++) {
      g.fillStyle = isBlackKey(p) ? "#1a1a24" : "#2a2a36";
      g.fillRect(GUTTER - 6, yOf(p) + 0.5, 5, Math.max(1, rowH - 1));
    }
    // seconds grid
    const step = dur > 240 ? 30 : dur > 60 ? 10 : dur > 20 ? 5 : 1;
    g.fillStyle = "#1c1c26";
    for (let t = step; t < dur; t += step) g.fillRect(Math.round(xOf(t)), 0, 1, height);

    if (markerTime != null && markerTime > 0) {
      g.fillStyle = "rgba(139,92,246,0.06)";
      g.fillRect(GUTTER, 0, xOf(markerTime) - GUTTER, height);
      g.fillStyle = "rgba(167,139,250,0.55)"; g.fillRect(Math.round(xOf(markerTime)), 0, 1, height);
      if (markerLabel) { g.fillStyle = "#a78bfa"; g.font = "10.5px system-ui"; g.textBaseline = "top"; g.fillText(markerLabel, xOf(markerTime) + 5, 5); }
    }

    // notes: opacity carries velocity; sounding notes glow cyan (single track) or brighten (tracks).
    // Drums are outlines so they stay readable where they overlap pitched notes.
    const h = Math.max(1.5, rowH - 1);
    for (const n of notes) {
      const [t, d, p, v, ti] = n;
      if (p < lo || p > hi) continue;
      const x = xOf(t);
      const w = Math.max(1.5, (d / dur) * plotW - 0.5);
      const y = yOf(p) + 0.5;
      const active = position >= t && position < t + d;
      const a = 0.35 + 0.65 * (v / 127);
      const st = styles?.get(ti);
      g.beginPath();
      g.roundRect(x, y, w, h, Math.min(2, h / 2));
      if (!st) {
        g.fillStyle = active ? `rgba(34,211,238,${Math.min(1, a + 0.2)})` : `rgba(167,139,250,${a})`;
        g.fill();
      } else if (st.drum) {
        g.globalAlpha = active ? 1 : 0.4 + 0.5 * (v / 127);
        g.strokeStyle = st.color; g.lineWidth = 1; g.stroke();
        g.globalAlpha = 1;
      } else {
        g.globalAlpha = active ? 1 : a;
        g.fillStyle = st.color; g.fill();
        g.globalAlpha = 1;
      }
    }
    // playhead
    if (position > 0) {
      const x = Math.round(xOf(Math.min(position, dur)));
      g.fillStyle = "#22d3ee"; g.fillRect(x, 0, 1.5, height);
      g.fillStyle = "rgba(34,211,238,0.12)"; g.fillRect(x - 4, 0, 4, height);
    }
  }, [notes, lo, hi, width, height, dur, position, markerTime, markerLabel, styles]); // eslint-disable-line react-hooks/exhaustive-deps

  const onMove = (e: React.MouseEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    const t = ((x - GUTTER) / plotW) * dur;
    const pitch = hi - Math.floor(y / rowH);             // row under the cursor
    const slack = dur * 0.004;                            // make very short notes hoverable
    const hit = notes.find((n) => n[2] === pitch && t >= n[0] - slack && t <= n[0] + n[1] + slack);
    setHover(hit ? { x, y, n: hit } : null);
  };

  return (
    <div className="roll" ref={wrap} style={{ height }}>
      <canvas
        ref={canvas}
        style={{ height }}
        role="img"
        aria-label={`Piano roll: ${notes.length} notes over ${fmtTime(duration)}, pitch ${pitchName(lo)}–${pitchName(hi)}`}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
        onClick={(e) => {
          if (!onSeek) return;
          const r = canvas.current!.getBoundingClientRect();
          onSeek(Math.max(0, Math.min(dur, ((e.clientX - r.left - GUTTER) / plotW) * dur)));
        }}
      />
      {hover && (
        <div className="tooltip" style={{ left: Math.min(hover.x + 12, width - 170), top: Math.max(4, hover.y - 64) }}>
          <div className="t-head">{styles?.get(hover.n[4])?.drum ? `drum ${hover.n[2]}` : `${pitchName(hover.n[2])} · pitch ${hover.n[2]}`}</div>
          {styles?.get(hover.n[4]) && <div className="t-row"><span>track</span><b>{styles.get(hover.n[4])!.label}</b></div>}
          <div className="t-row"><span>onset</span><b>{fmtTime(hover.n[0])}</b></div>
          <div className="t-row"><span>duration</span><b>{hover.n[1].toFixed(3)} s</b></div>
          <div className="t-row"><span>velocity</span><b>{hover.n[3]}</b></div>
        </div>
      )}
    </div>
  );
}
