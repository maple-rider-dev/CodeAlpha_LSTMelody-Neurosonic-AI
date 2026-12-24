import { useEffect, useRef, useState } from "react";
import type { WaveformData } from "../api/types";

export function Waveform({ data, position, onSeek }: {
  data: WaveformData; position: number; onSeek?: (t: number) => void;
}) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(800);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(200, e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const height = 84;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(width * dpr);
    c.height = Math.round(height * dpr);
    const g = c.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, width, height);
    const n = data.min.length;
    if (!n) return;
    const peak = Math.max(1e-3, data.peak);
    const mid = height / 2;
    const playedX = (position / Math.max(data.duration_s, 1e-3)) * width;
    const barW = width / n;
    for (let i = 0; i < n; i++) {
      const x = i * barW;
      const top = mid - (data.max[i] / peak) * (mid - 4);
      const bot = mid - (data.min[i] / peak) * (mid - 4);
      g.fillStyle = x < playedX ? "#22d3ee" : "rgba(167,139,250,0.45)";
      g.fillRect(x, top, Math.max(1, barW - (barW > 2 ? 0.5 : 0)), Math.max(1, bot - top));
    }
    g.fillStyle = "rgba(255,255,255,0.06)";
    g.fillRect(0, mid, width, 1);
  }, [data, width, position]);

  return (
    <div className="wave" ref={wrap}>
      <canvas
        ref={canvas}
        role="img"
        aria-label={`Waveform, ${data.duration_s.toFixed(1)} seconds, peak ${data.peak.toFixed(2)}`}
        onClick={(e) => {
          if (!onSeek) return;
          const r = canvas.current!.getBoundingClientRect();
          onSeek(((e.clientX - r.left) / r.width) * data.duration_s);
        }}
      />
    </div>
  );
}
