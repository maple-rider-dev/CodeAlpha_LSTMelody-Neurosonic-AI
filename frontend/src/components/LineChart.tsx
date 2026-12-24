import { useEffect, useMemo, useRef, useState } from "react";
import { extent, linear, nearestIndex, niceTicks } from "../lib/scale";

export interface Series {
  name: string;
  color: string;            // CSS value, e.g. "var(--series-1)"
  points: { x: number; y: number }[];
  markers?: boolean;        // sparse series (e.g. per-epoch validation) get >=8px markers
}

interface Props {
  series: Series[];
  height?: number;
  xLabel: string;
  yLabel: string;
  xFormat?: (v: number) => string;
  yFormat?: (v: number) => string;
  yZero?: boolean;          // include 0 in the y domain (magnitudes)
}

const M = { top: 12, right: 84, bottom: 34, left: 52 };

/** One y-axis only. Two measures with different units belong in two charts. */
export function LineChart({ series, height = 220, xLabel, yLabel, xFormat = String, yFormat = (v) => v.toPrecision(3), yZero }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(600);
  const [hoverX, setHoverX] = useState<number | null>(null);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(260, e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const visible = series.filter((s) => s.points.length);
  const allX = visible.flatMap((s) => s.points.map((p) => p.x));
  const allY = visible.flatMap((s) => s.points.map((p) => p.y));
  const [x0, x1] = extent(allX);
  let [y0, y1] = extent(allY, 0.06);
  if (yZero) y0 = Math.min(0, y0);
  const x = linear([x0, x1], [M.left, width - M.right]);
  const y = linear([y0, y1], [height - M.bottom, M.top]);
  const xt = niceTicks(x0, x1, Math.max(2, Math.floor((width - M.left - M.right) / 90)));
  const yt = niceTicks(y0, y1, 4);

  const paths = useMemo(() => visible.map((s) =>
    s.points.map((p, i) => `${i ? "L" : "M"}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`).join("")),
  [visible, x, y]); // eslint-disable-line react-hooks/exhaustive-deps

  // per-series nearest point to the hovered x
  const hover = hoverX == null ? null : visible.map((s) => {
    const i = nearestIndex(s.points.map((p) => p.x), hoverX);
    return i < 0 ? null : { s, p: s.points[i] };
  }).filter(Boolean) as { s: Series; p: { x: number; y: number } }[];
  const hx = hover?.length ? hover[0].p.x : null;

  // end-of-line direct labels, nudged apart vertically when they would collide
  const ends = visible.map((s) => ({ s, yPx: y(s.points[s.points.length - 1].y) })).sort((a, b) => a.yPx - b.yPx);
  for (let i = 1; i < ends.length; i++) if (ends[i].yPx - ends[i - 1].yPx < 14) ends[i].yPx = ends[i - 1].yPx + 14;

  if (!visible.length) return <div className="empty" style={{ height }}>No data yet</div>;

  return (
    <div className="chart" ref={wrap}>
      {visible.length >= 2 && (
        <div className="legend" style={{ marginBottom: 6 }}>
          {visible.map((s) => <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>)}
        </div>
      )}
      <svg width={width} height={height} role="img" aria-label={`${yLabel} by ${xLabel}`}
           onMouseMove={(e) => {
             const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
             const px = e.clientX - r.left;
             setHoverX(px < M.left || px > width - M.right ? null : x.invert(px));
           }}
           onMouseLeave={() => setHoverX(null)}>
        {yt.map((v) => (
          <g key={`y${v}`}>
            <line x1={M.left} x2={width - M.right} y1={y(v)} y2={y(v)} stroke="var(--grid)" strokeWidth={1} />
            <text className="tick" x={M.left - 8} y={y(v)} textAnchor="end" dominantBaseline="middle">{yFormat(v)}</text>
          </g>
        ))}
        <line x1={M.left} x2={width - M.right} y1={height - M.bottom} y2={height - M.bottom} stroke="var(--axis)" />
        {xt.map((v) => (
          <text key={`x${v}`} className="tick" x={x(v)} y={height - M.bottom + 16} textAnchor="middle">{xFormat(v)}</text>
        ))}
        <text className="axis-title" x={M.left} y={height - 2}>{xLabel}</text>

        {visible.map((s, i) => (
          <g key={s.name}>
            <path d={paths[i]} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
            {s.markers && s.points.map((p) => (
              <circle key={p.x} cx={x(p.x)} cy={y(p.y)} r={4} fill={s.color} stroke="var(--panel)" strokeWidth={2} />
            ))}
          </g>
        ))}
        {visible.length <= 4 && ends.map(({ s, yPx }) => (
          <text key={`l${s.name}`} className="series-label" x={width - M.right + 8} y={yPx} dominantBaseline="middle">{s.name}</text>
        ))}

        {hx != null && hover && (
          <g pointerEvents="none">
            <line x1={x(hx)} x2={x(hx)} y1={M.top} y2={height - M.bottom} stroke="var(--text-3)" strokeWidth={1} />
            {hover.map(({ s, p }) => (
              <circle key={s.name} cx={x(p.x)} cy={y(p.y)} r={4.5} fill={s.color} stroke="var(--panel)" strokeWidth={2} />
            ))}
          </g>
        )}
      </svg>
      {hx != null && hover && (
        <div className="tooltip" style={{ left: Math.min(x(hx) + 12, width - 180), top: M.top }}>
          <div className="t-head">{xLabel} {xFormat(hx)}</div>
          {hover.map(({ s, p }) => (
            <div className="t-row" key={s.name}>
              <span><i style={{ display: "inline-block", width: 8, height: 2, background: s.color, marginRight: 6, verticalAlign: "middle" }} />{s.name}</span>
              <b>{yFormat(p.y)}</b>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/** Chart + table-view twin (every value reachable without hover). */
export function ChartCard({ title, unit, children, rows, columns }: {
  title: string; unit?: string; children: React.ReactNode;
  rows: (string | number)[][]; columns: string[];
}) {
  const [table, setTable] = useState(false);
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <h2 className="panel-title">{title}</h2>
          {unit && <div className="panel-sub">{unit}</div>}
        </div>
        <div className="seg" role="group" aria-label={`${title} view`}>
          <button aria-pressed={!table} onClick={() => setTable(false)}>Chart</button>
          <button aria-pressed={table} onClick={() => setTable(true)}>Table</button>
        </div>
      </div>
      {table ? (
        <div className="table-wrap" style={{ maxHeight: 260, overflowY: "auto" }}>
          <table className="data">
            <thead><tr>{columns.map((c, i) => <th key={c} className={i ? "num" : ""}>{c}</th>)}</tr></thead>
            <tbody>{rows.map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j} className="num">{v}</td>)}</tr>)}</tbody>
          </table>
        </div>
      ) : children}
    </section>
  );
}
