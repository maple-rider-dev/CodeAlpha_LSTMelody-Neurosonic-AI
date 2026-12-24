import { useMemo, useState } from "react";
import type { Navigate } from "../App";
import { api } from "../api/client";
import { IconDownload, IconLoader, IconRefresh, IconTrash, IconWave } from "../components/Icons";
import { Alert, Empty, Panel, ValidBadge } from "../components/ui";
import { fmtDate, fmtInt, fmtNum, fmtTime } from "../lib/format";
import { useAsync } from "../lib/hooks";

type Filter = "all" | "valid" | "invalid" | "audio";

export default function History({ navigate }: { navigate: Navigate }) {
  const gens = useAsync(() => api.generations(1000), []);
  const health = useAsync(api.health, []);
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const renderOk = health.data?.render.available ?? false;

  const rows = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return (gens.data?.generations ?? []).filter((g) => {
      if (filter === "valid" && !g.validity.valid) return false;
      if (filter === "invalid" && g.validity.valid) return false;
      if (filter === "audio" && !g.has_audio) return false;
      if (!needle) return true;
      return [g.label, g.generation_id, g.model.run_id].some((s) => s?.toLowerCase().includes(needle));
    });
  }, [gens.data, q, filter]);

  const act = async (id: string, fn: () => Promise<unknown>) => {
    setBusy(id);
    setError(null);
    try { await fn(); gens.reload(); } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(null); }
  };

  return (
    <div className="fade-in">
      <div className="page-head">
        <div>
          <h1>History</h1>
          <p>Every generation is stored with its model, checkpoint, seed, settings and evaluation metrics.</p>
        </div>
        <button className="btn" onClick={gens.reload}><IconRefresh />Refresh</button>
      </div>

      <div className="row" style={{ marginBottom: 14 }}>
        <input className="input" style={{ maxWidth: 320 }} placeholder="Search label, id or run…" value={q}
               onChange={(e) => setQ(e.target.value)} aria-label="Search generations" />
        <div className="seg" role="group" aria-label="Filter">
          {(["all", "valid", "invalid", "audio"] as Filter[]).map((f) => (
            <button key={f} aria-pressed={filter === f} onClick={() => setFilter(f)}>{f === "audio" ? "has WAV" : f}</button>
          ))}
        </div>
        <span className="faint" style={{ fontSize: 12.5 }}>{rows.length} of {gens.data?.generations.length ?? 0}</span>
      </div>

      {(error || gens.error) && <div style={{ marginBottom: 12 }}><Alert kind="bad">{error ?? gens.error}</Alert></div>}

      <Panel>
        {rows.length ? (
          <div className={`table-wrap ${gens.loading ? "stale" : ""}`}>
            <table className="data">
              <thead>
                <tr>
                  <th>Created</th><th>Label</th><th>Model</th><th className="num">Temp / top-p</th>
                  <th className="num">Seed</th><th className="num">Notes</th><th className="num">Length</th>
                  <th className="num">Rep. 4-gram</th><th>Check</th><th style={{ textAlign: "right" }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((g) => (
                  <tr key={g.generation_id}>
                    <td>{fmtDate(g.created)}</td>
                    <td><button className="btn btn-ghost btn-sm" onClick={() => navigate("studio", g.generation_id)}>
                      {g.label ?? g.generation_id.slice(0, 8)}</button></td>
                    <td className="mono">{g.model.model_type} · {g.model.checkpoint}@{fmtInt(g.model.step)}</td>
                    <td className="num">{fmtNum(g.request.temperature, 2)} / {fmtNum(g.request.top_p, 2)}</td>
                    <td className="num">{g.seed_effective}</td>
                    <td className="num">{fmtInt(g.features.n_notes)}</td>
                    <td className="num">{fmtTime(g.features.duration_s ?? 0)}</td>
                    <td className="num">{fmtNum(g.features.repetition_4gram, 3)}</td>
                    <td><ValidBadge valid={g.validity.valid} reasons={g.validity.reasons} /></td>
                    <td>
                      <div className="row" style={{ justifyContent: "flex-end", flexWrap: "nowrap" }}>
                        <a className="btn btn-sm" href={api.midiUrl(g.generation_id)} download aria-label="Download MIDI"><IconDownload />MIDI</a>
                        {g.has_audio ? (
                          <a className="btn btn-sm" href={api.wavUrl(g.generation_id)} download aria-label="Download WAV"><IconDownload />WAV</a>
                        ) : (
                          <button className="btn btn-sm" disabled={!renderOk || busy === g.generation_id}
                                  title={renderOk ? "Render with FluidSynth" : "FluidSynth/SoundFont not configured"}
                                  onClick={() => act(g.generation_id, () => api.render(g.generation_id))}>
                            {busy === g.generation_id ? <IconLoader /> : <IconWave />}Render
                          </button>
                        )}
                        <button className="btn btn-sm btn-danger btn-icon" aria-label="Delete" disabled={busy === g.generation_id}
                                onClick={() => confirm("Delete this generation and its files?") &&
                                  act(g.generation_id, () => api.deleteGeneration(g.generation_id))}><IconTrash /></button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <Empty>{gens.loading ? "Loading…" : "No generations match."}</Empty>}
      </Panel>
    </div>
  );
}
