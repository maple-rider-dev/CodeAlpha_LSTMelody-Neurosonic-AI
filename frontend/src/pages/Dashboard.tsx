import type { Navigate } from "../App";
import { api } from "../api/client";
import { IconSpark, IconTraining } from "../components/Icons";
import { Alert, Empty, Panel, StateBadge, Tile, ValidBadge } from "../components/ui";
import { fmtCompact, fmtDate, fmtInt, fmtNum, fmtTime } from "../lib/format";
import { useAsync } from "../lib/hooks";

export default function Dashboard({ navigate }: { navigate: Navigate }) {
  const health = useAsync(api.health, [], 3000);
  const models = useAsync(api.models, [], 10000);
  const runs = useAsync(api.runs, [], 10000);
  const gens = useAsync(() => api.generations(6), [], 10000);
  const h = health.data;
  const active = models.data?.active;

  return (
    <div className="fade-in">
      <div className="page-head">
        <div>
          <h1>Dashboard</h1>
          <p>Local GPU status, active model, recent training runs and generations.</p>
        </div>
        <div className="row">
          <button className="btn" onClick={() => navigate("training")}><IconTraining />Training runs</button>
          <button className="btn btn-primary" onClick={() => navigate("studio")}><IconSpark />New generation</button>
        </div>
      </div>

      {health.error && <Alert kind="bad">{health.error}</Alert>}

      <div className="grid cols-4" style={{ marginTop: 16 }}>
        <Tile label="GPU" value={h?.device?.replace("NVIDIA GeForce ", "") ?? (h ? "none" : "…")}
              note={h ? (h.cuda_available ? "CUDA available" : "CUDA not available") : undefined} />
        <Tile label="GPU utilization" value={h?.gpu.gpu_util_pct != null ? `${h.gpu.gpu_util_pct}%` : "—"}
              note={h?.gpu.gpu_power_w != null ? `${fmtNum(h.gpu.gpu_power_w, 0)} W · ${fmtInt(h.gpu.gpu_mem_used_mib)} MiB used (all processes)` : "live, every 3 s"} />
        <Tile label="Active model" value={active ? active.model_type.toUpperCase() : "None"}
              note={active ? `${fmtCompact(active.parameters)} params · step ${fmtInt(active.step)}` :
                <button className="btn btn-sm" onClick={() => navigate("models")}>Load a model</button>} />
        <Tile label="Audio rendering" value={h ? (h.render.available ? "Ready" : "Unavailable") : "…"}
              note={h ? (h.render.available ? "FluidSynth + SoundFont" : "Configure FluidSynth/SoundFont in .env") : undefined} />
      </div>

      <div className="grid cols-2" style={{ marginTop: 16 }}>
        <Panel title="Recent training runs" actions={<button className="btn btn-sm btn-ghost" onClick={() => navigate("training")}>All runs</button>}>
          {runs.data?.runs.length ? (
            <div className="table-wrap">
              <table className="data">
                <thead><tr><th>Run</th><th>State</th><th className="num">Epoch</th><th className="num">Best val loss</th></tr></thead>
                <tbody>
                  {runs.data.runs.slice(0, 6).map((r) => (
                    <tr key={r.run_id} className="selectable" onClick={() => navigate("training", r.run_id)}>
                      <td className="mono">{r.run_id}</td>
                      <td><StateBadge state={r.state} /></td>
                      <td className="num">{r.epochs_completed}/{r.epochs ?? "—"}</td>
                      <td className="num">{fmtNum(r.best_val_loss, 4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : <Empty>{runs.error ?? "No training runs yet. Start one with scripts/train.py."}</Empty>}
        </Panel>

        <Panel title="Recent generations" actions={<button className="btn btn-sm btn-ghost" onClick={() => navigate("history")}>History</button>}>
          {gens.data?.generations.length ? (
            <div className="table-wrap">
              <table className="data">
                <thead><tr><th>Created</th><th>Label</th><th className="num">Notes</th><th className="num">Length</th><th>Check</th></tr></thead>
                <tbody>
                  {gens.data.generations.map((g) => (
                    <tr key={g.generation_id} className="selectable" onClick={() => navigate("studio", g.generation_id)}>
                      <td>{fmtDate(g.created)}</td>
                      <td>{g.label ?? <span className="faint">{g.generation_id.slice(0, 8)}</span>}</td>
                      <td className="num">{fmtInt(g.features.n_notes)}</td>
                      <td className="num">{fmtTime(g.features.duration_s ?? 0)}</td>
                      <td><ValidBadge valid={g.validity.valid} reasons={g.validity.reasons} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : <Empty>{gens.error ?? "Nothing generated yet."}</Empty>}
        </Panel>
      </div>
    </div>
  );
}
