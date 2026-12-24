import { useState } from "react";
import type { Navigate } from "../App";
import { api } from "../api/client";
import { IconLoader, IconRefresh } from "../components/Icons";
import { Alert, Empty, Panel, StateBadge } from "../components/ui";
import { fmtCompact, fmtInt, fmtNum } from "../lib/format";
import { useAsync } from "../lib/hooks";

export default function Models({ navigate }: { navigate: Navigate }) {
  const models = useAsync(api.models, []);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const active = models.data?.active;

  const act = async (key: string, fn: () => Promise<unknown>) => {
    setBusy(key);
    setError(null);
    try { await fn(); models.reload(); } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(null); }
  };

  return (
    <div className="fade-in">
      <div className="page-head">
        <div>
          <h1>Models</h1>
          <p>Checkpoints produced by local training runs. Loading one makes it the model used by the Studio.</p>
        </div>
        <button className="btn" onClick={models.reload}><IconRefresh />Refresh</button>
      </div>
      {(error || models.error) && <div style={{ marginBottom: 12 }}><Alert kind="bad">{error ?? models.error}</Alert></div>}

      <div className="grid cols-2">
        <Panel title="Active model" actions={active && (
          <>
            <button className="btn btn-sm btn-primary" onClick={() => navigate("studio")}>Open studio</button>
            <button className="btn btn-sm" disabled={!!busy} onClick={() => act("unload", api.unloadModel)}>Unload</button>
          </>
        )}>
          {active ? (
            <dl className="kv">
              <dt>Run</dt><dd>{active.run_id}</dd>
              <dt>Checkpoint</dt><dd>{active.checkpoint} · epoch {active.epoch} · step {fmtInt(active.step)}</dd>
              <dt>Type</dt><dd>{active.model_type}</dd>
              <dt>Parameters</dt><dd>{fmtInt(active.parameters)} ({fmtCompact(active.parameters)})</dd>
              <dt>Best val loss</dt><dd>{fmtNum(active.best_val_loss, 4)}</dd>
              <dt>Context (train)</dt><dd>{active.seq_len} tokens</dd>
              <dt>Device</dt><dd>{active.device}</dd>
              <dt>Architecture</dt><dd>{JSON.stringify(active.model_params)}</dd>
              <dt>Tokenizer</dt><dd>{String(active.tokenizer.type)} · vocab {active.vocab_size} · beat_res {JSON.stringify(active.tokenizer.beat_res)}</dd>
            </dl>
          ) : <Empty>No model loaded.</Empty>}
        </Panel>

        <Panel title="Available checkpoints">
          {models.data?.runs.length ? (
            <div className="table-wrap">
              <table className="data">
                <thead><tr><th>Run</th><th>State</th><th className="num">Params</th><th className="num">Best val</th><th style={{ textAlign: "right" }}>Load</th></tr></thead>
                <tbody>
                  {models.data.runs.map((r) => (
                    <tr key={r.run_id} aria-selected={active?.run_id === r.run_id}>
                      <td className="mono">
                        <button className="btn btn-ghost btn-sm" onClick={() => navigate("training", r.run_id)}>{r.run_id}</button>
                      </td>
                      <td><StateBadge state={r.state} /></td>
                      <td className="num">{fmtCompact(r.parameters)}</td>
                      <td className="num">{fmtNum(r.best_val_loss, 4)}</td>
                      <td>
                        <div className="row" style={{ justifyContent: "flex-end", flexWrap: "nowrap" }}>
                          {(["best", "last"] as const).map((c) => (
                            <button key={c} className="btn btn-sm" disabled={!r.checkpoints[c] || !!busy}
                                    title={r.checkpoints[c] ? `Load ${c}.pt` : `no ${c}.pt`}
                                    onClick={() => act(`${r.run_id}:${c}`, () => api.loadModel(r.run_id, c))}>
                              {busy === `${r.run_id}:${c}` ? <IconLoader /> : null}{c}
                            </button>
                          ))}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : <Empty>{models.loading ? "Loading…" : "No checkpoints yet."}</Empty>}
        </Panel>
      </div>
    </div>
  );
}
