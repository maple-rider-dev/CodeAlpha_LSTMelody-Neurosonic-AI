import { useEffect } from "react";
import type { Navigate } from "../App";
import { api } from "../api/client";
import type { RunDetail } from "../api/types";
import { IconAlert, IconRefresh } from "../components/Icons";
import { ChartCard, LineChart } from "../components/LineChart";
import { Alert, Empty, Panel, StateBadge, Tile } from "../components/ui";
import { fmtCompact, fmtDate, fmtInt, fmtNum } from "../lib/format";
import { useAsync } from "../lib/hooks";

const S1 = "var(--series-1)";
const S2 = "var(--series-2)";

function Charts({ d }: { d: RunDetail }) {
  const steps = d.steps;
  const epochs = d.epochs;
  const stepRows = (key: keyof (typeof steps)[number], digits = 4) =>
    steps.map((s) => [s.step, fmtNum(s[key] as number, digits)]);

  return (
    <div className="grid cols-2" style={{ marginTop: 16 }}>
      <ChartCard title="Loss" unit="cross-entropy (nats/token) · train per logged step, validation per epoch"
                 columns={["step", "train loss", "val loss"]}
                 rows={[...steps.map((s) => [s.step, fmtNum(s.train_loss, 4), ""]),
                        ...epochs.map((e) => [e.step, "", fmtNum(e.val_loss, 4)])].sort((a, b) => Number(a[0]) - Number(b[0]))}>
        <LineChart xLabel="step" yLabel="loss" yFormat={(v) => v.toFixed(2)} series={[
          { name: "train", color: S1, points: steps.map((s) => ({ x: s.step, y: s.train_loss })) },
          { name: "validation", color: S2, markers: true, points: epochs.map((e) => ({ x: e.step, y: e.val_loss })) },
        ]} />
      </ChartCard>
      <ChartCard title="Learning rate" unit="per optimizer step" columns={["step", "lr"]}
                 rows={steps.map((s) => [s.step, s.lr.toExponential(3)])}>
        <LineChart xLabel="step" yLabel="learning rate" yZero yFormat={(v) => v.toExponential(1)}
                   series={[{ name: "lr", color: S1, points: steps.map((s) => ({ x: s.step, y: s.lr })) }]} />
      </ChartCard>
      <ChartCard title="Throughput" unit="tokens per second" columns={["step", "tokens/s"]} rows={stepRows("tokens_per_s", 0)}>
        <LineChart xLabel="step" yLabel="tokens/s" yZero yFormat={fmtCompact}
                   series={[{ name: "tokens/s", color: S1, points: steps.map((s) => ({ x: s.step, y: s.tokens_per_s })) }]} />
      </ChartCard>
      <ChartCard title="GPU memory" unit="PyTorch peak allocated (MiB)" columns={["step", "MiB"]} rows={stepRows("torch_peak_alloc_mib", 0)}>
        <LineChart xLabel="step" yLabel="MiB" yZero yFormat={fmtCompact}
                   series={[{ name: "peak MiB", color: S1, points: steps.filter((s) => s.torch_peak_alloc_mib != null).map((s) => ({ x: s.step, y: s.torch_peak_alloc_mib! })) }]} />
      </ChartCard>
      <ChartCard title="GPU utilization" unit="% (instantaneous NVML sample at each log step)" columns={["step", "%"]} rows={stepRows("gpu_util_pct", 0)}>
        <LineChart xLabel="step" yLabel="%" yZero yFormat={(v) => `${v.toFixed(0)}`}
                   series={[{ name: "util %", color: S1, points: steps.filter((s) => s.gpu_util_pct != null).map((s) => ({ x: s.step, y: s.gpu_util_pct! })) }]} />
      </ChartCard>
      <ChartCard title="Epoch duration" unit="seconds per epoch (train + validation)" columns={["epoch", "seconds"]}
                 rows={epochs.map((e) => [e.epoch, fmtNum(e.epoch_time_s, 1)])}>
        <LineChart xLabel="epoch" yLabel="seconds" yZero yFormat={(v) => v.toFixed(0)}
                   series={[{ name: "seconds", color: S1, markers: true, points: epochs.map((e) => ({ x: e.epoch, y: e.epoch_time_s })) }]} />
      </ChartCard>
    </div>
  );
}

export default function Training({ navigate, selectedId }: { navigate: Navigate; selectedId?: string }) {
  const runs = useAsync(api.runs, [], 10000);
  const list = runs.data?.runs ?? [];
  const current = selectedId ?? list[0]?.run_id;
  const running = list.find((r) => r.run_id === current)?.state === "running";
  const detail = useAsync(() => (current ? api.run(current) : Promise.resolve(null)), [current], running ? 5000 : undefined);
  const d = detail.data;

  useEffect(() => {
    if (!selectedId && list[0]) navigate("training", list[0].run_id);
  }, [selectedId, list, navigate]);

  const st = d?.status ?? {};
  const lastStep = d?.steps[d.steps.length - 1];
  const lastEpoch = d?.epochs[d.epochs.length - 1];
  const flags = d?.epochs.filter((e) => e.overfitting_suspected) ?? [];
  const params = (d?.env as { parameters?: number } | undefined)?.parameters;

  return (
    <div className="fade-in">
      <div className="page-head">
        <div>
          <h1>Training</h1>
          <p>Read-only view of runs under <span className="mono">runs/</span>. Training runs as its own process:
            <span className="mono"> scripts\train.py --config configs\&lt;lstm|transformer&gt;_baseline.yaml</span></p>
        </div>
        <button className="btn" onClick={() => { runs.reload(); detail.reload(); }}><IconRefresh />Refresh</button>
      </div>

      {runs.error && <Alert kind="bad">{runs.error}</Alert>}
      {!list.length && !runs.loading && <Panel><Empty>No training runs found.</Empty></Panel>}

      {list.length > 0 && (
        <div className="row" style={{ marginBottom: 14 }}>
          <select className="input" style={{ maxWidth: 420 }} value={current} aria-label="Run"
                  onChange={(e) => navigate("training", e.target.value)}>
            {list.map((r) => <option key={r.run_id} value={r.run_id}>{r.run_id} · {r.state}</option>)}
          </select>
          {running && <span className="badge live"><span className="dot" />live · refreshing every 5 s</span>}
        </div>
      )}

      {d && (
        <div className={detail.loading && !running ? "stale" : ""}>
          <div className="grid cols-4">
            <Tile label="State" value={<StateBadge state={st.state} />} note={`updated ${fmtDate(st.updated)}`} />
            <Tile label="Progress" value={`${d.epochs.length} / ${st.epochs ?? "—"} epochs`}
                  note={`step ${fmtInt(st.global_step)} · ${fmtInt(st.steps_per_epoch)} steps/epoch`} />
            <Tile label="Best validation loss" value={fmtNum(st.best_val_loss ?? null, 4)}
                  note={lastEpoch ? `last: ${fmtNum(lastEpoch.val_loss, 4)} · acc ${fmtNum(lastEpoch.val_acc * 100, 1)}%` : "no epoch finished yet"} />
            <Tile label="Throughput" value={lastStep ? `${fmtCompact(lastStep.tokens_per_s)} tok/s` : "—"}
                  note={`${params ? fmtCompact(params) + " params · " : ""}${lastEpoch?.peak_vram_mib ? fmtInt(lastEpoch.peak_vram_mib) + " MiB peak" : ""}`} />
          </div>

          {st.error && <div style={{ marginTop: 12 }}><Alert kind="bad">Run failed: {st.error}</Alert></div>}
          {flags.length > 0 && (
            <div style={{ marginTop: 12 }}>
              <Alert kind="warn">Overfitting suspected at epoch {flags.map((e) => e.epoch).join(", ")}: validation loss rose two
                epochs in a row while training loss fell.</Alert>
            </div>
          )}

          <Charts d={d} />

          <div className="grid cols-2" style={{ marginTop: 16 }}>
            <Panel title="Epochs">
              {d.epochs.length ? (
                <div className="table-wrap" style={{ maxHeight: 320, overflowY: "auto" }}>
                  <table className="data">
                    <thead><tr><th className="num">Epoch</th><th className="num">Train</th><th className="num">Val</th>
                      <th className="num">Gap</th><th className="num">Val acc</th><th className="num">Time</th><th>Note</th></tr></thead>
                    <tbody>
                      {d.epochs.map((e) => (
                        <tr key={e.epoch}>
                          <td className="num">{e.epoch}</td><td className="num">{fmtNum(e.train_loss, 4)}</td>
                          <td className="num">{fmtNum(e.val_loss, 4)}</td><td className="num">{fmtNum(e.generalization_gap, 4)}</td>
                          <td className="num">{fmtNum(e.val_acc * 100, 1)}%</td><td className="num">{fmtNum(e.epoch_time_s, 0)}s</td>
                          <td>{e.improved ? <span className="badge good">best</span> : e.overfitting_suspected ?
                            <span className="badge warn"><IconAlert />overfit?</span> : null}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : <Empty>No completed epochs.</Empty>}
            </Panel>
            <Panel title="Configuration" sub="saved with the run (config.yaml)">
              <pre className="mono" style={{ margin: 0, maxHeight: 320, overflow: "auto", color: "var(--text-2)" }}>
                {JSON.stringify(d.config, null, 2)}
              </pre>
            </Panel>
          </div>
        </div>
      )}
    </div>
  );
}
