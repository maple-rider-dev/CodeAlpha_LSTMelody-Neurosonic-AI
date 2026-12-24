import { useEffect, useState } from "react";
import type { Navigate } from "../App";
import { api, waitForJob } from "../api/client";
import type { GenerateRequest, Generation, Job, NotesPayload, Upload, WaveformData } from "../api/types";
import { IconDownload, IconLoader, IconSpark, IconTrash, IconUpload, IconWave, IconX } from "../components/Icons";
import { Player } from "../components/Player";
import { Alert, Empty, Panel, ValidBadge } from "../components/ui";
import { fmtCompact, fmtDate, fmtInt, fmtNum, fmtTime } from "../lib/format";
import { useAsync } from "../lib/hooks";
import { FAMILY_LABEL } from "../lib/tracks";

const DEFAULTS: GenerateRequest = {
  max_new_tokens: 1024, temperature: 1.0, top_k: 0, top_p: 0.95, num_samples: 1, seed: null,
  upload_id: null, prompt_tokens: 256, style: null, composer: null, instruments: null, transpose: 0, tempo_scale: 1.0, max_seconds: null,
  render_audio: false, label: null,
};

function Slider({ label, value, min, max, step, onChange, format = String, hint }: {
  label: string; value: number; min: number; max: number; step: number;
  onChange: (v: number) => void; format?: (v: number) => string; hint?: string;
}) {
  return (
    <div className="field">
      <div className="field-row"><span className="label">{label}</span><span className="value">{format(value)}</span></div>
      <input type="range" min={min} max={max} step={step} value={value} aria-label={label}
             onChange={(e) => onChange(Number(e.target.value))} />
      {hint && <span className="hint">{hint}</span>}
    </div>
  );
}

export default function Studio({ navigate, selectedId }: { navigate: Navigate; selectedId?: string }) {
  const health = useAsync(api.health, [], 15000);
  const models = useAsync(api.models, []);
  const [req, setReq] = useState<GenerateRequest>(DEFAULTS);
  const [randomSeed, setRandomSeed] = useState(true);
  const [loadRun, setLoadRun] = useState("");
  const [loadCkpt, setLoadCkpt] = useState<"best" | "last">("best");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [upload, setUpload] = useState<Upload | null>(null);
  const [uploadNotes, setUploadNotes] = useState<NotesPayload | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [batch, setBatch] = useState<string[]>([]);
  const [gen, setGen] = useState<Generation | null>(null);
  const [notes, setNotes] = useState<NotesPayload | null>(null);
  const [wave, setWave] = useState<WaveformData | null>(null);

  const active = models.data?.active ?? null;
  const loadable = (models.data?.runs ?? []).filter((r) => r.checkpoints.best || r.checkpoints.last);
  const renderOk = health.data?.render.available ?? false;
  const controls = active?.controls ?? null;
  const set = <K extends keyof GenerateRequest>(k: K, v: GenerateRequest[K]) => setReq((r) => ({ ...r, [k]: v }));

  useEffect(() => {
    if (!loadRun && loadable.length) setLoadRun(loadable[0].run_id);
  }, [loadable, loadRun]);

  // conditioning defaults whenever a different model is loaded
  useEffect(() => {
    setReq((r) => ({
      ...r,
      style: controls?.style?.[0] ?? null,
      composer: null,
      instruments: controls ? (controls.inst?.includes("piano") ? ["piano"] : controls.inst?.slice(0, 1) ?? []) : null,
    }));
  }, [active?.run_id, active?.checkpoint]); // eslint-disable-line react-hooks/exhaustive-deps

  const toggleInst = (i: string) => setReq((r) => {
    const cur = r.instruments ?? [];
    return { ...r, instruments: cur.includes(i) ? cur.filter((x) => x !== i) : [...cur, i] };
  });
  // with an upload, an empty instrument selection means "use the upload's instruments" (sent as null)
  const instMissing = !!controls && !upload && !(req.instruments?.length);

  // open a generation (from the URL, or after a job finishes)
  useEffect(() => {
    if (!selectedId) return;
    let alive = true;
    setError(null);
    (async () => {
      try {
        const g = await api.generation(selectedId);
        const n = await api.notes(selectedId);
        const w = g.has_audio || g.audio?.status === "ok" ? await api.waveform(selectedId).catch(() => null) : null;
        if (alive) { setGen(g); setNotes(n); setWave(w); }
      } catch (e) {
        if (alive) setError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => { alive = false; };
  }, [selectedId]);

  const run = async (label: string, fn: () => Promise<void>) => {
    setBusy(label);
    setError(null);
    try { await fn(); } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(null); }
  };

  const loadModel = () => run("Loading model…", async () => {
    await api.loadModel(loadRun, loadCkpt);
    models.reload();
  });

  const unloadModel = () => run("Unloading…", async () => { await api.unloadModel(); models.reload(); });

  const onUpload = (f: File | undefined) => f && run("Uploading…", async () => {
    const u = await api.upload(f);
    setUpload(u);
    set("upload_id", u.upload_id);
    setUploadNotes(await api.uploadNotes(u.upload_id));
  });

  const clearUpload = () => { setUpload(null); setUploadNotes(null); set("upload_id", null); };

  const generate = () => run("Generating…", async () => {
    const cond = controls
      ? { style: req.style, composer: req.style === "maestro" ? req.composer : null,
          instruments: req.instruments?.length ? req.instruments : null }
      : { style: null, composer: null, instruments: null };
    const body = { ...req, ...cond, seed: randomSeed ? null : req.seed ?? 0, label: req.label?.trim() || null };
    const j = await api.generate(body);
    setJob(j);
    const done = await waitForJob(j.job_id, setJob);
    if (done.status === "failed") throw new Error(done.error ?? "generation failed");
    setBatch(done.generation_ids);
    navigate("studio", done.generation_ids[0]);
  });

  const renderAudio = () => gen && run("Rendering audio…", async () => {
    const g = await api.render(gen.generation_id);
    setGen(g);
    setWave(await api.waveform(gen.generation_id));
  });

  const remove = () => gen && confirm("Delete this generation and its files?") && run("Deleting…", async () => {
    await api.deleteGeneration(gen.generation_id);
    setBatch((b) => b.filter((x) => x !== gen.generation_id));
    setGen(null); setNotes(null); setWave(null);
    navigate("studio");
  });

  const f = gen?.features ?? {};
  const hasWav = !!gen && (gen.has_audio || gen.audio?.status === "ok");

  return (
    <div className="fade-in">
      <div className="page-head">
        <div>
          <h1>Studio</h1>
          <p>Generate from scratch or continue an uploaded MIDI. Conditioned models also take a style, composer and
            instruments. Transpose, tempo and length are applied to the decoded MIDI after generation; the model
            is not conditioned on them.</p>
        </div>
      </div>
      {error && <div style={{ marginBottom: 12 }}><Alert kind="bad">{error}</Alert></div>}

      <div className="grid studio">
        {/* ---------------- settings ---------------- */}
        <div className="grid">
          <Panel title="Model">
            {active ? (
              <div className="grid" style={{ gap: 8 }}>
                <div className="mono" style={{ wordBreak: "break-all" }}>{active.run_id}</div>
                <div className="row muted" style={{ fontSize: 12.5 }}>
                  <span>{active.model_type.toUpperCase()}</span>·<span>{fmtCompact(active.parameters)} params</span>·
                  <span>{active.checkpoint} @ step {fmtInt(active.step)}</span>·<span>{active.device}</span>
                </div>
                <div><button className="btn btn-sm" onClick={unloadModel} disabled={!!busy}>Unload</button></div>
              </div>
            ) : loadable.length ? (
              <div className="grid" style={{ gap: 8 }}>
                <select className="input" value={loadRun} onChange={(e) => setLoadRun(e.target.value)} aria-label="Run">
                  {loadable.map((r) => <option key={r.run_id} value={r.run_id}>{r.run_id}</option>)}
                </select>
                <div className="spread">
                  <div className="seg" role="group" aria-label="Checkpoint">
                    {(["best", "last"] as const).map((c) => (
                      <button key={c} aria-pressed={loadCkpt === c} onClick={() => setLoadCkpt(c)}
                              disabled={!loadable.find((r) => r.run_id === loadRun)?.checkpoints[c]}>{c}</button>
                    ))}
                  </div>
                  <button className="btn btn-primary btn-sm" onClick={loadModel} disabled={!!busy || !loadRun}>Load</button>
                </div>
              </div>
            ) : <Empty>No checkpoints found. Train a model first.</Empty>}
          </Panel>

          <Panel title="Sampling">
            <Slider label="New tokens" value={req.max_new_tokens} min={64} max={4096} step={64}
                    onChange={(v) => set("max_new_tokens", v)}
                    hint={controls ? "Multi-track tokens: density depends on the number of instruments" : "≈ 37 tokens per second of music (REMI-16)"} />
            <Slider label="Temperature" value={req.temperature} min={0.1} max={2} step={0.05}
                    onChange={(v) => set("temperature", v)} format={(v) => v.toFixed(2)} />
            <Slider label="Top-p" value={req.top_p} min={0.05} max={1} step={0.01}
                    onChange={(v) => set("top_p", v)} format={(v) => v.toFixed(2)} />
            <Slider label="Top-k" value={req.top_k} min={0} max={200} step={1}
                    onChange={(v) => set("top_k", v)} format={(v) => (v ? String(v) : "off")} />
            <Slider label="Samples" value={req.num_samples} min={1} max={8} step={1} onChange={(v) => set("num_samples", v)} />
            <div className="field">
              <div className="field-row">
                <span className="label">Seed</span>
                <label className="check"><input type="checkbox" checked={randomSeed}
                       onChange={(e) => setRandomSeed(e.target.checked)} />random</label>
              </div>
              <input className="input" type="number" min={0} disabled={randomSeed} value={req.seed ?? 0}
                     aria-label="Seed" onChange={(e) => set("seed", Math.max(0, Number(e.target.value) | 0))} />
              <span className="hint">The seed actually used is stored with every generation.</span>
            </div>
          </Panel>

          {controls && (
            <Panel title="Conditioning" sub="Control tokens at the start of the sequence">
              {controls.style && (
                <div className="field">
                  <span className="label">Style</span>
                  <div className="seg" role="group" aria-label="Style">
                    {controls.style.map((st) => (
                      <button key={st} aria-pressed={req.style === st} onClick={() => set("style", st)}>
                        {st === "maestro" ? "Classical piano (MAESTRO)" : st === "lakh" ? "Pop / multi-track (Lakh)" : st}
                      </button>
                    ))}
                  </div>
                </div>
              )}
              {req.style === "maestro" && controls.composer && (
                <div className="field">
                  <label htmlFor="composer">Composer</label>
                  <select id="composer" className="input" value={req.composer ?? "other"}
                          onChange={(e) => set("composer", e.target.value)}>
                    {controls.composer.map((c) => <option key={c} value={c}>{c[0].toUpperCase() + c.slice(1)}</option>)}
                  </select>
                </div>
              )}
              {controls.inst && (
                <div className="field">
                  <span className="label">Instruments</span>
                  <div className="chips" role="group" aria-label="Instruments">
                    {controls.inst.map((i) => (
                      <button key={i} className="chip" aria-pressed={!!req.instruments?.includes(i)} onClick={() => toggleInst(i)}>
                        {FAMILY_LABEL[i] ?? i}
                      </button>
                    ))}
                  </div>
                  <span className="hint">
                    {upload && !req.instruments?.length ? "None selected: the uploaded file's instruments are used."
                      : instMissing ? "Choose at least one instrument." : "General MIDI families the model is asked to use."}
                  </span>
                </div>
              )}
            </Panel>
          )}

          <Panel title="Continuation" sub="Optional: continue an existing MIDI file">
            {upload ? (
              <div className="grid" style={{ gap: 8 }}>
                <div className="spread">
                  <span className="mono" style={{ wordBreak: "break-all" }}>{upload.filename}</span>
                  <button className="btn btn-ghost btn-icon btn-sm" onClick={clearUpload} aria-label="Remove upload"><IconX /></button>
                </div>
                <span className="hint">{fmtInt(upload.info.n_notes)} notes · {fmtTime(upload.info.duration_s ?? 0)}</span>
                <Slider label="Prompt tokens" value={req.prompt_tokens} min={16} max={2048} step={16}
                        onChange={(v) => set("prompt_tokens", v)} hint="First N tokens of the file become the prompt" />
              </div>
            ) : (
              <label className="btn" style={{ width: "100%" }}>
                <IconUpload />Upload MIDI
                <input type="file" accept=".mid,.midi,audio/midi" hidden onChange={(e) => onUpload(e.target.files?.[0])} />
              </label>
            )}
          </Panel>

          <Panel title="Post-processing" sub="Applied to the decoded MIDI">
            <Slider label="Transpose" value={req.transpose} min={-12} max={12} step={1}
                    onChange={(v) => set("transpose", v)} format={(v) => `${v > 0 ? "+" : ""}${v} st`} />
            <Slider label="Tempo" value={req.tempo_scale} min={0.5} max={2} step={0.05}
                    onChange={(v) => set("tempo_scale", v)} format={(v) => `${v.toFixed(2)}×`} />
            <div className="field">
              <div className="field-row">
                <label className="check"><input type="checkbox" checked={req.max_seconds != null}
                       onChange={(e) => set("max_seconds", e.target.checked ? 30 : null)} />Limit length</label>
                {req.max_seconds != null && <span className="value">{req.max_seconds}s</span>}
              </div>
              {req.max_seconds != null && (
                <input type="range" min={5} max={300} step={5} value={req.max_seconds} aria-label="Max seconds"
                       onChange={(e) => set("max_seconds", Number(e.target.value))} />
              )}
            </div>
            <label className="check" title={renderOk ? "" : "FluidSynth/SoundFont not configured"}>
              <input type="checkbox" checked={req.render_audio && renderOk} disabled={!renderOk}
                     onChange={(e) => set("render_audio", e.target.checked)} />Render WAV after generating
            </label>
            <hr className="divider" />
            <div className="field">
              <label htmlFor="label">Label</label>
              <input id="label" className="input" maxLength={120} value={req.label ?? ""} placeholder="optional"
                     onChange={(e) => set("label", e.target.value)} />
            </div>
            <button className="btn btn-primary" style={{ width: "100%", height: 40 }} onClick={generate}
                    disabled={!active || !!busy || instMissing}>
              {busy === "Generating…" ? <><IconLoader />{job?.status === "queued" ? "Queued…" : "Generating…"}</> : <><IconSpark />Generate</>}
            </button>
            {!active && <span className="hint">Load a model to enable generation.</span>}
          </Panel>
        </div>

        {/* ---------------- output ---------------- */}
        <div className="grid">
          {batch.length > 1 && (
            <div className="seg" role="group" aria-label="Samples from last run">
              {batch.map((id, i) => (
                <button key={id} aria-pressed={id === gen?.generation_id} onClick={() => navigate("studio", id)}>Sample {i + 1}</button>
              ))}
            </div>
          )}

          {gen && notes ? (
            <Panel
              title={gen.label ?? `Generation ${gen.generation_id.slice(0, 8)}`}
              sub={`${fmtDate(gen.created)} · ${gen.model.model_type.toUpperCase()} ${gen.model.run_id} (${gen.model.checkpoint} @ ${fmtInt(gen.model.step)})`}
              actions={<>
                <ValidBadge valid={gen.validity.valid} reasons={gen.validity.reasons} />
                <a className="btn btn-sm" href={api.midiUrl(gen.generation_id)} download><IconDownload />MIDI</a>
                {hasWav ? (
                  <a className="btn btn-sm" href={api.wavUrl(gen.generation_id)} download><IconDownload />WAV</a>
                ) : (
                  <button className="btn btn-sm" onClick={renderAudio} disabled={!renderOk || !!busy}
                          title={renderOk ? "Render with FluidSynth" : "FluidSynth/SoundFont not configured"}>
                    {busy === "Rendering audio…" ? <IconLoader /> : <IconWave />}Render WAV
                  </button>
                )}
                <button className="btn btn-sm btn-danger btn-icon" onClick={remove} aria-label="Delete generation" disabled={!!busy}><IconTrash /></button>
              </>}
            >
              <Player notes={notes} wavUrl={hasWav ? api.wavUrl(gen.generation_id) : null} waveform={wave} />
              {gen.audio?.status === "failed" && <div style={{ marginTop: 10 }}><Alert kind="warn">Render failed: {gen.audio.error}</Alert></div>}
              <hr className="divider" />
              <div className="grid cols-3" style={{ gap: 18 }}>
                <dl className="kv">
                  <dt>Notes</dt><dd>{fmtInt(f.n_notes)}</dd>
                  <dt>Duration</dt><dd>{fmtTime(f.duration_s ?? 0)}</dd>
                  <dt>Notes / s</dt><dd>{fmtNum(f.notes_per_s, 2)}</dd>
                  <dt>Pitch range</dt><dd>{fmtInt(f.pitch_range)} st</dd>
                  <dt>Unique pitches</dt><dd>{fmtInt(f.unique_pitches)}</dd>
                </dl>
                <dl className="kv">
                  <dt>Pitch-class entropy</dt><dd>{fmtNum(f.pitch_class_entropy, 3)} bits</dd>
                  <dt>Polyphony mean / max</dt><dd>{fmtNum(f.polyphony_mean, 2)} / {fmtInt(f.polyphony_max)}</dd>
                  <dt>Silence ratio</dt><dd>{fmtNum(f.silence_ratio, 3)}</dd>
                  <dt>Velocity mean ± sd</dt><dd>{fmtNum(f.velocity_mean, 1)} ± {fmtNum(f.velocity_std, 1)}</dd>
                </dl>
                <dl className="kv">
                  <dt>Repeated 4-grams</dt><dd>{fmtNum(f.repetition_4gram, 3)}</dd>
                  <dt>Repeated 8-grams</dt><dd>{fmtNum(f.repetition_8gram, 3)}</dd>
                  <dt>Longest repeat</dt><dd>{fmtNum(f.longest_repeat_fraction, 3)}</dd>
                  <dt>Seed</dt><dd>{gen.seed_effective}</dd>
                  {!!gen.controls?.length && <><dt>Controls</dt><dd className="mono" style={{ fontSize: 11.5 }}>{gen.controls.join(" ")}</dd></>}
                  <dt>Tokens</dt><dd>{gen.prompt_tokens} prompt + {gen.new_tokens} new{gen.ended_with_eos ? " (EOS)" : ""}</dd>
                  <dt>Time</dt><dd>{fmtNum(gen.generation_time_s, 2)} s</dd>
                </dl>
              </div>
            </Panel>
          ) : uploadNotes ? (
            <Panel title="Prompt preview" sub={upload?.filename}>
              <Player notes={uploadNotes} />
            </Panel>
          ) : (
            <Panel title="Output">
              <Empty>{selectedId && !error ? "Loading…" : "Generated music appears here: piano roll, playback, metrics and downloads."}</Empty>
            </Panel>
          )}
          {busy && busy !== "Generating…" && <span className="hint"><IconLoader width={12} height={12} /> {busy}</span>}
        </div>
      </div>
    </div>
  );
}
