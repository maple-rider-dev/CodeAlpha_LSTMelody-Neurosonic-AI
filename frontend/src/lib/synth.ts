import type { NoteTuple } from "../api/types";

/**
 * Lightweight Web Audio preview synth: plays a note list in the browser without rendering a WAV.
 * It is a simple additive tone with a piano-like decay — a preview, not the FluidSynth render.
 */
export class PreviewSynth {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private voices: { osc: AudioScheduledSourceNode[]; gain: GainNode }[] = [];
  private startedAt = 0;      // ctx time corresponding to `offset`
  private offset = 0;         // playback position (s) at startedAt
  private timer: ReturnType<typeof setTimeout> | null = null;
  playing = false;

  private ensure(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext();
      this.master = this.ctx.createGain();
      this.master.gain.value = 0.18;
      const comp = this.ctx.createDynamicsCompressor();
      this.master.connect(comp).connect(this.ctx.destination);
    }
    return this.ctx;
  }

  position(): number {
    if (!this.ctx || !this.playing) return this.offset;
    return this.offset + (this.ctx.currentTime - this.startedAt);
  }

  /** Schedule notes from `from` seconds. Schedules in chunks to keep large pieces cheap. */
  async play(notes: NoteTuple[], drumTracks: Set<number>, from: number, duration: number, onEnd: () => void): Promise<void> {
    this.stop();
    const ctx = this.ensure();
    if (ctx.state === "suspended") await ctx.resume();
    this.offset = from;
    this.startedAt = ctx.currentTime + 0.05;
    this.playing = true;
    let i = notes.findIndex((n) => n[0] + n[1] > from);
    if (i < 0) i = notes.length;
    const horizon = 2.0;
    const pump = () => {
      if (!this.playing || !this.ctx) return;
      const now = this.position();
      while (i < notes.length && notes[i][0] < now + horizon) {
        const [t, d, p, v, ti] = notes[i];
        const start = this.startedAt + (t - from);
        if (drumTracks.has(ti)) {
          if (start >= this.ctx.currentTime) this.drum(p, v, start);
        } else if (start + d > this.ctx.currentTime) this.voice(p, v, Math.max(start, this.ctx.currentTime), d);
        i++;
      }
      if (now >= duration) {
        this.stop();
        onEnd();
        return;
      }
      this.timer = setTimeout(pump, 250);
    };
    pump();
  }

  private voice(pitch: number, velocity: number, start: number, dur: number) {
    const ctx = this.ctx!;
    const f = 440 * 2 ** ((pitch - 69) / 12);
    const gain = ctx.createGain();
    const peak = (velocity / 127) ** 1.5;
    const end = start + Math.max(0.05, dur);
    const attackEnd = start + 0.006;
    const decayEnd = Math.min(end, start + 1.2);   // decay must finish before the release begins
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(peak, attackEnd);
    if (decayEnd > attackEnd + 0.005) {
      gain.gain.exponentialRampToValueAtTime(Math.max(peak * 0.25, 1e-4), decayEnd);
    }
    gain.gain.setTargetAtTime(0.0001, end, 0.08);
    const osc = [1, 2, 3].map((h, k) => {
      const o = ctx.createOscillator();
      o.type = k === 0 ? "triangle" : "sine";
      o.frequency.value = f * h;
      const g = ctx.createGain();
      g.gain.value = [1, 0.35, 0.12][k];
      o.connect(g).connect(gain);
      o.start(start);
      o.stop(end + 0.5);
      return o;
    });
    gain.connect(this.master!);
    const voice = { osc, gain };
    this.voices.push(voice);
    osc[0].onended = () => {
      gain.disconnect();
      this.voices = this.voices.filter((x) => x !== voice);
    };
  }

  private noise: AudioBuffer | null = null;

  /** GM drum note as a short filtered noise burst: kicks low and long, cymbals high and bright. */
  private drum(pitch: number, velocity: number, start: number) {
    const ctx = this.ctx!;
    if (!this.noise) {
      this.noise = ctx.createBuffer(1, Math.round(ctx.sampleRate * 0.5), ctx.sampleRate);
      const ch = this.noise.getChannelData(0);
      for (let k = 0; k < ch.length; k++) ch[k] = Math.random() * 2 - 1;
    }
    const kick = pitch === 35 || pitch === 36;
    const cymbal = pitch >= 42 && pitch !== 43 && pitch !== 45 && pitch !== 47 && pitch !== 48 && pitch !== 50;
    const src = ctx.createBufferSource();
    src.buffer = this.noise;
    const filter = ctx.createBiquadFilter();
    filter.type = kick ? "lowpass" : cymbal ? "highpass" : "bandpass";
    filter.frequency.value = kick ? 140 : cymbal ? 7000 : 1800;
    const gain = ctx.createGain();
    const len = kick ? 0.25 : cymbal ? 0.18 : 0.12;
    const peak = (velocity / 127) ** 1.5 * (kick ? 1.6 : 0.7);
    gain.gain.setValueAtTime(peak, start);
    gain.gain.exponentialRampToValueAtTime(1e-4, start + len);
    src.connect(filter).connect(gain).connect(this.master!);
    src.start(start);
    src.stop(start + len + 0.02);
    const voice = { osc: [src], gain };
    this.voices.push(voice);
    src.onended = () => {
      gain.disconnect();
      this.voices = this.voices.filter((x) => x !== voice);
    };
  }

  pause(): void {
    const pos = this.position();
    this.stop();
    this.offset = pos;
  }

  stop(): void {
    this.playing = false;
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    for (const v of this.voices) {
      v.osc.forEach((o) => { try { o.stop(); } catch { /* already stopped */ } });
      v.gain.disconnect();
    }
    this.voices = [];
  }

  seek(t: number): void {
    this.offset = Math.max(0, t);
  }
}
