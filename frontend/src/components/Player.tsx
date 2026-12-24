import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { NotesPayload, WaveformData } from "../api/types";
import { fmtTime } from "../lib/format";
import { PreviewSynth } from "../lib/synth";
import { trackStyles } from "../lib/tracks";
import { IconPause, IconPlay, IconStop } from "./Icons";
import { PianoRoll } from "./PianoRoll";
import { Waveform } from "./Waveform";

type Source = "wav" | "synth";

/**
 * Playback for one piece: rendered WAV through <audio> when available, otherwise the in-browser
 * preview synth driven by the note list. The piano roll and waveform share one playhead.
 */
export function Player({ notes, wavUrl, waveform, rollHeight = 300, markerTime, markerLabel }: {
  notes: NotesPayload;
  wavUrl?: string | null;
  waveform?: WaveformData | null;
  rollHeight?: number;
  markerTime?: number | null;
  markerLabel?: string;
}) {
  const [source, setSource] = useState<Source>(wavUrl ? "wav" : "synth");
  const [playing, setPlaying] = useState(false);
  const [pos, setPos] = useState(0);
  const audio = useRef<HTMLAudioElement>(null);
  const synth = useRef<PreviewSynth | null>(null);
  const raf = useRef<number>(0);
  const duration = source === "wav" && waveform ? waveform.duration_s : notes.duration_s;
  const tracks = useMemo(() => trackStyles(notes), [notes]);
  const drumTracks = useMemo(() => new Set(notes.tracks.filter((t) => t.is_drum).map((t) => t.index)), [notes]);

  useEffect(() => setSource(wavUrl ? "wav" : "synth"), [wavUrl]);

  const stopAll = useCallback(() => {
    synth.current?.stop();
    audio.current?.pause();
    cancelAnimationFrame(raf.current);
    setPlaying(false);
  }, []);

  // stop and rewind whenever the piece or source changes; clean up on unmount
  useEffect(() => {
    stopAll();
    setPos(0);
    synth.current?.seek(0);
    if (audio.current) audio.current.currentTime = 0;
  }, [notes, source, stopAll]);
  useEffect(() => () => { stopAll(); }, [stopAll]);

  const tick = useCallback(() => {
    const t = source === "wav" ? audio.current?.currentTime ?? 0 : synth.current?.position() ?? 0;
    setPos(t);
    raf.current = requestAnimationFrame(tick);
  }, [source]);

  const play = async () => {
    if (source === "wav") {
      if (!audio.current) return;
      await audio.current.play();
    } else {
      synth.current ??= new PreviewSynth();
      await synth.current.play(notes.notes, drumTracks, pos >= duration ? 0 : pos, duration, () => {
        cancelAnimationFrame(raf.current);
        setPlaying(false);
        setPos(0);
        synth.current?.seek(0);
      });
    }
    setPlaying(true);
    raf.current = requestAnimationFrame(tick);
  };

  const pause = () => {
    if (source === "wav") audio.current?.pause();
    else synth.current?.pause();
    cancelAnimationFrame(raf.current);
    setPlaying(false);
  };

  const stop = () => {
    stopAll();
    setPos(0);
    synth.current?.seek(0);
    if (audio.current) audio.current.currentTime = 0;
  };

  const seek = (t: number) => {
    const clamped = Math.max(0, Math.min(duration, t));
    setPos(clamped);
    if (source === "wav") {
      if (audio.current) audio.current.currentTime = clamped;
    } else if (synth.current?.playing) {
      void synth.current.play(notes.notes, drumTracks, clamped, duration, () => setPlaying(false));
    } else {
      (synth.current ??= new PreviewSynth()).seek(clamped);
    }
  };

  return (
    <div className="grid" style={{ gap: 12 }}>
      <PianoRoll notes={notes.notes} duration={notes.duration_s} position={pos} onSeek={seek}
                 height={rollHeight} markerTime={markerTime} markerLabel={markerLabel} styles={tracks?.byTrack} />
      {tracks && (
        <ul className="track-legend" aria-label="Tracks">
          {tracks.legend.map((e) => (
            <li key={e.label}>
              <span className={`swatch${e.drum ? " swatch-outline" : ""}`} style={e.drum ? { borderColor: e.color } : { background: e.color }} />
              {e.label}<span className="muted">{e.notes.toLocaleString()}</span>
            </li>
          ))}
        </ul>
      )}
      {source === "wav" && waveform && <Waveform data={waveform} position={pos} onSeek={seek} />}
      {wavUrl && (
        <audio ref={audio} src={wavUrl} preload="auto"
               onEnded={() => { cancelAnimationFrame(raf.current); setPlaying(false); setPos(0); }} />
      )}
      <div className="transport">
        {playing ? (
          <button className="btn btn-primary btn-icon" onClick={pause} aria-label="Pause"><IconPause /></button>
        ) : (
          <button className="btn btn-primary btn-icon" onClick={() => void play()} aria-label="Play"
                  disabled={!notes.notes.length}><IconPlay /></button>
        )}
        <button className="btn btn-icon" onClick={stop} aria-label="Stop"><IconStop /></button>
        <span className="time">{fmtTime(pos)} / {fmtTime(duration)}</span>
        <input className="progress" type="range" min={0} max={duration || 0} step={0.05} value={pos}
               aria-label="Seek" onChange={(e) => seek(Number(e.target.value))} />
        <div className="seg" role="group" aria-label="Playback source">
          <button aria-pressed={source === "wav"} disabled={!wavUrl}
                  title={wavUrl ? "Rendered audio (FluidSynth)" : "Render audio first"}
                  onClick={() => wavUrl && setSource("wav")}>WAV</button>
          <button aria-pressed={source === "synth"} title="In-browser preview synth (approximate timbre)"
                  onClick={() => setSource("synth")}>Preview synth</button>
        </div>
      </div>
      {notes.truncated && <span className="hint">Display truncated to the first 20,000 notes.</span>}
    </div>
  );
}
