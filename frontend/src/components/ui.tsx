import type { ReactNode } from "react";
import { IconAlert, IconCheck, IconX } from "./Icons";

export function Panel({ title, sub, actions, children, className = "" }: {
  title?: ReactNode; sub?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={`panel ${className}`}>
      {(title || actions) && (
        <div className="panel-head">
          <div>
            {title && <h2 className="panel-title">{title}</h2>}
            {sub && <div className="panel-sub">{sub}</div>}
          </div>
          {actions && <div className="row">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function Tile({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="panel tile">
      <span className="tile-label">{label}</span>
      <span className="tile-value">{value}</span>
      {note && <span className="tile-note">{note}</span>}
    </div>
  );
}

const STATE_KIND: Record<string, "good" | "warn" | "bad" | "live" | ""> = {
  running: "live", queued: "live", completed: "good", done: "good", early_stopping: "good",
  stopped_max_steps: "warn", interrupted: "warn", failed: "bad", unknown: "",
};

const STATE_LABEL: Record<string, string> = {
  early_stopping: "early stopped", stopped_max_steps: "stopped (max steps)",
};

/** Status is never color-only: each badge carries an icon or pulsing dot plus a text label. */
export function StateBadge({ state }: { state: string | null | undefined }) {
  const s = state ?? "unknown";
  const kind = STATE_KIND[s] ?? "";
  const icon = kind === "good" ? <IconCheck /> : kind === "bad" ? <IconX /> : kind === "warn" ? <IconAlert /> : <span className="dot" />;
  return <span className={`badge ${kind}`}>{icon}{STATE_LABEL[s] ?? s.replace(/_/g, " ")}</span>;
}

export function ValidBadge({ valid, reasons }: { valid: boolean; reasons?: string[] }) {
  return valid ? (
    <span className="badge good" title="Passes validity checks"><IconCheck />valid</span>
  ) : (
    <span className="badge warn" title={reasons?.join(", ")}><IconAlert />{reasons?.[0]?.replace(/_/g, " ") ?? "invalid"}</span>
  );
}

export function Alert({ kind = "", children }: { kind?: "" | "bad" | "warn"; children: ReactNode }) {
  return <div className={`alert ${kind}`} role={kind === "bad" ? "alert" : "status"}><IconAlert />{children}</div>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>;
}
