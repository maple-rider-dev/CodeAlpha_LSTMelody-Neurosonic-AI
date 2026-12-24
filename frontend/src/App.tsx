import { useEffect, useState, type ReactElement } from "react";
import { api } from "./api/client";
import { IconDashboard, IconHistory, IconModels, IconStudio, IconTraining } from "./components/Icons";
import { useAsync } from "./lib/hooks";
import Dashboard from "./pages/Dashboard";
import History from "./pages/History";
import Models from "./pages/Models";
import Studio from "./pages/Studio";
import Training from "./pages/Training";

export type Page = "dashboard" | "studio" | "history" | "training" | "models";
export interface Route { page: Page; id?: string }
export type Navigate = (page: Page, id?: string) => void;

const PAGES: { page: Page; label: string; icon: ReactElement }[] = [
  { page: "dashboard", label: "Dashboard", icon: <IconDashboard /> },
  { page: "studio", label: "Studio", icon: <IconStudio /> },
  { page: "history", label: "History", icon: <IconHistory /> },
  { page: "training", label: "Training", icon: <IconTraining /> },
  { page: "models", label: "Models", icon: <IconModels /> },
];

function parseHash(): Route {
  const [, page, id] = window.location.hash.split("/");
  const known = PAGES.some((p) => p.page === page);
  return { page: known ? (page as Page) : "dashboard", id: id || undefined };
}

export default function App() {
  const [route, setRoute] = useState<Route>(parseHash);
  const health = useAsync(api.health, [], 10000);

  useEffect(() => {
    const on = () => setRoute(parseHash());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);

  const navigate: Navigate = (page, id) => {
    window.location.hash = `/${page}${id ? `/${id}` : ""}`;
  };

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark" aria-hidden><IconStudio width={16} height={16} color="#fff" /></div>
          <div>
            <div className="brand-name">NEUROSONIC</div>
            <div className="brand-sub">AI MUSIC RESEARCH</div>
          </div>
        </div>
        <nav className="nav" aria-label="Main">
          {PAGES.map((p) => (
            <button key={p.page} aria-current={route.page === p.page ? "page" : undefined}
                    onClick={() => navigate(p.page)}>
              {p.icon}{p.label}
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          {health.error ? (
            <span className="badge bad">backend offline</span>
          ) : health.data ? (
            <>
              <span>{health.data.device ?? "CPU only"}</span>
              <span>API v{health.data.version} · {health.data.model_loaded ? "model loaded" : "no model loaded"}</span>
            </>
          ) : <span>connecting…</span>}
        </div>
      </aside>
      <main className="main">
        {route.page === "dashboard" && <Dashboard navigate={navigate} />}
        {route.page === "studio" && <Studio navigate={navigate} selectedId={route.id} />}
        {route.page === "history" && <History navigate={navigate} />}
        {route.page === "training" && <Training navigate={navigate} selectedId={route.id} />}
        {route.page === "models" && <Models navigate={navigate} />}
      </main>
    </div>
  );
}
