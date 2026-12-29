import { NavLink, Outlet } from "react-router-dom";
import { useDataSource } from "../api/useDataSource";
import type { Mode } from "../api/source";
import styles from "./Layout.module.css";

const LINKS = [
  { to: "/", label: "Query", end: true },
  { to: "/trace", label: "Agent trace", end: false },
  { to: "/graph", label: "Graph", end: false },
  { to: "/evaluation", label: "Evaluation", end: false },
];

const MODES: { mode: Mode; label: string }[] = [
  { mode: "live", label: "Live" },
  { mode: "sample", label: "Sample" },
];

export function Layout() {
  const { mode, reason, checking, setMode } = useDataSource();
  return (
    <>
      <header className={styles.header}>
        <div className={styles.bar}>
          <NavLink to="/" className={styles.brand}>
            <strong>PCOS evidence explorer</strong>
            <span>Vector RAG, GraphRAG and an agent over PubMed</span>
          </NavLink>
          <nav className={styles.nav} aria-label="Pages">
            {LINKS.map((link) => (
              <NavLink
                key={link.to}
                to={link.to}
                end={link.end}
                className={({ isActive }) => `${styles.link} ${isActive ? styles.active : ""}`}
              >
                {link.label}
              </NavLink>
            ))}
          </nav>
          <div className={styles.mode}>
            <span title={reason}>{checking ? "Checking backend" : "Data"}</span>
            <div className={styles.toggle} role="group" aria-label="Data source">
              {MODES.map((option) => (
                <button
                  key={option.mode}
                  type="button"
                  aria-pressed={mode === option.mode}
                  onClick={() => setMode(option.mode)}
                >
                  {option.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </header>
      <main className={styles.main}>
        <Outlet />
      </main>
      <footer className={styles.footer}>Research summary, not medical advice.</footer>
    </>
  );
}
