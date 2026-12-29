import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { DataSourceContext } from "./dataSourceState";
import { liveSource, sampleSource, type DataSource, type Mode } from "./source";

interface Props {
  children: ReactNode;
  live?: DataSource;
  sample?: DataSource;
  /** Skip the health check and start in this mode. */
  initialMode?: Mode;
}

export function DataSourceProvider({ children, live, sample, initialMode }: Props) {
  const sources = useMemo(
    () => ({ live: live ?? liveSource(), sample: sample ?? sampleSource() }),
    [live, sample],
  );
  const [mode, setModeState] = useState<Mode>(initialMode ?? "sample");
  const [reason, setReason] = useState(initialMode ? "chosen at start" : "checking the backend");
  const [checking, setChecking] = useState(initialMode === undefined);

  useEffect(() => {
    if (initialMode !== undefined) return;
    let cancelled = false;
    sources.live
      .health()
      .then((health) => {
        if (cancelled) return;
        if (health.status === "unavailable") {
          setReason("the backend reports itself unavailable");
        } else {
          setModeState("live");
          setReason(health.status === "degraded" ? "backend degraded" : "backend reachable");
        }
      })
      .catch(() => {
        if (!cancelled) setReason("the backend is not reachable");
      })
      .finally(() => {
        if (!cancelled) setChecking(false);
      });
    return () => {
      cancelled = true;
    };
  }, [sources, initialMode]);

  const setMode = useCallback((next: Mode) => {
    setModeState(next);
    setReason("chosen in the header");
  }, []);

  const value = useMemo(
    () => ({ source: sources[mode], mode, reason, checking, setMode }),
    [sources, mode, reason, checking, setMode],
  );
  return <DataSourceContext.Provider value={value}>{children}</DataSourceContext.Provider>;
}
