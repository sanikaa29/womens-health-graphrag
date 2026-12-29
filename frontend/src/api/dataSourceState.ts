import { createContext } from "react";
import type { DataSource, Mode } from "./source";

export interface DataSourceState {
  source: DataSource;
  mode: Mode;
  /** Why the app is in its current mode, for the header. */
  reason: string;
  checking: boolean;
  setMode(mode: Mode): void;
}

export const DataSourceContext = createContext<DataSourceState | null>(null);
