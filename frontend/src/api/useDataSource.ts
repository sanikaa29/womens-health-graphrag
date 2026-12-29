import { useContext } from "react";
import { DataSourceContext, type DataSourceState } from "./dataSourceState";

export function useDataSource(): DataSourceState {
  const state = useContext(DataSourceContext);
  if (!state) throw new Error("useDataSource needs a DataSourceProvider");
  return state;
}
