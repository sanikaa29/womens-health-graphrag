import { useContext } from "react";
import { QueryContext, type QueryState } from "./queryState";

export function useQueryState(): QueryState {
  const state = useContext(QueryContext);
  if (!state) throw new Error("useQueryState needs a QueryProvider");
  return state;
}
