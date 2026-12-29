import { lazy, Suspense } from "react";
import { Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { EvaluationPage } from "./pages/EvaluationPage";
import { NotFoundPage } from "./pages/NotFoundPage";
import { QueryPage } from "./pages/QueryPage";
import { TracePage } from "./pages/TracePage";

// Cytoscape is most of the bundle, so it loads only when the graph page opens.
const GraphPage = lazy(() => import("./pages/GraphPage").then((m) => ({ default: m.GraphPage })));

export function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<QueryPage />} />
        <Route path="trace" element={<TracePage />} />
        <Route
          path="graph"
          element={
            <Suspense fallback={<p role="status">Loading the graph view…</p>}>
              <GraphPage />
            </Suspense>
          }
        />
        <Route path="evaluation" element={<EvaluationPage />} />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  );
}
