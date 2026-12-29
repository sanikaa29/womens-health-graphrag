import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { DataSourceProvider } from "./api/DataSourceContext";
import { App } from "./App";
import { QueryProvider } from "./query/QueryProvider";
import "./styles/global.css";

const forced = import.meta.env.VITE_DATA_MODE;
const initialMode = forced === "live" || forced === "sample" ? forced : undefined;

const root = document.getElementById("root");
if (!root) throw new Error("missing #root element");

createRoot(root).render(
  <StrictMode>
    <BrowserRouter>
      <DataSourceProvider initialMode={initialMode}>
        <QueryProvider>
          <App />
        </QueryProvider>
      </DataSourceProvider>
    </BrowserRouter>
  </StrictMode>,
);
