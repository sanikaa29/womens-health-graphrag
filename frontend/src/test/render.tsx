import { render } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { DataSourceProvider } from "../api/DataSourceContext";
import type { DataSource, Mode } from "../api/source";
import { QueryProvider } from "../query/QueryProvider";

interface Options {
  route?: string;
  live?: DataSource;
  sample?: DataSource;
  initialMode?: Mode;
}

export function renderWithProviders(ui: ReactElement, options: Options = {}) {
  return render(
    <MemoryRouter initialEntries={[options.route ?? "/"]}>
      <DataSourceProvider
        live={options.live}
        sample={options.sample}
        initialMode={options.initialMode}
      >
        <QueryProvider>{ui}</QueryProvider>
      </DataSourceProvider>
    </MemoryRouter>,
  );
}
