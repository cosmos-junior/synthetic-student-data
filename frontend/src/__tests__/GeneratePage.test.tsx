import { render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import type { InstitutionalDataset } from "../types";
import { GeneratePage } from "../pages/GeneratePage";

const api = vi.hoisted(() => ({
  createBatchJobs: vi.fn(),
  createJob: vi.fn(),
  downloadJobCsv: vi.fn(),
  listDatasets: vi.fn(),
  previewJob: vi.fn(),
}));

vi.mock("../api", () => api);

const dataset: InstitutionalDataset = {
  id: "dataset-1",
  name: "Generic sample",
  description: "",
  category: "institutional_generic",
  category_display: "Institutional Generic",
  original_filename: "sample.csv",
  file_size_bytes: 100,
  file_sha256: "abc",
  row_count: 100,
  column_count: 2,
  authorization_confirmed: true,
  profile_json: {
    row_count: 100,
    column_count: 2,
    duplicate_rows: 0,
    missing_count: 0,
    missing_pct: 0,
    numerical_columns: ["amount"],
    categorical_columns: ["region"],
    boolean_columns: [],
    datetime_columns: [],
    identifier_candidates: [],
    sensitive_candidates: [],
    columns: [],
    correlation_matrix: {},
  },
  metadata_json: {},
  column_overrides: {},
  metadata_version: 1,
  metadata_confirmed: true,
  validation_warnings: [],
  quasi_identifier_columns: [],
  sensitive_attribute_columns: [],
  direct_identifier_columns: [],
  owner_username: "researcher",
  created_at: "",
  updated_at: "",
};

describe("GeneratePage dataset recommendation handoff", () => {
  it("preselects the dataset passed from Dataset Explorer", async () => {
    api.listDatasets.mockResolvedValue([dataset]);
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={["/generate?dataset=dataset-1"]}>
          <GeneratePage token="test-token" />
        </MemoryRouter>
      </QueryClientProvider>
    );

    await waitFor(() => {
      expect((screen.getByRole("combobox") as HTMLSelectElement).value).toBe("dataset-1");
    });
    expect(screen.getByText("Generic sample")).toBeInTheDocument();
  });
});
