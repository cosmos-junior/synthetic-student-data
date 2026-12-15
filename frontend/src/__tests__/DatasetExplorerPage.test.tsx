import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { CategoryInconsistency, InstitutionalDataset, OutlierDetail } from "../types";
import { DatasetExplorerPage } from "../pages/DatasetExplorerPage";

const api = vi.hoisted(() => ({
  confirmDatasetMetadata: vi.fn(),
  fetchCategoryInconsistencies: vi.fn(),
  fetchOutlierDetails: vi.fn(),
  listDatasets: vi.fn(),
  previewDataset: vi.fn(),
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
  row_count: 6,
  column_count: 4,
  authorization_confirmed: true,
  profile_json: {
    row_count: 6,
    column_count: 4,
    duplicate_rows: 0,
    missing_count: 0,
    missing_pct: 0,
    numerical_columns: ["amount"],
    categorical_columns: ["region", "condition"],
    boolean_columns: [],
    datetime_columns: [],
    identifier_candidates: ["record_id"],
    sensitive_candidates: ["condition"],
    quasi_identifier_candidates: [{ column: "region", reason: "Moderate cardinality." }],
    columns: [
      { name: "record_id", detected_sdtype: "id", pandas_dtype: "object", missing_count: 0, missing_pct: 0, unique_count: 6, is_identifier: true, is_sensitive: false },
      { name: "region", detected_sdtype: "categorical", pandas_dtype: "object", missing_count: 0, missing_pct: 0, unique_count: 2, is_identifier: false, is_sensitive: false },
      { name: "condition", detected_sdtype: "categorical", pandas_dtype: "object", missing_count: 0, missing_pct: 0, unique_count: 2, is_identifier: false, is_sensitive: true },
      { name: "amount", detected_sdtype: "numerical", pandas_dtype: "int64", missing_count: 0, missing_pct: 0, unique_count: 6, is_identifier: false, is_sensitive: false, stats: { min: 10, max: 1000, mean: 176, median: 12.5, std: 402, outlier_count: 1 } },
    ],
    correlation_matrix: {},
  },
  metadata_json: {},
  column_overrides: { record_id: "id" },
  preprocessing_config: { missing_strategy: "keep", excluded_columns: [] },
  metadata_version: 2,
  metadata_confirmed: false,
  validation_warnings: [],
  quasi_identifier_columns: [],
  sensitive_attribute_columns: [],
  direct_identifier_columns: ["record_id"],
  owner_username: "researcher",
  created_at: "",
  updated_at: "",
};

const outliers: OutlierDetail[] = [
  {
    column: "amount",
    detection_method: "IQR (1.5 × IQR rule)",
    lower_bound: 5,
    upper_bound: 20,
    outlier_count: 1,
    outlier_pct: 16.67,
    sample_values: [1000],
    col_min: 10,
    col_max: 1000,
  },
];

const inconsistencies: CategoryInconsistency[] = [
  {
    column: "region",
    normalised_key: "north",
    variants: [
      { value: "north", count: 2 },
      { value: "NORTH", count: 1 },
    ],
    recommended: "north",
    total_affected: 3,
  },
];

function renderExplorer() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <DatasetExplorerPage token="test-token" />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("Dataset Explorer review workflows", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    api.listDatasets.mockResolvedValue([dataset]);
    api.previewDataset.mockResolvedValue({
      dataset_id: dataset.id,
      total_rows: 6,
      page: 1,
      page_size: 15,
      columns: ["region"],
      rows: [],
    });
    api.fetchOutlierDetails.mockResolvedValue({ dataset_id: dataset.id, outliers });
    api.fetchCategoryInconsistencies.mockResolvedValue({
      dataset_id: dataset.id,
      inconsistencies,
    });
    api.confirmDatasetMetadata.mockResolvedValue(dataset);
  });

  it("shows a readiness assessment for the selected dataset profile", async () => {
    renderExplorer();

    expect(await screen.findByText("Synthetic Data Readiness")).toBeInTheDocument();
    expect(screen.getByText("Dataset suitability recommendations")).toBeInTheDocument();
    expect(screen.getByText("Generation model comparison")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Continue to generation" })).toHaveAttribute(
      "href",
      "/generate?dataset=dataset-1"
    );
    expect(api.listDatasets).toHaveBeenCalledTimes(1);
  });

  it("shows an explicit error when dataset profiles cannot be loaded", async () => {
    api.listDatasets.mockRejectedValue(new Error("Service unavailable"));

    renderExplorer();

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Dataset profiles could not be loaded."
    );
  });

  it("updates the readiness assessment when another dataset is selected", async () => {
    api.listDatasets.mockResolvedValue([
      dataset,
      {
        ...dataset,
        id: "dataset-2",
        name: "Second sample",
        profile_json: { ...dataset.profile_json, row_count: 100 },
      },
    ]);

    renderExplorer();
    await screen.findByText("Synthetic Data Readiness");

    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "50");
    fireEvent.change(screen.getAllByRole("combobox")[0], {
      target: { value: "dataset-2" },
    });

    await waitFor(() =>
      expect(screen.getByRole("progressbar")).toHaveAttribute(
        "aria-valuenow",
        "90"
      )
    );
  });

  it("gracefully reports missing profiling data without requesting profile-dependent data", async () => {
    api.listDatasets.mockResolvedValue([
      { ...dataset, profile_json: {} as InstitutionalDataset["profile_json"] },
    ]);

    renderExplorer();

    expect(
      await screen.findByText(/Profiling information is missing or incomplete/)
    ).toBeInTheDocument();
    expect(api.previewDataset).not.toHaveBeenCalled();
    expect(api.fetchOutlierDetails).not.toHaveBeenCalled();
    expect(api.fetchCategoryInconsistencies).not.toHaveBeenCalled();
  });

  it("rejects invalid profile values and malformed optional profile fields", async () => {
    api.listDatasets.mockResolvedValue([
      {
        ...dataset,
        profile_json: {
          ...dataset.profile_json,
          missing_pct: -1,
          constant_columns: "amount",
        } as unknown as InstitutionalDataset["profile_json"],
      },
    ]);

    renderExplorer();

    expect(
      await screen.findByText(/Profiling information is missing or incomplete/)
    ).toBeInTheDocument();
    expect(api.previewDataset).not.toHaveBeenCalled();
    expect(api.fetchOutlierDetails).not.toHaveBeenCalled();
    expect(api.fetchCategoryInconsistencies).not.toHaveBeenCalled();
  });

  it("saves accepted category mapping, chosen outlier treatment, and privacy exclusions", async () => {
    renderExplorer();
    await screen.findByText(/Representative values: 1000/);

    fireEvent.change(screen.getByLabelText("Outlier operation amount"), { target: { value: "cap" } });
    fireEvent.click(screen.getByRole("button", { name: "Accept" }));
    fireEvent.click(screen.getByLabelText("Exclude amount from privacy evaluation"));
    fireEvent.click(screen.getByRole("button", { name: "Save Dataset Configuration" }));

    await waitFor(() => expect(api.confirmDatasetMetadata).toHaveBeenCalledTimes(1));
    const args = api.confirmDatasetMetadata.mock.calls[0];
    expect(args[4]).toEqual([]);
    expect(args[5]).toEqual([]);
    expect(args[6]).toEqual([{ column: "amount", operation: "cap", lower_bound: 5, upper_bound: 20 }]);
    expect(args[7]).toEqual([{ column: "region", mapping: { NORTH: "north" } }]);
    expect(args[8]).toEqual(["record_id"]);
    expect(args[9]).toBe(2);
    expect(args[10]).toEqual(["amount"]);
  });

  it("keeps a rejected category suggestion unchanged", async () => {
    renderExplorer();
    await screen.findByText(/Representative values: 1000/);
    fireEvent.click(screen.getByRole("button", { name: "Reject" }));
    fireEvent.click(screen.getByRole("button", { name: "Save Dataset Configuration" }));

    await waitFor(() => expect(api.confirmDatasetMetadata).toHaveBeenCalledTimes(1));
    expect(api.confirmDatasetMetadata.mock.calls[0][7]).toEqual([]);
  });
});
