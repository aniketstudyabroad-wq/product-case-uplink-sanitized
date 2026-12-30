/**
 * Loads fixed framework master CSVs for /product-case-transfer only.
 * Files are served from public/framework/master/ (not user uploads).
 */

import Papa from "papaparse";

export const FRAMEWORK_MASTER_FILES = [
  "vat_capabilities.csv",
  "vat_mapping_attributes.csv",
  "decision_variable_mapping.csv",
  "vat_implementation_feasibility.csv",
  "strategy_utility_assumptions.csv",
] as const;

export type FrameworkMasterFileName = (typeof FRAMEWORK_MASTER_FILES)[number];

export type ParsedMasterTable = {
  fileName: FrameworkMasterFileName;
  headers: string[];
  rows: Record<string, string>[];
  rowCount: number;
  parseErrors: string[];
};

export type FrameworkMasterLoadResult = {
  ok: boolean;
  status: "loaded" | "missing_files" | "parse_errors" | "fetch_error";
  tables: Partial<Record<FrameworkMasterFileName, ParsedMasterTable>>;
  missingFiles: string[];
  /** Per-file PapaParse or fetch issues */
  parseErrors: { file: string; messages: string[] }[];
  fetchErrors: { file: string; message: string }[];
};

function frameworkMasterUrl(fileName: FrameworkMasterFileName): string {
  const base = import.meta.env.BASE_URL ?? "/";
  const normalizedBase = base.endsWith("/") ? base : `${base}/`;
  return `${normalizedBase}framework/master/${fileName}`;
}

function parseCsvText(text: string): Pick<ParsedMasterTable, "headers" | "rows" | "parseErrors"> {
  const result = Papa.parse<Record<string, string>>(text, {
    header: true,
    skipEmptyLines: true,
  });
  const headers = result.meta.fields ?? [];
  const rows = (result.data ?? []).filter(Boolean);
  const parseErrors = (result.errors ?? []).map((e) =>
    e.row != null ? `Row ${e.row + 1}: ${e.message}` : e.message,
  );
  return { headers, rows, parseErrors };
}

/**
 * Fetches and parses all framework master CSVs. Never throws — returns structured status.
 */
export async function loadFrameworkMasterTables(): Promise<FrameworkMasterLoadResult> {
  const tables: Partial<Record<FrameworkMasterFileName, ParsedMasterTable>> = {};
  const missingFiles: string[] = [];
  const parseErrors: { file: string; messages: string[] }[] = [];
  const fetchErrors: { file: string; message: string }[] = [];

  for (const fileName of FRAMEWORK_MASTER_FILES) {
    let response: Response;
    try {
      response = await fetch(frameworkMasterUrl(fileName));
    } catch (err) {
      const message = err instanceof Error ? err.message : "Network error";
      fetchErrors.push({ file: fileName, message });
      continue;
    }

    if (response.status === 404) {
      missingFiles.push(fileName);
      continue;
    }

    if (!response.ok) {
      fetchErrors.push({
        file: fileName,
        message: `HTTP ${response.status} ${response.statusText}`,
      });
      continue;
    }

    let text: string;
    try {
      text = await response.text();
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to read response body";
      fetchErrors.push({ file: fileName, message });
      continue;
    }

    const trimmed = text.trim();
    if (trimmed.length === 0) {
      parseErrors.push({ file: fileName, messages: ["File is empty."] });
      continue;
    }

    const parsed = parseCsvText(text);
    if (parsed.parseErrors.length > 0) {
      parseErrors.push({ file: fileName, messages: parsed.parseErrors });
    }

    tables[fileName] = {
      fileName,
      headers: parsed.headers,
      rows: parsed.rows,
      rowCount: parsed.rows.length,
      parseErrors: parsed.parseErrors,
    };
  }

  if (missingFiles.length > 0) {
    return {
      ok: false,
      status: "missing_files",
      tables,
      missingFiles,
      parseErrors,
      fetchErrors,
    };
  }

  if (fetchErrors.length > 0) {
    return {
      ok: false,
      status: "fetch_error",
      tables,
      missingFiles,
      parseErrors,
      fetchErrors,
    };
  }

  const filesWithParseErrors = parseErrors.filter((e) => e.messages.length > 0);
  if (filesWithParseErrors.length > 0) {
    return {
      ok: false,
      status: "parse_errors",
      tables,
      missingFiles,
      parseErrors: filesWithParseErrors,
      fetchErrors,
    };
  }

  const allPresent = FRAMEWORK_MASTER_FILES.every((f) => tables[f] != null);
  if (!allPresent) {
    const notLoaded = FRAMEWORK_MASTER_FILES.filter((f) => tables[f] == null);
    return {
      ok: false,
      status: "missing_files",
      tables,
      missingFiles: notLoaded,
      parseErrors,
      fetchErrors,
    };
  }

  return {
    ok: true,
    status: "loaded",
    tables: tables as Record<FrameworkMasterFileName, ParsedMasterTable>,
    missingFiles: [],
    parseErrors: [],
    fetchErrors: [],
  };
}

export function getFrameworkMasterRowCounts(
  result: FrameworkMasterLoadResult,
): { file: FrameworkMasterFileName; rowCount: number; headerCount: number }[] {
  return FRAMEWORK_MASTER_FILES.map((file) => {
    const table = result.tables[file];
    return {
      file,
      rowCount: table?.rowCount ?? 0,
      headerCount: table?.headers.length ?? 0,
    };
  }).filter((entry) => result.tables[entry.file] != null);
}
