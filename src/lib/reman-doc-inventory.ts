/**
 * Phase 1: reman document ZIP inventory + heuristic Excel extraction preview.
 * No PDF/DOCX parsing, no CSV generation, no framework execution.
 */

import JSZip from "jszip";
import * as XLSX from "xlsx";

// TODO: add PDF/DOCX text extraction
// TODO: map accepted criteria text to fixed defect attributes
// TODO: generate draft part_input_data.csv
// TODO: generate draft defect_state_mapping.csv
// TODO: allow user review/edit mappings
// TODO: export generated CSV bundle
// TODO: connect generated CSVs to framework runner

export type DocumentType =
  | "Bill of Material"
  | "Acceptance Criteria"
  | "Cleaning Method"
  | "End-of-Line Test"
  | "Product Definition"
  | "Other / Unknown";

export type ExtractionConfidence = "High" | "Medium" | "Low";
export type ClassificationConfidence = "High" | "Medium" | "Low";

export type ClassifiedZipFile = {
  path: string;
  fileName: string;
  productFamily: string | null;
  productVariant: string | null;
  detectedType: DocumentType;
  confidence: ClassificationConfidence;
  extension: string;
};

export type ProductVariantSummary = {
  productFamily: string;
  productVariant: string;
  fileCount: number;
  detectedDocumentTypes: string[];
};

export type DraftBomRow = {
  productVariant: string;
  sourceFile: string;
  sourceSheet: string;
  sourceRow: number;
  partName: string;
  quantity: string;
  reuseFlag: string;
  replaceFlag: string;
  functionTestFlag: string;
  acceptanceCriteriaReference: string;
  notes: string;
  extractionConfidence: ExtractionConfidence;
};

export type DraftAcceptanceRow = {
  productVariant: string;
  sourceFile: string;
  sourceSheet: string;
  sourceRow: number;
  partName: string;
  rawDefectCriterionText: string;
  acceptRejectWording: string;
  inspectionMethod: string;
  notes: string;
  extractionConfidence: ExtractionConfidence;
};

export type RemanInventoryResult = {
  zipFilesDetected: number;
  totalZipEntries: number;
  productVariants: ProductVariantSummary[];
  files: ClassifiedZipFile[];
  bomRows: DraftBomRow[];
  acceptanceRows: DraftAcceptanceRow[];
  bomFilesDetected: number;
  acceptanceFilesDetected: number;
  rowsNeedingReview: number;
  parseWarnings: string[];
};

const VARIANT_FOLDER_RE = /^(PD-|STR-)[\w.-]+$/i;

function normalizePath(path: string): string {
  return path.replace(/\\/g, "/");
}

function fileNameFromPath(path: string): string {
  const parts = normalizePath(path).split("/");
  return parts[parts.length - 1] ?? path;
}

function extensionOf(path: string): string {
  const name = fileNameFromPath(path).toLowerCase();
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot) : "";
}

/** Detect product family + variant folder from ZIP path segments. */
export function detectVariantFromPath(path: string): {
  productFamily: string | null;
  productVariant: string | null;
} {
  const parts = normalizePath(path).split("/").filter(Boolean);
  if (parts.length < 2) return { productFamily: null, productVariant: null };

  const componentsIdx = parts.findIndex((p) => p.toLowerCase() === "components");
  if (componentsIdx >= 0 && parts.length > componentsIdx + 2) {
    const family = parts[componentsIdx + 1];
    const variant = parts[componentsIdx + 2];
    if (!fileNameFromPath(variant).includes(".")) {
      return { productFamily: family, productVariant: variant };
    }
  }

  for (let i = parts.length - 2; i >= 0; i--) {
    if (VARIANT_FOLDER_RE.test(parts[i])) {
      const productVariant = parts[i];
      const productFamily = i > 0 ? parts[i - 1] : "Unknown";
      return { productFamily, productVariant };
    }
  }

  return { productFamily: null, productVariant: null };
}

function pathContainsProductDefinitionFolder(path: string): boolean {
  const lower = normalizePath(path).toLowerCase();
  return (
    lower.includes("product-definition") ||
    lower.includes("product definition") ||
    lower.includes("product_definition")
  );
}

function filenameContainsVariant(fileName: string, variant: string | null): boolean {
  if (!variant) return false;
  const fn = fileName.toLowerCase();
  const v = variant.toLowerCase();
  if (fn.includes(v)) return true;
  const compact = v.replace(/[.\-]/g, "");
  return compact.length > 4 && fn.replace(/[.\-_\s]/g, "").includes(compact);
}

/** Classify reman document by filename/path keywords (Phase 1 — no content parsing). */
export function classifyRemanFile(
  path: string,
  productVariant: string | null,
): { detectedType: DocumentType; confidence: ClassificationConfidence } {
  const fileName = fileNameFromPath(path);
  const n = fileName.toLowerCase();
  const pathLower = normalizePath(path).toLowerCase();
  const ext = extensionOf(path);

  if (n.includes("bom") || n.includes("bill of material") || pathLower.includes("bill of material")) {
    const strong = n.includes("bill of material") || n.includes("bom");
    return { detectedType: "Bill of Material", confidence: strong ? "High" : "Medium" };
  }
  if (n.includes("acceptance") || n.includes("criteria")) {
    const strong = n.includes("acceptance") && n.includes("criteria");
    return {
      detectedType: "Acceptance Criteria",
      confidence: strong ? "High" : n.includes("acceptance") || n.includes("criteria") ? "Medium" : "Low",
    };
  }
  if (n.includes("cleaning")) {
    return { detectedType: "Cleaning Method", confidence: "High" };
  }
  if (
    n.includes("eol") ||
    n.includes("end of line") ||
    n.includes("test parameters") ||
    pathLower.includes("end-of-line")
  ) {
    return { detectedType: "End-of-Line Test", confidence: "High" };
  }
  if (
    (ext === ".docx" || ext === ".pdf") &&
    (pathContainsProductDefinitionFolder(path) || filenameContainsVariant(fileName, productVariant))
  ) {
    return { detectedType: "Product Definition", confidence: "High" };
  }
  if (ext === ".docx" || ext === ".pdf") {
    return { detectedType: "Product Definition", confidence: "Medium" };
  }

  return { detectedType: "Other / Unknown", confidence: "Low" };
}

function cellStr(value: unknown): string {
  if (value == null) return "";
  return String(value).trim();
}

function normalizeHeader(value: unknown): string {
  return cellStr(value).toLowerCase().replace(/\s+/g, " ");
}

type SheetMatrix = unknown[][];

function sheetToMatrix(sheet: XLSX.WorkSheet): SheetMatrix {
  return XLSX.utils.sheet_to_json(sheet, { header: 1, defval: "" }) as SheetMatrix;
}

function rowIsEmpty(row: unknown[]): boolean {
  return row.every((c) => cellStr(c) === "");
}

function findHeaderRowIndex(matrix: SheetMatrix, hints: string[]): number {
  const limit = Math.min(matrix.length, 80);
  for (let r = 0; r < limit; r++) {
    const row = matrix[r];
    if (!row || rowIsEmpty(row)) continue;
    const headers = row.map(normalizeHeader);
    const matchCount = headers.filter((h) =>
      h ? hints.some((hint) => h.includes(hint) || hint.includes(h)) : false,
    ).length;
    const hasPart = headers.some((h) =>
      ["part", "component", "item", "no.", "no"].some((k) => h === k || h.startsWith(`${k} `)),
    );
    const hasContent = headers.some((h) =>
      ["description", "quantity", "qty", "criterion", "acceptance", "defect", "reuse", "replace"].some(
        (k) => h.includes(k),
      ),
    );
    if (matchCount >= 2 || (hasPart && hasContent)) return r;
  }
  return -1;
}

function buildColumnMap(headerRow: unknown[]): Map<string, number> {
  const map = new Map<string, number>();
  headerRow.forEach((cell, idx) => {
    const h = normalizeHeader(cell);
    if (h) map.set(h, idx);
  });
  return map;
}

function pickColumn(map: Map<string, number>, aliases: string[]): number | undefined {
  for (const alias of aliases) {
    for (const [header, idx] of map) {
      if (header === alias || header.includes(alias)) return idx;
    }
  }
  return undefined;
}

function getCell(row: unknown[], col: number | undefined): string {
  if (col == undefined || col < 0) return "";
  return cellStr(row[col]);
}

function bomRowConfidence(row: {
  partName: string;
  quantity: string;
  reuseFlag: string;
  replaceFlag: string;
  acceptanceCriteriaReference: string;
}): ExtractionConfidence {
  if (!row.partName) return "Low";
  const hasSecondary =
    !!row.quantity ||
    !!row.reuseFlag ||
    !!row.replaceFlag ||
    !!row.acceptanceCriteriaReference;
  if (hasSecondary) return "High";
  return "Medium";
}

function acceptanceRowConfidence(row: {
  partName: string;
  rawDefectCriterionText: string;
  partInferred: boolean;
}): ExtractionConfidence {
  if (row.partName && row.rawDefectCriterionText) return "High";
  if (row.rawDefectCriterionText && row.partInferred) return "Medium";
  if (row.rawDefectCriterionText) return "Medium";
  return "Low";
}

export function extractBomRowsFromWorkbook(
  workbook: XLSX.WorkBook,
  sourceFile: string,
  productVariant: string,
): DraftBomRow[] {
  const rows: DraftBomRow[] = [];
  const hints = ["part", "description", "quantity", "qty", "reuse", "replace", "acceptance"];

  for (const sheetName of workbook.SheetNames) {
    const matrix = sheetToMatrix(workbook.Sheets[sheetName]);
    const headerIdx = findHeaderRowIndex(matrix, hints);
    if (headerIdx < 0) continue;

    const colMap = buildColumnMap(matrix[headerIdx]);
    const partCol = pickColumn(colMap, ["part", "item", "component"]);
    const descCol = pickColumn(colMap, [
      "part description",
      "description",
      "part name",
      "part desc",
    ]);
    const qtyCol = pickColumn(colMap, ["quantity", "qty", "q'ty"]);
    const reuseCol = pickColumn(colMap, ["reuse"]);
    const replaceCol = pickColumn(colMap, ["replace", "replacement"]);
    const fnTestCol = pickColumn(colMap, ["function test", "functional test", "fct test"]);
    const acCol = pickColumn(colMap, ["acceptance criteria", "acceptance", "ac reference"]);
    const notesCol = pickColumn(colMap, ["notes", "comment", "remarks"]);

    for (let r = headerIdx + 1; r < matrix.length; r++) {
      const row = matrix[r];
      if (!row || rowIsEmpty(row)) continue;

      const partFromPartCol = getCell(row, partCol);
      const partFromDesc = getCell(row, descCol);
      const partName = partFromPartCol || partFromDesc;
      if (!partName) continue;

      const draft = {
        productVariant,
        sourceFile,
        sourceSheet: sheetName,
        sourceRow: r + 1,
        partName,
        quantity: getCell(row, qtyCol),
        reuseFlag: getCell(row, reuseCol),
        replaceFlag: getCell(row, replaceCol),
        functionTestFlag: getCell(row, fnTestCol),
        acceptanceCriteriaReference: getCell(row, acCol),
        notes: getCell(row, notesCol),
        extractionConfidence: "Low" as ExtractionConfidence,
      };
      draft.extractionConfidence = bomRowConfidence(draft);
      rows.push(draft);
    }
  }

  return rows;
}

export function extractAcceptanceRowsFromWorkbook(
  workbook: XLSX.WorkBook,
  sourceFile: string,
  productVariant: string,
): DraftAcceptanceRow[] {
  const rows: DraftAcceptanceRow[] = [];
  const hints = ["part", "component", "criterion", "acceptance", "defect", "reject", "scrap", "nok"];

  for (const sheetName of workbook.SheetNames) {
    const matrix = sheetToMatrix(workbook.Sheets[sheetName]);
    const headerIdx = findHeaderRowIndex(matrix, hints);
    if (headerIdx < 0) continue;

    const colMap = buildColumnMap(matrix[headerIdx]);
    const partCol = pickColumn(colMap, ["part", "component", "item"]);
    const criterionCol = pickColumn(colMap, [
      "acceptance criteria",
      "criterion",
      "defect",
      "reject condition",
      "criteria",
    ]);
    const okCol = pickColumn(colMap, ["ok", "accept", "pass"]);
    const nokCol = pickColumn(colMap, ["nok", "reject", "fail", "scrap"]);
    const inspectCol = pickColumn(colMap, [
      "inspection method",
      "inspection",
      "method",
      "test method",
    ]);
    const notesCol = pickColumn(colMap, ["notes", "comment", "remarks"]);

    let lastPartName = "";

    for (let r = headerIdx + 1; r < matrix.length; r++) {
      const row = matrix[r];
      if (!row || rowIsEmpty(row)) continue;

      const partDirect = getCell(row, partCol);
      if (partDirect) lastPartName = partDirect;

      const rawDefectCriterionText = getCell(row, criterionCol);
      const ok = getCell(row, okCol);
      const nok = getCell(row, nokCol);
      const acceptRejectParts = [ok, nok].filter(Boolean);
      const acceptRejectWording = acceptRejectParts.join(" / ");

      if (!rawDefectCriterionText && !partDirect) continue;

      const partName = partDirect || lastPartName;
      const partInferred = !partDirect && !!lastPartName && !!rawDefectCriterionText;

      const draft = {
        productVariant,
        sourceFile,
        sourceSheet: sheetName,
        sourceRow: r + 1,
        partName,
        rawDefectCriterionText,
        acceptRejectWording,
        inspectionMethod: getCell(row, inspectCol),
        notes: getCell(row, notesCol),
        extractionConfidence: "Low" as ExtractionConfidence,
      };
      draft.extractionConfidence = acceptanceRowConfidence({
        partName,
        rawDefectCriterionText,
        partInferred,
      });
      rows.push(draft);
    }
  }

  return rows;
}

function buildVariantSummaries(files: ClassifiedZipFile[]): ProductVariantSummary[] {
  const map = new Map<string, ProductVariantSummary>();

  for (const f of files) {
    const family = f.productFamily ?? "Unknown";
    const variant = f.productVariant ?? "Unassigned";
    const key = `${family}\0${variant}`;
    if (!map.has(key)) {
      map.set(key, {
        productFamily: family,
        productVariant: variant,
        fileCount: 0,
        detectedDocumentTypes: [],
      });
    }
    const entry = map.get(key)!;
    entry.fileCount += 1;
    if (!entry.detectedDocumentTypes.includes(f.detectedType)) {
      entry.detectedDocumentTypes.push(f.detectedType);
    }
  }

  return [...map.values()].sort(
    (a, b) =>
      a.productFamily.localeCompare(b.productFamily) ||
      a.productVariant.localeCompare(b.productVariant),
  );
}

function countRowsNeedingReview(bomRows: DraftBomRow[], acceptanceRows: DraftAcceptanceRow[]): number {
  const lowOrMedium = (c: ExtractionConfidence) => c === "Low" || c === "Medium";
  return (
    bomRows.filter((r) => lowOrMedium(r.extractionConfidence)).length +
    acceptanceRows.filter((r) => lowOrMedium(r.extractionConfidence)).length
  );
}

/**
 * Read reman document ZIP(s) and produce Phase 1 inventory + draft extraction tables.
 */
export async function buildRemanInventoryFromZipFiles(
  zipFiles: File[],
): Promise<RemanInventoryResult> {
  const files: ClassifiedZipFile[] = [];
  const bomRows: DraftBomRow[] = [];
  const acceptanceRows: DraftAcceptanceRow[] = [];
  const parseWarnings: string[] = [];
  let totalZipEntries = 0;

  for (const zipFile of zipFiles) {
    let zip: JSZip;
    try {
      zip = await JSZip.loadAsync(zipFile);
    } catch {
      parseWarnings.push(`Could not open ZIP "${zipFile.name}".`);
      continue;
    }

    const entries = Object.values(zip.files).filter((e) => !e.dir);
    totalZipEntries += entries.length;

    const classified: ClassifiedZipFile[] = [];
    for (const entry of entries) {
      const path = normalizePath(entry.name);
      const { productFamily, productVariant } = detectVariantFromPath(path);
      const { detectedType, confidence } = classifyRemanFile(path, productVariant);
      classified.push({
        path,
        fileName: fileNameFromPath(path),
        productFamily,
        productVariant,
        detectedType,
        confidence,
        extension: extensionOf(path),
      });
    }
    files.push(...classified);

    for (const file of classified) {
      if (file.extension !== ".xlsx") continue;
      const entry = zip.file(file.path);
      if (!entry) continue;

      const variant = file.productVariant ?? "Unassigned";
      const sourceFile = file.path;

      try {
        const buffer = await entry.async("arraybuffer");
        const workbook = XLSX.read(buffer, { type: "array" });

        if (file.detectedType === "Bill of Material") {
          bomRows.push(...extractBomRowsFromWorkbook(workbook, sourceFile, variant));
        } else if (file.detectedType === "Acceptance Criteria") {
          acceptanceRows.push(
            ...extractAcceptanceRowsFromWorkbook(workbook, sourceFile, variant),
          );
        }
      } catch {
        parseWarnings.push(`Could not parse Excel "${sourceFile}".`);
      }
    }
  }

  const bomFilesDetected = files.filter(
    (f) => f.detectedType === "Bill of Material" && f.extension === ".xlsx",
  ).length;
  const acceptanceFilesDetected = files.filter(
    (f) => f.detectedType === "Acceptance Criteria" && f.extension === ".xlsx",
  ).length;

  return {
    zipFilesDetected: zipFiles.length,
    totalZipEntries,
    productVariants: buildVariantSummaries(files),
    files,
    bomRows,
    acceptanceRows,
    bomFilesDetected,
    acceptanceFilesDetected,
    rowsNeedingReview: countRowsNeedingReview(bomRows, acceptanceRows),
    parseWarnings,
  };
}

export function filterInventoryByVariant<T extends { productVariant: string }>(
  rows: T[],
  selectedVariant: string | null,
  unassignedLabel = "Unassigned",
): T[] {
  if (!selectedVariant) return rows;
  return rows.filter((r) => r.productVariant === selectedVariant);
}

export function filterFilesByVariant(
  files: ClassifiedZipFile[],
  selectedVariant: string | null,
): ClassifiedZipFile[] {
  if (!selectedVariant) return files;
  return files.filter((f) => (f.productVariant ?? "Unassigned") === selectedVariant);
}
