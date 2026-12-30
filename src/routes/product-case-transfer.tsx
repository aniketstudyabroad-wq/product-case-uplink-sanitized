import { createFileRoute } from "@tanstack/react-router";
import { useMemo, useRef, useState } from "react";
import Papa from "papaparse";
import JSZip from "jszip";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  buildRemanInventoryFromZipFiles,
  filterFilesByVariant,
  filterInventoryByVariant,
  type ClassificationConfidence,
  type DraftAcceptanceRow,
  type DraftBomRow,
  type ExtractionConfidence,
  type RemanInventoryResult,
} from "@/lib/reman-doc-inventory";
import {
  FRAMEWORK_MASTER_FILES,
  getFrameworkMasterRowCounts,
  loadFrameworkMasterTables,
  type FrameworkMasterLoadResult,
} from "@/lib/framework-master-loader";
import {
  runTransferTestEvaluator,
  type ScenarioResultRow,
  type ScenarioStatus,
} from "@/lib/product-case-transfer-runner";

export const Route = createFileRoute("/product-case-transfer")({
  head: () => ({
    meta: [
      { title: "Product Case Transfer Tool" },
      {
        name: "description",
        content:
          "Upload product-case files, validate them against the framework schema, and prepare them for circular strategy evaluation.",
      },
    ],
  }),
  component: ProductCaseTransferPage,
});

// ---- Schema definition ---------------------------------------------------

type SchemaSpec = Record<string, string[]>;

const REQUIRED_SCHEMA: SchemaSpec = {
  "part_input_data.csv": [
    "part",
    "mass_m_kg",
    "new_replacement_mass_kg",
    "baseline_virgin_feedstock_kg",
    "recycling_recovery_rate",
    "unrecoverable_eol_fraction",
    "new_subpart_replacement_cost",
    "currency",
  ],
  "defect_state_mapping.csv": ["part", "defect_state", "defect_attribute", "output"],
  "vat_process_input.csv": [
    "vat",
    "vat_class",
    "currency",
    "vat_process_cost",
    "virgin_material_input_factor_of_m",
    "fixed_material_input_kg",
    "process_waste_factor_of_m",
    "fixed_process_waste_kg",
    "material_input_counts_as_v",
    "cost_confidence",
    "source_note",
  ],
};

// Key columns that must never contain blank values.
const KEY_COLUMNS: SchemaSpec = {
  "part_input_data.csv": ["part"],
  "defect_state_mapping.csv": ["part", "defect_state", "defect_attribute", "output"],
  "vat_process_input.csv": ["vat"],
};

const VALID_DEFECT_ATTRIBUTE_LIST = [
  "material_loss",
  "surface_wear",
  "crack_fracture",
  "dimensional_deviation",
  "deformation_distortion",
  "contamination_deposit",
  "seizure_motion_impairment",
  "broken_feature",
  "structural_section",
  "rotating_surface",
  "flow_surface",
  "bore_seat",
  "interface_joint",
  "fastening_feature",
  "sensing_feature",
].join(", ");

// Fixed framework defect attribute vocabulary.
const FIXED_DEFECT_ATTRIBUTES = new Set<string>([
  "material_loss",
  "surface_wear",
  "crack_fracture",
  "dimensional_deviation",
  "deformation_distortion",
  "contamination_deposit",
  "seizure_motion_impairment",
  "broken_feature",
  "structural_section",
  "rotating_surface",
  "flow_surface",
  "bore_seat",
  "interface_joint",
  "fastening_feature",
  "sensing_feature",
]);

type ParsedCsv = {
  headers: string[];
  rows: Record<string, string>[];
  parseErrors: string[];
};

type ValidationRow = {
  file: string;
  detected: boolean;
  required: string[];
  missing: string[];
  emptyColumns: string[];
  blankKeyColumns: string[];
  status: "pass" | "warning" | "fail";
};

type UploadMessage = { level: "error" | "warning"; text: string };

type AttributeCorrection = {
  attribute: string;
  whyInvalid: string;
  suggestedAction: string;
};

// ---- Helpers -------------------------------------------------------------

/** Normalize part names for relationship matching only (does not mutate uploads). */
function normalizePartNameForMatching(name: string): string {
  let n = name.trim().toLowerCase();
  // Replace common punctuation/separators with spaces.
  n = n.replace(/[/\-_,.;:&|\\]/g, " ");
  // Remove parentheses/brackets but keep their contents.
  n = n.replace(/[()[\]{}]/g, " ");
  // Collapse whitespace.
  n = n.replace(/\s+/g, " ").trim();
  // Synonyms → canonical key.
  if (n === "rotating wheel" || n === "impeller rotating wheel") {
    n = "impeller rotating wheel";
  }
  return n;
}

function getUnknownAttributeCorrection(attr: string): AttributeCorrection {
  const trimmed = attr.trim();
  const lower = trimmed.toLowerCase();
  if (lower === "replacement_only_likely") {
    return {
      attribute: trimmed,
      whyInvalid: "Replacement judgement/consequence, not a defect mechanism.",
      suggestedAction:
        "replacement_only_likely is not a valid defect attribute. It is a replacement judgement/consequence, not an observed defect mechanism. Move it to a notes/comment column, or replace it with the underlying technical defect attribute.",
    };
  }
  return {
    attribute: trimmed,
    whyInvalid: `"${trimmed}" is not part of the fixed framework defect vocabulary.`,
    suggestedAction: `Move it to a notes/comment column, or map the underlying defect reason to one of the allowed defect attributes: ${VALID_DEFECT_ATTRIBUTE_LIST}.`,
  };
}

async function readCsvFile(file: File): Promise<ParsedCsv> {
  const text = await file.text();
  return parseCsvText(text);
}

function parseCsvText(text: string): ParsedCsv {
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

function isBlank(value: string | undefined | null): boolean {
  return value == null || String(value).trim() === "";
}

// Normalize Yes/No output (case-insensitive). Returns null when invalid.
function normalizeOutput(value: string | undefined | null): "Yes" | "No" | null {
  if (value == null) return null;
  const v = String(value).trim().toLowerCase();
  if (v === "yes") return "Yes";
  if (v === "no") return "No";
  return null;
}

function distinctNonBlank(rows: Record<string, string>[], col: string): Set<string> {
  const set = new Set<string>();
  for (const r of rows) {
    const v = r[col];
    if (!isBlank(v)) set.add(String(v).trim());
  }
  return set;
}

function summarizeValues(values: string[], limit = 6): string {
  if (values.length <= limit) return values.join(", ");
  return `${values.slice(0, limit).join(", ")} (+${values.length - limit} more)`;
}

// ---- Component -----------------------------------------------------------

function ProductCaseTransferPage() {
  const [csvFiles, setCsvFiles] = useState<Record<string, ParsedCsv>>({});
  const [remanInventory, setRemanInventory] = useState<RemanInventoryResult | null>(null);
  const [selectedVariant, setSelectedVariant] = useState<string>("");
  const [uploadMessages, setUploadMessages] = useState<UploadMessage[]>([]);
  const [scenarioResults, setScenarioResults] = useState<ScenarioResultRow[] | null>(null);
  const [masterLoad, setMasterLoad] = useState<FrameworkMasterLoadResult | null>(null);
  const [masterLoading, setMasterLoading] = useState(false);
  const [busy, setBusy] = useState(false);

  const csvInputRef = useRef<HTMLInputElement>(null);
  const docInputRef = useRef<HTMLInputElement>(null);

  const handleCsvUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setBusy(true);
    const messages: UploadMessage[] = [];
    try {
      const next: Record<string, ParsedCsv> = { ...csvFiles };
      const seenThisBatch = new Set<string>();

      const addCsv = (base: string, parsed: ParsedCsv) => {
        if (next[base] || seenThisBatch.has(base)) {
          const note = REQUIRED_SCHEMA[base] ? " (required CSV)" : "";
          messages.push({
            level: "warning",
            text: `Duplicate file "${base}"${note} was uploaded — the latest version replaced the previous one.`,
          });
        }
        seenThisBatch.add(base);
        if (parsed.parseErrors.length > 0) {
          messages.push({
            level: "error",
            text: `Parse error in "${base}": ${summarizeValues(parsed.parseErrors, 3)}`,
          });
        }
        next[base] = parsed;
      };

      for (const file of Array.from(files)) {
        const lower = file.name.toLowerCase();
        if (lower.endsWith(".zip")) {
          let zip: JSZip;
          try {
            zip = await JSZip.loadAsync(file);
          } catch {
            messages.push({
              level: "error",
              text: `Could not open ZIP "${file.name}". The file may be corrupt or not a valid archive.`,
            });
            continue;
          }
          for (const entry of Object.values(zip.files)) {
            if (entry.dir) continue;
            const base = entry.name.split("/").pop() ?? entry.name;
            if (!base.toLowerCase().endsWith(".csv")) {
              messages.push({
                level: "warning",
                text: `Skipped non-CSV entry "${base}" inside "${file.name}".`,
              });
              continue;
            }
            try {
              const text = await entry.async("string");
              addCsv(base, parseCsvText(text));
            } catch {
              messages.push({
                level: "error",
                text: `Could not read "${base}" from "${file.name}".`,
              });
            }
          }
        } else if (lower.endsWith(".csv")) {
          try {
            addCsv(file.name, await readCsvFile(file));
          } catch {
            messages.push({
              level: "error",
              text: `Could not read CSV "${file.name}".`,
            });
          }
        } else {
          messages.push({
            level: "warning",
            text: `Unsupported file type: "${file.name}". Expected .csv or .zip.`,
          });
        }
      }
      setCsvFiles(next);
      setUploadMessages(messages);
      setScenarioResults(null);
    } finally {
      setBusy(false);
      if (csvInputRef.current) csvInputRef.current.value = "";
    }
  };

  const handleDocZipUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setBusy(true);
    const messages: UploadMessage[] = [];
    try {
      const zipFiles: File[] = [];
      for (const file of Array.from(files)) {
        if (file.name.toLowerCase().endsWith(".zip")) {
          zipFiles.push(file);
        } else {
          messages.push({
            level: "warning",
            text: `Unsupported file type: "${file.name}". Expected a .zip archive.`,
          });
        }
      }
      if (zipFiles.length === 0) {
        setUploadMessages(messages);
        return;
      }

      const inventory = await buildRemanInventoryFromZipFiles(zipFiles);
      setRemanInventory(inventory);
      setSelectedVariant("");
      for (const w of inventory.parseWarnings) {
        messages.push({ level: "warning", text: w });
      }
      setUploadMessages(messages);
    } finally {
      setBusy(false);
      if (docInputRef.current) docInputRef.current.value = "";
    }
  };

  const handleReset = () => {
    setCsvFiles({});
    setRemanInventory(null);
    setSelectedVariant("");
    setUploadMessages([]);
    setScenarioResults(null);
    setMasterLoad(null);
    setBusy(false);
    if (csvInputRef.current) csvInputRef.current.value = "";
    if (docInputRef.current) docInputRef.current.value = "";
  };

  const handleLoadMasterTables = async () => {
    setMasterLoading(true);
    try {
      const result = await loadFrameworkMasterTables();
      setMasterLoad(result);
      setScenarioResults(null);
    } finally {
      setMasterLoading(false);
    }
  };

  // ---- Validation --------------------------------------------------------

  const validation = useMemo(() => {
    const rows: ValidationRow[] = [];
    const blankKeyMessages: string[] = [];

    for (const [file, required] of Object.entries(REQUIRED_SCHEMA)) {
      const parsed = csvFiles[file];
      const keys = KEY_COLUMNS[file] ?? [];

      if (!parsed) {
        rows.push({
          file,
          detected: false,
          required,
          missing: required,
          emptyColumns: [],
          blankKeyColumns: [],
          status: "fail",
        });
        continue;
      }

      const headerSet = new Set(parsed.headers.map((h) => h.trim()));
      const missing = required.filter((c) => !headerSet.has(c));
      const present = required.filter((c) => headerSet.has(c));

      // Required columns present but entirely blank across all rows.
      const emptyColumns = present.filter(
        (c) => parsed.rows.length > 0 && parsed.rows.every((r) => isBlank(r[c])),
      );

      // Key columns with at least one blank value.
      const blankKeyColumns: string[] = [];
      for (const key of keys) {
        if (!headerSet.has(key)) continue;
        const blankCount = parsed.rows.filter((r) => isBlank(r[key])).length;
        if (blankCount > 0) {
          blankKeyColumns.push(key);
          blankKeyMessages.push(
            `${file}: key column "${key}" has ${blankCount} blank value(s).`,
          );
        }
      }

      // Non-key blanks → warning only.
      const nonKeyBlank = present.some(
        (c) => !keys.includes(c) && parsed.rows.some((r) => isBlank(r[c])),
      );

      let status: ValidationRow["status"];
      if (missing.length > 0 || emptyColumns.length > 0 || blankKeyColumns.length > 0) {
        status = "fail";
      } else if (nonKeyBlank) {
        status = "warning";
      } else {
        status = "pass";
      }

      rows.push({
        file,
        detected: true,
        required,
        missing,
        emptyColumns,
        blankKeyColumns,
        status,
      });
    }

    // ---- Relationship validation ----
    const partInput = csvFiles["part_input_data.csv"];
    const defectMap = csvFiles["defect_state_mapping.csv"];

    const relationshipErrors: string[] = [];
    const aliasPartWarnings: string[] = [];
    const unknownAttributes: string[] = [];
    const attributeCorrections: AttributeCorrection[] = [];
    const invalidOutputs: string[] = [];

    // Fixed defect attribute + output validation on defect_state_mapping.csv.
    if (defectMap) {
      const unknown = new Set<string>();
      const badOutputs = new Set<string>();
      for (const r of defectMap.rows) {
        const attr = r["defect_attribute"];
        if (!isBlank(attr) && !FIXED_DEFECT_ATTRIBUTES.has(String(attr).trim().toLowerCase())) {
          unknown.add(String(attr).trim());
        }
        const out = r["output"];
        if (!isBlank(out) && normalizeOutput(out) == null) {
          badOutputs.add(String(out).trim());
        }
      }
      unknownAttributes.push(...unknown);
      for (const attr of unknown) {
        attributeCorrections.push(getUnknownAttributeCorrection(attr));
      }
      invalidOutputs.push(...badOutputs);
    }

    if (partInput && defectMap) {
      const partNormToOriginal = new Map<string, Set<string>>();
      for (const r of partInput.rows) {
        if (isBlank(r["part"])) continue;
        const orig = String(r["part"]).trim();
        const norm = normalizePartNameForMatching(orig);
        if (!partNormToOriginal.has(norm)) partNormToOriginal.set(norm, new Set());
        partNormToOriginal.get(norm)!.add(orig);
      }

      const partInputOriginals = distinctNonBlank(partInput.rows, "part");
      const defectPartsSeen = new Set<string>();
      const aliasMsgSeen = new Set<string>();
      const orphan = new Set<string>();

      for (const r of defectMap.rows) {
        if (isBlank(r["part"])) continue;
        const defectPartOrig = String(r["part"]).trim();
        if (defectPartsSeen.has(defectPartOrig)) continue;
        defectPartsSeen.add(defectPartOrig);

        if (partInputOriginals.has(defectPartOrig)) continue;

        const defectNorm = normalizePartNameForMatching(defectPartOrig);
        const inputOriginals = partNormToOriginal.get(defectNorm);

        if (inputOriginals && inputOriginals.size > 0) {
          const matchedTo = [...inputOriginals].sort()[0];
          const msg = `Part name matched by normalization: ${defectPartOrig} \u2194 ${matchedTo}`;
          if (!aliasMsgSeen.has(msg)) {
            aliasMsgSeen.add(msg);
            aliasPartWarnings.push(msg);
          }
        } else {
          orphan.add(defectPartOrig);
        }
      }

      if (orphan.size > 0) {
        relationshipErrors.push(
          `defect_state_mapping.csv references part(s) not in part_input_data.csv: ${summarizeValues([...orphan])}`,
        );
      }
    }

    // Non-key blank warnings collected for the summary.
    const warnings: string[] = [];
    for (const row of rows) {
      if (row.status === "warning") {
        warnings.push(`${row.file}: contains blank values in non-key columns.`);
      }
    }
    warnings.push(...aliasPartWarnings);

    const filesDetected = rows.filter((r) => r.detected).length;
    const totalMissingColumns = rows.reduce((sum, r) => sum + r.missing.length, 0);

    const hasFail =
      rows.some((r) => r.status === "fail") ||
      relationshipErrors.length > 0 ||
      unknownAttributes.length > 0 ||
      invalidOutputs.length > 0;
    const hasWarning =
      rows.some((r) => r.status === "warning") ||
      aliasPartWarnings.length > 0 ||
      warnings.length > aliasPartWarnings.length;

    const overall: "pass" | "warning" | "fail" = hasFail
      ? "fail"
      : hasWarning
        ? "warning"
        : "pass";

    return {
      rows,
      relationshipErrors,
      aliasPartWarnings,
      unknownAttributes,
      attributeCorrections,
      invalidOutputs,
      blankKeyMessages,
      warnings,
      filesDetected,
      totalMissingColumns,
      overall,
    };
  }, [csvFiles]);

  const partInput = csvFiles["part_input_data.csv"];
  const defectMap = csvFiles["defect_state_mapping.csv"];
  const vatInput = csvFiles["vat_process_input.csv"];

  const stats = useMemo(() => {
    const parts = new Set<string>();
    partInput?.rows.forEach((r) => r.part && parts.add(r.part));
    const defectStates = new Set<string>();
    defectMap?.rows.forEach((r) => r.defect_state && defectStates.add(r.defect_state));
    return {
      parts: parts.size,
      defectStates: defectStates.size,
      partDefectRows: defectMap?.rows.length ?? 0,
      vatRows: vatInput?.rows.length ?? 0,
    };
  }, [partInput, defectMap, vatInput]);

  const variantFilter = selectedVariant || null;

  const filteredRemanFiles = useMemo(
    () => (remanInventory ? filterFilesByVariant(remanInventory.files, variantFilter) : []),
    [remanInventory, variantFilter],
  );

  const filteredBomRows = useMemo(
    () => (remanInventory ? filterInventoryByVariant(remanInventory.bomRows, variantFilter) : []),
    [remanInventory, variantFilter],
  );

  const filteredAcceptanceRows = useMemo(
    () =>
      remanInventory
        ? filterInventoryByVariant(remanInventory.acceptanceRows, variantFilter)
        : [],
    [remanInventory, variantFilter],
  );

  const filteredRowsNeedingReview = useMemo(() => {
    const needsReview = (c: ExtractionConfidence) => c === "Low" || c === "Medium";
    return (
      filteredBomRows.filter((r) => needsReview(r.extractionConfidence)).length +
      filteredAcceptanceRows.filter((r) => needsReview(r.extractionConfidence)).length
    );
  }, [filteredBomRows, filteredAcceptanceRows]);

  const hasUploads =
    Object.keys(csvFiles).length > 0 || remanInventory != null || masterLoad != null;
  const validationOk = validation.overall === "pass" || validation.overall === "warning";
  const frameworkMastersLoaded = masterLoad?.ok === true;
  const canRunEvaluation =
    validationOk && frameworkMastersLoaded && !!partInput && !!defectMap && !!vatInput;

  const masterPanelStatus = ((): string => {
    if (masterLoading) return "Loading…";
    if (masterLoad == null) return "Not loaded";
    if (masterLoad.ok) return "Loaded";
    if (masterLoad.status === "missing_files") return "Missing files";
    if (masterLoad.status === "parse_errors") return "Parse errors";
    if (masterLoad.status === "fetch_error") return "Fetch errors";
    return "Not loaded";
  })();

  const handleRunEvaluation = () => {
    if (!partInput || !defectMap || !vatInput || !frameworkMastersLoaded) return;
    setScenarioResults(
      runTransferTestEvaluator({
        partInput,
        defectMap,
        vatInput,
        frameworkMastersLoaded: true,
      }),
    );
  };

  return (
    <div className="min-h-screen bg-background">
      <div className="container mx-auto max-w-6xl px-4 py-10 space-y-8">
        {/* Header */}
        <header className="space-y-3">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="space-y-3">
              <h1 className="text-3xl font-bold tracking-tight">Product Case Transfer Tool</h1>
              <p className="text-muted-foreground">
                Upload product-case files, validate them against the framework schema, and prepare
                them for circular strategy evaluation.
              </p>
            </div>
            <Button variant="outline" onClick={handleReset} disabled={busy || !hasUploads}>
              Reset session
            </Button>
          </div>
          <Alert>
            <AlertTitle>Session-only prototype</AlertTitle>
            <AlertDescription>
              This prototype does not write to Supabase. Uploaded files are processed only in the
              current session.
            </AlertDescription>
          </Alert>
        </header>

        {/* Upload messages */}
        {uploadMessages.length > 0 && (
          <Alert variant={uploadMessages.some((m) => m.level === "error") ? "destructive" : "default"}>
            <AlertTitle>
              {uploadMessages.some((m) => m.level === "error")
                ? "Upload issues detected"
                : "Upload warnings"}
            </AlertTitle>
            <AlertDescription>
              <ul className="list-disc pl-5 space-y-1">
                {uploadMessages.map((m, i) => (
                  <li key={i} className="text-sm">
                    <span className="font-medium">{m.level === "error" ? "Error: " : "Warning: "}</span>
                    {m.text}
                  </li>
                ))}
              </ul>
            </AlertDescription>
          </Alert>
        )}

        {/* Upload section */}
        <div className="grid gap-6 md:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle>Option A — Model-ready CSV bundle</CardTitle>
              <CardDescription>
                Upload individual CSV files or one ZIP containing the three required CSVs.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <input
                ref={csvInputRef}
                type="file"
                multiple
                accept=".csv,.zip"
                disabled={busy}
                onChange={(e) => handleCsvUpload(e.target.files)}
                className="block w-full text-sm file:mr-3 file:rounded-md file:border file:border-input file:bg-secondary file:px-3 file:py-1.5 file:text-sm file:font-medium hover:file:bg-secondary/80"
              />
              <p className="text-xs text-muted-foreground">
                Required uploads: part_input_data.csv, defect_state_mapping.csv,
                vat_process_input.csv
              </p>
              <p className="text-xs text-muted-foreground">
                Generated after framework execution (not uploaded): scenario_results_baseline.csv,
                scenario_results_full.csv, validation_expected_counts.csv
              </p>
              {Object.keys(csvFiles).length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {Object.keys(csvFiles).map((n) => (
                    <Badge key={n} variant="secondary">
                      {n}
                    </Badge>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Option B — Reman document ZIP</CardTitle>
              <CardDescription>
                Upload a reman product ZIP (e.g. Starter.zip). Phase 1 inventories structure,
                classifies files, and previews draft Excel extractions — no CSV generation yet.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <input
                ref={docInputRef}
                type="file"
                multiple
                accept=".zip,application/zip"
                disabled={busy}
                onChange={(e) => handleDocZipUpload(e.target.files)}
                className="block w-full text-sm file:mr-3 file:rounded-md file:border file:border-input file:bg-secondary file:px-3 file:py-1.5 file:text-sm file:font-medium hover:file:bg-secondary/80"
              />
              <p className="text-xs text-muted-foreground">
                Parses .xlsx BOM and acceptance-criteria sheets heuristically. PDF/DOCX are listed
                only in this phase.
              </p>
              {remanInventory != null && (
                <p className="text-xs text-muted-foreground">
                  {remanInventory.totalZipEntries} file(s) in {remanInventory.zipFilesDetected} ZIP
                  {remanInventory.zipFilesDetected === 1 ? "" : "s"} —{" "}
                  {remanInventory.productVariants.length} variant
                  {remanInventory.productVariants.length === 1 ? "" : "s"} detected.
                </p>
              )}
            </CardContent>
          </Card>
        </div>

        {/* Validation summary */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-3">
              Validation summary
              <StatusBadge status={validation.overall} />
            </CardTitle>
            <CardDescription>
              Aggregated schema, key, relationship, and vocabulary checks.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid grid-cols-2 gap-4 md:grid-cols-3">
              <Stat label="Required files detected" value={`${validation.filesDetected}/3`} />
              <Stat label="Total missing columns" value={validation.totalMissingColumns} />
              <Stat label="Relationship errors" value={validation.relationshipErrors.length} />
              <Stat label="Unknown defect attributes" value={validation.unknownAttributes.length} />
              <Stat label="Blank key values" value={validation.blankKeyMessages.length} />
              <Stat label="Warnings" value={validation.warnings.length} />
            </div>

            {validation.blankKeyMessages.length > 0 && (
              <IssueList title="Blank key values" items={validation.blankKeyMessages} />
            )}
            {validation.relationshipErrors.length > 0 && (
              <IssueList title="Relationship errors" items={validation.relationshipErrors} />
            )}
            {validation.aliasPartWarnings.length > 0 && (
              <IssueList
                title="Alias / normalized part-name matches"
                items={validation.aliasPartWarnings}
                muted
              />
            )}
            {validation.invalidOutputs.length > 0 && (
              <IssueList
                title="Invalid output values (must be Yes/No)"
                items={[summarizeValues(validation.invalidOutputs)]}
              />
            )}
            {validation.warnings.length > 0 && (
              <IssueList title="Warnings" items={validation.warnings} muted />
            )}
          </CardContent>
        </Card>

        {/* Suggested corrections for unknown defect attributes */}
        {validation.attributeCorrections.length > 0 && (
          <Card>
            <CardHeader>
              <CardTitle>Suggested corrections</CardTitle>
              <CardDescription>
                Unknown defect attributes block validation Pass. Fix these before running the
                framework.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <SuggestedCorrectionsTable corrections={validation.attributeCorrections} />
            </CardContent>
          </Card>
        )}

        {/* Validation table */}
        <Card>
          <CardHeader>
            <CardTitle>Schema validation</CardTitle>
            <CardDescription>Per-file header and key-column validation.</CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>File</TableHead>
                  <TableHead>Detected?</TableHead>
                  <TableHead>Required columns present?</TableHead>
                  <TableHead>Missing columns</TableHead>
                  <TableHead>Empty / blank-key columns</TableHead>
                  <TableHead>Status</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {validation.rows.map((v) => (
                  <TableRow key={v.file}>
                    <TableCell className="font-mono text-xs">{v.file}</TableCell>
                    <TableCell>{v.detected ? "Yes" : "No"}</TableCell>
                    <TableCell>
                      {v.detected
                        ? `${v.required.length - v.missing.length}/${v.required.length}`
                        : "\u2014"}
                    </TableCell>
                    <TableCell className="text-xs">
                      {v.missing.length ? v.missing.join(", ") : "\u2014"}
                    </TableCell>
                    <TableCell className="text-xs">
                      {v.emptyColumns.length || v.blankKeyColumns.length
                        ? [...v.emptyColumns, ...v.blankKeyColumns].join(", ")
                        : "\u2014"}
                    </TableCell>
                    <TableCell>
                      <StatusBadge status={v.status} />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>

        {/* Data preview */}
        {(partInput || defectMap) && (
          <Card>
            <CardHeader>
              <CardTitle>Data preview</CardTitle>
              <CardDescription>Quick look at the uploaded product case.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
                <Stat label="Parts" value={stats.parts} />
                <Stat label="Defect states" value={stats.defectStates} />
                <Stat label="Part–defect rows" value={stats.partDefectRows} />
                <Stat label="VAT process rows" value={stats.vatRows} />
              </div>

              {partInput && <PreviewTable title="part_input_data.csv (first 10)" data={partInput} />}
              {defectMap && (
                <PreviewTable title="defect_state_mapping.csv (first 10)" data={defectMap} />
              )}
            </CardContent>
          </Card>
        )}

        {/* Framework master files */}
        <Card>
          <CardHeader>
            <CardTitle>Framework master files</CardTitle>
            <CardDescription>
              Fixed framework logic from{" "}
              <span className="font-mono text-xs">public/framework/master/</span> (not user
              uploads).
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex flex-wrap items-center gap-3">
              <span className="text-sm text-muted-foreground">Status:</span>
              <MasterLoadStatusBadge status={masterPanelStatus} />
            </div>
            <ul className="list-disc pl-5 text-xs text-muted-foreground space-y-1 font-mono">
              {FRAMEWORK_MASTER_FILES.map((f) => (
                <li key={f}>{f}</li>
              ))}
            </ul>
            <Button
              variant="secondary"
              disabled={masterLoading || busy}
              onClick={handleLoadMasterTables}
            >
              {masterLoading ? "Loading…" : "Load framework master tables"}
            </Button>
            {masterLoad?.ok && (
              <div className="overflow-x-auto rounded-md border">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Master file</TableHead>
                      <TableHead>Columns</TableHead>
                      <TableHead>Rows</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {getFrameworkMasterRowCounts(masterLoad).map((row) => (
                      <TableRow key={row.file}>
                        <TableCell className="font-mono text-xs">{row.file}</TableCell>
                        <TableCell className="text-xs">{row.headerCount}</TableCell>
                        <TableCell className="text-xs">{row.rowCount}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            )}
            {masterLoad != null && !masterLoad.ok && (
              <Alert variant="destructive">
                <AlertTitle>Framework master files could not be loaded</AlertTitle>
                <AlertDescription className="space-y-2">
                  {masterLoad.status === "missing_files" && (
                    <div>
                      <p className="text-sm font-medium">Missing files:</p>
                      <ul className="list-disc pl-5 text-sm">
                        {masterLoad.missingFiles.map((f) => (
                          <li key={f} className="font-mono">
                            public/framework/master/{f}
                          </li>
                        ))}
                      </ul>
                      <p className="mt-2 text-sm">
                        Add the five master CSV files to{" "}
                        <span className="font-mono">public/framework/master/</span> and reload.
                      </p>
                    </div>
                  )}
                  {masterLoad.fetchErrors.length > 0 && (
                    <ul className="list-disc pl-5 text-sm space-y-1">
                      {masterLoad.fetchErrors.map((e) => (
                        <li key={e.file}>
                          <span className="font-mono">{e.file}</span>: {e.message}
                        </li>
                      ))}
                    </ul>
                  )}
                  {masterLoad.parseErrors.length > 0 && (
                    <div>
                      <p className="text-sm font-medium">Parse errors:</p>
                      <ul className="list-disc pl-5 text-sm space-y-1">
                        {masterLoad.parseErrors.map((e) => (
                          <li key={e.file}>
                            <span className="font-mono">{e.file}</span>:{" "}
                            {summarizeValues(e.messages, 3)}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </AlertDescription>
              </Alert>
            )}
          </CardContent>
        </Card>

        {/* Transfer-test runner */}
        <Card>
          <CardHeader>
            <CardTitle>Run evaluation</CardTitle>
            <CardDescription>
              Session-only scenario preview from validated uploads (prototype screening mode).
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <Alert>
              <AlertTitle>Transfer-test runner (prototype)</AlertTitle>
              <AlertDescription>
                This first transfer-test runner validates uploaded product-case data and prepares
                scenario rows. VAT Keep/Drop screening and decision-variable scoring are not
                implemented yet. When master tables are loaded, the runner uses prototype screening
                only.
              </AlertDescription>
            </Alert>
            <Button disabled={!canRunEvaluation || busy || masterLoading} onClick={handleRunEvaluation}>
              Run framework evaluation
            </Button>
            {!validationOk && (
              <p className="text-sm text-muted-foreground">
                Resolve validation Fail status before running the transfer-test evaluator.
              </p>
            )}
            {validationOk && !frameworkMastersLoaded && (
              <p className="text-sm text-muted-foreground">
                Load framework master tables before running the transfer-test evaluator.
              </p>
            )}
            {canRunEvaluation && scenarioResults == null && (
              <p className="text-sm text-muted-foreground">
                Validation is {validation.overall} and framework masters are loaded. Click to generate
                the session scenario result table.
              </p>
            )}
            {/* TODO: normalize no-VAT values (None, "-", "—", blank) during model execution. */}
            {/* TODO: add generated validation report export. */}
            {/* TODO: add generated CSV download bundle. */}
          </CardContent>
        </Card>

        {scenarioResults != null && scenarioResults.length > 0 && (
          <Card>
            <CardHeader>
              <CardTitle>Session scenario results</CardTitle>
              <CardDescription>
                {scenarioResults.length} part–defect scenario
                {scenarioResults.length === 1 ? "" : "s"} — prototype screening mode. Framework
                master tables loaded; full evaluator wiring is the next step (not written to
                Supabase).
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="overflow-x-auto rounded-md border">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Part</TableHead>
                      <TableHead>Defect state</TableHead>
                      <TableHead>Active defect attributes</TableHead>
                      <TableHead>Candidate VAT count</TableHead>
                      <TableHead>Economic inputs available?</TableHead>
                      <TableHead>Status</TableHead>
                      <TableHead>Trace reason</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {scenarioResults.map((row) => (
                      <TableRow key={`${row.part}-${row.defectState}`}>
                        <TableCell className="text-xs">{row.part}</TableCell>
                        <TableCell className="text-xs">{row.defectState}</TableCell>
                        <TableCell className="max-w-[200px] text-xs">
                          {row.activeDefectAttributes}
                        </TableCell>
                        <TableCell className="text-xs">{row.candidateVatCount}</TableCell>
                        <TableCell className="text-xs">{row.economicInputsAvailable}</TableCell>
                        <TableCell>
                          <ScenarioStatusBadge status={row.status} />
                        </TableCell>
                        <TableCell className="min-w-[280px] text-xs text-muted-foreground">
                          {row.traceReason}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            </CardContent>
          </Card>
        )}

        {scenarioResults != null && scenarioResults.length === 0 && (
          <Alert>
            <AlertTitle>No scenarios generated</AlertTitle>
            <AlertDescription>
              defect_state_mapping.csv has no part + defect_state rows to evaluate.
            </AlertDescription>
          </Alert>
        )}

        {/* Reman document ZIP — Phase 1 inventory */}
        {remanInventory != null && (
          <>
            <Alert>
              <AlertTitle>Phase 1 — review warnings</AlertTitle>
              <AlertDescription>
                <ul className="list-disc pl-5 space-y-1 text-sm">
                  <li>PDF/DOCX parsing is not active in Phase 1.</li>
                  <li>Extracted rows are draft only and require human review.</li>
                  <li>Defect-attribute mapping to the fixed framework vocabulary is not performed yet.</li>
                  <li>Final CSV generation (part_input_data, defect_state_mapping) is not active yet.</li>
                  <li>Framework execution is not connected to document ZIP uploads yet.</li>
                </ul>
              </AlertDescription>
            </Alert>

            <Card>
              <CardHeader>
                <CardTitle>Extraction summary</CardTitle>
                <CardDescription>Document inventory and draft row counts from the reman ZIP.</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
                  <Stat label="ZIP files detected" value={remanInventory.zipFilesDetected} />
                  <Stat
                    label="Product variants detected"
                    value={remanInventory.productVariants.length}
                  />
                  <Stat label="BOM files detected" value={remanInventory.bomFilesDetected} />
                  <Stat
                    label="Acceptance criteria files detected"
                    value={remanInventory.acceptanceFilesDetected}
                  />
                  <Stat label="BOM rows extracted" value={remanInventory.bomRows.length} />
                  <Stat
                    label="Acceptance criteria rows extracted"
                    value={remanInventory.acceptanceRows.length}
                  />
                  <Stat label="Rows needing review" value={filteredRowsNeedingReview} />
                  <Stat label="ZIP entries (files)" value={remanInventory.totalZipEntries} />
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Product variants</CardTitle>
                <CardDescription>
                  Detected from ZIP folder structure (e.g. Components/Starter/PD-00015762.0/…).
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="max-w-md space-y-2">
                  <label className="text-sm font-medium" htmlFor="variant-select">
                    Select product variant
                  </label>
                  <Select
                    value={selectedVariant || "__all__"}
                    onValueChange={(v) => setSelectedVariant(v === "__all__" ? "" : v)}
                  >
                    <SelectTrigger id="variant-select">
                      <SelectValue placeholder="Select product variant" />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="__all__">All variants</SelectItem>
                      {remanInventory.productVariants.map((v) => (
                        <SelectItem key={v.productVariant} value={v.productVariant}>
                          {v.productFamily} — {v.productVariant}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <div className="overflow-x-auto rounded-md border">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Product family</TableHead>
                        <TableHead>Product variant</TableHead>
                        <TableHead>File count</TableHead>
                        <TableHead>Detected document types</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {remanInventory.productVariants.map((v) => (
                        <TableRow key={`${v.productFamily}-${v.productVariant}`}>
                          <TableCell className="text-xs">{v.productFamily}</TableCell>
                          <TableCell className="font-mono text-xs">{v.productVariant}</TableCell>
                          <TableCell className="text-xs">{v.fileCount}</TableCell>
                          <TableCell className="text-xs">
                            {v.detectedDocumentTypes.join(", ") || "—"}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>File classification</CardTitle>
                <CardDescription>
                  {filteredRemanFiles.length} file
                  {filteredRemanFiles.length === 1 ? "" : "s"}
                  {selectedVariant ? ` for ${selectedVariant}` : " (all variants)"}.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="overflow-x-auto rounded-md border">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>File path</TableHead>
                        <TableHead>Product variant</TableHead>
                        <TableHead>Detected type</TableHead>
                        <TableHead>Confidence</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {filteredRemanFiles.map((f) => (
                        <TableRow key={f.path}>
                          <TableCell className="max-w-[320px] font-mono text-xs break-all">
                            {f.path}
                          </TableCell>
                          <TableCell className="font-mono text-xs">
                            {f.productVariant ?? "Unassigned"}
                          </TableCell>
                          <TableCell>
                            <Badge variant="outline">{f.detectedType}</Badge>
                          </TableCell>
                          <TableCell>
                            <ClassificationConfidenceBadge confidence={f.confidence} />
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Draft BOM extraction</CardTitle>
                <CardDescription>
                  Heuristic rows from .xlsx Bill of Material files — for review only.
                </CardDescription>
              </CardHeader>
              <CardContent>
                {filteredBomRows.length === 0 ? (
                  <p className="text-sm text-muted-foreground">
                    No BOM rows extracted for the current selection.
                  </p>
                ) : (
                  <DraftBomTable rows={filteredBomRows} />
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Draft acceptance criteria extraction</CardTitle>
                <CardDescription>
                  Heuristic rows from .xlsx acceptance criteria files — for review only.
                </CardDescription>
              </CardHeader>
              <CardContent>
                {filteredAcceptanceRows.length === 0 ? (
                  <p className="text-sm text-muted-foreground">
                    No acceptance criteria rows extracted for the current selection.
                  </p>
                ) : (
                  <DraftAcceptanceTable rows={filteredAcceptanceRows} />
                )}
              </CardContent>
            </Card>
          </>
        )}

        {/* Fixed framework assumptions */}
        <Card>
          <CardHeader>
            <CardTitle>Fixed framework assumptions</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 text-sm">
            <p>The transfer tool assumes these framework-level files remain fixed in the app:</p>
            <ul className="list-disc pl-6 text-muted-foreground space-y-1 font-mono text-xs">
              <li>vat_capabilities.csv</li>
              <li>vat_mapping_attributes.csv</li>
              <li>decision_variable_mapping.csv</li>
              <li>vat_implementation_feasibility.csv</li>
              <li>strategy_utility_assumptions.csv</li>
            </ul>
            <p className="pt-2">Shared framework rules also remain fixed:</p>
            <ul className="list-disc pl-6 text-muted-foreground space-y-1">
              <li>same defect attribute vocabulary</li>
              <li>same decision variables</li>
              <li>same VAT capability library</li>
              <li>same VAT screening logic</li>
              <li>same circular strategy enablement rules</li>
              <li>same economic/MCI calculation structure</li>
            </ul>
            <p>Only product-case data changes:</p>
            <ul className="list-disc pl-6 text-muted-foreground space-y-1">
              <li>part names</li>
              <li>defect states</li>
              <li>active defect attributes</li>
              <li>part mass/cost values</li>
              <li>case-specific notes</li>
            </ul>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function MasterLoadStatusBadge({ status }: { status: string }) {
  if (status === "Loaded") {
    return <Badge className="bg-green-600 hover:bg-green-600">{status}</Badge>;
  }
  if (status === "Not loaded" || status === "Loading…") {
    return <Badge variant="secondary">{status}</Badge>;
  }
  return <Badge variant="destructive">{status}</Badge>;
}

function ScenarioStatusBadge({ status }: { status: ScenarioStatus }) {
  if (status === "Ready for framework execution") {
    return <Badge className="bg-green-600 hover:bg-green-600">Ready</Badge>;
  }
  if (status === "Mapping pending") {
    return (
      <Badge className="bg-yellow-500 hover:bg-yellow-500 text-black whitespace-nowrap">
        Mapping pending
      </Badge>
    );
  }
  return <Badge variant="destructive">Data insufficient</Badge>;
}

function StatusBadge({ status }: { status: ValidationRow["status"] }) {
  if (status === "pass") return <Badge className="bg-green-600 hover:bg-green-600">Pass</Badge>;
  if (status === "warning")
    return <Badge className="bg-yellow-500 hover:bg-yellow-500 text-black">Warning</Badge>;
  return <Badge variant="destructive">Fail</Badge>;
}

function Stat({ label, value }: { label: string; value: number | string }) {
  return (
    <div className="rounded-lg border p-4">
      <div className="text-2xl font-semibold">{value}</div>
      <div className="text-xs text-muted-foreground">{label}</div>
    </div>
  );
}

function SuggestedCorrectionsTable({ corrections }: { corrections: AttributeCorrection[] }) {
  return (
    <div className="overflow-x-auto rounded-md border">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Unknown attribute</TableHead>
            <TableHead>Why invalid</TableHead>
            <TableHead>Suggested action</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {corrections.map((c) => (
            <TableRow key={c.attribute}>
              <TableCell className="font-mono text-xs">{c.attribute}</TableCell>
              <TableCell className="text-xs">{c.whyInvalid}</TableCell>
              <TableCell className="text-xs">{c.suggestedAction}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}

function IssueList({ title, items, muted }: { title: string; items: string[]; muted?: boolean }) {
  return (
    <div className="space-y-1">
      <h4 className={`text-sm font-semibold ${muted ? "text-muted-foreground" : ""}`}>{title}</h4>
      <ul className="list-disc pl-5 space-y-1">
        {items.map((item, i) => (
          <li key={i} className="text-xs text-muted-foreground">
            {item}
          </li>
        ))}
      </ul>
    </div>
  );
}

function ClassificationConfidenceBadge({
  confidence,
}: {
  confidence: ClassificationConfidence;
}) {
  if (confidence === "High") {
    return <Badge className="bg-green-600 hover:bg-green-600">High</Badge>;
  }
  if (confidence === "Medium") {
    return (
      <Badge className="bg-yellow-500 hover:bg-yellow-500 text-black whitespace-nowrap">
        Medium
      </Badge>
    );
  }
  return <Badge variant="secondary">Low</Badge>;
}

function ExtractionConfidenceBadge({ confidence }: { confidence: ExtractionConfidence }) {
  return <ClassificationConfidenceBadge confidence={confidence} />;
}

function DraftBomTable({ rows }: { rows: DraftBomRow[] }) {
  const preview = rows.slice(0, 100);
  return (
    <div className="space-y-2">
      {rows.length > 100 && (
        <p className="text-xs text-muted-foreground">
          Showing first 100 of {rows.length} draft BOM rows.
        </p>
      )}
      <div className="overflow-x-auto rounded-md border">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Variant</TableHead>
              <TableHead>Source</TableHead>
              <TableHead>Sheet</TableHead>
              <TableHead>Row</TableHead>
              <TableHead>Part name</TableHead>
              <TableHead>Qty</TableHead>
              <TableHead>Reuse</TableHead>
              <TableHead>Replace</TableHead>
              <TableHead>Fn test</TableHead>
              <TableHead>AC ref</TableHead>
              <TableHead>Notes</TableHead>
              <TableHead>Confidence</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {preview.map((r, i) => (
              <TableRow key={`${r.sourceFile}-${r.sourceSheet}-${r.sourceRow}-${i}`}>
                <TableCell className="font-mono text-xs">{r.productVariant}</TableCell>
                <TableCell className="max-w-[160px] text-xs break-all">{r.sourceFile}</TableCell>
                <TableCell className="text-xs">{r.sourceSheet}</TableCell>
                <TableCell className="text-xs">{r.sourceRow}</TableCell>
                <TableCell className="text-xs">{r.partName}</TableCell>
                <TableCell className="text-xs">{r.quantity || "—"}</TableCell>
                <TableCell className="text-xs">{r.reuseFlag || "—"}</TableCell>
                <TableCell className="text-xs">{r.replaceFlag || "—"}</TableCell>
                <TableCell className="text-xs">{r.functionTestFlag || "—"}</TableCell>
                <TableCell className="max-w-[120px] text-xs">{r.acceptanceCriteriaReference || "—"}</TableCell>
                <TableCell className="max-w-[120px] text-xs">{r.notes || "—"}</TableCell>
                <TableCell>
                  <ExtractionConfidenceBadge confidence={r.extractionConfidence} />
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </div>
  );
}

function DraftAcceptanceTable({ rows }: { rows: DraftAcceptanceRow[] }) {
  const preview = rows.slice(0, 100);
  return (
    <div className="space-y-2">
      {rows.length > 100 && (
        <p className="text-xs text-muted-foreground">
          Showing first 100 of {rows.length} draft acceptance criteria rows.
        </p>
      )}
      <div className="overflow-x-auto rounded-md border">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Variant</TableHead>
              <TableHead>Source</TableHead>
              <TableHead>Sheet</TableHead>
              <TableHead>Row</TableHead>
              <TableHead>Part name</TableHead>
              <TableHead>Defect / criterion</TableHead>
              <TableHead>Accept / reject</TableHead>
              <TableHead>Inspection</TableHead>
              <TableHead>Notes</TableHead>
              <TableHead>Confidence</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {preview.map((r, i) => (
              <TableRow key={`${r.sourceFile}-${r.sourceSheet}-${r.sourceRow}-${i}`}>
                <TableCell className="font-mono text-xs">{r.productVariant}</TableCell>
                <TableCell className="max-w-[160px] text-xs break-all">{r.sourceFile}</TableCell>
                <TableCell className="text-xs">{r.sourceSheet}</TableCell>
                <TableCell className="text-xs">{r.sourceRow}</TableCell>
                <TableCell className="text-xs">{r.partName || "—"}</TableCell>
                <TableCell className="max-w-[200px] text-xs">{r.rawDefectCriterionText || "—"}</TableCell>
                <TableCell className="text-xs">{r.acceptRejectWording || "—"}</TableCell>
                <TableCell className="text-xs">{r.inspectionMethod || "—"}</TableCell>
                <TableCell className="max-w-[120px] text-xs">{r.notes || "—"}</TableCell>
                <TableCell>
                  <ExtractionConfidenceBadge confidence={r.extractionConfidence} />
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </div>
  );
}

function PreviewTable({ title, data }: { title: string; data: ParsedCsv }) {
  const rows = data.rows.slice(0, 10);
  return (
    <div className="space-y-2">
      <h4 className="text-sm font-semibold">{title}</h4>
      <div className="overflow-x-auto rounded-md border">
        <Table>
          <TableHeader>
            <TableRow>
              {data.headers.map((h) => (
                <TableHead key={h} className="whitespace-nowrap text-xs">
                  {h}
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((r, i) => (
              <TableRow key={i}>
                {data.headers.map((h) => (
                  <TableCell key={h} className="whitespace-nowrap text-xs">
                    {r[h] ?? ""}
                  </TableCell>
                ))}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </div>
  );
}
