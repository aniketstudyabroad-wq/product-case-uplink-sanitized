/**

 * Session-only in-memory evaluator for /product-case-transfer.

 * Uses validated uploaded CSVs; does not write to Supabase.

 */



// TODO: consume loaded vat_capabilities for screening

// TODO: consume loaded vat_mapping_attributes for treatment applicability/restoration sufficiency

// TODO: consume loaded decision_variable_mapping for DV evaluation

// TODO: consume loaded vat_implementation_feasibility for implementation feasibility

// TODO: consume loaded strategy_utility_assumptions for MCI utility logic

// TODO: compute actual VAT Keep/Drop

// TODO: compute decision-variable results

// TODO: compute final CS and economics



export type ScenarioStatus =

  | "Ready for framework execution"

  | "Mapping pending"

  | "Data insufficient";



export type ScenarioResultRow = {

  part: string;

  defectState: string;

  activeDefectAttributes: string;

  candidateVatCount: number;

  economicInputsAvailable: "Yes" | "No";

  status: ScenarioStatus;

  traceReason: string;

};



export type ParsedCsvInput = {

  headers: string[];

  rows: Record<string, string>[];

};



function isBlank(value: string | undefined | null): boolean {

  return value == null || String(value).trim() === "";

}



function normalizeOutput(value: string | undefined | null): "Yes" | "No" | null {

  if (value == null) return null;

  const v = String(value).trim().toLowerCase();

  if (v === "yes") return "Yes";

  if (v === "no") return "No";

  return null;

}



/** Same rules as route relationship matching (matching only). */

function normalizePartNameForMatching(name: string): string {

  let n = name.trim().toLowerCase();

  n = n.replace(/[/\-_,.;:&|\\]/g, " ");

  n = n.replace(/[()[\]{}]/g, " ");

  n = n.replace(/\s+/g, " ").trim();

  if (n === "rotating wheel" || n === "impeller rotating wheel") {

    n = "impeller rotating wheel";

  }

  return n;

}



function findPartRow(

  partInput: ParsedCsvInput,

  partName: string,

): Record<string, string> | undefined {

  const trimmed = partName.trim();

  const exact = partInput.rows.find((r) => !isBlank(r["part"]) && String(r["part"]).trim() === trimmed);

  if (exact) return exact;

  const norm = normalizePartNameForMatching(trimmed);

  return partInput.rows.find(

    (r) => !isBlank(r["part"]) && normalizePartNameForMatching(String(r["part"])) === norm,

  );

}



function distinctVatCount(vatInput: ParsedCsvInput): number {

  const vats = new Set<string>();

  for (const r of vatInput.rows) {

    if (!isBlank(r["vat"])) vats.add(String(r["vat"]).trim());

  }

  return vats.size;

}



type PartDefectScenario = {

  part: string;

  defectState: string;

  activeAttributes: string[];

};



function buildPartDefectScenarios(defectMap: ParsedCsvInput): PartDefectScenario[] {

  const map = new Map<string, PartDefectScenario>();



  for (const r of defectMap.rows) {

    if (isBlank(r["part"]) || isBlank(r["defect_state"])) continue;

    const part = String(r["part"]).trim();

    const defectState = String(r["defect_state"]).trim();

    const key = `${part}\0${defectState}`;

    if (!map.has(key)) {

      map.set(key, { part, defectState, activeAttributes: [] });

    }

    const scenario = map.get(key)!;

    if (normalizeOutput(r["output"]) === "Yes" && !isBlank(r["defect_attribute"])) {

      const attr = String(r["defect_attribute"]).trim();

      if (!scenario.activeAttributes.includes(attr)) {

        scenario.activeAttributes.push(attr);

      }

    }

  }



  return [...map.values()].sort((a, b) =>

    a.part.localeCompare(b.part) || a.defectState.localeCompare(b.defectState),

  );

}



function resolveScenarioStatus(

  activeAttributes: string[],

  economicInputsAvailable: boolean,

  frameworkMastersLoaded: boolean,

): ScenarioStatus {

  if (!economicInputsAvailable || activeAttributes.length === 0) {

    return "Data insufficient";

  }

  if (!frameworkMastersLoaded) {

    return "Mapping pending";

  }

  // Master tables loaded; full evaluator wiring (Keep/Drop, DV scoring) is next.

  return "Mapping pending";

}



function buildTraceReason(

  scenario: PartDefectScenario,

  candidateVatCount: number,

  economicInputsAvailable: boolean,

  frameworkMastersLoaded: boolean,

): string {

  const parts: string[] = [];

  const attrsLabel =

    scenario.activeAttributes.length > 0

      ? scenario.activeAttributes.join(", ")

      : "none";



  if (!economicInputsAvailable) {

    parts.push(

      "Missing part mass (mass_m_kg) and/or replacement cost (new_subpart_replacement_cost) in part_input_data.csv for this part.",

    );

  }

  if (scenario.activeAttributes.length === 0) {

    parts.push("No active defect attributes (output=Yes).");

  }



  if (scenario.activeAttributes.length > 0 && economicInputsAvailable) {

    parts.push(

      `Prototype screening mode: ${candidateVatCount} VAT candidate(s) from vat_process_input.csv evaluated as placeholders.`,

    );

    parts.push(

      `Active attributes (${attrsLabel}): each VAT candidate marked "Needs framework mapping" — Keep/Drop not computed (evaluator wiring pending).`,

    );

    parts.push("Decision-variable results: Pending framework mapping (scoring not implemented).");



    if (frameworkMastersLoaded) {

      parts.push(

        "Framework master tables loaded. Full evaluator wiring is the next step.",

      );

    } else {

      parts.push(

        "Load framework master tables before connecting VAT capability and decision-variable screening.",

      );

    }

  }



  return parts.join(" ");

}



/**

 * Baseline transfer-test runner: builds session scenario rows from uploaded CSVs.

 * Does not compute final circular strategy or validated Keep/Drop in prototype mode.

 */

export function runTransferTestEvaluator(input: {

  partInput: ParsedCsvInput;

  defectMap: ParsedCsvInput;

  vatInput: ParsedCsvInput;

  frameworkMastersLoaded: boolean;

}): ScenarioResultRow[] {

  const candidateVatCount = distinctVatCount(input.vatInput);

  const scenarios = buildPartDefectScenarios(input.defectMap);



  return scenarios.map((scenario) => {

    const partRow = findPartRow(input.partInput, scenario.part);

    const hasMass = partRow != null && !isBlank(partRow["mass_m_kg"]);

    const hasCost = partRow != null && !isBlank(partRow["new_subpart_replacement_cost"]);

    const economicInputsAvailable = hasMass && hasCost;



    const status = resolveScenarioStatus(

      scenario.activeAttributes,

      economicInputsAvailable,

      input.frameworkMastersLoaded,

    );

    const traceReason = buildTraceReason(

      scenario,

      candidateVatCount,

      economicInputsAvailable,

      input.frameworkMastersLoaded,

    );



    return {

      part: scenario.part,

      defectState: scenario.defectState,

      activeDefectAttributes:

        scenario.activeAttributes.length > 0 ? scenario.activeAttributes.join(", ") : "—",

      candidateVatCount,

      economicInputsAvailable: economicInputsAvailable ? "Yes" : "No",

      status,

      traceReason,

    };

  });

}


