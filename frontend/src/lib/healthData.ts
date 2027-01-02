import { ChatTurn, OrganNodeFinding, OrganSystemId, PatientHealthProfile } from "./types";

export const ORGAN_METADATA: Record<
  OrganSystemId,
  { label: string; shortLabel: string; anatomicalNote: string }
> = {
  heart: {
    label: "Heart & Cardiovascular",
    shortLabel: "Heart",
    anatomicalNote: "Thoracic cardiac chamber node",
  },
  lungs: {
    label: "Lungs & Respiratory",
    shortLabel: "Lungs",
    anatomicalNote: "Bilateral pulmonary airway node",
  },
  metabolic: {
    label: "Metabolic & Lipids",
    shortLabel: "Metabolic",
    anatomicalNote: "Hepatic & endocrine glucose zone",
  },
  renal: {
    label: "Kidney & Renal Function",
    shortLabel: "Kidney",
    anatomicalNote: "Renal filtration & electrolytes",
  },
};

export const SYNTHETIC_HEALTH_PROFILES: Record<string, PatientHealthProfile> = {
  "SYN-001": {
    profileId: "SYN-001",
    greetingName: "SYN-001 · Aarav Mehta",
    title: "SYN-001 · Aarav Mehta (46M)",
    subtitle: "Preventive Health Assessment • 12 Feb 2026 • Northbridge Sample Clinic",
    overallLevel: "attention",
    overallSummary:
      "Elevated fasting glucose (112 mg/dL), HbA1c (6.0%), and LDL cholesterol (142 mg/dL) with a single clinic BP of 138/86 mmHg. Kidney, liver, and hemoglobin labs are within normal range. No diabetes or hypertension diagnosis is established in this report.",
    vitalsMiniCards: [
      {
        id: "hba1c",
        label: "HbA1c",
        value: "6.0",
        unit: "%",
        reference: "Ref: 4.0–5.6% (Above)",
        severity: "attention",
        progressPct: 76,
        sparkline: [5.4, 5.6, 5.8, 6.0],
      },
      {
        id: "glucose",
        label: "Fasting Glucose",
        value: "112",
        unit: "mg/dL",
        reference: "Ref: 70–99 mg/dL (Above)",
        severity: "attention",
        progressPct: 74,
        sparkline: [94, 98, 105, 112],
      },
      {
        id: "spo2",
        label: "SpO2",
        value: "98",
        unit: "%",
        reference: "Room air · Normal",
        severity: "normal",
        progressPct: 98,
        sparkline: [97, 98, 98, 98],
      },
      {
        id: "egfr",
        label: "eGFR (Renal)",
        value: "96",
        unit: "mL/min",
        reference: "Ref: ≥90 · Creatinine 0.9",
        severity: "normal",
        progressPct: 92,
        sparkline: [94, 95, 96, 96],
      },
    ],
    medications: [],
    checkupsChecklist: [
      "Discuss nutrition and regular physical activity with primary clinician",
      "Repeat fasting plasma glucose and HbA1c assessment (no confirmed diabetes diagnosis)",
      "Repeat blood pressure check or home BP log (single clinic reading 138/86 mmHg)",
    ],
    organs: {
      metabolic: {
        organ: "metabolic",
        title: "Metabolic & Lipid Panel",
        severity: "attention",
        severityLabel: "Attention",
        statusPct: 48,
        headlineMetric: "HbA1c 6.0% · LDL 142 mg/dL",
        documentedFindings: [
          "Fasting plasma glucose: 112 mg/dL (Ref: 70–99 mg/dL) — Above reference",
          "HbA1c: 6.0% (Ref: 4.0–5.6%) — Above reference",
          "Total cholesterol 218 mg/dL, LDL 142 mg/dL, Triglycerides 170 mg/dL — Above target",
          "BMI: 28.4 kg/m² (Height 172 cm, Weight 84 kg)",
        ],
        missingOrNotDocumented: [
          "No confirmed diabetes diagnosis is established in this record",
          "No oral glucose tolerance test or prior medication history documented",
        ],
        recommendedCheckups:
          "Discuss nutrition, physical activity, and a repeat fasting glucose / HbA1c assessment with a primary healthcare clinician.",
        patientGuidance:
          "Your blood sugar and cholesterol markers are mildly above the lab's standard range, which means they deserve a follow-up check rather than assuming a formal diagnosis today.",
      },
      heart: {
        organ: "heart",
        title: "Cardiovascular Vitals",
        severity: "borderline",
        severityLabel: "Monitor",
        statusPct: 68,
        headlineMetric: "BP 138/86 mmHg · Pulse 78 bpm",
        documentedFindings: [
          "Single clinic blood pressure reading: 138/86 mmHg",
          "Pulse: 78 beats/min (Regular)",
          "HDL cholesterol: 42 mg/dL (Ref: ≥40 mg/dL) — Within interval",
        ],
        missingOrNotDocumented: [
          "No confirmed hypertension diagnosis recorded",
          "No home blood-pressure log or 12-lead ECG included",
        ],
        recommendedCheckups:
          "Repeat blood pressure measurement or track a home blood-pressure log as noted in the clinic plan.",
        patientGuidance:
          "A single mildly elevated clinic blood pressure reading is worth rechecking at rest before drawing conclusions.",
      },
      lungs: {
        organ: "lungs",
        title: "Respiratory Observations",
        severity: "normal",
        severityLabel: "Normal",
        statusPct: 95,
        headlineMetric: "SpO2 98% · RR 16/min",
        documentedFindings: [
          "Oxygen saturation: 98% on room air",
          "Respiratory rate: 16 breaths/min at rest",
          "Denies breathlessness at rest, chest pain, or recent fever",
        ],
        missingOrNotDocumented: ["Smoking status is not documented in this report"],
        recommendedCheckups: "No additional respiratory imaging or follow-up ordered in this visit.",
        patientGuidance: "Breathing rate and oxygen levels recorded at rest are within expected healthy limits.",
      },
      renal: {
        organ: "renal",
        title: "Kidney & Baseline Bloods",
        severity: "normal",
        severityLabel: "Normal",
        statusPct: 96,
        headlineMetric: "eGFR 96 · Creatinine 0.9 mg/dL",
        documentedFindings: [
          "eGFR: 96 mL/min/1.73m² (Ref: ≥90) — Within reference",
          "Creatinine: 0.9 mg/dL (Ref: 0.7–1.3 mg/dL) — Within reference",
          "ALT: 31 U/L and Hemoglobin: 14.6 g/dL — Within reference",
        ],
        missingOrNotDocumented: ["Urine albumin-to-creatinine ratio not included in this summary"],
        recommendedCheckups: "Continue routine preventive kidney monitoring during annual checkups.",
        patientGuidance: "Your documented kidney filtration and routine blood count values are comfortably in the normal range.",
      },
    },
  },
  "SYN-002": {
    profileId: "SYN-002",
    greetingName: "SYN-002 · Nila Raman",
    title: "SYN-002 · Nila Raman (59F)",
    subtitle: "Cardiology Outpatient Assessment • 4 Mar 2026 • Lakeside Cardiology",
    overallLevel: "attention",
    overallSummary:
      "Intermittent exertional chest tightness for ~3 weeks with nonspecific T-wave changes (V4–V6) and BP 146/88 mmHg. LVEF is 58% and serial troponin I measurements are normal (4 ng/L < 16 ng/L). Planned outpatient exercise stress test is pending.",
    vitalsMiniCards: [
      {
        id: "lvef",
        label: "LVEF (Echo)",
        value: "58",
        unit: "%",
        reference: "Normal systolic function",
        severity: "normal",
        progressPct: 88,
        sparkline: [56, 58, 58, 58],
      },
      {
        id: "troponin",
        label: "Troponin I (0h / 3h)",
        value: "4",
        unit: "ng/L",
        reference: "Ref: <16 ng/L · Stable",
        severity: "normal",
        progressPct: 25,
        sparkline: [4, 4, 4, 4],
      },
      {
        id: "spo2",
        label: "SpO2",
        value: "97",
        unit: "%",
        reference: "Room air · Clear CXR",
        severity: "normal",
        progressPct: 97,
        sparkline: [97, 97, 97, 97],
      },
      {
        id: "hba1c",
        label: "HbA1c / eGFR",
        value: "Not documented",
        reference: "Absent in Cardiology note",
        severity: "undocumented",
        progressPct: 0,
        sparkline: [],
      },
    ],
    medications: ["Atorvastatin 10 mg orally once daily"],
    checkupsChecklist: [
      "Outpatient exercise stress testing (documented cardiology plan)",
      "Cardiovascular risk factor and LDL (151 mg/dL) review at follow-up",
      "Urgent evaluation if chest tightness occurs at rest or worsens (no angiography result recorded)",
    ],
    organs: {
      heart: {
        organ: "heart",
        title: "Cardiac Workup & Vitals",
        severity: "attention",
        severityLabel: "Attention",
        statusPct: 52,
        headlineMetric: "LVEF 58% · Troponin 4 ng/L · BP 146/88",
        documentedFindings: [
          "Echocardiogram: LVEF 58%, normal RV function, mild mitral regurgitation, no wall-motion abnormality",
          "High-sensitivity troponin I: 4 ng/L at presentation & 4 ng/L at 3h (Ref: <16 ng/L)",
          "12-lead ECG: Sinus rhythm 82 bpm, nonspecific T-wave changes in V4–V6, no ST elevation",
          "Current medication: Atorvastatin 10 mg orally once daily",
        ],
        missingOrNotDocumented: [
          "No coronary angiography result is present in the report",
          "No exercise stress-test result or coronary CT angiography is documented yet",
          "No final diagnosis of coronary artery disease recorded",
        ],
        recommendedCheckups:
          "Outpatient exercise stress testing (documented clinician plan) and cardiovascular risk factor review; seek urgent care if chest discomfort occurs at rest.",
        patientGuidance:
          "Your heart's pumping strength (58%) and troponin blood checks look reassuring, but your doctor planned an exercise stress test to look closer at the chest tightness when walking uphill.",
      },
      metabolic: {
        organ: "metabolic",
        title: "Lipid Profile",
        severity: "borderline",
        severityLabel: "Monitor",
        statusPct: 62,
        headlineMetric: "LDL 151 mg/dL · Total 226 mg/dL",
        documentedFindings: [
          "Prior known dyslipidaemia; currently taking Atorvastatin 10 mg once daily",
          "Total cholesterol 226 mg/dL, LDL 151 mg/dL, HDL 48 mg/dL, Triglycerides 135 mg/dL",
        ],
        missingOrNotDocumented: ["Diabetes status and fasting glucose/HbA1c are not documented"],
        recommendedCheckups: "Review cholesterol targets and Atorvastatin adherence at cardiology follow-up.",
        patientGuidance:
          "Cholesterol remains above ideal heart targets despite low-dose statin therapy; your doctor can review whether your current plan needs adjustment.",
      },
      lungs: {
        organ: "lungs",
        title: "Chest Imaging & Oxygen",
        severity: "normal",
        severityLabel: "Normal",
        statusPct: 94,
        headlineMetric: "SpO2 97% · Clear Chest X-Ray",
        documentedFindings: [
          "Chest X-ray: No focal air-space opacity or pleural effusion; normal cardiomediastinal silhouette",
          "Oxygen saturation: 97% on room air; respiratory rate 18 breaths/min",
          "Mild exertional breathlessness noted alongside chest tightness",
        ],
        missingOrNotDocumented: ["Smoking history is not documented"],
        recommendedCheckups: "No separate lung imaging planned outside scheduled cardiac stress evaluation.",
        patientGuidance: "Your chest X-ray is clear and resting oxygen level is normal.",
      },
      renal: {
        organ: "renal",
        title: "Kidney Labs",
        severity: "undocumented",
        severityLabel: "Not documented",
        statusPct: 0,
        headlineMetric: "No renal lab panel in record",
        documentedFindings: [],
        missingOrNotDocumented: [
          "Serum creatinine and eGFR are not included in Cardiology Outpatient report SYN-002",
        ],
        recommendedCheckups: "Not documented in this cardiology summary.",
        patientGuidance:
          "Kidney test numbers were not part of this outpatient cardiology note, so no abnormality or normal range is claimed here.",
      },
    },
  },
  "SYN-003": {
    profileId: "SYN-003",
    greetingName: "SYN-003 · Dev Iyer",
    title: "SYN-003 · Dev Iyer (34M)",
    subtitle: "Respiratory Admission & Discharge • 18–21 Apr 2026 • Eastfield Sample Hospital",
    overallLevel: "attention",
    overallSummary:
      "Admitted with right lower lobe community-acquired pneumonia (Haemophilus influenzae, CRP 86 mg/L, WBC 13.8 ×10⁹/L, SpO2 94%). Stabilized on oxygen and antibiotics to afebrile >24h and SpO2 97% at discharge with oral follow-up therapy.",
    vitalsMiniCards: [
      {
        id: "spo2",
        label: "SpO2 Recovery",
        value: "94 → 97",
        unit: "%",
        reference: "Room air at discharge",
        severity: "normal",
        progressPct: 97,
        sparkline: [94, 95, 96, 97],
      },
      {
        id: "crp",
        label: "CRP (Inflammation)",
        value: "86",
        unit: "mg/L",
        reference: "Ref: <5 mg/L (Admission)",
        severity: "attention",
        progressPct: 86,
        sparkline: [12, 45, 86, 52],
      },
      {
        id: "creatinine",
        label: "Creatinine",
        value: "0.8",
        unit: "mg/dL",
        reference: "Ref: 0.7–1.3 · Normal",
        severity: "normal",
        progressPct: 88,
        sparkline: [0.8, 0.8, 0.8, 0.8],
      },
      {
        id: "hba1c",
        label: "HbA1c / LVEF",
        value: "Not documented",
        reference: "Absent in Respiratory note",
        severity: "undocumented",
        progressPct: 0,
        sparkline: [],
      },
    ],
    medications: [
      "Amoxicillin-clavulanate 625 mg orally every 8h (5 days)",
      "Paracetamol 500 mg orally as needed for fever (max 3/24h)",
    ],
    checkupsChecklist: [
      "Primary-care review in 1 week post-discharge",
      "Repeat chest X-ray in 6 weeks if symptoms have not fully resolved",
      "Seek urgent medical review for worsening breathlessness, fever, or confusion",
    ],
    organs: {
      lungs: {
        organ: "lungs",
        title: "Pulmonary Infection & Recovery",
        severity: "attention",
        severityLabel: "Attention",
        statusPct: 50,
        headlineMetric: "RLL Pneumonia · SpO2 94% -> 97%",
        documentedFindings: [
          "Chest X-ray (18 Apr): Patchy air-space opacity in right lower zone, no pleural effusion",
          "Sputum culture: Haemophilus influenzae isolated (susceptible to amoxicillin-clavulanate)",
          "Inflammation markers: CRP 86 mg/L (Ref: <5), WBC 13.8 ×10⁹/L, Neutrophils 10.9 ×10⁹/L",
          "Discharge status: Afebrile >24h, SpO2 97% on room air; prescribed amoxicillin-clavulanate & paracetamol",
        ],
        missingOrNotDocumented: [
          "Smoking history and vaccination status are not documented",
          "No CT chest, pulmonary function test, or allergy history included",
        ],
        recommendedCheckups:
          "Primary-care review in 1 week; repeat chest X-ray in 6 weeks if symptoms have not fully resolved. Seek urgent care for worsening breathlessness or persistent fever.",
        patientGuidance:
          "Your lung infection responded well to hospital treatment and oxygen improved to 97%. Finish the prescribed medication course and attend the 1-week checkup.",
      },
      heart: {
        organ: "heart",
        title: "Acute Admission Vitals",
        severity: "borderline",
        severityLabel: "Monitor",
        statusPct: 72,
        headlineMetric: "Admission Pulse 104 bpm · BP 124/78",
        documentedFindings: [
          "Admission pulse 104 beats/min with fever 38.2 °C (blood pressure 124/78 mmHg)",
          "Blood cultures: No growth after 5 days",
        ],
        missingOrNotDocumented: ["No ECG or echocardiogram documented in this respiratory summary"],
        recommendedCheckups: "Confirm resting pulse normalized after infection resolution at 1-week review.",
        patientGuidance:
          "A faster heart rate during fever and infection is common and stabilizes once the fever clears.",
      },
      renal: {
        organ: "renal",
        title: "Renal & Electrolytes",
        severity: "normal",
        severityLabel: "Normal",
        statusPct: 95,
        headlineMetric: "Creatinine 0.8 · Na 137 · K 4.1",
        documentedFindings: [
          "Creatinine: 0.8 mg/dL (Ref: 0.7–1.3 mg/dL) — Within reference",
          "Sodium 137 mmol/L and Potassium 4.1 mmol/L — Within reference",
          "Hemoglobin 13.9 g/dL, Platelets 278 ×10⁹/L — Within reference",
        ],
        missingOrNotDocumented: ["Follow-up repeat renal labs not listed post-discharge"],
        recommendedCheckups: "Stay well hydrated during oral antibiotic recovery.",
        patientGuidance: "Your kidney function and blood electrolytes were completely normal during admission.",
      },
      metabolic: {
        organ: "metabolic",
        title: "Metabolic & Lipids",
        severity: "undocumented",
        severityLabel: "Not documented",
        statusPct: 0,
        headlineMetric: "No metabolic/lipid panel in note",
        documentedFindings: [],
        missingOrNotDocumented: [
          "HbA1c, fasting glucose, and cholesterol results are not documented in SYN-003",
        ],
        recommendedCheckups: "Not documented in this hospital respiratory summary.",
        patientGuidance:
          "Blood sugar and cholesterol panels were not part of this hospital discharge record.",
      },
    },
  },
};

function makeEmptyOrgan(organ: OrganSystemId): OrganNodeFinding {
  return {
    organ,
    title: ORGAN_METADATA[organ].label,
    severity: "undocumented",
    severityLabel: "Not documented",
    statusPct: 0,
    headlineMetric: "Select a record or ask a question",
    documentedFindings: [],
    missingOrNotDocumented: [
      `No ${ORGAN_METADATA[organ].shortLabel.toLowerCase()} measurements inspected yet in the current selection.`,
    ],
    recommendedCheckups:
      "Select a sample patient (SYN-001 to SYN-003) above or ask a question about your uploaded report.",
    patientGuidance:
      "Choose a patient record above or upload a medical note to inspect organ findings and tailored follow-ups.",
  };
}

export function buildHealthProfileForWorkspace(
  activePatientId: string | null,
  uploadedFilename: string | null,
  turns: ChatTurn[]
): PatientHealthProfile {
  if (activePatientId && SYNTHETIC_HEALTH_PROFILES[activePatientId]) {
    return SYNTHETIC_HEALTH_PROFILES[activePatientId];
  }

  const lower = turns.map((t) => t.answer).join("\n").toLowerCase();
  const organs: Record<OrganSystemId, OrganNodeFinding> = {
    heart: makeEmptyOrgan("heart"),
    lungs: makeEmptyOrgan("lungs"),
    metabolic: makeEmptyOrgan("metabolic"),
    renal: makeEmptyOrgan("renal"),
  };

  if (/\b(troponin|lvef|ejection fraction|ecg|chest tightness|blood pressure|mmhg|atorvastatin)\b/i.test(lower)) {
    const isAttn = /\b(elevated|chest tightness|t-wave|146\/88|138\/86)\b/i.test(lower);
    organs.heart = {
      organ: "heart",
      title: "Heart & Cardiovascular",
      severity: isAttn ? "borderline" : "normal",
      severityLabel: isAttn ? "Monitor" : "Normal",
      statusPct: isAttn ? 66 : 90,
      headlineMetric: "Surfaced in session Q&A",
      documentedFindings: turns
        .filter((t) => /troponin|lvef|ejection|ecg|blood pressure|chest|atorvastatin/i.test(t.answer))
        .slice(0, 2)
        .map((t) => t.answer.slice(0, 180) + (t.answer.length > 180 ? "..." : "")),
      missingOrNotDocumented: ["Inspect Citations below answers to verify primary source chunks."],
      recommendedCheckups: "Confirm cardiac measurements against the primary uploaded report.",
      patientGuidance: "Cardiovascular terms surfaced in your recent answers.",
    };
  }

  if (/\b(spo2|pneumonia|sputum|haemophilus|chest x-ray|opacity|breathlessness|asthma|copd)\b/i.test(lower)) {
    const isAttn = /\b(pneumonia|opacity|94%|haemophilus)\b/i.test(lower);
    organs.lungs = {
      organ: "lungs",
      title: "Lungs & Respiratory",
      severity: isAttn ? "attention" : "normal",
      severityLabel: isAttn ? "Attention" : "Normal",
      statusPct: isAttn ? 52 : 92,
      headlineMetric: "Surfaced in session Q&A",
      documentedFindings: turns
        .filter((t) => /spo2|pneumonia|sputum|x-ray|lung|respirat/i.test(t.answer))
        .slice(0, 2)
        .map((t) => t.answer.slice(0, 180) + (t.answer.length > 180 ? "..." : "")),
      missingOrNotDocumented: ["Only facts returned by retrieved document chunks are shown."],
      recommendedCheckups: "Verify follow-up imaging timelines in the primary document.",
      patientGuidance: "Respiratory findings from your active session appear here.",
    };
  }

  if (/\b(hba1c|glucose|cholesterol|ldl|triglyceride|metformin)\b/i.test(lower)) {
    const isAttn = /\b(6\.0%|112 mg\/dl|142|151|above)\b/i.test(lower);
    organs.metabolic = {
      organ: "metabolic",
      title: "Metabolic & Lipids",
      severity: isAttn ? "attention" : "borderline",
      severityLabel: isAttn ? "Attention" : "Monitor",
      statusPct: isAttn ? 50 : 68,
      headlineMetric: "Surfaced in session Q&A",
      documentedFindings: turns
        .filter((t) => /hba1c|glucose|cholesterol|ldl|metformin/i.test(t.answer))
        .slice(0, 2)
        .map((t) => t.answer.slice(0, 180) + (t.answer.length > 180 ? "..." : "")),
      missingOrNotDocumented: ["Review lab units and reference thresholds in the cited report."],
      recommendedCheckups: "Review metabolic markers alongside your healthcare professional.",
      patientGuidance: "Metabolic lab values surfaced in your session Q&A.",
    };
  }

  if (/\b(egfr|creatinine|kidney|renal|sodium|potassium)\b/i.test(lower)) {
    const isNorm = /\b(egfr 96|0\.9|0\.8|within reference|normal)\b/i.test(lower);
    organs.renal = {
      organ: "renal",
      title: "Kidney & Renal Function",
      severity: isNorm ? "normal" : "borderline",
      severityLabel: isNorm ? "Normal" : "Monitor",
      statusPct: isNorm ? 94 : 68,
      headlineMetric: "Surfaced in session Q&A",
      documentedFindings: turns
        .filter((t) => /egfr|creatinine|kidney|renal|sodium|potassium/i.test(t.answer))
        .slice(0, 2)
        .map((t) => t.answer.slice(0, 180) + (t.answer.length > 180 ? "..." : "")),
      missingOrNotDocumented: [],
      recommendedCheckups: "Check kidney thresholds before starting or adjusting medications like Metformin.",
      patientGuidance: "Kidney metrics discussed in your session appear here.",
    };
  }

  return {
    profileId: uploadedFilename || "SYN-001",
    greetingName: uploadedFilename ? uploadedFilename : "All Demo Records",
    title: uploadedFilename ? `Uploaded Note · ${uploadedFilename}` : "All Demo Records Overview",
    subtitle: uploadedFilename
      ? "Ask questions in Clinical Assistant or select a synthetic patient chip above"
      : "Select SYN-001, SYN-002, or SYN-003 above to explore complete vitals, organ pins, and medications",
    overallLevel: Object.values(organs).some((o) => o.severity === "attention")
      ? "attention"
      : Object.values(organs).some((o) => o.severity === "borderline")
      ? "borderline"
      : "undocumented",
    overallSummary: uploadedFilename
      ? `Your uploaded note "${uploadedFilename}" is indexed and ready. Ask targeted questions in Clinical Assistant to surface extracted vitals and recommendations.`
      : "Choose SYN-001, SYN-002, or SYN-003 above to view a complete telemedicine bento dashboard with anatomical organ pins and grounded clinical facts.",
    isUploadedNote: Boolean(uploadedFilename),
    vitalsMiniCards: [
      { id: "v1", label: "HbA1c", value: "Not documented", reference: "Pick a patient record", severity: "undocumented", progressPct: 0, sparkline: [] },
      { id: "v2", label: "LVEF", value: "Not documented", reference: "Pick a patient record", severity: "undocumented", progressPct: 0, sparkline: [] },
      { id: "v3", label: "SpO2", value: "Not documented", reference: "Pick a patient record", severity: "undocumented", progressPct: 0, sparkline: [] },
      { id: "v4", label: "eGFR", value: "Not documented", reference: "Pick a patient record", severity: "undocumented", progressPct: 0, sparkline: [] },
    ],
    medications: [],
    checkupsChecklist: [
      "Select SYN-001, SYN-002, or SYN-003 above for record-grounded checkups",
      "Or ask about your uploaded file in Clinical Assistant",
    ],
    organs,
  };
}
