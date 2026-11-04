# SYNTHETIC MEDICAL REPORTS

A fictional, de-identified sample corpus for testing document ingestion, hybrid retrieval, reranking, citations, and grounded question answering.

**Important safety notice:** Every patient, date, value, clinician, and facility in this file is fictional and created for software testing. These records are not real medical records and must not be used for diagnosis, treatment, or clinical decision-making.

---

## Corpus Guide

This dataset contains three fictional patient records with different document types:
- **SYN-001:** A preventive health assessment with laboratory results
- **SYN-002:** A cardiology outpatient assessment with ECG and echocardiogram findings
- **SYN-003:** A respiratory admission with blood tests, imaging, and discharge information

Some topics overlap across records, while some questions have intentionally absent answers so that your RAG system can be tested for abstention.

---

## PATIENT RECORD 001 — PREVENTIVE HEALTH ASSESSMENT

- **Document ID:** SYN-001
- **Patient:** Aarav Mehta (fictional)
- **Age:** 46 years
- **Sex:** Male
- **Assessment date:** 12 February 2026
- **Facility:** Northbridge Sample Clinic

### Reason for visit
Routine annual health assessment. The patient reports reduced physical activity over the previous six months. He denies chest pain, breathlessness at rest, fainting, or recent fever. Family history recorded in this fictional example: father diagnosed with type 2 diabetes in his late 50s.

### Vitals and examination
- **Blood pressure:** 138/86 mmHg (Single clinic reading)
- **Pulse:** 78 beats/min (Regular)
- **Respiratory rate:** 16 breaths/min (At rest)
- **Temperature:** 36.8 °C (Oral)
- **Height:** 172 cm
- **Weight:** 84 kg
- **BMI:** 28.4 kg/m² (Calculated from recorded height and weight)
- **Oxygen saturation:** 98% (Room air)

### Laboratory results
- **Fasting plasma glucose:** 112 mg/dL (Reference: 70–99 mg/dL) [Flag: Above reference]
- **HbA1c:** 6.0% (Reference: 4.0–5.6%) [Flag: Above reference]
- **Total cholesterol:** 218 mg/dL (Reference: <200 mg/dL) [Flag: Above reference]
- **LDL cholesterol:** 142 mg/dL (Lab target: <100 mg/dL) [Flag: Above lab target]
- **HDL cholesterol:** 42 mg/dL (Reference: ≥40 mg/dL) [Flag: Within lab interval]
- **Triglycerides:** 170 mg/dL (Reference: <150 mg/dL) [Flag: Above reference]
- **Creatinine:** 0.9 mg/dL (Reference: 0.7–1.3 mg/dL) [Flag: Within reference]
- **eGFR:** 96 mL/min/1.73m² (Reference: ≥90 mL/min/1.73m²) [Flag: Within reference]
- **ALT:** 31 U/L (Reference: 7–56 U/L) [Flag: Within reference]
- **Hemoglobin:** 14.6 g/dL (Reference: 13.5–17.5 g/dL) [Flag: Within reference]

### Assessment recorded by clinic
The report notes elevated fasting glucose and HbA1c relative to the laboratory reference intervals, a lipid profile with elevated total cholesterol, LDL cholesterol, and triglycerides, and a BMI in the overweight range. The single blood-pressure reading is documented as 138/86 mmHg. The note does not establish a diagnosis of diabetes or hypertension.

### Plan documented in this sample record
The clinician's note recommends discussing nutrition, regular physical activity, and repeat blood-pressure and glucose assessment with the patient's usual healthcare professional. No medication is prescribed in this record. No follow-up date is specified.

### Record limitations
No oral glucose tolerance test, home blood-pressure log, family history beyond the statement above, or medication history is included. The report does not state the patient's smoking status.

---

## PATIENT RECORD 002 — CARDIOLOGY OUTPATIENT ASSESSMENT

- **Document ID:** SYN-002
- **Patient:** Nila Raman (fictional)
- **Age:** 59 years
- **Sex:** Female
- **Assessment date:** 4 March 2026
- **Facility:** Lakeside Sample Cardiology Centre

### Presenting history
The patient attended an outpatient clinic reporting intermittent central chest tightness while walking uphill for approximately three weeks. Episodes usually settle within five minutes of rest. She reports no episode at rest in the preceding 48 hours. She also reports mild exertional breathlessness. The note records no fever or productive cough.

### Relevant history and observations
- **Known conditions:** Dyslipidaemia noted in prior records
- **Current smoking:** Not documented
- **Blood pressure:** 146/88 mmHg
- **Pulse:** 84 beats/min, regular
- **Respiratory rate:** 18 breaths/min
- **Oxygen saturation:** 97% on room air
- **Temperature:** 36.7 °C

### Investigations
- **12-lead ECG:** Sinus rhythm at 82 beats/min. No acute ST-segment elevation reported. Nonspecific T-wave changes are noted in leads V4–V6.
- **High-sensitivity troponin I:** 4 ng/L at presentation; 4 ng/L on repeat after 3 hours. The laboratory report lists <16 ng/L as its reference threshold for this sample.
- **Echocardiogram:** Left ventricular ejection fraction (LVEF) estimated at 58%. No regional wall-motion abnormality reported. Mild mitral regurgitation noted. Right ventricular size and systolic function described as normal.
- **Lipid profile:** Total cholesterol 226 mg/dL; LDL 151 mg/dL; HDL 48 mg/dL; triglycerides 135 mg/dL.
- **Chest X-ray:** No focal air-space opacity or pleural effusion. Cardiomediastinal silhouette described as within normal limits.

### Cardiology impression
The cardiology note states that the exertional symptom pattern requires further evaluation for possible stable angina. It records no biochemical evidence of myocardial injury in the two troponin measurements shown. The note explicitly states that the ECG and troponin results alone do not exclude every cardiac cause of chest discomfort.

### Plan documented
The clinician documents a plan for outpatient exercise stress testing, review of cardiovascular risk factors, and follow-up after the test. The note advises urgent medical assessment if chest discomfort occurs at rest, becomes severe or prolonged, or is accompanied by collapse or marked breathlessness. No coronary angiography result is present. No final diagnosis of coronary artery disease is recorded.

### Medication reconciliation
- **Atorvastatin:** Listed as current medication, 10 mg orally once daily.
- **Aspirin:** Not listed, Not documented.
- **Beta blocker:** Not listed, Not documented.

### Record limitations
No stress-test result, coronary CT angiography, coronary angiography, or long-term rhythm monitoring result is included. The report does not state whether the patient has diabetes.

---

## PATIENT RECORD 003 — RESPIRATORY ADMISSION AND DISCHARGE SUMMARY

- **Document ID:** SYN-003
- **Patient:** Dev Iyer (fictional)
- **Age:** 34 years
- **Sex:** Male
- **Admission:** 18 April 2026
- **Discharge:** 21 April 2026
- **Facility:** Eastfield Sample Hospital

### Presenting complaint and history
The patient presented with four days of fever, cough with yellow sputum, fatigue, and right-sided discomfort when taking a deep breath. He reported no recent long-distance travel. Past medical history in the supplied note is recorded as 'no chronic respiratory diagnosis documented'.

### Admission observations
- **Temperature:** 38.2 °C
- **Blood pressure:** 124/78 mmHg
- **Pulse:** 104 beats/min
- **Respiratory rate:** 22 breaths/min
- **Oxygen saturation:** 94% on room air

### Laboratory results
- **White blood cell count:** 13.8 ×10⁹/L (Reference: 4.0–11.0 ×10⁹/L) [Flag: Above reference]
- **Neutrophils:** 10.9 ×10⁹/L (Reference: 2.0–7.5 ×10⁹/L) [Flag: Above reference]
- **Hemoglobin:** 13.9 g/dL (Reference: 13.5–17.5 g/dL) [Flag: Within reference]
- **Platelets:** 278 ×10⁹/L (Reference: 150–400 ×10⁹/L) [Flag: Within reference]
- **CRP:** 86 mg/L (Reference: <5 mg/L) [Flag: Above reference]
- **Creatinine:** 0.8 mg/dL (Reference: 0.7–1.3 mg/dL) [Flag: Within reference]
- **Sodium:** 137 mmol/L (Reference: 135–145 mmol/L) [Flag: Within reference]
- **Potassium:** 4.1 mmol/L (Reference: 3.5–5.1 mmol/L) [Flag: Within reference]

### Imaging and microbiology
- **Chest X-ray (18 April):** Patchy air-space opacity in the right lower zone. No pleural effusion reported.
- **Sputum Gram stain:** Many neutrophils; mixed bacterial forms reported. Sample quality described as acceptable.
- **Sputum culture:** Haemophilus influenzae isolated; reported susceptible to amoxicillin-clavulanate in the laboratory summary.
- **Blood cultures:** No growth after five days.

### Hospital course
The discharge summary records that the patient received intravenous fluids, oxygen by nasal cannula for the first 12 hours, and antibiotic treatment during admission. Oxygen was discontinued after clinical improvement. The patient was afebrile for more than 24 hours before discharge and was documented as maintaining oxygen saturation of 97% on room air.

### Discharge diagnosis and medications
- **Discharge diagnosis recorded:** Community-acquired pneumonia involving the right lower lobe.
- **Discharge medications:**
  - Amoxicillin-clavulanate 625 mg orally every 8 hours for 5 additional days
  - Paracetamol 500 mg orally as needed for fever, maximum 3 doses in 24 hours
*(These are fictional record entries, not recommendations for any real person).*

### Follow-up instructions in the sample record
The patient was advised to attend a primary-care review in one week and to seek urgent assessment for worsening breathlessness, persistent fever, confusion, or inability to maintain oral intake. A repeat chest X-ray in six weeks was suggested if symptoms had not fully resolved.

### Record limitations
No CT chest, pulmonary function test, arterial blood gas, or allergy history is included. The report does not document vaccination status or smoking history.

---

## CROSS-RECORD INDEX AND RETRIEVAL NOTES

### Shared concepts across the corpus
- **Blood pressure:** SYN-001, SYN-002, SYN-003
- **Oxygen saturation:** SYN-001, SYN-002, SYN-003
- **Cholesterol / LDL:** SYN-001, SYN-002
- **Creatinine:** SYN-001, SYN-003
- **Chest X-ray:** SYN-002, SYN-003
- **Breathlessness / exertional symptoms:** SYN-002, SYN-003
- **Medication information:** SYN-002, SYN-003

### Intentional gaps for abstention testing
The corpus does not contain:
- A coronary angiography result for SYN-002
- An exercise stress-test result for SYN-002
- A diabetes diagnosis for SYN-001
- A smoking history for any patient
- An allergy list for SYN-003
- A CT chest result for SYN-003
- A personalised treatment recommendation for a real person

Your RAG should state that these details are not present rather than guessing.

