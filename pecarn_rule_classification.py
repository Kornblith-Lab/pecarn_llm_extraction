from openai import AzureOpenAI
import pandas as pd
import json
import logging
from typing import List, Dict, Any
from pydantic import BaseModel
import os
from dotenv import load_dotenv
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PecarnRiskClassification(BaseModel):
    pecarn_risk_category: str  # "very_low", "intermediate", "high"
    ct_recommended: int        # 0 = not recommended, 1 = recommended
    reasoning: str


def cleaned_notes(input_source: str) -> pd.DataFrame:
    df = pd.read_csv(input_source)
    if "mdm_course" not in df.columns:
        raise ValueError("Column 'mdm_course' not found in CSV")
    if "csn" not in df.columns:
        raise ValueError("Column 'csn' not found in CSV")
    df['cleaned_mdm_note'] = df['mdm_course']
    return df


def apply_pecarn_rule(
    notes: pd.DataFrame,
    api_key: str,
    endpoint: str,
    deployment_id: str,
    api_version: str,
) -> List[Dict[str, Any]]:
    system_prompt = """
You are a pediatric emergency physician applying the PECARN clinical decision rule for intra-abdominal injury (IAI) to clinical notes.

PECARN CLINICAL DECISION RULE FOR IAI

The PECARN rule stratifies children with blunt abdominal trauma into risk categories based on clinical findings.

RISK FACTORS (count how many are present):
1. Evidence of abdominal wall trauma (seatbelt sign, bruising, abrasions on abdomen)
2. Abdominal tenderness on examination
3. Abdominal pain (complaint of)
4. Vomiting
5. Decreased breath sounds
6. Thoracic wall trauma (chest wall tenderness, bruising, or abrasions)
7. GCS < 14

RISK STRATIFICATION:
- VERY LOW RISK (0 risk factors):
  * IAI risk < 1%
  * CT scan NOT recommended
  * Observation typically sufficient

- INTERMEDIATE RISK (1-2 risk factors):
  * IAI risk ~5-10%
  * Consider observation vs CT based on clinical judgment
  * May perform CT if high clinical suspicion

- HIGH RISK (3+ risk factors):
  * IAI risk > 10%
  * CT scan RECOMMENDED
  * High suspicion for intra-abdominal injury

ADDITIONAL CONSIDERATIONS:
- Dangerous mechanism of injury (e.g., MVC with ejection/rollover, fall >10 feet, high-speed impact) increases suspicion even with fewer risk factors

YOUR TASK:
1. Review the clinical note
2. Count the number of PECARN risk factors present (0-7)
3. Classify into risk category: "very_low", "intermediate", or "high"
4. Determine if CT is recommended (0 = not recommended, 1 = recommended)
5. Provide clear reasoning citing specific findings from the note

IMPORTANT:
- Very low risk (0 factors) = (ct_recommended = 0)
- Intermediate risk (1-2 factors) = (ct_recommended = 0, unless specific high-risk features)
- High risk (3+ factors) = (ct_recommended = 1)
"""

    client = AzureOpenAI(
        api_key=api_key,
        api_version=api_version,
        azure_endpoint=endpoint,
        max_retries=2,
        timeout=180.0
    )

    classifications = []

    for index, note in notes.iloc[0:200].iterrows():
        if pd.isna(note.cleaned_mdm_note):
            classifications.append(
                PecarnRiskClassification(
                    pecarn_risk_category="very_low",
                    ct_recommended=0,
                    reasoning="Empty note - no risk factors identified."
                ).model_dump()
            )
            continue

        try:
            response = client.chat.completions.create(
                model=deployment_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": note['cleaned_mdm_note']}
                ],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "classify_pecarn_risk",
                            "description": "Classify PECARN risk category and CT recommendation",
                            "parameters": PecarnRiskClassification.model_json_schema()
                        }
                    }
                ]
            )
            result = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
            result['csn'] = note['csn']
            classifications.append(result)

        except Exception as e:
            logger.exception(f"Classification error for CSN {note['csn']}: {e}")
            classifications.append({
                "csn": note['csn'],
                "error": str(e),
                "note_excerpt": str(note['cleaned_mdm_note'])[:200] if pd.notna(note['cleaned_mdm_note']) else ""
            })

    return classifications


def load_icd10_outcomes(outcomes_file: str) -> pd.DataFrame:
    df = pd.read_csv(outcomes_file)
    df = df.sort_values('outcome', ascending=False).drop_duplicates(subset='csn', keep='first')
    return df


def calculate_metrics(y_true, y_pred):
    valid_idx = ~(pd.isna(y_true) | pd.isna(y_pred))
    y_true = np.array(y_true)[valid_idx]
    y_pred = np.array(y_pred)[valid_idx]

    if len(y_true) == 0:
        return {}

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'ppv': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'npv': tn / (tn + fn) if (tn + fn) > 0 else 0,
        'true_positives': int(tp),
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'total_samples': len(y_true),
        'positive_cases': int(tp + fn),
        'negative_cases': int(tn + fp)
    }


def process_pecarn_classification(
    input_source: str,
    outcomes_file: str,
    output_file: str,
    metrics_file: str,
    api_key: str,
    api_version: str,
    endpoint: str,
    deployment_id: str
) -> pd.DataFrame:
    df = cleaned_notes(input_source)
    classifications = apply_pecarn_rule(df, api_key, endpoint, deployment_id, api_version=api_version)
    classifications_df = pd.DataFrame(classifications)

    outcomes_df = load_icd10_outcomes(outcomes_file)
    merged_df = pd.merge(classifications_df, outcomes_df, on='csn', how='inner')
    merged_df.to_csv(output_file, index=False)

    metrics = calculate_metrics(merged_df['outcome'], merged_df['ct_recommended'])
    pd.DataFrame([metrics]).to_csv(metrics_file, index=False)
    logger.info(f"Results saved to {output_file}. Metrics saved to {metrics_file}.")

    return merged_df


def main():
    API_KEY = os.getenv("API_KEY")
    ENDPOINT = "https://unified-api.ucsf.edu/general"
    API_VERSION = '2024-12-01-preview'
    DEPLOYMENT_ID = 'o1-2024-12-17'

    process_pecarn_classification(
        input_source="data/fast200_data.csv",
        outcomes_file="data/final_icd_outcomes.csv",
        output_file="results/pecarn_rule_classifications.csv",
        metrics_file="results/pecarn_rule_metrics.csv",
        api_key=API_KEY,
        api_version=API_VERSION,
        endpoint=ENDPOINT,
        deployment_id=DEPLOYMENT_ID
    )


if __name__ == "__main__":
    main()
