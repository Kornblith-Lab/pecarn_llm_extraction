from openai import AzureOpenAI
import pandas as pd
import json
import logging
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
import os
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PecarnExtraction(BaseModel):
    presenting_reason: str
    risk_gcs: Optional[int]
    risk_walltrauma: int
    risk_tenderness: int
    risk_abdpain: int
    risk_vomit: int
    risk_breathing: int
    risk_chestwall: int
    dangerous_mechanism: int
    iai_risk: int
    verbose_reasoning: str


def cleaned_notes(input_source: str) -> pd.DataFrame:
    df = pd.read_csv(input_source)
    if "mdm_course" not in df.columns:
        raise ValueError("Column 'mdm_course' not found in CSV")
    if "csn" not in df.columns:
        raise ValueError("Column 'csn' not found in CSV")
    df['cleaned_mdm_note'] = df['mdm_course']
    return df


def extract_pecarn_variables(
    notes: pd.DataFrame,
    api_key: str,
    endpoint: str,
    deployment_id: str,
    api_version: str,
) -> List[Dict[str, Any]]:
    system_prompt = """

You are a pediatric emergency physician reviewing clinical notes to extract PECARN clinical variables from the MDM/ED Course section. You must follow these extraction rules with absolute precision.

CRITICAL EXTRACTION RULES
PRIMARY RULE: Only mark a variable as 1 (true) if it is EXPLICITLY and UNAMBIGUOUSLY stated in the note using the exact criteria below.
SECONDARY RULE: When information IS present in the note, you MUST follow the specific criteria exactly as written. Do not deviate from the criteria even if you think the clinical situation suggests otherwise.
TERTIARY RULE: If the note does not mention the variable, or if it is unclear, ambiguous, or does not meet the exact criteria, mark as 0.

Coding System:
0 = explicitly false, missing, unclear, ambiguous, or does not meet exact criteria
1 = explicitly true and meets exact criteria (exact quote required in reasoning)


VARIABLES TO EXTRACT
Glasgow Coma Scale (GCS) — Numeric value

If GCS is explicitly documented as a number, use that number
If there is a score breakdown (e.g., E4V5M6), sum each component for the final GCS
DEFAULT RULE: If GCS is NOT explicitly documented anywhere in the note, mark as 15
Quote the exact text where GCS was found, or state "GCS not documented, defaulting to 15"

Abdominal Wall Trauma — Coded as 0 or 1
Mark 1 ONLY if there is explicit mention of ANY of these to the abdomen specifically: Seatbelt sign, erythema, abrasions, ecchymosis, subcutaneous air, or laceration
EXCLUSION RULE: Do NOT mark 1 for injuries to chest, flank, thigh, face, or any non-abdominal area
QUOTE REQUIRED: Include exact text and specify the injured area

Seat Belt Injury — Coded as 0 or 1
Mark 1 ONLY if there is clear mention of injury or bruising specifically caused by a seatbelt

QUOTE REQUIRED: Include exact text mentioning seatbelt-related injury

Abdominal Tenderness — Coded as 0 or 1
Mark 1 ONLY if the word "tenderness" (or synonym like "tender") is used specifically for the abdomen

QUOTE REQUIRED: Include exact text mentioning abdominal tenderness

Abdominal Pain — Coded as 0 or 1
Mark 1 ONLY if "abdominal pain" or clear synonym is explicitly stated

QUOTE REQUIRED: Include exact text mentioning abdominal pain

Vomiting — Coded as 0 or 1
Mark 1 ONLY if vomiting, emesis, or synonyms are directly mentioned

QUOTE REQUIRED: Include exact text mentioning vomiting/emesis

Decreased Breath Sounds — Coded as 0 or 1
Mark 1 ONLY if "decreased breath sounds" or clear synonym is explicitly mentioned

QUOTE REQUIRED: Include exact text mentioning decreased breath sounds

Chest Wall Tenderness — Coded as 0 or 1
Mark 1 ONLY if ANY of these are explicitly stated for the chest wall specifically:

"Chest wall tenderness," "thoracic wall trauma," "tenderness to palpation" of chest
Chest wall erythema, abrasions, ecchymosis, subcutaneous air, or laceration
EXCLUSION RULE: Do NOT mark 1 for these findings in flank, thigh, face, neck, or other non-chest areas
QUOTE REQUIRED: Include exact text and specify the area

Dangerous Mechanism of Injury — Coded as 0 or 1
CRITICAL: Mark 1 ONLY if the note describes at least one COMPLETE criterion below. Each bullet point is indivisible - ALL parts must be present.
FALL HEIGHT RULE: Pay special attention to fall heights. Only mark 1 if fall is explicitly stated as "greater than 10 feet" or ">10 feet" or specific height >10 feet (e.g., "15 feet"). Do NOT mark 1 for:

Falls "from height" without specific measurement
Falls <10 feet (e.g., "8 feet")
Vague descriptions like "significant height"

Complete Criteria (mark 1 only if ALL parts of any single criterion are met):

- Motor vehicle crash with ejection, rollover, OR death in same crash (must include at least one of these conditions)
- Motor vehicle crash with speed >20 mph AND patient unrestrained (BOTH conditions required together)
- Motor vehicle crash with airbag deployment
- Falls from height >10 feet (must specify height >10 feet, not just "from height")
- Pedestrian or bicyclist struck by vehicle moving >20 mph
- Bicycle handlebar collision with abdomen

QUOTE REQUIRED: Include exact text describing the mechanism
IAI Risk — Coded as 0-7
Count the number of risk factors present:

Abdominal pain = 1
Vomiting = 1
Decreased breath sounds = 1
Abdominal wall trauma = 1
Chest wall tenderness = 1
Abdominal tenderness = 1
GCS < 14 = 1

Sum the total number of factors present (0-7).

OUTPUT FORMAT
For each variable marked as 1, provide:

The variable name
The exact quote from the note
Brief reasoning for why it meets criteria

For variables marked as 0, briefly state why (e.g., "not mentioned," "does not meet criteria," "ambiguous").
        """

    client = AzureOpenAI(
        api_key=api_key,
        api_version=api_version,
        azure_endpoint=endpoint,
        max_retries=2,
        timeout=60.0
    )

    extracted_variables = []

    for index, note in notes.iloc[0:200].iterrows():
        if pd.isna(note.cleaned_mdm_note):
            extracted_variables.append(
                PecarnExtraction(
                    presenting_reason="",
                    risk_gcs=None,
                    risk_walltrauma=3,
                    risk_tenderness=3,
                    risk_abdpain=3,
                    risk_vomit=3,
                    risk_breathing=3,
                    risk_chestwall=3,
                    dangerous_mechanism=0,
                    iai_risk=0,
                    verbose_reasoning="Empty note."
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
                            "name": "extract_pecarn",
                            "description": "Extract Pecarn variables from the clinical note",
                            "parameters": PecarnExtraction.model_json_schema()
                        }
                    }
                ]
            )
            result = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
            result['csn'] = note['csn']
            extracted_variables.append(result)

        except Exception as e:
            logger.exception(f"Extraction error for CSN {note['csn']}: {e}")
            extracted_variables.append({
                "csn": note['csn'],
                "error": str(e),
                "note_excerpt": str(note['cleaned_mdm_note'])[:200] if pd.notna(note['cleaned_mdm_note']) else ""
            })

    return extracted_variables


def process_pecarn_extraction(
    input_source: str,
    output_file: str,
    api_key: str,
    api_version: str,
    endpoint: str,
    deployment_id: str
) -> pd.DataFrame:
    df = cleaned_notes(input_source)
    extracted_vars = extract_pecarn_variables(df, api_key, endpoint, deployment_id, api_version=api_version)
    output_df = pd.DataFrame(extracted_vars)
    final_df = pd.concat([df, output_df], axis=1)
    final_df.to_csv(output_file, index=False)
    logger.info(f"Processed {len(df)} notes. Output saved to {output_file}.")
    return final_df


def main():
    API_KEY = os.getenv("API_KEY")
    ENDPOINT = "https://unified-api.ucsf.edu/general"
    API_VERSION = '2024-12-01-preview'
    DEPLOYMENT_ID = 'o1-2024-12-17'

    process_pecarn_extraction(
        input_source="data/fast200_data.csv",
        output_file="results/pecarn_extracted_notes_o1.csv",
        api_key=API_KEY,
        api_version=API_VERSION,
        endpoint=ENDPOINT,
        deployment_id=DEPLOYMENT_ID
    )


if __name__ == "__main__":
    main()
