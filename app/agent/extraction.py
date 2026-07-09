"""LLM-powered extraction / summarization helpers used inside the tools.

These functions are what make the tools "LLM-driven" rather than hard-coded:
they prompt gemma2-9b-it to parse a free-text utterance into structured HCP
interaction fields, produce a concise summary, and classify sentiment.

We use JSON-prompt parsing (rather than native structured-output binding) so the
logic is robust across Groq models.
"""
import json
import re

from .dates import date_reference
from .llm import get_extraction_llm

# Fields the extractor is allowed to populate, with guidance for the model.
FIELD_GUIDE = """
- hcp_name: full name of the healthcare professional (e.g. "Dr. Jane Smith")
- hcp_specialty: their medical specialty (e.g. "Cardiology", "Oncology")
- interaction_type: one of [Call, Meeting, Email, Virtual, Conference, Lunch]
- interaction_date: ISO date YYYY-MM-DD. Resolve relative dates using the date table above.
- location: where it happened (clinic, hospital, city, "virtual")
- products_discussed: comma-separated product/brand names mentioned
- discussion_summary: a concise 1-2 sentence professional summary of what was discussed
- sentiment: exactly one of [Positive, Neutral, Negative] reflecting the HCP's attitude
- samples_distributed: any samples/materials left, else ""
- follow_up_required: true/false — whether a follow-up is needed
- follow_up_date: ISO date YYYY-MM-DD if a follow-up time was mentioned, else ""
- follow_up_notes: what the follow-up should cover, else ""
"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_json(text: str) -> dict:
    """Best-effort extraction of a JSON object from an LLM response."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = re.sub(r"^json", "", text, flags=re.IGNORECASE).strip()
    match = _JSON_RE.search(text)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def extract_interaction_fields(raw_text: str) -> dict:
    """Extract structured HCP-interaction fields from a free-text utterance."""
    prompt = f"""You are a life-science CRM assistant helping a pharmaceutical field
representative log an interaction with a Healthcare Professional (HCP).

{date_reference()}

Extract the following fields from the rep's message. Only include a field if the
message provides (or clearly implies) a value; omit fields you cannot determine.
Return STRICT JSON only — no prose, no markdown.

Fields:
{FIELD_GUIDE}

Rep's message:
\"\"\"{raw_text}\"\"\"

JSON:"""

    resp = get_extraction_llm().invoke(prompt)
    data = _parse_json(resp.content)
    return _clean(data)


def compute_field_edits(current_form: dict, instruction: str) -> dict:
    """Given the current form and a correction instruction, return ONLY the
    fields that should change. Untouched fields must be omitted."""
    prompt = f"""You are editing an existing HCP interaction record for a pharma rep.

{date_reference()}

Here is the CURRENT form (JSON):
{json.dumps(current_form, indent=2)}

The rep now says:
\"\"\"{instruction}\"\"\"

Return STRICT JSON containing ONLY the fields that must change based on the
instruction. Do NOT include fields that stay the same. Use the same field names
and value conventions as below:
{FIELD_GUIDE}

JSON (changed fields only):"""

    resp = get_extraction_llm().invoke(prompt)
    data = _parse_json(resp.content)
    return _clean(data)


def _clean(data: dict) -> dict:
    """Normalize extracted values (types, casing) to match the form schema."""
    if not isinstance(data, dict):
        return {}

    cleaned: dict = {}
    for key, value in data.items():
        if value is None or value == "":
            continue
        if key == "follow_up_required":
            cleaned[key] = _to_bool(value)
        elif key == "sentiment" and isinstance(value, str):
            cleaned[key] = value.strip().capitalize()
        elif key == "products_discussed" and isinstance(value, list):
            cleaned[key] = ", ".join(str(v) for v in value)
        elif key == "samples_distributed" and isinstance(value, list):
            cleaned[key] = ", ".join(str(v) for v in value)
        else:
            cleaned[key] = value
    return cleaned


def _to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "yes", "1", "required", "y"}
