from typing import Any, Dict, List, Optional


def generate_answer(
    query: str,
    retrieved_docs: List[Dict[str, Any]],
    total_screened: Optional[int] = None,
    required_skills: Optional[List[str]] = None,
    required_years: float = 0.0,
) -> str:
    if not retrieved_docs:
        return "No candidates matched the active search prompt and filter criteria."

    if "error" in retrieved_docs[0]:
        return f"Screening Error: {retrieved_docs[0]['error']}"

    screened_count = total_screened if total_screened is not None else len(retrieved_docs)
    req_skills = required_skills or []

    criteria_parts = []
    if req_skills:
        criteria_parts.append("Skills: " + ", ".join(req_skills))
    if required_years > 0:
        criteria_parts.append(f"Minimum Experience: {required_years:g} yrs")
    criteria_line = " | ".join(criteria_parts) if criteria_parts else "Semantic role alignment (open criteria)"

    lines = [
        f"Screened {screened_count} candidate dossier(s); displaying top {len(retrieved_docs)} ranked match(es).",
        f"Criteria Applied — {criteria_line}",
        "",
    ]

    for i, doc in enumerate(retrieved_docs[:5], start=1):
        matched = doc.get("matched_skills", [])
        missing = doc.get("missing_skills", [])
        exp = doc.get("candidate_experience", 0.0)
        sem = doc.get("semantic_pct", 0.0)
        score = doc.get("final_score", 0.0)

        reasons = [f"{sem}% semantic alignment"]
        if matched:
            reasons.append(f"matched {', '.join(matched)}")
        if missing:
            reasons.append(f"missing {', '.join(missing)}")
        if required_years > 0:
            if doc.get("lacking_experience", 0) == 0:
                reasons.append(f"meets {required_years:g}+ yrs requirement ({exp:g} yrs)")
            else:
                reasons.append(f"{exp:g} yrs exp ({doc['lacking_experience']:g} yrs below target)")
        elif exp > 0:
            reasons.append(f"{exp:g} yrs experience")

        lines.append(f"#{i} {doc['source']} — {score}% Overall ({'; '.join(reasons)})")

    if len(retrieved_docs) > 5:
        lines.append(f"...and {len(retrieved_docs) - 5} additional ranked candidate(s) below.")

    return "\n".join(lines)
