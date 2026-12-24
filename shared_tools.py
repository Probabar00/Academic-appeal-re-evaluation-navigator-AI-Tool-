import os
import re
from datetime import datetime, date
from langchain_core.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from rag import search_policies

# Example committee windows (adjust to match your hackathon's mock circulars)
APPEAL_WINDOWS = {
    "re_totalling": {"form": "FORM-RT-01", "days_after_result": 7, "fee_inr": 500},
    "photocopy_inspection": {"form": "FORM-PC-02", "days_after_result": 10, "fee_inr": 1200},
    "answer_key_challenge": {"form": "FORM-AK-03", "days_after_result": 5, "fee_inr": 1000},
}

EXPECTED_COURSE_PATTERN = re.compile(r"^[A-Z]{2,4}\d{3}$")

@tool
def query_appeal_policies(question: str) -> str:
    """Search examination ordinances, re-evaluation circulars, grading policies, and past appeal outcomes."""
    return search_policies(question, k=4)

@tool
def check_receipt_and_attachments(
    receipt_pdf_path: str,
    course_code: str,
    has_answer_sheet_copy: bool = False,
    has_key_evidence: bool = False,
) -> dict:
    """Validate fee receipt PDF text, course code format, and flag missing petition attachments."""
    missing = []
    warnings = []
    extracted_text = ""

    normalized_code = course_code.strip().upper()
    if not EXPECTED_COURSE_PATTERN.match(normalized_code):
        warnings.append(f"Course code '{course_code}' does not match standard format (e.g., EE302).")

    if not receipt_pdf_path or not os.path.exists(receipt_pdf_path):
        missing.append("fee_receipt_pdf (file not found)")
    else:
        try:
            pages = PyPDFLoader(receipt_pdf_path).load()
            extracted_text = "\n".join(p.page_content for p in pages)
            lower = extracted_text.lower()
            if not any(k in lower for k in ["receipt", "txn", "transaction", "paid", "fee", "challan"]):
                warnings.append("PDF uploaded, but payment/receipt keywords were not clearly detected.")
            if normalized_code.lower() not in lower:
                warnings.append(f"Course code {normalized_code} not found inside fee receipt PDF.")
        except Exception as e:
            missing.append(f"fee_receipt_pdf (unreadable: {e})")

    if not has_answer_sheet_copy:
        missing.append("photocopy_or_exam_record")
    if not has_key_evidence:
        missing.append("answer_key_reference_or_marking_scheme")

    return {
        "course_code": normalized_code,
        "ready_for_committee": len(missing) == 0 and len(warnings) == 0,
        "missing_attachments": missing,
        "warnings": warnings,
        "receipt_excerpt": extracted_text[:300].strip(),
    }

@tool
def check_appeal_eligibility(
    appeal_type: str,
    component: str,
    current_grade: str,
    days_since_result: int,
    has_paid_fee: bool,
) -> dict:
    """Evaluate eligibility for re-totalling, photocopy inspection, or answer-key challenge."""
    key = appeal_type.strip().lower().replace(" ", "_").replace("-", "_")
    comp = component.strip().lower()

    if key not in APPEAL_WINDOWS:
        return {
            "eligible": False,
            "reason": f"Unknown appeal type '{appeal_type}'. Use re_totalling, photocopy_inspection, or answer_key_challenge.",
        }

    rule = APPEAL_WINDOWS[key]
    reasons = []
    eligible = True

    if comp in {"lab", "practical", "laboratory"} and key != "re_totalling":
        eligible = False
        reasons.append("Lab/practical components are generally restricted to arithmetic re-totalling only.")

    if days_since_result > rule["days_after_result"]:
        eligible = False
        reasons.append(f"Window closed: {days_since_result} days elapsed (limit: {rule['days_after_result']} days).")

    if not has_paid_fee:
        eligible = False
        reasons.append("Fee receipt confirmation is required before committee forwarding.")

    if current_grade.strip().upper() in {"F", "I"} and key == "answer_key_challenge":
        reasons.append("Verify Grade/Incomplete ordinance before filing answer-key challenge.")

    return {
        "eligible": eligible,
        "appeal_type": key,
        "required_form": rule["form"],
        "fee_inr": rule["fee_inr"],
        "component": comp,
        "reasons": reasons or ["Meets window, component, and fee prerequisites (confirm against latest senate circular)."],
    }

@tool
def track_committee_deadline(
    result_published_date: str,
    appeal_type: str,
    current_cgpa: float,
    scholarship_cutoff_cgpa: float,
) -> dict:
    """Calculate appeal deadline, remaining days, and scholarship CGPA risk."""
    key = appeal_type.strip().lower().replace(" ", "_").replace("-", "_")
    rule = APPEAL_WINDOWS.get(key, APPEAL_WINDOWS["re_totalling"])

    pub_date = datetime.strptime(result_published_date.strip(), "%Y-%m-%d").date()
    deadline = date.fromordinal(pub_date.toordinal() + rule["days_after_result"])
    today = date.today()
    days_remaining = (deadline - today).days

    cgpa_gap = round(scholarship_cutoff_cgpa - current_cgpa, 3)
    at_risk = cgpa_gap > 0

    return {
        "form": rule["form"],
        "result_published_date": pub_date.isoformat(),
        "deadline_date": deadline.isoformat(),
        "days_remaining_from_today": days_remaining,
        "status": "OVERDUE" if days_remaining < 0 else ("URGENT" if days_remaining <= 2 else "OPEN"),
        "scholarship_at_risk": at_risk,
        "cgpa_deficit_to_cutoff": max(0.0, cgpa_gap),
    }

@tool
def draft_appeal_letter(
    student_name: str,
    roll_number: str,
    course_code: str,
    course_title: str,
    current_grade: str,
    appeal_type: str,
    form_code: str,
    factual_grounds: str,
    attachments_included: list[str],
) -> str:
    """Draft a concise, factual petition addressed to Dr. Kulkarni, Chair, Grievances Committee."""
    att_lines = "\n".join(f"- {a}" for a in attachments_included) if attachments_included else "- None attached (PENDING)"
    return (
        f"To: Dr. Kulkarni, Chair — Academic Grievances Committee\n"
        f"Subject: Petition ({form_code}) for {appeal_type.replace('_', ' ').title()} — "
        f"{course_code} ({course_title})\n\n"
        f"Respected Sir/Madam,\n\n"
        f"I, {student_name} (Roll No: {roll_number}), request a {appeal_type.replace('_', ' ')} "
        f"for {course_code} ({course_title}), in which my recorded grade is {current_grade}.\n\n"
        f"Factual Grounds:\n{factual_grounds.strip()}\n\n"
        f"Attachments Enclosed:\n{att_lines}\n\n"
        f"Respectfully,\n{student_name} ({roll_number})"
    )