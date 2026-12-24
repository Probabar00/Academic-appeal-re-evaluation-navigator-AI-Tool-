import gradio as gr
from langchain.agents import create_agent
from llm import run_llm
from rag import ingest_policy_docs
from shared_tools import (
    query_appeal_policies,
    check_receipt_and_attachments,
    check_appeal_eligibility,
    track_committee_deadline,
    draft_appeal_letter,
)

ingest_policy_docs()

tools = [
    query_appeal_policies,
    check_receipt_and_attachments,
    check_appeal_eligibility,
    track_committee_deadline,
    draft_appeal_letter,
]

SYSTEM_PROMPT = """You are the Academic Appeal & Re-Evaluation Navigator for the Grievances Committee.
Always ground policy claims in query_appeal_policies when available, and explicitly note conflicts
between older manuals and newer senate circulars.
Use the tools to:
1. Check eligibility and required form/component rules.
2. Flag missing attachments or wrong course codes.
3. Report exact deadlines and scholarship CGPA risk.
4. Draft a factual, concise petition to Dr. Kulkarni.
Never fabricate receipt numbers or approval guarantees."""

agent = create_agent(
    model=run_llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
)

def run_agent(
    student_name: str,
    roll_number: str,
    course_code: str,
    course_title: str,
    current_grade: str,
    appeal_type: str,
    component: str,
    result_date: str,
    days_since_result: int,
    current_cgpa: float,
    cutoff_cgpa: float,
    receipt_path: str,
    has_copy: bool,
    has_key_ev: bool,
    grounds: str,
) -> str:
    user_prompt = (
        f"Student: {student_name} ({roll_number}), Course: {course_code} - {course_title}, "
        f"Grade: {current_grade}, Appeal: {appeal_type}, Component: {component}, "
        f"Result Date: {result_date}, Days Since Result: {days_since_result}, "
        f"CGPA: {current_cgpa} (Cutoff: {cutoff_cgpa}), Receipt Path: {receipt_path or 'NONE'}, "
        f"Has Photocopy: {has_copy}, Has Key Evidence: {has_key_ev}. "
        f"Grounds: {grounds}. Run all relevant checks and draft the petition."
    )
    response = agent.invoke({"messages": [{"role": "user", "content": user_prompt}]})
    last_msg = response["messages"][-1]
    return getattr(last_msg, "content", str(last_msg))

def deploy_agent():
    with gr.Blocks(title="Academic Appeal & Re-Evaluation Navigator") as iface:
        gr.Markdown("## Academic Appeal & Re-Evaluation Navigator (Dr. Kulkarni's Desk)")
        with gr.Row():
            student_name = gr.Textbox(label="Student Name", value="Siddharth")
            roll_number = gr.Textbox(label="Roll Number", value="EE23B041")
            course_code = gr.Textbox(label="Course Code", value="EE302")
            course_title = gr.Textbox(label="Course Title", value="Signals & Systems")
        with gr.Row():
            current_grade = gr.Textbox(label="Current Grade", value="C")
            appeal_type = gr.Dropdown(
                ["re_totalling", "photocopy_inspection", "answer_key_challenge"],
                value="answer_key_challenge",
                label="Appeal Type",
            )
            component = gr.Dropdown(["theory", "lab", "practical"], value="theory", label="Component")
            result_date = gr.Textbox(label="Result Date (YYYY-MM-DD)", value="2026-12-18")
        with gr.Row():
            days_since_result = gr.Number(label="Days Since Result", value=6, precision=0)
            current_cgpa = gr.Number(label="Current CGPA", value=8.35)
            cutoff_cgpa = gr.Number(label="Scholarship Cutoff CGPA", value=8.50)
            receipt_path = gr.Textbox(label="Fee Receipt PDF Path", value="./receipts/siddharth_receipt.pdf")
        with gr.Row():
            has_copy = gr.Checkbox(label="Photocopy / Record Attached", value=False)
            has_key_ev = gr.Checkbox(label="Answer Key Evidence Attached", value=True)
        grounds = gr.Textbox(
            label="Factual Grounds",
            value="Expected A; Q4(b) and Q7(a) appear mis-keyed relative to standard Signals & Systems derivation.",
        )
        submit_btn = gr.Button("Navigator Check & Draft Petition")
        output = gr.Markdown()

        submit_btn.click(
            fn=run_agent,
            inputs=[
                student_name, roll_number, course_code, course_title, current_grade,
                appeal_type, component, result_date, days_since_result, current_cgpa,
                cutoff_cgpa, receipt_path, has_copy, has_key_ev, grounds,
            ],
            outputs=output,
        )
        iface.launch()

if __name__ == "__main__":
    deploy_agent()