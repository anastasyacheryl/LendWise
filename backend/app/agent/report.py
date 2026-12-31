"""PDF assessment report."""
from datetime import datetime
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from ..labels import LABELS, plain_text
from ..schemas import Affordability, Decision, LoanApplication, PolicyReference, WhatIfResult

# The built-in PDF fonts only cover Latin-1.
REPLACEMENTS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "•": "-",
                              "≥": ">=", "≤": "<=", "…": "...", "\u00a0": " "})


def _latin1(text: str) -> str:
    return str(text).translate(REPLACEMENTS).encode("latin-1", "replace").decode("latin-1")


class _Report(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 6, f"LendWise prototype. A recommendation for the loan officer, not a final decision. "
                        f"Page {self.page_no()}", align="C")

    def heading(self, text: str):
        self.ln(3)
        self.set_font("Helvetica", "B", 12)
        self.cell(0, 8, _latin1(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_font("Helvetica", "", 9)

    def paragraph(self, text: str):
        self.multi_cell(0, 5, _latin1(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def rows(self, rows: list[tuple], widths: tuple, header: bool = True):
        with self.table(col_widths=widths, first_row_as_headings=header, line_height=5, text_align="LEFT") as table:
            for row in rows:
                cells = table.row()
                for value in row:
                    cells.cell(_latin1(value))


def write_report(path: Path, *, assessment_id: str, created_at: datetime, application: LoanApplication,
                 prediction: dict, affordability: Affordability, decision: Decision, explanation: str,
                 passages: list[PolicyReference], what_ifs: list[WhatIfResult], notes: list[str] | None = None) -> None:
    pdf = _Report()
    pdf.set_title("LendWise loan assessment")
    pdf.set_auto_page_break(True, margin=16)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "LendWise loan assessment", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    pdf.paragraph(f"Assessment {assessment_id}, {created_at:%d %b %Y %H:%M %Z}")
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 10, f"Recommendation: {decision.outcome.upper()}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    pdf.paragraph(explanation)
    for note in notes or []:
        pdf.paragraph(f"Note: {note}")

    pdf.heading("Application")
    a = affordability
    pdf.rows([
        ("Loan amount", f"RM {application.loan_amount_rm:,.2f}", "Monthly income", f"RM {a.total_income_rm:,.2f}"),
        ("Tenure", f"{application.loan_duration_months} months", "Existing repayments", f"RM {a.existing_repayments_rm:,.2f}"),
        ("Interest rate", f"{application.interest_rate_percent:g}% a year", "Monthly instalment", f"RM {a.monthly_instalment_rm:,.2f}"),
        ("Income check", LABELS["verification_type"][application.verification_type.value], "Residual income", f"RM {a.residual_income_rm:,.2f}"),
        ("Total interest", f"RM {a.total_interest_rm:,.2f}", "Debt service ratio", f"{a.debt_service_ratio:.1%}"),
    ], (20, 30, 24, 26), header=False)

    pdf.heading(f"Default risk: {prediction['probability_of_default']:.1%} within 12 months")
    pdf.rows([("Main factor", "Value", "Effect")] + [
        (f["label"], f["value"], f["effect"]) for f in prediction["top_factors"]], (50, 28, 22))
    for warning in prediction["warnings"]:
        pdf.paragraph(f"Note: {warning}")

    pdf.heading("Decision rules")
    pdf.rows([("Rule", "Result", "Value", "Limit", "Source")] + [
        (c.rule, c.result, plain_text(c.value), c.limit, c.source) for c in decision.checks], (19, 10, 18, 22, 31))

    if what_ifs:
        pdf.heading("What-if scenarios")
        pdf.rows([("Amount", "Tenure", "Rate", "PD", "Instalment", "DSR", "Outcome")] + [
            (f"RM {w.loan_amount_rm:,.0f}", f"{w.loan_duration_months} months", f"{w.interest_rate_percent:g}%",
             f"{w.probability_of_default:.1%}", f"RM {w.affordability.monthly_instalment_rm:,.2f}",
             f"{w.affordability.debt_service_ratio:.1%}", w.decision.outcome) for w in what_ifs],
            (16, 15, 10, 11, 18, 12, 18))
    if passages:
        pdf.heading("Policy passages consulted")
        for p in passages:
            pages = f"p. {p.page_start}" if p.page_start == p.page_end else f"pp. {p.page_start}-{p.page_end}"
            pdf.paragraph(f"- {p.document}, {pages}, section {p.section}")

    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))
