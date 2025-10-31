# src/report_builder.py
from __future__ import annotations
import os
from pathlib import Path
from datetime import datetime
from io import BytesIO
from typing import Optional, Dict, List

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ---- 폰트: 한글 폰트가 있으면 사용, 없으면 기본 폰트(Helvetica)로 폴백
# 프로젝트에 assets/NotoSansKR-Regular.ttf 등을 두면 자동 등록됩니다.
_FONT_NAME = "Helvetica"
for candidate in [
    "assets/NotoSansKR-Regular.ttf",
    "assets/NanumGothic.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansKR-Regular.otf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]:
    p = Path(candidate)
    if p.exists():
        try:
            pdfmetrics.registerFont(TTFont("KR", str(p)))
            _FONT_NAME = "KR"
            break
        except Exception:
            pass

def _cur(v: float) -> str:
    try:
        return f"{int(round(float(v))):,} 원"
    except Exception:
        return "-"

def _text(c: canvas.Canvas, x: float, y: float, s: str, size: int = 11, bold: bool=False):
    c.setFont(_FONT_NAME, size)
    c.drawString(x, y, s)

def _line(c: canvas.Canvas, x1: float, y1: float, x2: float, y2: float):
    c.line(x1, y1, x2, y2)

def make_payslip_pdf(
    result_row: Dict,
    emp_row: Dict,
    period: str,
    out_path: Path,
    company: str = "ABCLABS",
) -> Path:
    """
    단일 직원 명세서 PDF 생성.
    - result_row: df_result.iloc[i].to_dict()
    - emp_row: df_emp row (same employee_id)
    - period: 'YYYY-MM'
    - out_path: 출력 파일 경로 (예: generated/payslip_E001_2025-09.pdf)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # PDF 캔버스
    c = canvas.Canvas(str(out_path), pagesize=A4)
    W, H = A4  # 595 x 842 pt

    # 여백/격자
    margin = 18 * mm
    x = margin
    y = H - margin

    # 헤더
    _text(c, x, y, f"{company} — Payslip", 16)
    y -= 14
    _text(c, x, y, f"Period: {period}", 11)
    y -= 10
    _line(c, x, y, W - margin, y)
    y -= 18

    # 직원 정보
    _text(c, x, y, "Employee", 13); y -= 14
    _text(c, x, y, f"Name: {emp_row.get('name','-')}     ID: {emp_row.get('employee_id','-')}     Dept: {emp_row.get('dept','-')}", 11)
    y -= 10
    _text(c, x, y, f"Hire Date: {emp_row.get('hire_date','-')}", 11)
    y -= 10
    _line(c, x, y, W - margin, y)
    y -= 16

    # 금액 표
    _text(c, x, y, "Earnings", 12); y -= 12
    _text(c, x, y, f"Base (monthly): {_cur(result_row.get('base',0))}", 11); y -= 12
    _text(c, x, y, f"Base (prorated): {_cur(result_row.get('prorated',0))}", 11); y -= 12
    _text(c, x, y, f"OT pay: {_cur(result_row.get('ot_pay',0))}", 11); y -= 12
    _text(c, x, y, f"Gross: {_cur(result_row.get('gross',0))}", 11); y -= 16

    _text(c, x, y, "Deductions", 12); y -= 12
    _text(c, x, y, f"Unpaid deduction: {_cur(result_row.get('unpaid_deduction',0))}", 11); y -= 12
    _text(c, x, y, f"Tax total: {_cur(result_row.get('tax_total',0))}", 11); y -= 16

    _line(c, x, y, W - margin, y); y -= 14
    _text(c, x, y, f"Net Pay: {_cur(result_row.get('net_pay',0))}", 13)
    y -= 22
    _line(c, x, y, W - margin, y); y -= 10

    # 은행 정보(있으면)
    bank = emp_row.get("bank_name", "-")
    acc  = emp_row.get("bank_account", "-")
    _text(c, x, y, f"Bank: {bank}   Account: {acc}", 10)

    # 푸터
    _text(c, W - margin - 160, margin, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", 8)

    c.showPage()
    c.save()
    return out_path

def generate_payslip_for_employee(
    df_result: pd.DataFrame,
    df_emp: pd.DataFrame,
    employee_id: str,
    period: str,
    out_dir: str = "generated",
    company: str = "ABCLABS",
) -> Path:
    r = df_result[df_result["employee_id"] == employee_id]
    if r.empty:
        raise ValueError(f"Result not found for employee_id={employee_id}")
    e = df_emp[df_emp["employee_id"] == employee_id]
    if e.empty:
        raise ValueError(f"Employee not found in employees.csv: {employee_id}")

    out_dir = Path(out_dir)
    out_path = out_dir / f"payslip_{employee_id}_{period}.pdf"
    return make_payslip_pdf(r.iloc[0].to_dict(), e.iloc[0].to_dict(), period, out_path, company=company)

def generate_all_payslips(
    df_result: pd.DataFrame,
    df_emp: pd.DataFrame,
    period: str,
    out_dir: str = "generated",
    company: str = "ABCLABS",
) -> List[Path]:
    paths: List[Path] = []
    for emp_id in df_result["employee_id"].tolist():
        paths.append(generate_payslip_for_employee(df_result, df_emp, emp_id, period, out_dir=out_dir, company=company))
    return paths
