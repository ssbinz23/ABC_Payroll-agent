# src/calc_engine.py
"""
급여 계산 엔진 (KR 4대보험 + 재직자 필터 + 월 누진세)
- period(YYYY-MM) 별 계산
- 재직자 판정: (hire_date <= 월말) AND (terminate_date is NA OR terminate_date >= 월초)
- 4대보험: 국민연금/건강보험/장기요양/고용보험 (근로자 부담분)
- 장기요양: ltc_rate_employee가 없으면 nhi × ltc_rate_pct_of_nhi 로 계산
- 보험료 산정 기준 상한(contrib_base_cap_monthly) 있으면 cap 적용
- 소득세: income_tax_brackets(월 기준) + 지방소득세 10%
"""

from __future__ import annotations
from typing import Dict, Any
import pandas as pd
import numpy as np
import json

# -----------------------------
# 내부 유틸
# -----------------------------
def _to_ts(s: pd.Series) -> pd.Series:
    """문자열/빈값을 안전하게 pandas.Timestamp로 변환 (tz 없음)"""
    return pd.to_datetime(s, errors="coerce").dt.tz_localize(None)

def _period_bounds(period_str: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """'YYYY-MM' -> (월초 00:00:00, 월말 23:59:59.999…) 의 Timestamp 튜플"""
    p = pd.Period(period_str, freq="M")
    start = p.start_time.tz_localize(None)
    end = p.end_time.tz_localize(None)
    return start, end

def _active_mask(df_emp: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """해당 월에 재직한 직원만 True
       조건: (hire_date <= end) AND (terminate_date is NA OR terminate_date >= start)
    """
    hire = _to_ts(df_emp.get("hire_date"))
    term = _to_ts(df_emp.get("terminate_date"))
    cond_hire = hire.isna() | (hire <= end)
    cond_term = term.isna() | (term >= start)
    return (cond_hire & cond_term)

def _pick_tax_row(df_tax: pd.DataFrame) -> Dict[str, Any]:
    """세율표에서 가장 마지막(최신) 행을 dict로 반환. Key 누락 시 0 또는 None 처리."""
    row = df_tax.iloc[-1].to_dict()

    # 표준 키 추출 (없으면 0)
    nps = float(row.get("nps_rate_employee", 0) or 0)
    nhi = float(row.get("nhi_rate_employee", 0) or 0)
    ei  = float(row.get("ei_rate_employee", 0) or 0)

    # 장기요양: 우선 직접율, 없으면 '건보 대비 비율' 사용
    ltc_direct = row.get("ltc_rate_employee", None)
    ltc_pct_of_nhi = row.get("ltc_rate_pct_of_nhi", None)

    try:
        ltc = float(ltc_direct) if ltc_direct not in (None, "") else None
    except Exception:
        ltc = None

    try:
        ltc_pct = float(ltc_pct_of_nhi) if ltc_pct_of_nhi not in (None, "") else None
    except Exception:
        ltc_pct = None

    # 기준보수 상한(월)
    try:
        cap = float(row.get("contrib_base_cap_monthly", 0) or 0)
    except Exception:
        cap = 0.0

    # 누진세 구간
    brackets_raw = row.get("income_tax_brackets", "[]")
    try:
        brackets = json.loads(brackets_raw)
    except Exception:
        brackets = []

    return {
        "nps_rate": nps,
        "nhi_rate": nhi,
        "ei_rate": ei,
        "ltc_rate": ltc,             # 없으면 None
        "ltc_pct_of_nhi": ltc_pct,   # 없으면 None
        "cap_monthly": cap,          # 0이면 미적용
        "brackets": brackets,
    }

def _calc_progressive_tax(amount: float, brackets: list[dict]) -> float:
    """월 과세표준에 누진세율 적용. brackets: [{'up_to':14000000,'rate':0.06}, ...]"""
    if amount <= 0:
        return 0.0
    tax = 0.0
    last = 0.0
    for br in brackets:
        up_to = br.get("up_to", None)
        rate = float(br.get("rate", 0) or 0)
        if up_to is None:                 # 마지막 구간 (상한 없음)
            tax += max(amount - last, 0) * rate
            break
        span = max(min(amount, up_to) - last, 0)
        if span > 0:
            tax += span * rate
            last = up_to
        if amount <= up_to:
            break
    return max(tax, 0.0)

# -----------------------------
# 메인 계산
# -----------------------------
def calculate_payroll(df_emp: pd.DataFrame,
                      df_time: pd.DataFrame,
                      df_tax: pd.DataFrame) -> pd.DataFrame:
    """
    필요 컬럼
      - employees: employee_id, base_salary_monthly, hire_date, terminate_date
      - timesheet: employee_id, period, worked_hours, ot_hours, night_hours, holiday_hours, unpaid_leave_hours
      - tax_table: nps_rate_employee, nhi_rate_employee, [ltc_rate_employee or ltc_rate_pct_of_nhi], ei_rate_employee,
                   income_tax_brackets(JSON), [contrib_base_cap_monthly]
    반환 컬럼
      employee_id, period, base, prorated, ot_pay, night_pay, holiday_pay,
      unpaid_deduction, gross, social_nps, social_nhi, social_ltc, social_ei,
      income_tax, local_income_tax, tax_total, net_pay
    """
    if df_emp is None or df_time is None or df_tax is None:
        return pd.DataFrame()

    # 문자열 키 통일
    df_emp = df_emp.copy()
    df_time = df_time.copy()
    df_emp["employee_id"] = df_emp["employee_id"].astype(str)
    df_time["employee_id"] = df_time["employee_id"].astype(str)

    # timesheet에 여러 period가 있다면, 각 period별로 나눠서 계산하도록 groupby
    if "period" not in df_time.columns:
        # period가 없다면 'unknown'으로 처리
        df_time["period"] = "unknown"

    tax_cfg = _pick_tax_row(df_tax)

    results = []
    for period, ts in df_time.groupby("period"):
        # 월 경계
        try:
            start_ts, end_ts = _period_bounds(period)
        except Exception:
            # 잘못된 period 값이면 스킵
            continue

        # 해당 월 재직자만 필터
        active_mask = _active_mask(df_emp, start_ts, end_ts)
        emp_active = df_emp.loc[active_mask].copy()
        if emp_active.empty:
            continue

        # timesheet는 같은 employee_id가 여러 줄이면 합산
        agg = (ts.groupby("employee_id", as_index=False)
                 .agg(worked_hours=("worked_hours","sum"),
                      ot_hours=("ot_hours","sum"),
                      night_hours=("night_hours","sum"),
                      holiday_hours=("holiday_hours","sum"),
                      unpaid_leave_hours=("unpaid_leave_hours","sum")))

        # 재직자와 조인
        merged = emp_active.merge(agg, on="employee_id", how="inner")
        if merged.empty:
            continue

        # 숫자 컬럼 안전 변환
        for c in ["base_salary_monthly","worked_hours","ot_hours",
                  "night_hours","holiday_hours","unpaid_leave_hours"]:
            merged[c] = pd.to_numeric(merged.get(c, 0), errors="coerce").fillna(0.0)

        # 계산 파라미터
        BASE_MONTH_HOURS = 168.0           # 내부 기준(시간제 일할/OT 단가 산정)
        OT_MULTI = 1.5
        NIGHT_MULTI = 1.25                  # (필요 시 조정)
        HOLIDAY_MULTI = 1.5                 # (필요 시 조정)

        cap = float(tax_cfg["cap_monthly"] or 0.0)
        nps_r = tax_cfg["nps_rate"]
        nhi_r = tax_cfg["nhi_rate"]
        ei_r  = tax_cfg["ei_rate"]
        ltc_r = tax_cfg["ltc_rate"]          # None 가능
        ltc_pct = tax_cfg["ltc_pct_of_nhi"]  # None 가능

        brackets = tax_cfg["brackets"] or []

        for _, r in merged.iterrows():
            emp_id = r["employee_id"]
            base_month = float(r["base_salary_monthly"])

            # 일할/수당 단가
            hourly = base_month / BASE_MONTH_HOURS

            # 각 항목
            worked = float(r["worked_hours"])
            ot     = float(r["ot_hours"])
            night  = float(r["night_hours"])
            holi   = float(r["holiday_hours"])
            unpaid = float(r["unpaid_leave_hours"])

            prorated          = hourly * worked
            ot_pay            = hourly * ot   * OT_MULTI
            night_pay         = hourly * night * (NIGHT_MULTI - 1.0)   # 가산분만 별도 계상 시 (필요 시 +1.0로 수정)
            holiday_pay       = hourly * holi * HOLIDAY_MULTI
            unpaid_deduction  = hourly * unpaid

            gross = prorated + ot_pay + night_pay + holiday_pay - unpaid_deduction

            # ----- 4대보험 산출(근로자 부담) -----
            # 산정 기준 보수 (상한 적용)
            base_for_contrib = min(base_month, cap) if cap > 0 else base_month
            base_for_contrib = max(base_for_contrib, 0)

            nps = base_for_contrib * nps_r
            nhi = base_for_contrib * nhi_r

            # 장기요양: 직접율이 있으면 base×율, 없으면 (건보×비율)
            if ltc_r is not None:
                ltc = base_for_contrib * float(ltc_r)
            elif ltc_pct is not None:
                ltc = nhi * float(ltc_pct)
            else:
                ltc = 0.0

            ei  = base_for_contrib * ei_r

            social_total = nps + nhi + ltc + ei

            # 과세표준(단순): 총지급 - 4대보험
            taxable = max(gross - social_total, 0.0)

            income_tax = _calc_progressive_tax(taxable, brackets)
            local_tax  = income_tax * 0.10   # 지방소득세 10%

            tax_total = social_total + income_tax + local_tax
            net_pay   = gross - tax_total

            results.append({
                "employee_id": emp_id,
                "period": period,

                "base": round(base_month, 0),
                "prorated": round(prorated, 0),
                "ot_pay": round(ot_pay, 0),
                "night_pay": round(night_pay, 0),
                "holiday_pay": round(holiday_pay, 0),
                "unpaid_deduction": round(unpaid_deduction, 0),

                "gross": round(gross, 0),

                "social_nps": round(nps, 0),
                "social_nhi": round(nhi, 0),
                "social_ltc": round(ltc, 0),
                "social_ei": round(ei, 0),

                "income_tax": round(income_tax, 0),
                "local_income_tax": round(local_tax, 0),

                "tax_total": round(tax_total, 0),
                "net_pay": round(net_pay, 0),
            })

    return pd.DataFrame(results)
