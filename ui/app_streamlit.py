# ui/app_streamlit.py
from __future__ import annotations

import os, sys, csv, re, zipfile
from io import StringIO, BytesIO
from pathlib import Path
from typing import Optional

import streamlit as st
import pandas as pd
import openai as _openai
from datetime import datetime
from zoneinfo import ZoneInfo
from pandas.tseries.offsets import MonthEnd

from dotenv import load_dotenv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
load_dotenv(Path.cwd() / ".env")

# --------------------------- 기본 설정/스타일 ---------------------------
st.set_page_config(page_title="Payroll AI Agent", page_icon="🧾", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:.6rem;}
.stTabs [data-baseweb="tab-list"]{gap:8px;background:#f0f2f6;border-radius:10px;padding:10px 12px;margin:8px 0 14px 0;}
.stTabs [data-baseweb="tab"]{font-size:1.2rem;font-weight:800;color:#111;border-radius:8px;padding:8px 12px;}
div.stButton > button{background:#f0f2f6;color:#000;border:1px solid #d3d3d3;border-radius:6px;}
div.stButton > button:hover{background:#e0e0e0;}
.run-btn button{background:#f2f8fc !important;border:1px solid #cce0ed !important;font-weight:700;height:3rem;}
.run-btn button:hover{background:#cce0ed !important;}
h1{font-size:2rem;font-weight:800;color:#000;margin:.4rem 0 .2rem 0;}
h2{font-size:1.2rem;font-weight:800;color:#000;margin:.6rem 0;}
h3{font-size:1.06rem;font-weight:700;color:#000;margin:.4rem 0;}
.footer-sep{margin:28px 0 18px;}
.footer-space{height:16px;}
</style>
""", unsafe_allow_html=True)

# --------------------------- 경로/모듈 ---------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.audit import log_event
try:
    from src.calc_engine import calculate_payroll
except Exception as e:
    calculate_payroll = None
    st.warning(f"계산 엔진 임포트 경고: {e}")

try:
    from src.report_builder import generate_payslip_for_employee, generate_all_payslips
    _report_ready = True
except Exception:
    _report_ready = False

# --------------------------- 로그인 ---------------------------
st.title("🧾 Payroll AI Agent")
ADMIN_PASS = os.getenv("ADMIN_PASS", "")
ss = st.session_state
ss.setdefault("authed", False)
if not ss.authed:
    with st.expander("🔐 관리자 로그인", expanded=True):
        pw = st.text_input("관리자 비밀번호", type="password")
        if st.button("로그인", use_container_width=True):
            if ADMIN_PASS and pw == ADMIN_PASS:
                ss.authed = True
                st.success("로그인 성공"); st.rerun()
            else:
                st.error("비밀번호가 올바르지 않습니다.")
    st.stop()

# --------------------------- 스키마/라벨 ---------------------------
REQUIRED_EMP_COLS = {"employee_id","name","dept","hire_date","terminate_date","base_salary_monthly","bank_name","bank_account","work_schedule_weekly_hours","pay_cycle"}
REQUIRED_TIME_COLS = {"employee_id","period","worked_hours","ot_hours","night_hours","holiday_hours","unpaid_leave_hours","notes"}
REQUIRED_TAX_COLS  = {"country","year","rule_version","nps_rate_employee","nhi_rate_employee","ltc_rate_employee","ei_rate_employee","income_tax_brackets","currency"}

MONEY_COLS = {"base","prorated","ot_pay","unpaid_deduction","gross","tax_total","net_pay"}

EMP_KOR_COLS = {
    "employee_id":"사번","name":"이름","dept":"부서","hire_date":"입사일","terminate_date":"퇴사일",
    "base_salary_monthly":"기본급(월)","bank_name":"은행","bank_account":"계좌",
    "work_schedule_weekly_hours":"주당시간","pay_cycle":"지급주기",
}
TIME_KOR_COLS = {
    "employee_id":"사번","period":"기간","worked_hours":"근로시간",
    "ot_hours":"연장시간","night_hours":"야간시간","holiday_hours":"휴일시간",
    "unpaid_leave_hours":"무급휴가시간","notes":"비고",
}
TAX_KOR_COLS = {
    "country":"국가","year":"연도","rule_version":"버전",
    "nps_rate_employee":"국민연금(근로자)","nps_rate_employer":"국민연금(사업주)",
    "nhi_rate_employee":"건강보험(근로자)","nhi_rate_employer":"건강보험(사업주)",
    "ltc_rate_employee":"요양보험(근로자)","ltc_rate_pct_of_nhi":"장기요양(건보의%)",
    "ei_rate_employee":"고용보험(근로자)","ei_rate_employer":"고용보험(사업주)",
    "ei_employer_extra":"고용보험추가(사업주)","contrib_base_cap_monthly":"국민연금상한액",
    "income_tax_brackets":"소득세구간","currency":"통화",
}

RESULT_ORDER = [
    "employee_id","period","base","prorated","ot_pay","night_pay","holiday_pay",
    "unpaid_deduction","gross","social_nps","social_nhi","social_ltc","social_ei",
    "income_tax","local_income_tax","tax_total","net_pay",
]
RESULT_KOR_COLS = {
    "employee_id":"사번","period":"기간","base":"기본급","prorated":"일할급","ot_pay":"연장수당",
    "night_pay":"야간수당","holiday_pay":"휴일수당","unpaid_deduction":"무급공제",
    "gross":"총지급","social_nps":"국민연금","social_nhi":"건강보험","social_ltc":"장기요양",
    "social_ei":"고용보험","income_tax":"소득세","local_income_tax":"지방소득세",
    "tax_total":"공제합계","net_pay":"실수령액",
}
RESULT_MONEY_COLS = [
    "base","prorated","ot_pay","night_pay","holiday_pay","unpaid_deduction","gross",
    "social_nps","social_nhi","social_ltc","social_ei","income_tax","local_income_tax","tax_total","net_pay",
]

# --------------------------- 유틸 ---------------------------
@st.cache_data(show_spinner=False)
def read_csv_path(path: str, dtype: Optional[dict]=None) -> pd.DataFrame:
    p = Path(path)
    if not p.exists(): return pd.DataFrame()
    return pd.read_csv(p, dtype=dtype, encoding="utf-8-sig", engine="python",
                       quoting=csv.QUOTE_MINIMAL, quotechar='"')

def read_csv_from_path(path: Path, dtype=None) -> pd.DataFrame:
    try:
        return read_csv_path(str(path), dtype)
    except Exception as e:
        st.error(f"CSV 읽기 오류: {path.name} - {e}"); return pd.DataFrame()

def read_csv_from_upload(file, dtype=None) -> pd.DataFrame:
    try:
        raw = file.read()
        text = raw.decode("utf-8-sig", errors="replace")
        return pd.read_csv(StringIO(text), dtype=dtype, engine="python",
                           quoting=csv.QUOTE_MINIMAL, quotechar='"')
    except Exception as e:
        st.error(f"업로드 CSV 읽기 오류: {getattr(file,'name','uploaded.csv')} - {e}"); return pd.DataFrame()

def validate_columns(df: pd.DataFrame, required: set[str], name: str) -> list[str]:
    if df is None or df.empty: return [f"{name}: 데이터가 비어있습니다."]
    missing = required - set(df.columns)
    return [f"{name}: 누락 컬럼 → {sorted(missing)}"] if missing else []

@st.cache_data(show_spinner=False)
def load_defaults():
    return (
        read_csv_from_path(DATA_DIR / "employees.csv"),
        read_csv_from_path(DATA_DIR / "timesheet.csv"),
        read_csv_from_path(DATA_DIR / "tax_table.csv"),
    )

def round100(x: float|int) -> int:
    try: return int(round(float(x)/100.0)*100)
    except Exception: return 0

def money_str(x: float|int) -> str:
    return f"{round100(x):,}"

def abnormal_style(val):
    if pd.isna(val): return "background-color:#fde2e2;"
    try:
        if float(val) < 0: return "background-color:#ffcccc;"
    except: pass
    return ""

def df_round100_and_format(df: pd.DataFrame, money_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in money_cols:
        if c in out.columns:
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{round100(v):,}")
    return out

def _today_seoul_ts() -> pd.Timestamp:
    return (pd.Timestamp.now(tz=ZoneInfo("Asia/Seoul")).tz_localize(None).normalize())

def _filter_active_employees(df_emp: pd.DataFrame, df_res: pd.DataFrame) -> pd.DataFrame:
    if df_emp is None or df_res is None or df_emp.empty or df_res.empty:
        return df_res
    today = _today_seoul_ts()
    td = pd.to_datetime(df_emp.get("terminate_date"), errors="coerce")
    if hasattr(td, "dt") and getattr(td.dt, "tz", None) is not None:
        td = td.dt.tz_localize(None)
    td = td.dt.normalize()
    active_ids = set(df_emp.loc[td.isna() | (td >= today), "employee_id"].astype(str))
    return df_res[df_res["employee_id"].astype(str).isin(active_ids)].copy()

def _filter_active_ids(df_emp: pd.DataFrame, id_series: pd.Series) -> list[str]:
    if df_emp is None or id_series is None or df_emp.empty:
        return id_series.tolist() if id_series is not None else []
    today = _today_seoul_ts()
    td = pd.to_datetime(df_emp.get("terminate_date"), errors="coerce")
    if hasattr(td, "dt") and getattr(td.dt, "tz", None) is not None:
        td = td.dt.tz_localize(None)
    td = td.dt.normalize()
    active_ids = set(df_emp.loc[td.isna() | (td >= today), "employee_id"].astype(str))
    return [str(eid) for eid in id_series.astype(str).tolist() if eid in active_ids]

def smart_summarize_text(text: str, max_chars: int = 1200) -> str:
    if not text or len(text) <= max_chars:
        return text
    try:
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if hasattr(_openai, "OpenAI"):
            client = _openai.OpenAI()
            resp = client.chat.completions.create(
                model=model, temperature=0.2,
                messages=[
                    {"role":"system","content":"간결하고 정확하게 요약하라."},
                    {"role":"user","content":f"{max_chars}자 이내로 핵심만 요약:\n---\n{text}"}
                ],
            )
            s = (resp.choices[0].message.content or "").strip()
            if s: return s[:max_chars]
    except Exception:
        pass
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    head = "\n".join(lines[:20])
    if len(lines) > 20: head += "\n… (요약됨)"
    return head[:max_chars]

def strip_md_emphasis(s: str) -> str:
    if not s: return ""
    s = s.strip()
    m = re.match(r"^```(?:\w+)?\n([\s\S]*?)\n```$", s)
    if m: s = m.group(1).strip()
    s = s.replace("`", "")
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    s = re.sub(r"_([^_]+)_", r"\1", s)
    s = re.sub(r"~~([^~]+)~~", r"\1", s)
    s = re.sub(r"\*{2,}", "", s)
    return s

def tidy_answer(s: str) -> str:
    if not s: return ""
    s = strip_md_emphasis(s)
    s = re.sub(r"(?<!\n)\s*[•\-]\s*", r"\n- ", s)
    s = re.sub(r"(계산식|계산 결과)\s*[:：]\s*", r"\1: ", s)
    s = re.sub(r"\s*\=\s*(?=\d{1,3}(?:,\d{3})+)", r" = ", s)
    s = re.sub(r"(?<=[\.!?])\s+(?=[^\s\-•\d])", r"\n", s)
    s = re.sub(r"(다|요|임|음|함|습니다|입니다|있습니다)\.\s*(?![\n\-•])", r"\1.\n", s)
    s = re.sub(r"(\n|^)\s*(\d+)\.\s*", r"\n\2. ", s)
    s = re.sub(r"\s*(따라서|결론적으로|그러므로|즉|한편|또한)\s*", r"\n\n\1 ", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def infer_calc_period(df_time: Optional[pd.DataFrame]) -> str:
    if df_time is None or df_time.empty or "period" not in df_time.columns:
        return "2025-09"
    vals = pd.to_datetime(df_time["period"].astype(str) + "-01", errors="coerce")
    if vals.isna().all(): return "2025-09"
    return vals.max().strftime("%Y-%m")

def filter_emp_time_for_period(df_emp: pd.DataFrame, df_time: pd.DataFrame, period: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df_emp is None or df_emp.empty:
        return df_emp, df_time[df_time["period"] == period].copy()
    start = pd.to_datetime(f"{period}-01", errors="coerce")
    end = (start + MonthEnd(1)).normalize()
    emp = df_emp.copy()
    emp["hire_date_dt"] = pd.to_datetime(emp.get("hire_date"), errors="coerce")
    emp["term_date_dt"] = pd.to_datetime(emp.get("terminate_date"), errors="coerce")
    active_mask = (emp["hire_date_dt"].isna() | (emp["hire_date_dt"] <= end)) & \
                  (emp["term_date_dt"].isna() | (emp["term_date_dt"] >= start))
    emp_active = emp.loc[active_mask].drop(columns=["hire_date_dt","term_date_dt"], errors="ignore").copy()
    emp_ids = set(emp_active["employee_id"].astype(str))
    ts = df_time.copy()
    ts = ts[(ts["period"] == period) & (ts["employee_id"].astype(str).isin(emp_ids))]
    return emp_active, ts

def get_df_res_round() -> pd.DataFrame:
    if ss.get("df_result") is None or ss.df_result is None or ss.df_result.empty:
        return pd.DataFrame()
    d = ss.df_result.copy()
    for c in MONEY_COLS:
        if c in d.columns:
            d[c] = d[c].apply(round100)
    return d

# --------------------------- 세션 기본값 ---------------------------
for k in ("df_emp","df_time","df_tax","df_result","qa_answer","qa_input","qa_focus"):
    ss.setdefault(k, None)

# --------------------------- 사이드바 ---------------------------
with st.sidebar:
    st.header("📁 CSV 업로드")
    st.caption("업로드하지 않으면 [샘플 불러오기]로 data/의 샘플을 사용합니다.")
    emp_upl = st.file_uploader("employees.csv", type=["csv"])
    time_upl = st.file_uploader("timesheet.csv", type=["csv"])
    tax_upl  = st.file_uploader("tax_table.csv", type=["csv"])

    c1, c2 = st.columns(2)
    with c1:
        if st.button("샘플 불러오기", use_container_width=True):
            ss.df_emp, ss.df_time, ss.df_tax = load_defaults()
            ss.df_result = None
            log_event("load_samples", {}, actor="ui")
            st.success("샘플 CSV를 불러왔습니다.")
    with c2:
        if st.button("세션 초기화", use_container_width=True):
            for k in ("df_emp","df_time","df_tax","df_result","qa_answer","qa_input","qa_focus"): ss[k]=None
            st.rerun()

if emp_upl is not None: ss.df_emp  = read_csv_from_upload(emp_upl)
if time_upl is not None: ss.df_time = read_csv_from_upload(time_upl)
if tax_upl is not None: ss.df_tax  = read_csv_from_upload(tax_upl)
if ss.df_emp is None and ss.df_time is None and ss.df_tax is None:
    ss.df_emp, ss.df_time, ss.df_tax = load_defaults()

# --------------------------- 탭 ---------------------------
tab1, tab2, tab3 = st.tabs(["👥 인사 정보", "💰 급여 계산 & 분석", "💬 질의응답"])

# ==== TAB1: 데이터 미리보기 ====
with tab1:
    st.subheader("👤 직원 목록 (employees.csv)")
    df = ss.df_emp
    if df is not None and not df.empty:
        errs = validate_columns(df, REQUIRED_EMP_COLS, "employees")
        if errs: st.warning("\n".join(errs))
        st.dataframe(df.rename(columns=EMP_KOR_COLS).head(200), use_container_width=True)
        st.caption(f"데이터 수: {len(df)}")
    else:
        st.error("employees.csv 로드 실패 또는 비어있음")

    st.divider()
    st.subheader("🕒 근태 집계 (timesheet.csv)")
    df = ss.df_time
    if df is not None and not df.empty:
        errs = validate_columns(df, REQUIRED_TIME_COLS, "timesheet")
        if errs: st.warning("\n".join(errs))
        st.dataframe(df.rename(columns=TIME_KOR_COLS).head(200), use_container_width=True)
        st.caption(f"데이터 수: {len(df)}")
    else:
        st.error("timesheet.csv 로드 실패 또는 비어있음")

    st.divider()
    st.subheader("🧮 요율/세율 (tax_table.csv)")
    df = ss.df_tax
    if df is not None and not df.empty:
        errs = validate_columns(df, REQUIRED_TAX_COLS, "tax_table")
        if errs: st.warning("\n".join(errs))
        prev = df.copy()
        if "income_tax_brackets" in prev.columns:
            prev["income_tax_brackets"] = prev["income_tax_brackets"].astype(str).str.slice(0, 100)+"..."
        st.dataframe(prev.rename(columns=TAX_KOR_COLS).head(100), use_container_width=True)
        st.caption(f"데이터 수: {len(df)}")
    else:
        st.error("tax_table.csv 로드 실패 또는 비어있음")

# ==== TAB2: 급여 계산 & 분석 ====
with tab2:
    st.header("💰 급여 계산")
    with st.container():
        st.markdown('<div class="run-btn">', unsafe_allow_html=True)
        clicked = st.button("급여 계산 실행", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    if clicked:
        if calculate_payroll is None:
            st.error("calc_engine 가 로드되지 않았습니다.")
        elif any(df is None or df.empty for df in [ss.df_emp, ss.df_time, ss.df_tax]):
            st.error("세 CSV(employees/timesheet/tax_table)를 모두 로드한 뒤 다시 시도하세요.")
        else:
            try:
                calc_period = infer_calc_period(ss.df_time)
                emp_for_calc, time_for_calc = filter_emp_time_for_period(ss.df_emp, ss.df_time, calc_period)
                if emp_for_calc.empty or time_for_calc.empty:
                    st.warning(f"{calc_period} 기준 계산 가능한 데이터가 없습니다. (재직자/근태 확인)")
                else:
                    with st.spinner(f"{calc_period} 급여 계산 중..."):
                        df_result = calculate_payroll(emp_for_calc, time_for_calc, ss.df_tax)
                    if df_result is None or df_result.empty:
                        st.warning("계산 결과가 비어있습니다. 입력 데이터를 확인하세요.")
                    else:
                        if "period" not in df_result.columns:
                            df_result = df_result.copy(); df_result["period"] = calc_period
                        ss.df_result = df_result
                        st.success(f"✅ {calc_period} 급여 계산이 완료되었습니다.")
            except Exception as e:
                st.error(f"급여 계산 중 오류: {e}")

    st.divider()
    st.subheader("📊 계산 결과 미리보기")
    if ss.df_result is None or ss.df_result.empty:
        st.info("먼저 위의 '급여 계산 실행'을 완료해주세요.")
    else:
        df_res_numeric = _filter_active_employees(ss.df_emp, ss.df_result.copy())
        cols = [c for c in RESULT_ORDER if c in df_res_numeric.columns]
        df_view = df_res_numeric[cols].copy()
        df_view_fmt = df_round100_and_format(df_view, RESULT_MONEY_COLS).rename(columns=RESULT_KOR_COLS)
        st.caption("음수·누락값·OT 과다 등의 이상치는 붉게 표시됩니다.")
        st.dataframe(df_view_fmt.style.map(abnormal_style), use_container_width=True)
        st.caption(f"계산된 직원 수: {len(df_view_fmt)}명")

        st.divider()
        st.subheader("🏢 부서별 급여 요약")
        if ss.df_emp is not None and "dept" in ss.df_emp.columns:
            merged = pd.merge(df_res_numeric, ss.df_emp[["employee_id","dept"]], on="employee_id", how="left")
            summary = (merged.groupby("dept", dropna=False)
                       .agg(인원수=("employee_id","count"),
                            총지급액=("net_pay","sum"),
                            평균실수령액=("net_pay","mean"))
                       .reset_index())
            summary["총지급액"] = summary["총지급액"].map(lambda x: f"{round100(x):,}")
            summary["평균실수령액"] = summary["평균실수령액"].map(lambda x: f"{round100(x):,}")
            st.dataframe(summary.rename(columns={"dept":"부서"}), use_container_width=True)
        else:
            st.info("부서 정보가 없어 요약을 생략했습니다.")

        st.divider()
        st.subheader("🧾 직원별 명세서 미리보기")
        df_res_round_num = df_res_numeric.copy()
        for c in MONEY_COLS:
            if c in df_res_round_num.columns:
                df_res_round_num[c] = df_res_round_num[c].apply(round100)
        emp_ids = _filter_active_ids(ss.df_emp, df_res_round_num["employee_id"])
        if not emp_ids:
            st.info("표시할 재직자가 없습니다.")
        else:
            sel_id = st.selectbox("직원을 선택하세요", emp_ids, key="payslip_preview_emp")
            r = df_res_round_num[df_res_round_num["employee_id"]==sel_id].iloc[0]
            e = ss.df_emp[ss.df_emp["employee_id"]==sel_id].iloc[0]
            st.markdown(f"""
            <div style='padding:1.2rem;border-radius:10px;background-color:#F3F6FA;border:1px solid #E0E0E0;'>
              <h3 style='margin-top:0;margin-bottom:.5rem;'>{e['name']} ({e['dept']})</h3>
              <p><b>기본급:</b> {money_str(r['base'])} 원</p>
              <p><b>총지급액:</b> {money_str(r['gross'])} 원</p>
              <p><b>공제합계:</b> {money_str(r['tax_total'])} 원</p>
              <p style='font-weight:700;'>💰 <b>실수령액:</b> {money_str(r['net_pay'])} 원</p>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    st.header("🧾 급여 명세서 PDF 생성")
    df_res_round_all = get_df_res_round()
    if df_res_round_all.empty:
        st.info("급여 계산 결과가 없습니다. 먼저 '급여 계산 실행'을 완료해주세요.")
    elif not _report_ready:
        st.info("reportlab 설치/임포트 문제로 PDF 생성을 사용할 수 없습니다.")
    else:
        df_res_round_all = _filter_active_employees(ss.df_emp, df_res_round_all)
        emp_ids = _filter_active_ids(ss.df_emp, df_res_round_all["employee_id"])
        if not emp_ids:
            st.info("PDF 생성 대상으로 표시할 재직자가 없습니다.")
        else:
            emp_sel_pdf = st.selectbox("직원 선택 (PDF 생성 대상)", emp_ids, key="pdf_emp_select_unique")
            default_period = infer_calc_period(ss.df_time)
            c1, c2 = st.columns([2,1])
            with c1: period = st.text_input("명세서 기간(YYYY-MM)", value=default_period)
            with c2: company = st.text_input("회사명", value="ABCLABS")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("선택 직원 PDF 생성", use_container_width=True):
                    try:
                        pdf_path = generate_payslip_for_employee(df_res_round_all, ss.df_emp, emp_sel_pdf,
                                                                 period, out_dir="generated", company=company)
                        st.success(f"생성 완료: {pdf_path.name}")
                        st.download_button(f"⬇️ 다운로드: {pdf_path.name}",
                                           data=Path(pdf_path).read_bytes(),
                                           file_name=pdf_path.name, mime="application/pdf",
                                           use_container_width=True)
                    except Exception as e:
                        st.error(f"PDF 생성 오류: {e}")
            with b2:
                if st.button("전체 PDF 일괄 생성 (ZIP)", use_container_width=True):
                    try:
                        paths = generate_all_payslips(df_res_round_all, ss.df_emp, period,
                                                      out_dir="generated", company=company)
                        mem = BytesIO()
                        with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
                            for p in paths: zf.write(str(p), arcname=Path(p).name)
                        mem.seek(0)
                        st.success(f"총 {len(paths)}개 PDF 생성 완료")
                        st.download_button("⬇️ payslips.zip 다운로드", data=mem,
                                           file_name=f"payslips_{period}.zip",
                                           mime="application/zip", use_container_width=True)
                    except Exception as e:
                        st.error(f"ZIP 생성 오류: {e}")

    if ss.df_result is not None and not ss.df_result.empty:
        st.divider()
        st.header("✅ 관리자 승인 & 내보내기")
        approv = st.toggle("관리자 승인", value=False, help="승인 시 내보내기 버튼이 활성화됩니다.")
        period_export = infer_calc_period(ss.df_time)
        memo = st.text_input("이체 메모", value="월급")
        st.caption("은행 CSV: period, employee_id, name, bank_name, bank_account, amount(반올림), memo")

        @st.cache_data
        def make_bank_csv_bytes(df_result_rounded: pd.DataFrame, df_emp: pd.DataFrame, period: str, memo: str):
            merged = pd.merge(df_result_rounded,
                              df_emp[["employee_id","name","bank_name","bank_account"]],
                              on="employee_id", how="left")
            out = merged[["employee_id","name","bank_name","bank_account","net_pay"]].copy()
            out.insert(0, "period", period)
            out.rename(columns={"net_pay":"amount"}, inplace=True)
            out["memo"] = memo
            return out.to_csv(index=False).encode("utf-8-sig")

        df_res_round_bank = get_df_res_round()
        df_res_round_bank = _filter_active_employees(ss.df_emp, df_res_round_bank)

        cex1, cex2 = st.columns(2)
        with cex1:
            st.text_input("기간(YYYY-MM)", value=period_export, key="export_period")
        with cex2:
            st.write("")
            if not approv:
                st.button("은행 이체 CSV 다운로드", disabled=True, use_container_width=True)
            else:
                csv_b = make_bank_csv_bytes(df_res_round_bank, ss.df_emp, ss.get("export_period", period_export), memo)
                st.download_button("⬇️ 은행 이체 CSV 다운로드", data=csv_b,
                                   file_name=f"bank_transfer_{ss.get('export_period', period_export)}.csv",
                                   mime="text/csv", use_container_width=True)

# ==== TAB3: 질의응답 ====
with tab3:

    # -------------------- LLM 모델 선택 --------------------
    st.header("⚙️ AI 모델 선택")

    colp1, colp2, colp3 = st.columns(3)
    colp1, colp2, colp3 = st.columns(3)

    with colp1:
        provider = st.selectbox(
            "Provider 선택",
            ["openai", "google", "anthropic"],
            index=0,
            key="llm_provider_select"
        )

    # Provider별 모델 리스트 정의
    provider_models = {
        "openai": ["gpt-4o", "gpt-4o-mini"],
        "google": ["gemini-2.5-flash", "gemini-2.5-flash-lite"],
        #"anthropic": ["claude-3-5-sonnet-latest", "claude-3-5-haiku-latest"],
        "anthropic": ["claude-3-5-haiku-latest"],
    }

    with colp2:
        model_name = st.selectbox(
            "모델 이름",
            provider_models.get(provider, []),
            key="llm_model_select"
        )

    with colp3:
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05, key="llm_temp")

    st.divider()
    st.header("💬 AI 질의응답")
    st.subheader("❓ 자주하는질문(FAQ)")
    faq_list = [
            "이번 달 총 급여 지출은 얼마야?",
            "부서별 평균 실수령액을 비교해줘.",
            "OT(초과근무)가 가장 많은 직원은 누구야?",
            "세금/공제 합계가 가장 큰 직원은 누구야?",
            "E001의 실수령액 변동 사유를 항목별로 설명해줘."
        ]
    faq_cols = st.columns(2)
    triggered_q = None
    for i, q in enumerate(faq_list):
        with faq_cols[i % 2]:
            if st.button(f"Q. {q}", use_container_width=True, key=f"faq_{i}"):
                triggered_q = q
    

    colq1, colq2 = st.columns([3, 1])
    with colq1:
        user_q = st.text_area("질문을 입력하세요", key="qa_input", height=110,
                              placeholder="예) E001의 총지급액과 실수령액 차이를 설명해줘")
    with colq2:
        focus_options = ["(선택 안 함)"]
        if ss.get("df_result") is not None and not ss.df_result.empty:
            df_res_active = _filter_active_employees(ss.df_emp, ss.df_result.copy())
            focus_options += _filter_active_ids(ss.df_emp, df_res_active["employee_id"])
        sel = st.selectbox("포커스 직원(선택)", focus_options, index=0, key="qa_focus_select")
        focus_id = None if sel == "(선택 안 함)" else sel
        ask_btn = st.button("질문하기", key="qa_submit", use_container_width=True)

    st.divider()
    st.subheader("🧠 답변")
    answer_box = st.container()
    question = triggered_q or (user_q.strip() if ask_btn and user_q else None)

    if question:
        policy_snippets = None
        try:
            from src.rag_handler import get_policy_snippets
            policy_snippets = get_policy_snippets(question)
        except Exception:
            policy_snippets = None

        df_res_for_qa = ss.get("df_result")
        if df_res_for_qa is not None and not df_res_for_qa.empty:
            df_res_for_qa = _filter_active_employees(ss.get("df_emp"), df_res_for_qa)

        try:
            from src.llm_agent import ask_payroll
            with answer_box:
                with st.spinner("AI 답변 중..."):
                    raw = ask_payroll(
                        question,
                        df_res_for_qa,
                        ss.get("df_emp"),
                        ss.get("df_time"),
                        policy_snippets=policy_snippets,
                        focus_employee=focus_id,
                        provider=provider,
                        model=model_name,
                        temperature=temperature,
                    )
            if not raw:
                ss.qa_answer = "⚠️ LLM 응답이 비어 있습니다. `ask_payroll()` 반환값을 확인하세요."
            else:
                summarized = smart_summarize_text(raw, max_chars=1200)
                ss.qa_answer = tidy_answer(summarized)
            log_event("qa_ask", {"q": question, "focus": focus_id}, actor="ui")
        except Exception as e:
            ss.qa_answer = f"질의응답 처리 중 오류: {e}"

    with answer_box:
        if ss.qa_answer:
            st.markdown(ss.qa_answer, unsafe_allow_html=False)
        else:
            st.caption("FAQ 버튼을 클릭하거나 질문을 입력해 보세요.")

# --------------------------- 푸터 ---------------------------
st.markdown("<div class='footer-sep'><hr/></div>", unsafe_allow_html=True)
st.markdown("<div class='footer-space'></div>", unsafe_allow_html=True)
st.caption(f"OpenAI SDK: {getattr(_openai, '__version__', 'unknown')}")
st.caption("ⓒ 2025 ABCLABS • Toy Project • Payroll Result Viewer")
