# src/llm_agent.py
from __future__ import annotations

import os
import re
import json
from typing import Optional, List, Dict
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------
# .env 로드 (루트/.env, CWD/.env 둘 다 시도)
# ---------------------------
try:
    from dotenv import load_dotenv
    _ROOT = Path(__file__).resolve().parents[1]
    load_dotenv(_ROOT / ".env")
    load_dotenv(Path.cwd() / ".env")
except Exception:
    pass


# ===========================
# LangChain LLM 팩토리
# ===========================
from langchain.schema import SystemMessage, HumanMessage

def _need(pkg: str):
    raise RuntimeError(f"'{pkg}' 패키지가 필요합니다. requirements.txt를 확인하세요.")

def _has_any_key(provider: str) -> bool:
    p = (provider or "").lower()
    if p == "openai":    return bool(os.getenv("OPENAI_API_KEY"))
    if p == "anthropic": return bool(os.getenv("ANTHROPIC_API_KEY"))
    if p == "google":    return bool(os.getenv("GOOGLE_API_KEY"))
    if p == "azure":     return bool(os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"))
    return False

def _resolve_anthropic_model(model: str) -> str:
    # 일부 계정에서 -latest 별칭이 404 → 날짜버전으로 우회
    mapping = {
        "claude-3-5-sonnet-latest": "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-latest":  "claude-3-5-haiku-20241022",
    }
    return mapping.get(model, model)

def _llm_factory(provider: str="openai", model: str="gpt-4o-mini",
                 temperature: float=0.2, max_tokens: int=700):
    p = (provider or "openai").lower()

    if p == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except Exception:
            _need("langchain-openai")
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY 환경변수가 없습니다.")
        return ChatOpenAI(model=model, temperature=temperature, max_tokens=max_tokens)

    if p == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except Exception:
            _need("langchain-anthropic")
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY 환경변수가 없습니다.")
        model = _resolve_anthropic_model(model)
        return ChatAnthropic(model=model, temperature=temperature, max_tokens=max_tokens)

    if p == "google":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except Exception:
            _need("langchain-google-genai")
        if not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("GOOGLE_API_KEY 환경변수가 없습니다.")
        # google은 인자명이 max_output_tokens
        return ChatGoogleGenerativeAI(model=model, temperature=temperature, max_output_tokens=max_tokens)

    if p == "azure":
        try:
            from langchain_openai import AzureChatOpenAI
        except Exception:
            _need("langchain-openai(Azure)")
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
        if not api_key or not endpoint:
            raise RuntimeError("AZURE_OPENAI_API_KEY 또는 AZURE_OPENAI_ENDPOINT 없음")
        return AzureChatOpenAI(
            azure_deployment=model,
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    raise ValueError(f"지원하지 않는 provider: {provider}")


# ===========================
# 프롬프트
# ===========================
SYS_PROMPT = """
너는 급여 데이터 분석 전문가다.
- 반드시 '제공된 표와 (우리가 이미 계산한) 결과 JSON'만 근거로 답하라. 임의 추정 금지.
- 숫자를 언급할 때는 '계산식과 핵심 수치(원 단위)'를 함께 보여줘.
- 데이터가 부족하면 '부족한 항목'을 명시하고, 어떤 CSV/컬럼이 필요한지 제안하라.
- 규정 검색 결과가 있으면 해당 조항을 1~2문장으로 인용해 근거를 덧붙여라.
- 한국어로 간결하고 명확하게 답하라.
""".strip()


# ===========================
# 컨텍스트(markdown) 생성
# ===========================
_MONEY_KEYS = {
    "base","prorated","ot_pay","night_pay","holiday_pay",
    "unpaid_deduction","gross","tax_total","net_pay"
}

def df_to_brief_markdown(df: pd.DataFrame, name: str, max_rows: int = 30) -> str:
    if df is None or df.empty:
        return f"### {name}\n(비어있음)\n"
    clip = df.copy().head(max_rows)
    for col in clip.columns:
        if col.lower() in _MONEY_KEYS:
            try:
                clip[col] = pd.to_numeric(clip[col], errors="coerce").fillna(0).astype(int).map(lambda x: f"{x:,}")
            except Exception:
                pass
    return f"### {name}\n{clip.to_markdown(index=False)}\n"

def build_context(df_result, df_emp, df_time,
                  policy_hits: Optional[str]=None,
                  focus_employee: Optional[str]=None) -> str:
    parts = []
    if focus_employee and df_result is not None and not df_result.empty and "employee_id" in df_result.columns:
        parts.append(df_to_brief_markdown(df_result[df_result["employee_id"]==focus_employee],
                                          f"계산결과(result) — employee_id={focus_employee}", 12))
    else:
        parts.append(df_to_brief_markdown(df_result, "계산결과(result)", 20))
    parts.append(df_to_brief_markdown(df_emp, "직원(employees)", 12))
    parts.append(df_to_brief_markdown(df_time, "근태(timesheet)", 12))
    if policy_hits:
        parts.append(f"### 규정/근거 (검색 상위)\n{policy_hits}\n")
    return "\n".join(parts)


# ===========================
# 1) 질문 유형 분류
# ===========================
def categorize_question(q: str) -> str:
    ql = (q or "").lower()
    if any(k in ql for k in ["총 급여", "총지급", "총액", "total", "sum", "합계"]):
        return "sum_all"
    if any(k in ql for k in ["부서별", "평균", "비교"]):
        return "dept_avg"
    if any(k in ql for k in ["ot", "초과근무", "연장근무", "가장 많은"]):
        return "topk_ot"
    if any(k in ql for k in ["공제", "세금", "가장 큰", "큰 직원"]):
        return "max_deduction"
    if re.search(r"\bE?\d{3,}\b", ql) or "사번" in ql or "실수령" in ql or "gross" in ql or "net" in ql:
        return "employee_explain"
    return "generic"


# ===========================
# 2) 판다스로 '정답 수치'를 먼저 계산
# ===========================
def _safe(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    return df if isinstance(df, pd.DataFrame) else pd.DataFrame()

def _round100(x) -> int:
    try:
        return int(round(float(x)/100.0)*100)
    except Exception:
        return 0

def _fmt_int(x: int) -> str:
    return f"{int(x):,}"

def _pick_metric_from_question(q: str) -> str:
    ql = (q or "").lower()
    # 'gross' 언급되면 gross, 기본은 net_pay
    if any(k in ql for k in ["gross", "총지급", "총 지급", "총 급여지급"]):
        return "gross"
    return "net_pay"

def compute_with_pandas(category: str,
                        df_result: Optional[pd.DataFrame],
                        df_emp: Optional[pd.DataFrame],
                        df_time: Optional[pd.DataFrame],
                        focus_employee: Optional[str]=None,
                        question: str="") -> Dict:
    res = _safe(df_result).copy()
    emp = _safe(df_emp).copy()
    out: Dict = {"category": category, "facts": {}, "notes": []}

    if res.empty:
        out["notes"].append("결과표(result)가 비어 있어 계산 불가")
        return out

    # 숫자화
    for c in ["base","prorated","ot_pay","night_pay","holiday_pay",
              "unpaid_deduction","gross","tax_total","net_pay"]:
        if c in res.columns:
            res[c] = pd.to_numeric(res[c], errors="coerce").fillna(0)

    # --- 합계형: LLM 우회 준비(항목 리스트 + 총합) ---
    if category == "sum_all":
        metric = _pick_metric_from_question(question)
        if metric not in res.columns:
            out["notes"].append(f"'{metric}' 컬럼이 없어 합계 불가")
            return out
        vals = res[["employee_id", metric]].copy()
        vals[metric] = vals[metric].map(_round100).astype(int)
        total = int(vals[metric].sum())
        out["facts"].update({
            "metric": metric,
            "items_used": vals.to_dict(orient="records"),
            "sum_total": total,
        })
        out["formula"] = f"sum({metric}) with round(100)"
        return out

    # --- 부서 평균/합계: LLM 우회 준비(표 데이터) ---
    if category == "dept_avg" and "employee_id" in res.columns and not emp.empty and "dept" in emp.columns:
        merged = pd.merge(res, emp[["employee_id","dept"]], on="employee_id", how="left")
        grp = merged.groupby("dept", dropna=False)["net_pay"].agg(["count","mean","sum"]).reset_index()
        grp["mean"] = grp["mean"].map(_round100).astype(int)
        grp["sum"]  = grp["sum"].map(_round100).astype(int)
        out["facts"]["dept_summary"] = grp.to_dict(orient="records")
        out["formula"] = "groupby(dept) on net_pay → count/mean/sum (rounded 100)"
        return out

    # --- OT 상위 ---
    if category == "topk_ot" and "ot_pay" in res.columns:
        top = res.sort_values("ot_pay", ascending=False).head(5)
        out["facts"]["topk_ot"] = (
            top[["employee_id","ot_pay"]]
            .assign(ot_pay=top["ot_pay"].map(_round100).astype(int))
            .to_dict(orient="records")
        )
        out["formula"] = "sort_values(ot_pay desc).head(5)"
        return out

    # --- 공제 최대 ---
    if category == "max_deduction" and "tax_total" in res.columns:
        if not res["tax_total"].isna().all():
            ridx = res["tax_total"].idxmax()
            row = res.loc[ridx]
            out["facts"]["max_deduction"] = {
                "employee_id": row.get("employee_id"),
                "tax_total": int(_round100(row.get("tax_total", 0)))
            }
            out["formula"] = "idxmax(tax_total)"
        return out

    # --- 특정 직원 요약 ---
    if category == "employee_explain":
        target_id = focus_employee
        if not target_id:
            m = re.search(r"(E?\d{3,})", question or "")
            if m: target_id = m.group(1)
        if target_id and "employee_id" in res.columns:
            r = res[res["employee_id"].astype(str) == str(target_id)]
            if not r.empty:
                row = r.iloc[0].to_dict()
                out["facts"]["employee"] = {
                    "employee_id": row.get("employee_id"),
                    "gross": _round100(row.get("gross", 0)),
                    "tax_total": _round100(row.get("tax_total", 0)),
                    "net_pay": _round100(row.get("net_pay", 0)),
                    "ot_pay": _round100(row.get("ot_pay", 0)) if "ot_pay" in r.columns else None,
                    "night_pay": _round100(row.get("night_pay", 0)) if "night_pay" in r.columns else None,
                    "holiday_pay": _round100(row.get("holiday_pay", 0)) if "holiday_pay" in r.columns else None,
                    "unpaid_deduction": _round100(row.get("unpaid_deduction", 0)) if "unpaid_deduction" in r.columns else None,
                }
                out["formula"] = "select row → key money fields (rounded 100)"
                return out
        out["notes"].append("대상 직원 식별 실패 (focus_employee 또는 사번 패턴 필요)")
        return out

    # --- generic: 최소 합계/인원 제공 ---
    if "net_pay" in res.columns:
        out["facts"]["sum_net_pay"] = int(_round100(res["net_pay"].sum()))
        out["facts"]["headcount"] = int(res["employee_id"].nunique()) if "employee_id" in res.columns else int(len(res))
        out["formula"] = "sum(net_pay), nunique(employee_id)"
    return out


# ===========================
# 3) 간단 RAG (정책문서 검색)
# ===========================
class _SimpleRetriever:
    def __init__(self, texts: List[str], model_name: str="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # noqa: WPS433
        import faiss  # noqa: WPS433
        self.model = SentenceTransformer(model_name)
        self.texts = texts
        embs = self.model.encode(texts, normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(embs.shape[1])
        self.index.add(embs.astype("float32"))

    def search(self, q: str, k: int=3) -> List[str]:
        if not q or not self.texts:
            return []
        qv = self.model.encode([q], normalize_embeddings=True).astype("float32")
        D, I = self.index.search(qv, k)
        return [self.texts[i] for i in I[0] if 0 <= i < len(self.texts)]

def _make_policy_hits(question: str,
                      policy_snippets: Optional[str]=None,
                      policy_docs: Optional[List[str]]=None) -> str:
    texts: List[str] = []
    if policy_docs:
        texts.extend([t for t in policy_docs if isinstance(t, str) and t.strip()])
    if isinstance(policy_snippets, str) and policy_snippets.strip():
        chunks = [c.strip() for c in re.split(r"\n\s*\n", policy_snippets) if c.strip()]
        texts.extend(chunks)
    if not texts:
        return ""
    try:
        retr = _SimpleRetriever(texts)
        hits = retr.search(question, k=3)
        return "\n---\n".join(hits[:3])
    except Exception:
        # 임베딩 실패 시 1~2개만 사용
        return "\n---\n".join(texts[:2])


# ===========================
# 4) LLM 호출(설명 전용) & 로컬 렌더러
# ===========================
def _answer_via_langchain(question: str, context_md: str, calc: Dict,
                          provider: str, model: str, temperature: float, max_tokens: int) -> str:
    llm = _llm_factory(provider=provider, model=model, temperature=temperature, max_tokens=max_tokens)
    facts_json = json.dumps(calc, ensure_ascii=False)
    user_msg = f"""
아래는 컨텍스트 표와 정책 검색 결과, 그리고 판다스로 계산된 '확정 수치(JSON)'입니다.
- 표는 참고용이며, 최종 수치는 반드시 '계산결과(JSON)'만 사용해 답변하세요.
- 계산 과정을 한 줄의 계산식과 함께 보여 주세요.

[컨텍스트]
{context_md}

[계산결과(JSON)]
{facts_json}

질문: {question}
""".strip()
    resp = llm.invoke([SystemMessage(content=SYS_PROMPT), HumanMessage(content=user_msg)])
    return (resp.content or "").strip()

def _answer_locally(calc: Dict) -> str:
    return "⚠️ LLM 미사용(또는 키 없음). 판다스 계산 결과:\n" + json.dumps(calc, ensure_ascii=False, indent=2)

# ---- 고정 렌더러(LLM 우회) ----
def _render_sum_all(calc: Dict) -> str:
    facts = calc.get("facts", {})
    metric = facts.get("metric", "net_pay")
    items = facts.get("items_used", [])
    total = int(facts.get("sum_total", 0))

    lines = [f"이번 달 총 급여 지출 계산 기준: **{metric}** 합계",
             "계산식에 사용된 항목(반올림, 원 단위):"]
    for r in items:
        lines.append(f"- {r.get('employee_id')}: {_fmt_int(int(r.get(metric, 0)))}")
    eq = " + ".join(_fmt_int(int(r.get(metric, 0))) for r in items)
    lines.append("")
    lines.append(f"**총액 = {eq} = {_fmt_int(total)}원**")
    return "\n".join(lines)

def _render_dept_avg(calc: Dict) -> str:
    facts = calc.get("facts", {})
    rows = facts.get("dept_summary", [])
    if not rows:
        return _answer_locally(calc)
    # 표 형태 텍스트
    header = "| 부서 | 인원 | 평균 실수령 | 총 실수령 |\n|---|---:|---:|---:|"
    body = "\n".join(
        f"| {r.get('dept','(없음)')} | {int(r.get('count',0))} | {_fmt_int(int(r.get('mean',0)))} | {_fmt_int(int(r.get('sum',0)))} |"
        for r in rows
    )
    return "\n".join([
        "부서별 실수령 요약(원, 반올림):",
        header,
        body
    ])


# ===========================
# 공개 API
# ===========================
def ask_payroll(
    question: str,
    df_result: Optional[pd.DataFrame],
    df_emp: Optional[pd.DataFrame],
    df_time: Optional[pd.DataFrame],
    policy_snippets: Optional[str] = None,
    focus_employee: Optional[str] = None,
    model: str = "gpt-4o-mini",
    provider: str = "openai",
    temperature: float = 0.2,
    max_tokens: int = 700,
    policy_docs: Optional[List[str]] = None,
) -> str:
    """
    End-to-end:
      1) 질문 유형 분류
      2) 판다스 계산(확정 수치)
      3) (옵션) 정책 RAG 검색
      4) 합계/부서요약은 LLM 우회 렌더러, 그 외는 LLM 설명
    """
    category = categorize_question(question or "")
    policy_hits = _make_policy_hits(question, policy_snippets=policy_snippets, policy_docs=policy_docs)
    context_md = build_context(df_result, df_emp, df_time, policy_hits, focus_employee)
    calc = compute_with_pandas(category, df_result, df_emp, df_time, focus_employee, question=question)

    # LLM 우회(숫자 정확성이 최우선)
    if category == "sum_all":
        return _render_sum_all(calc)
    if category == "dept_avg":
        return _render_dept_avg(calc)

    # 나머지는 LLM 설명 사용
    if _has_any_key(provider):
        try:
            return _answer_via_langchain(question, context_md, calc, provider, model, temperature, max_tokens)
        except Exception as e:
            return f"{provider} LLM 호출 오류: {e}\n\n" + _answer_locally(calc)
    else:
        return _answer_locally(calc)
