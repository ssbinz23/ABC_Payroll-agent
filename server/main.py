from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel, field_validator
import base64, hmac, hashlib, os, re, datetime as dt
from typing import Optional, Literal
from db import upsert_raw

WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "CHANGE_ME_STRONG_SECRET")

app = FastAPI(title="Payroll Intake")

EmploymentType = Literal["정규", "계약", "일용", "인턴", "파견"]
SalaryType = Literal["월급", "시급"]

class EmployeeIn(BaseModel):
    name: str
    phone: str
    hire_date: str
    employment_type: EmploymentType
    salary_type: SalaryType
    salary_amount: int
    birth: Optional[str] = None
    address: Optional[str] = None
    bank_account: Optional[str] = None
    email: Optional[str] = None

    @field_validator("phone")
    @classmethod
    def v_phone(cls, v):
        if not re.fullmatch(r"0\d{1,2}-?\d{3,4}-?\d{4}", v):
            raise ValueError("연락처 형식 오류")
        d = re.sub(r"\D", "", v)
        if len(d) == 10:
            return (f"{d[:2]}-{d[2:6]}-{d[6:]}" if d.startswith("02")
                    else f"{d[:3]}-{d[3:6]}-{d[6:]}")
        if len(d) == 11:
            return f"{d[:3]}-{d[3:7]}-{d[7:]}"
        raise ValueError("연락처 자리수 오류")

    @field_validator("hire_date","birth")
    @classmethod
    def v_date(cls, v):
        if v is None: return v
        dt.date.fromisoformat(v)
        if v > dt.date.today().isoformat():
            raise ValueError("미래 날짜 불가")
        return v

    @field_validator("salary_amount")
    @classmethod
    def v_amt(cls, v):
        if v <= 0: raise ValueError("급여액은 양수")
        return v

KMAP = {
    "이름":"name","연락처":"phone","생년월일":"birth","입사일":"hire_date",
    "고용형태":"employment_type","급여형태":"salary_type","급여액":"salary_amount",
    "계좌번호":"bank_account","주소":"address","이메일":"email"
}

def verify_signature(raw: bytes, header: str):
    if not header or not header.startswith("sha256="):
        raise HTTPException(401, "서명 누락")
    b64 = header.split("=",1)[1]
    expected = hmac.new(WEBHOOK_SECRET.encode(), raw, hashlib.sha256).digest()
    if not hmac.compare_digest(expected, base64.b64decode(b64)):
        raise HTTPException(401, "서명 불일치")

@app.post("/intake")
async def intake(req: Request):
    raw = await req.body()
    verify_signature(raw, req.headers.get("X-Signature"))
    j = await req.json()

    if j.get("source") != "google_form":
        raise HTTPException(400, "지원되지 않는 source")

    named = j["data"]           # {"이름":["홍길동"], ...}
    flat = {k:(v[0] if isinstance(v,list) else v) for k,v in named.items()}

    row = {}
    for k,v in flat.items():
        if k not in KMAP: continue
        key = KMAP[k]
        if key == "salary_amount":
            v = int(re.sub(r"[^\d]", "", str(v) or "0"))
        row[key] = str(v).strip()

    # 필수 누락 체크
    need = ["name","phone","hire_date","employment_type","salary_type","salary_amount"]
    miss = [k for k in need if not row.get(k)]
    if miss:
        raise HTTPException(422, f"필수값 누락: {','.join(miss)}")

    emp = EmployeeIn(**row)
    rid = upsert_raw(emp.model_dump())
    return {"ok": True, "raw_id": rid, "normalized": emp.model_dump()}
