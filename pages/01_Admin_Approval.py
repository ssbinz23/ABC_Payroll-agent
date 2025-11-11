import streamlit as st
from server.db import list_pending, approve, reject

st.set_page_config(page_title="Payroll - 승인", layout="wide")
st.title("인사정보 승인")

rows = list_pending()
if not rows:
    st.success("승인 대기 건이 없습니다.")
else:
    for r in rows:
        (rid, name, phone, hire_date, employment_type, salary_type, salary_amount, birth, address, bank_account, email) = r
        with st.expander(f"[{rid}] {name} / {phone} / {hire_date}"):
            c1, c2, c3 = st.columns(3)
            c1.write(f"고용형태: {employment_type}")
            c1.write(f"급여형태: {salary_type}")
            c1.write(f"급여액: {salary_amount:,} 원")
            c2.write(f"생년월일: {birth or '-'}")
            c2.write(f"이메일: {email or '-'}")
            c3.write(f"주소: {address or '-'}")
            c3.write(f"계좌: {bank_account or '-'}")
            b1, b2 = st.columns(2)
            if b1.button("✅ 승인", key=f"approve_{rid}"):
                if approve(rid):
                    st.success("승인되었습니다.")
                    st.rerun()
            if b2.button("❌ 반려", key=f"reject_{rid}"):
                if reject(rid):
                    st.warning("반려 처리")
                    st.rerun()
