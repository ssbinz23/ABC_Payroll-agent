# src/rag_handler.py
from __future__ import annotations
from pathlib import Path
from typing import Optional, List

def get_policy_snippets(query: str, docs_dir: str = "docs/rag_sources", k: int = 3) -> Optional[str]:
    """
    간소화된 RAG: docs/rag_sources 폴더의 .txt/.md를 단순 검색하여 상위 k개 반환.
    (faiss/chroma 설치 문제 회피용 라이트 버전)
    """
    base = Path(docs_dir)
    if not base.exists():
        return None

    files = list(base.glob("**/*.txt")) + list(base.glob("**/*.md"))
    if not files:
        return None

    query_lower = query.lower()
    scored: List[tuple[int, Path, str]] = []
    for fp in files:
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        score = text.lower().count(query_lower)
        if score > 0:
            scored.append((score, fp, text))
    if not scored:
        # 간단히 앞 k개 문서 일부만
        head = []
        for fp in files[:k]:
            try:
                t = fp.read_text(encoding="utf-8", errors="ignore")
                head.append(f"### {fp.name}\n" + t[:600])
            except Exception:
                pass
        return "\n\n".join(head) if head else None

    scored.sort(reverse=True, key=lambda x: x[0])
    out = []
    for _, fp, text in scored[:k]:
        out.append(f"### {fp.name}\n{text[:800]}")
    return "\n\n".join(out)
