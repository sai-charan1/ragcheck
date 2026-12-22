"""Benchmark target: the DocQA retrieval engine from github.com/sai-charan1/enterprise-rag-analyst.

Set DOCQA_REPO to a checkout of that repo. The evidence passed to ragcheck is the full
retrieved passages, best first, not just the answer sentence. Scoring an extractive answer
against itself would make every grounding check pass.
"""

import os
import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(os.environ.get("DOCQA_REPO", "../enterprise-rag-analyst")).resolve()
sys.path.insert(0, str(REPO))


@lru_cache(maxsize=1)
def _index():
    from core.hybrid import HybridIndex

    index = HybridIndex()
    for pdf in sorted((REPO / "sample_docs").glob("*.pdf")):
        index.add_pdf(str(pdf), pdf.name)
    return index


def _ask(question, mode):
    a = _index().answer(question, mode=mode)
    return {
        "answer": a.answer if a.missing else a.text,
        "refused": a.missing,
        "citations": [] if a.missing else [{"source": h.chunk.source, "text": h.chunk.text} for h in a.hits],
    }


def hybrid(question):
    return _ask(question, "hybrid")


def keyword(question):
    return _ask(question, "keyword")
