# semantic_model.py  (SemanticQAModelV4)
# Dependencies: pandas, numpy, scikit-learn

import os
import re
import json
import traceback
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from difflib import SequenceMatcher

# ----------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------
def safe_read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        pass

    try:
        return pd.read_csv(path, encoding="utf-8", engine="python")
    except Exception:
        pass

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()

    rows = []
    for line in text.splitlines():
        if "," in line:
            q, a = line.split(",", 1)
        else:
            q, a = line, ""
        rows.append((q.strip(), a.strip()))

    return pd.DataFrame(rows, columns=["question", "answer"])


def normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = str(s).lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


# ----------------------------------------------------------
# Lockmap (PERBAIKAN: tambah typo + angka seperti smester5)
# ----------------------------------------------------------
DEFAULT_LOCKMAP = {
    "rekinsa": "rekayasa instrumentasi dan automasi",
    "rekisa": "rekayasa instrumentasi dan automasi",
    "ria": "rekayasa instrumentasi dan automasi",
    "ia": "rekayasa instrumentasi dan automasi",
    "instrumentasi": "rekayasa instrumentasi dan automasi",
    "automasi": "rekayasa instrumentasi dan automasi",

    # typo semester
    "semster": "semester",
    "smester": "semester",
    "semseter": "semester",
    "semstre": "semester",
    "semter": "semester",
    "smter": "semester",
    "semstr": "semester",
    "sem": "semester",
    "smt": "semester",
    "semset": "semester",
    "ster": "semester",
    "setr": "semester",
    "smestr": " semester",

    # typo + angka (tanpa spasi)
    "semester5": "semester 5",
    "semster5": "semester 5",
    "smester5": "semester 5",
    "semseter5": "semester 5",

    "ta": "tugas akhir",
    "sempro": "seminar proposal",
    "semhas": "seminar hasil",
}

def apply_lockmap(text: str, lockmap: Dict[str, str]) -> str:
    t = text.lower()
    for k, v in lockmap.items():
        pattern = r"\b" + re.escape(k.lower()) + r"\b"
        t = re.sub(pattern, v.lower(), t)
    return t


# ----------------------------------------------------------
# MAIN MODEL CLASS
# ----------------------------------------------------------
class SemanticQAModelV4:
    def __init__(
        self,
        dataset_path: str,
        question_col_candidates: List[str] = None,
        answer_col_candidates: List[str] = None,
        lockmap: Optional[Dict[str, str]] = None,
        min_score: float = 0.15,
        max_results: int = 3,
    ):

        self.dataset_path = dataset_path
        self.min_score = min_score
        self.max_results = max_results
        self.lockmap = lockmap or DEFAULT_LOCKMAP.copy()

        self.q_cols = ["pertanyaan", "question", "q", "ask"]
        self.a_cols = ["jawaban", "answer", "a", "response"]

        self.raw_df = None
        self.questions = []
        self.answers = []
        self.normalized_questions = []
        self.vectorizer = None
        self.tfidf_matrix = None

        self._load_dataset()
        self._build_vectorizer()


    # ----------------------------------------------------------
    # LOAD DATASET
    # ----------------------------------------------------------
    def _load_dataset(self):
        df = safe_read_csv(self.dataset_path)

        q_col = None
        a_col = None

        for c in df.columns:
            if c.lower() in self.q_cols:
                q_col = c
            if c.lower() in self.a_cols:
                a_col = c

        if q_col is None or a_col is None:
            q_col = df.columns[0]
            a_col = df.columns[1]

        q_series = df[q_col].fillna("").astype(str)
        a_series = df[a_col].fillna("").astype(str)

        answers_clean = [self._preserve_newlines(s) for s in a_series.tolist()]
        questions_clean = [normalize_text(s) for s in q_series.tolist()]

        self.raw_df = pd.DataFrame({
            "question_raw": q_series.tolist(),
            "question": questions_clean,
            "answer_raw": a_series.tolist(),
            "answer": answers_clean
        })

        self.questions = self.raw_df["question"].tolist()
        self.answers = self.raw_df["answer"].tolist()

        self.normalized_questions = [
            apply_lockmap(q, self.lockmap) for q in self.questions
        ]


    def _preserve_newlines(self, s: str) -> str:
        if s is None:
            return ""
        s = s.replace("\\n", "\n").replace("\\r", "\r")
        s = s.replace("\r\n", "\n").replace("\r", "\n")
        return "\n".join([ln.rstrip() for ln in s.split("\n")]).strip()


    # ----------------------------------------------------------
    # VECTORIZE
    # ----------------------------------------------------------
    def _build_vectorizer(self):
        self.vectorizer = TfidfVectorizer(
            max_features=12000,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.normalized_questions)


    # ----------------------------------------------------------
    # RANKING
    # ----------------------------------------------------------
    def _rank(self, query: str):
        q_norm = apply_lockmap(normalize_text(query), self.lockmap)

        q_vec = self.vectorizer.transform([q_norm])
        sims = cosine_similarity(q_vec, self.tfidf_matrix).ravel()

        idxs = np.argsort(-sims)
        return [(int(i), float(sims[i])) for i in idxs if sims[i] > 0]


    # ----------------------------------------------------------
    # ANSWER (FINAL VERSION)
    # ----------------------------------------------------------
    def answer(self, query: str, top_k: int = None):

        if not query or query.strip() == "":
            return {"answer": "Pertanyaan kosong.", "score": 0.0}

        # ----------------------------------------------------------
        # ✅ FORCE MATCH SEMESTER (lebih fleksibel)
        # ----------------------------------------------------------
        q_norm = apply_lockmap(normalize_text(query), self.lockmap)

        # menangkap pola:
        # semester 5
        # semester5
        # semster 5
        # smester5
        m = re.search(r"semester\s*(\d)", q_norm)

        if m:
            sem_num = m.group(1)

            for idx, raw in enumerate(self.raw_df["question_raw"]):
                if f"[SEMESTER_{sem_num}]" in raw:
                    return {"answer": self.answers[idx], "score": 1.0}

        # ----------------------------------------------------------
        # NORMAL SEMANTIC MATCH
        # ----------------------------------------------------------
        ranked = self._rank(query)

        if not ranked:
            return {"answer": "Maaf, tidak ada jawaban.", "score": 0.0}

        best_idx, best_score = ranked[0]

        if best_score < self.min_score:
            return {"answer": "Maaf, tidak ada jawaban relevan.", "score": best_score}

        answer_text = self.answers[best_idx]
        answer_text = self._post_process_answer(answer_text)

        return {"answer": answer_text, "score": best_score}


    # ----------------------------------------------------------
    # POST PROCESS ANSWER
    # ----------------------------------------------------------
    def _post_process_answer(self, text: str) -> str:
        if text is None:
            return ""

        if re.search(r"\[SEMESTER_\d+\]", text):

            t = text

            t = re.sub(r"[\[\]]", "", t)

            t = re.sub(r"(SEMESTER_\d+)", r"\n\1\n", t)

            t = re.sub(r"(\d+\.\s+)", r"\n\1", t)

            return t.strip()

        return text


    def reload(self):
        self._load_dataset()
        self._build_vectorizer()


    def info(self):
        return {
            "dataset": self.dataset_path,
            "examples": len(self.questions),
            "model": "TFIDF V4",
        }
