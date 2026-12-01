"""Paths and I/O helpers shared by the evaluation scripts."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Iterable, List

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
PAPERS_DIR = EVAL_DIR / "evaluation_papers"
RESULTS_DIR = EVAL_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LANGUAGES = {
    "yor": {"name": "Yoruba", "nllb": "yor_Latn"},
    "ibo": {"name": "Igbo", "nllb": "ibo_Latn"},
    "hau": {"name": "Hausa", "nllb": "hau_Latn"},
}
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

# Short names for tables and figures, keyed by the start of the document id.
PAPER_LABELS = {
    "1-conflict-in-ng": "Conflict and violence (World Bank/NBS)",
    "1785165118": "University education (NG)",
    "2407-03495": "Codec-ASR",
    "2611-17530": "AI and the two margins of work",
    "2611-25869": "National production networks",
    "54877327": "Trade competitiveness brief (NG)",
    "are-penalty": "Penalty shootouts",
    "auditfirms": "Audit firms and tax avoidance (NG)",
    "demographic-bulletin": "Demographic Bulletin 2023 (NBS)",
    "eight-things": "Eight things about LLMs",
    "impact-of-ai": "AI tools and learning",
    "impact-of-financial-innovation": "Financial innovation and banks (CBN)",
    "improving-s-p-500": "S&P 500 volatility",
    "neurips-2025": "LLM-as-a-judge",
    "p175280": "Nigeria Development Update (World Bank)",
    "second-quarter-2024-cbn": "CBN Economic Report Q2 2024",
    "sentiment-and-volatility": "Sentiment and volatility",
}


def paper_label(doc_id: str) -> str:
    return next((label for prefix, label in PAPER_LABELS.items() if doc_id.startswith(prefix)), doc_id)


def load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(REPO_ROOT / ".env")


def require_env(*names: str) -> None:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        sys.exit(f"Missing settings in .env: {', '.join(missing)}")


def ensure_nltk() -> None:
    import nltk

    for package in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(package, quiet=True)


def read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def markdown_table(headers: List[str], rows: Iterable[List]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


class NLIJudge:
    """Entailment and contradiction probabilities from an MNLI/FEVER/ANLI DeBERTa model."""

    def __init__(self, model_name: str = NLI_MODEL):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.entail_idx, self.contra_idx = labels["entailment"], labels["contradiction"]

    def score(self, pairs: List[tuple], batch_size: int = 8) -> List[tuple]:
        """[(premise, hypothesis)] -> [(p_entail, p_contradict)]."""
        out = []
        step = max(batch_size, len(pairs) // 50 // batch_size * batch_size)  # report about every 2%
        for k in range(0, len(pairs), batch_size):
            if k and k % step == 0:
                print(f"  NLI: {k}/{len(pairs)} pairs", flush=True)
            batch = pairs[k : k + batch_size]
            texts = ([p for p, _ in batch], [h for _, h in batch])
            try:
                inputs = self.tokenizer(*texts, truncation="only_first", max_length=512, padding=True, return_tensors="pt")
            except Exception:  # a hypothesis longer than max_length on its own, e.g. a looping translation
                inputs = self.tokenizer(*texts, truncation="longest_first", max_length=512, padding=True, return_tensors="pt")
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(**inputs).logits, dim=-1)
            out += [(float(r[self.entail_idx]), float(r[self.contra_idx])) for r in probs]
        return out
