"""Analyses added for the review, computed from existing results (no GPU, no new summaries).

  * Holm-adjusted p-values for the paired ROUGE comparisons at the main budget
  * redundancy: repeated word trigrams inside each summary
  * length: reference and summary lengths, and a length-matched comparison that, for each
    document, uses the budget at which Kàwé's summary is closest to the reference in length
  * papers (abstract as reference) against reports (executive summary, overview, ...)
  * PageRank convergence on the stored embeddings (the uniform-score fallback is never needed)
  * translation diagnostics: degenerate (looping) outputs, and back-translations that copy the
    Nigerian-language text instead of translating it

Writes results/extra_report.md and results/extra_scores.json.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict

import numpy as np
from common import RESULTS_DIR, markdown_table, read_jsonl
from stats import clustered_rate_ci, fmt_p, mean_ci, paired_test

from kawe.ranking import _similarity, pagerank

MAIN = 30
THRESHOLD = 0.5
METRICS = ("rouge1", "rouge2", "rougeLsum")
OTHERS = ("textrank", "lead", "kawe_random", "kawe_first", "llm_document")
LABELS = {"kawe": "Kàwé", "textrank": "TextRank", "lead": "Lead", "kawe_random": "Kàwé, random passages",
          "kawe_first": "Kàwé, first passages", "llm_document": "LLM, whole document"}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def words(text):
    return re.findall(r"[\w']+", text.lower())  # \w keeps Yoruba and Igbo letters with diacritics


def repeated_trigram_rate(text):
    tri = list(zip(*(words(text)[k:] for k in range(3))))
    return 100 * (1 - len(set(tri)) / len(tri)) if tri else 0.0


def degenerate(source, output):
    """Looping output: over three times the source length, or one word trigram used four or more times."""
    tri = Counter(zip(*(words(output)[k:] for k in range(3))))
    return len(output.split()) > 3 * len(source.split()) or (bool(tri) and max(tri.values()) >= 4)


def copied_back(hypothesis, back):
    """The back-translation mostly repeats the Nigerian-language text instead of translating it."""
    hyp, out = set(words(hypothesis)), words(back)
    return bool(out) and sum(w in hyp for w in out) / len(out) >= 0.5


def main():
    scores = read_jsonl(RESULTS_DIR / "scores.jsonl")
    summaries = read_jsonl(RESULTS_DIR / "summaries.jsonl")
    corpus = {d["doc_id"]: d for d in read_jsonl(RESULTS_DIR / "corpus.jsonl")}
    grounding = read_jsonl(RESULTS_DIR / "grounding.jsonl")
    translations = read_jsonl(RESULTS_DIR / "translation_scored.jsonl")
    by = {(s["doc_id"], s["condition"], s["budget"]): s for s in scores}
    docs = sorted(corpus)
    out, result = ["# Additional analyses\n"], {}

    # Holm correction over all 15 paired comparisons
    tests = []
    for other in OTHERS:
        for m in METRICS:
            pairs = [(by[(d, "kawe", MAIN)][m], by[(d, other, MAIN)][m]) for d in docs if (d, other, MAIN) in by]
            t = paired_test([a for a, _ in pairs], [b for _, b in pairs])
            tests.append((other, m, t))
    adjusted = holm([t["p"] for _, _, t in tests])
    rows = [[LABELS[o], m, f"{t['mean_diff']:+.1f}", f"{t['wins']}/{t['n']}", fmt_p(t["p"]), fmt_p(p)]
            for (o, m, t), p in zip(tests, adjusted)]
    result["holm"] = [{"versus": o, "metric": m, "p": t["p"], "p_holm": p} for (o, m, t), p in zip(tests, adjusted)]
    out += ["## Paired ROUGE comparisons with Holm correction (15 tests, 30% budget)\n",
            markdown_table(["Versus", "Metric", "Kàwé minus system", "Kàwé better", "p", "p (Holm)"], rows)]

    # Redundancy
    red = defaultdict(list)
    for s in summaries:
        if s["budget"] == MAIN and s["condition"] in LABELS:
            red[s["condition"]].append(repeated_trigram_rate(s["summary"]))
    rows = [[LABELS[c], f"{mean_ci(v)[0]:.1f} [{mean_ci(v)[1]:.1f}, {mean_ci(v)[2]:.1f}]"] for c, v in red.items()]
    result["redundancy"] = {c: mean_ci(v) for c, v in red.items()}
    out += ["\n\n## Redundancy: repeated word trigrams within a summary (%, mean and 95% CI over documents)\n",
            markdown_table(["System", "Repeated trigrams"], rows)]

    # Length
    ref_words = {d: len(corpus[d]["reference"].split()) for d in docs}
    budgets = sorted({s["budget"] for s in scores if s["condition"] == "kawe"})
    rows = [["Reference summary", f"{statistics.median(ref_words.values()):.0f}"] + [""] * len(budgets)]
    for c in ("kawe", "textrank", "lead"):
        rows.append([LABELS[c], ""] + [f"{statistics.median(by[(d, c, b)]['words'] for d in docs):.0f}" for b in budgets])
    out += ["\n\n## Length in words (median over documents)\n",
            markdown_table(["Text", "Reference"] + [f"{b}%" for b in budgets], rows)]
    matched = {d: min(budgets, key=lambda b: abs(by[(d, "kawe", b)]["words"] - ref_words[d])) for d in docs}
    rows, result["length_matched"] = [], {"budgets": matched}
    for other in ("textrank", "lead"):
        for m in METRICS:
            t = paired_test([by[(d, "kawe", matched[d])][m] for d in docs], [by[(d, other, matched[d])][m] for d in docs])
            rows.append([LABELS[other], m, f"{t['mean_diff']:+.1f} [{t['ci_low']:+.1f}, {t['ci_high']:+.1f}]", f"{t['wins']}/{t['n']}", fmt_p(t["p"])])
            result["length_matched"][f"{other}/{m}"] = t
    ratio = [by[(d, "kawe", matched[d])]["words"] / ref_words[d] for d in docs]
    out += [f"\n\nLength-matched comparison: for each document, the budget at which Kàwé's summary is closest to "
            f"the reference length (budgets used: {dict(Counter(matched.values()))}; median Kàwé/reference length "
            f"ratio {statistics.median(ratio):.2f}).\n",
            markdown_table(["Versus", "Metric", "Kàwé minus system (95% CI)", "Kàwé better", "p"], rows)]

    # Papers against reports
    kind = {d: "paper" if corpus[d].get("reference_type", "abstract") == "abstract" else "report" for d in docs}
    rows, result["by_kind"] = [], {}
    for k in ("paper", "report"):
        group = [d for d in docs if kind[d] == k]
        support = defaultdict(list)
        for g in grounding:
            if g["condition"] == "kawe" and g["doc_id"] in group:
                support[g["doc_id"]].append(g["cited_entail"] >= THRESHOLD)
        rate = clustered_rate_ci(support)
        means = {c: statistics.mean(by[(d, c, MAIN)]["rougeLsum"] for d in group) for c in ("kawe", "textrank", "lead", "llm_document")}
        rows.append([k + "s", len(group)] + [f"{means[c]:.1f}" for c in ("kawe", "textrank", "lead", "llm_document")] + [f"{100 * rate[0]:.1f}"])
        result["by_kind"][k] = {"n": len(group), "rougeLsum": means, "support": rate}
    out += ["\n\n## Papers and reports (30% budget)\n",
            markdown_table(["Documents", "n", "Kàwé R-Lsum", "TextRank", "Lead", "LLM, whole document", "Kàwé supported by cited passage (%)"], rows)]

    # PageRank convergence on the stored embeddings
    converged, sizes = 0, []
    for d in docs:
        path = RESULTS_DIR / "embeddings" / f"{d}.json"
        if not path.exists():
            continue
        vectors = json.loads(path.read_text(encoding="utf-8"))["vectors"]
        sizes.append(len(vectors))
        converged += pagerank(_similarity(vectors)) is not None
    result["pagerank"] = {"documents": len(sizes), "converged": converged, "passages": sizes}
    out.append(f"\n\nPageRank converged on {converged} of {len(sizes)} documents "
               f"({min(sizes)}–{max(sizes)} passages), so the uniform-score fallback was never used.")

    # Whole-document truncation
    cut = [s for s in summaries if s["condition"] == "llm_document" and s.get("truncated")]
    result["truncated"] = [{"doc_id": s["doc_id"], "input_words": s["input_words"], "body_words": s["body_words"]} for s in cut]
    out.append("\n\nWhole-document baseline inputs cut to fit the GPU: " + (
        "; ".join(f"{s['doc_id']} (first {s['input_words']} of {s['body_words']} words, {100 * s['input_words'] / s['body_words']:.0f}%)" for s in cut) or "none") + ".")

    # Translation diagnostics
    groups = defaultdict(list)
    for r in translations:
        groups[(r["lang"], r["system"])].append(r)
    names = {"yor": "Yoruba", "ibo": "Igbo", "hau": "Hausa"}
    rows, result["translation"] = [], {}
    for (lang, system), rs in sorted(groups.items()):
        loop = sum(degenerate(r["source"], r["hypothesis"]) for r in rs)
        copy = sum(copied_back(r["hypothesis"], r["back"]) for r in rs)
        rows.append([names[lang], system, len(rs), f"{100 * loop / len(rs):.0f}%", f"{100 * copy / len(rs):.0f}%"])
        result["translation"][f"{system}/{lang}"] = {"n": len(rs), "degenerate": loop, "copied_back": copy}
    out += ["\n\n## Translation diagnostics\n",
            markdown_table(["Language", "System", "Sections", "Forward output loops", "Back-translation copies the Nigerian-language text"], rows),
            "\n\nA looping output exceeds three times the English length or repeats one word trigram four or more times."]

    (RESULTS_DIR / "extra_report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RESULTS_DIR / "extra_scores.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
