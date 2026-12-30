"""Deterministic prose & LaTeX style linter implementing anti-ai-slop-writing
and research-paper-writing hygiene checks on a LaTeX manuscript."""

from __future__ import annotations

import re
import sys
from pathlib import Path

BANNED_WORDS = [
    r"\bdelve[sd]?\b", r"\bdelving\b", r"\btapestry\b", r"\blandscape\b",
    r"\btestament\b", r"\bvibrant\b", r"\bpivotal\b", r"\bcrucial(?:ly)?\b",
    r"\bintricate\b", r"\bintricacies\b", r"\bmeticulous(?:ly)?\b",
    r"\bbolster(?:ed|s|ing)?\b", r"\bgarner(?:ed|s|ing)?\b",
    r"\bunderscore[sd]?\b", r"\bunderscoring\b", r"\binterplay\b",
    r"\bmultifaceted\b", r"\bnuanced\b", r"\bfoster(?:ed|s|ing)?\b",
    r"\bleverage[sd]?\b", r"\bleveraging\b", r"\butilize[sd]?\b", r"\butilizing\b",
    r"\bcommence[sd]?\b", r"\bfacilitate[sd]?\b", r"\bfacilitating\b",
    r"\bencompass(?:ed|es|ing)?\b", r"\bparamount\b", r"\bgroundbreaking\b",
    r"\bcutting-edge\b", r"\bgame-chang(?:ing|er)\b", r"\btransformative\b",
    r"\brevolutioni[sz]e[sd]?\b", r"\bseamless(?:ly)?\b",
    r"\bcomprehensive(?:ly)?\b", r"\bendeavou?r[sd]?\b", r"\baforementioned\b",
    r"\bharness(?:ed|es|ing)?\b", r"\bspearhead(?:ed|s|ing)?\b",
    r"\bnavigating\b", r"\bshowcas(?:e|ed|es|ing)\b", r"\bhighlight(?:ed|s|ing)?\b",
    r"\bemphasi[sz](?:e|ed|es|ing)\b", r"\benhanc(?:e|ed|es|ing)\b",
    r"\bunprecedented\b", r"\bremarkable\b", r"\bstunning\b", r"\bprofound\b",
    r"\bboast(?:s|ed|ing)?\b", r"\benduring\b", r"\bsynerg(?:y|ies)\b",
    r"\bempower(?:ed|s|ing)?\b", r"\belevat(?:e|ed|es|ing)\b",
    r"\bstreamlin(?:e|ed|es|ing)\b", r"\bsupercharg(?:e|ed|es|ing)\b",
    r"\bblistering\b", r"\bunanimous\b",
]

BANNED_PHRASES = [
    r"\bin essence\b", r"\bit goes without saying\b",
    r"\bit is worth noting\b", r"\bit's worth noting\b",
    r"\bit is important to note\b", r"\bit's important to note\b",
    r"\bat its core\b", r"\bin the realm of\b", r"\bwhen it comes to\b",
    r"\bnot just\b.{1,60}\bbut\b", r"\bnot only\b.{1,60}\bbut also\b",
    r"\bbridge the gap\b", r"\bmove the needle\b", r"\bin conclusion\b",
    r"\b(?:firstly|secondly|thirdly)\b", r"\bmoreover,\b", r"\bfurthermore,\b",
    r"\badditionally,\b", r"\binterestingly,\b", r"\bnotably,\b",
    r"\bimportantly,\b", r"\bindeed,\b", r"(?:^|\n\n)\s*overall,",
]


def strip_latex(tex: str) -> str:
    # Keep document body only
    m = re.search(r"\\begin\{document\}(.*)\\end\{document\}", tex, flags=re.S)
    body = m.group(1) if m else tex
    # Remove comments
    body = re.sub(r"(?<!\\)%.*", "", body)
    # Remove equations, tables, figures, bibliography
    for env in ["equation", "equation*", "align", "align*", "table", "table*", "figure", "figure*", "tabular"]:
        body = re.sub(rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}", " ", body, flags=re.S)
    body = re.sub(r"\\(?:cite[pt]?|ref|cref|Cref|label|input|includegraphics|bibliography|bibliographystyle|newcommand|renewcommand)\*?(?:\[[^\]]*\])?\{[^}]*\}", " ", body)
    body = re.sub(r"\$[^$]+\$", " MATH ", body)
    body = re.sub(r"\\(?:section|subsection|subsubsection)\*?\{([^}]*)\}", r"\n\n\1.\n\n", body)
    body = re.sub(r"\\(?:textbf|textit|emph|texttt|textsc)\{([^}]*)\}", r"\1", body)
    body = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", body)
    body = body.replace("{", "").replace("}", "")
    return body


def main() -> None:
    path = Path(sys.argv[1])
    raw = path.read_text()
    # Check bolded paragraph lead-ins in raw tex
    bold_openers = re.findall(r"\n\n\\(?:noindent)?\\textbf\{[^}]+\}", raw)
    # Count em dashes in body
    m = re.search(r"\\begin\{document\}(.*)\\end\{document\}", raw, flags=re.S)
    body_raw = m.group(1) if m else raw
    # Exclude table W--L--U or numeric ranges (--); match literal triple-dash ---
    em_dashes = re.findall(r"(?<!-)---(?!-)", re.sub(r"(?<!\\)%.*", "", body_raw))

    plain = strip_latex(raw)
    words = re.findall(r"\b[a-zA-Z][a-zA-Z'-]*\b", plain)
    n_words = len(words)

    issues = 0
    print(f"=== Prose Lint: {path} ({n_words} body words) ===")

    # 1. Banned words
    bw_hits = []
    for pat in BANNED_WORDS:
        for hit in re.finditer(pat, plain, flags=re.I):
            bw_hits.append(hit.group(0))
    if bw_hits:
        print(f"[FAIL] Banned words ({len(bw_hits)}): {sorted(set(w.lower() for w in bw_hits))}")
        issues += len(bw_hits)
    else:
        print("[PASS] Zero banned AI-slop words")

    # 2. Banned phrases
    bp_hits = []
    for pat in BANNED_PHRASES:
        for hit in re.finditer(pat, plain, flags=re.I):
            bp_hits.append(hit.group(0).strip())
    if bp_hits:
        print(f"[FAIL] Banned phrases ({len(bp_hits)}): {bp_hits}")
        issues += len(bp_hits)
    else:
        print("[PASS] Zero banned AI-slop phrases/openers")

    # 3. Em dashes
    max_em = max(1, n_words // 500)
    if len(em_dashes) > max_em:
        print(f"[FAIL] Em dashes: {len(em_dashes)} (limit <= {max_em} for {n_words} words)")
        issues += 1
    else:
        print(f"[PASS] Em dashes: {len(em_dashes)} (limit <= {max_em})")

    # 4. Bolded paragraph lead-ins
    if bold_openers:
        print(f"[FAIL] Bolded paragraph lead-ins ({len(bold_openers)}): {bold_openers[:5]}")
        issues += len(bold_openers)
    else:
        print("[PASS] Zero bolded paragraph lead-ins")

    # 5. Sentence length rhythm & parataxis check
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", plain) if len(re.findall(r"\b\w+\b", s)) >= 3]
    lens = [len(re.findall(r"\b\w+\b", s)) for s in sents]
    uniform_runs = []
    parataxis_runs = []
    for i in range(len(lens) - 2):
        a, b, c = lens[i], lens[i + 1], lens[i + 2]
        if max(a, b, c) - min(a, b, c) <= 2:
            uniform_runs.append((i, (a, b, c), sents[i][:50]))
        if a <= 10 and b <= 10 and c <= 10:
            parataxis_runs.append((i, (a, b, c), sents[i][:50]))
    if uniform_runs:
        print(f"[WARN] Uniform 3-sentence length runs ({len(uniform_runs)}): {uniform_runs[:5]}")
    else:
        print("[PASS] No uniform 3-sentence length runs")
    if parataxis_runs:
        print(f"[WARN] Short-sentence parataxis runs ({len(parataxis_runs)}): {parataxis_runs[:5]}")
    else:
        print("[PASS] No short-sentence parataxis runs")

    if lens:
        mean_l = sum(lens) / len(lens)
        sd_l = (sum((x - mean_l) ** 2 for x in lens) / len(lens)) ** 0.5
        print(f"[INFO] Sentences: {len(lens)}, mean={mean_l:.1f} words, sd={sd_l:.1f}, min={min(lens)}, max={max(lens)}")

    sys.exit(1 if issues > 0 else 0)


if __name__ == "__main__":
    main()
