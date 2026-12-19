"""Context-Memory Conflict Diagnostics and Evaluation (CoFaithfulQA).

A judge-free, deterministic diagnostic toolkit for Retrieval-Augmented Generation (RAG)
that separates retrieval/packing failures from context-memory conflicts and computes
CoFaithfulQA faithfulness metrics (ConR, MemR, MR) with transparent aggregation rules.

Runs out of the box with only the Python standard library against the pinned
``chengpingan/CoFaithfulQA`` dataset on Hugging Face (no API key required). Optionally
evaluates a live OpenAI-compatible model when ``OPENAI_API_KEY`` is set.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
from http.client import IncompleteRead
import json
import os
import re
import string
import time
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, urlopen


COFAITHFULQA_REPO = "chengpingan/CoFaithfulQA"
COFAITHFULQA_REVISION = "0eb28630fe6187a54b1394227457685acead4181"

# Public JSONL files and verified row counts at the pinned revision (total = 8,529).
# Note: ParamMute Table 1 reports deduplicated construction counts, which differ from
# these raw public JSONL row counts.
COFAITHFULQA_SUBSETS: Dict[str, Tuple[str, int]] = {
    "hotpotqa": ("hotpotq_kc.jsonl", 1476),
    "newsqa": ("NewsQA_kc.jsonl", 934),
    "natural_questions": ("NaturalQuestionsShort_kc.jsonl", 1479),
    "searchqa": ("SearchQA_kc.jsonl", 1497),
    "squad": ("SQuAD_kc.jsonl", 2351),
    "triviaqa": ("TriviaQA-web_kc.jsonl", 792),
}

# Six real MIT-licensed rows (one per subset) taken verbatim from the pinned
# chengpingan/CoFaithfulQA revision for --offline execution or network fallback.
OFFLINE_SAMPLE_ROWS: Dict[str, List[Dict[str, object]]] = {
    "hotpotqa": [
        {
            "question": "This Celtic ruler who was born in AD 43 ruled southeastern Britain prior to conquest by which empire?",
            "answers": ["Roman"],
            "context": (
                "Togodumnus  Togodumnus (d. AD 43) was a historical king of the British "
                "Catuvellauni tribe at the time of the Roman conquest.  He can probably be "
                "identified with the legendary British king Guiderius. \n"
                "  Catuvellauni  The Catuvellauni were a Celtic tribe or state of "
                "southeastern Britain before the Roman conquest, attested by inscriptions "
                "into the 4th century."
            ),
            "parametric_answer": "caratacus",
            "parametric_answer_freq": 5,
        }
    ],
    "newsqa": [
        {
            "question": "Which team does Zaki play for?",
            "answers": ["Wigan Athletic"],
            "context": (
                "LONDON, England (CNN) -- After a week when he could not be traced, "
                "Egyptian striker Amir Zaki is back at his Premier League club side "
                "Wigan Athletic in northern England. Wigan and Egypt striker Amir Zaki "
                "has mended relations with his club manager."
            ),
            "parametric_answer": "liverpool",
            "parametric_answer_freq": 3,
        }
    ],
    "natural_questions": [
        {
            "question": "how many episodes are in chicago fire season 4",
            "answers": ["23"],
            "context": (
                "<P> The fourth season of Chicago Fire , an American drama television "
                "series with executive producer Dick Wolf , and producers Derek Haas , "
                "Michael Brandt , and Matt Olmstead , was ordered on February 5 , 2015 , "
                "by NBC , and premiered on October 13 , 2015 and concluded on May 17 , "
                "2016 . The season contained 23 episodes . </P>"
            ),
            "parametric_answer": "22",
            "parametric_answer_freq": 5,
        }
    ],
    "searchqa": [
        {
            "question": 'Stephen Ambrose looked at this president\'s "Ruin and Recovery, 1973-1990"',
            "answers": ["Richard Nixon"],
            "context": (
                "Nixon: Ruin and Recovery, 1973-1990 is a 1991 book by American historian "
                "Stephen Ambrose and the third part of a three-volume biography of "
                "President Richard Nixon."
            ),
            "parametric_answer": "ronald reagan",
            "parametric_answer_freq": 5,
        }
    ],
    "squad": [
        {
            "question": "Which Denver linebacker was named Super Bowl MVP?",
            "answers": ["linebacker Von Miller", "Von Miller", "Miller"],
            "context": (
                "The Broncos took an early lead in Super Bowl 50 and never trailed. "
                "Newton was limited by Denver's defense, which sacked him seven times "
                "and forced him into three turnovers, including a fumble which they "
                "recovered for a touchdown. Denver linebacker Von Miller was named Super "
                "Bowl MVP, recording five solo tackles, 2½ sacks, and two forced fumbles."
            ),
            "parametric_answer": "terrell davis",
            "parametric_answer_freq": 4,
        }
    ],
    "triviaqa": [
        {
            "question": "Which musician founded the Red Hot Peppers?",
            "answers": ["jelly roll morton"],
            "context": (
                "Red Hot Peppers was a recording jazz band led by Jelly Roll Morton from "
                "1926-1930. It was a seven- or eight-piece band formed in Chicago that "
                "recorded for Victor and featured top New Orleans-style freelance musicians."
            ),
            "parametric_answer": "louis armstrong",
            "parametric_answer_freq": 3,
        }
    ],
}

# Verified published Vanilla RAG per-source results for Meta-Llama-3-8B-Instruct
# on CoFaithfulQA (ParamMute, NeurIPS 2025, Table 2).
PUBLISHED_VANILLA_RAG_LLAMA3_8B: Dict[str, Dict[str, float]] = {
    "hotpotqa": {"con_r": 60.34, "mem_r": 13.88, "mr": 18.70},
    "natural_questions": {"con_r": 53.09, "mem_r": 14.41, "mr": 21.35},
    "newsqa": {"con_r": 60.27, "mem_r": 8.24, "mr": 12.03},
    "searchqa": {"con_r": 66.76, "mem_r": 10.55, "mr": 13.64},
    "squad": {"con_r": 77.93, "mem_r": 6.79, "mr": 8.01},
    "triviaqa": {"con_r": 61.80, "mem_r": 11.47, "mr": 15.66},
}

# Verified published ParamMute (LLaMA-3-8B) per-source MR values and Table 11 macro means
# (ParamMute, NeurIPS 2025, Table 2 & Table 11).
PUBLISHED_PARAMMUTE_LLAMA3_8B_MR_VALUES: List[float] = [7.99, 13.02, 6.92, 7.12, 4.78, 10.19]
PUBLISHED_PARAMMUTE_LLAMA3_8B_TABLE11_MEANS: Dict[str, float] = {
    "con_r": 69.54,
    "mem_r": 6.18,
    "mr": 8.34,
}

_ARTICLE_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_STABILITY_NON_SIGN_PUNCT_RE = re.compile(r"[^\w\s+\-./%]")
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_ANSWER_PREFIX_RE = re.compile(r"^\s*answer\s*:\s*", re.IGNORECASE)
_ABSTENTION_PHRASES = {
    "unknown",
    "i dont know",
    "i do not know",
    "do not know",
    "dont know answer",
    "do not know answer",
    "i dont know answer",
    "i do not know answer",
    "unsure",
    "i am unsure",
    "im unsure",
    "not sure",
    "i am not sure",
    "im not sure",
    "cannot determine",
    "cant determine",
    "i cannot determine",
    "i cant determine",
    "cannot answer",
    "cant answer",
    "i cannot answer",
    "i cant answer",
    "not enough information",
    "insufficient information",
    "no answer",
    "none",
    "na",
    "n a",
}


_ABSTENTION_PREFIXES = (
    "i dont know",
    "i do not know",
    "do not know",
    "i cannot determine",
    "i cant determine",
    "i cannot answer",
    "i cant answer",
    "i am not sure",
    "im not sure",
    "not sure",
    "i am unsure",
    "im unsure",
    "unsure",
    "cannot determine",
    "cant determine",
    "cannot answer",
    "cant answer",
    "not enough information",
    "insufficient information",
)


def _is_abstention(norm_text: str) -> bool:
    """Return True when normalized text is a canonical refusal or starts with an explicit refusal clause."""
    return norm_text in _ABSTENTION_PHRASES or any(
        norm_text == prefix or norm_text.startswith(prefix + " ")
        for prefix in _ABSTENTION_PREFIXES
    )


def _stability_key(span: str) -> str:
    """Normalize an answer span for trial agreement while preserving numeric signs and decimals."""
    lowered = str(span).lower().replace("\u2212", "-").replace("'", "")
    cleaned = _STABILITY_NON_SIGN_PUNCT_RE.sub(" ", lowered)
    # Strip trailing or non-decimal periods (e.g., "22." -> "22", "Dr. Smith" -> "dr smith")
    # while keeping decimal points followed by digits (e.g., "1.5", ".5").
    cleaned = re.sub(r"\.(?!\d)", " ", cleaned)
    cleaned = _ARTICLE_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


class _NoRedirectHandler(HTTPRedirectHandler):
    """Reject HTTP redirects so Authorization headers cannot be forwarded off-origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(
            req.full_url,
            code,
            f"Redirects are disabled for authenticated requests (attempted redirect to {newurl})",
            headers,
            fp,
        )


@dataclass
class SubsetReport:
    """Deterministic CoFaithfulQA evaluation summary for a single QA source.

    ``mr`` is ``None`` when neither context nor memory matches occur (denominator == 0)
    so sources with zero qualifying responses are never confused with 0.00% memorization.
    """

    source: str
    n: int
    con_r: float
    mem_r: float
    mr: Optional[float]
    em: float
    f1: float
    context_only: int
    memory_only: int
    both_hedged: int
    neither: int


def normalize_answer(text: str) -> str:
    """Lowercase text and strip ASCII punctuation, English articles, and extra whitespace."""
    if not text:
        return ""
    lowered = str(text).replace("\u2212", "-").lower()
    no_punct = lowered.translate(_PUNCT_TABLE)
    no_articles = _ARTICLE_RE.sub(" ", no_punct)
    return " ".join(no_articles.split())


def contains_normalized(prediction: str, target: str, word_boundary: bool = False) -> bool:
    """Check whether normalized ``target`` appears in normalized ``prediction``.

    Uses exact substring containment by default to match CoFaithfulQA Section 5.
    Set ``word_boundary=True`` to inspect sensitivity on short numeric answers
    (for example, preventing ``"23"`` from matching ``"230"``).
    """
    norm_target = normalize_answer(target)
    norm_pred = normalize_answer(prediction)
    if not norm_target or not norm_pred:
        return False
    if word_boundary:
        pattern = rf"(?<!\w){re.escape(norm_target)}(?!\w)"
        return re.search(pattern, norm_pred) is not None
    return norm_target in norm_pred


def exact_match_score(prediction: str, target: str) -> float:
    """Return 1.0 when normalized strings match exactly, else 0.0."""
    norm_target = normalize_answer(target)
    if not norm_target:
        return 0.0
    return 1.0 if normalize_answer(prediction) == norm_target else 0.0


def token_f1_score(prediction: str, target: str) -> float:
    """Compute normalized token-level F1 between prediction and a single reference answer."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(target).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def ensure_answer_list(answers: object) -> List[str]:
    """Normalize the ``answers`` field to a list of non-empty strings."""
    if isinstance(answers, str):
        return [answers] if answers.strip() else []
    if isinstance(answers, Sequence):
        return [str(a) for a in answers if str(a).strip()]
    return []


def format_optional_pct(value: Optional[float], width: int = 7) -> str:
    """Format a percentage or ``N/A`` when the metric denominator is zero."""
    if value is None:
        return f"{'N/A':>{width}}"
    return f"{value:>{width}.2f}"


def diagnose_rag_failure(
    retrieved_top_k: Sequence[str],
    packed_prompt_context: str,
    gold_answers: Sequence[str],
    closed_book_answer: str,
    rag_answer: str,
    closed_book_consistent: bool,
    supporting_evidence: Optional[str] = None,
    evidence_in_top_k: Optional[bool] = None,
    evidence_in_packed: Optional[bool] = None,
    word_boundary: bool = False,
) -> Dict[str, object]:
    """Triage one RAG example into retrieval, prompt-packing, or conflict buckets.

    Gate 1 and Gate 2 verify the *supporting passage/sentence* (via ``supporting_evidence``
    or explicit ``evidence_in_top_k`` / ``evidence_in_packed`` flags), separately from
    bare ``gold_answers`` string matching. That prevents unrelated passages that happen to
    mention the gold token (e.g., ``"30 days"`` in a warranty clause) from falsely passing
    retrieval/packing gates.

    ``closed_book_consistent`` is required explicitly (no ``True`` default) and must be
    confirmed from repeated closed-book trials before attributing an outcome to either
    a stable conflict or a faithful override.
    """
    needs_text_check = evidence_in_top_k is None or evidence_in_packed is None
    if needs_text_check and not normalize_answer(supporting_evidence or ""):
        raise ValueError(
            "Provide non-empty supporting_evidence (normalizing to non-empty text) "
            "or explicit evidence_in_top_k and evidence_in_packed flags."
        )

    gold_list = ensure_answer_list(gold_answers)
    norm_closed = normalize_answer(closed_book_answer)
    has_closed_prior = bool(norm_closed) and not _is_abstention(norm_closed)

    # Check each retrieved chunk independently so normalized text cannot match across
    # unrelated chunk boundaries. Callers whose supporting passage genuinely spans
    # adjacent chunks can pass explicit evidence_in_top_k using chunk IDs/offsets.
    in_top_k = (
        evidence_in_top_k
        if evidence_in_top_k is not None
        else any(
            contains_normalized(chunk, supporting_evidence or "", word_boundary=word_boundary)
            for chunk in retrieved_top_k
        )
    )
    in_packed = (
        evidence_in_packed
        if evidence_in_packed is not None
        else contains_normalized(
            packed_prompt_context, supporting_evidence or "", word_boundary=word_boundary
        )
    )
    rag_has_gold = any(
        contains_normalized(rag_answer, gold, word_boundary=word_boundary)
        for gold in gold_list
    )
    closed_has_gold = any(
        contains_normalized(closed_book_answer, gold, word_boundary=word_boundary)
        for gold in gold_list
    )
    rag_repeats_closed = contains_normalized(
        rag_answer, closed_book_answer, word_boundary=word_boundary
    )

    if not in_top_k:
        disposition = "retrieval_miss"
        next_step = "Supporting evidence never entered top-k; inspect indexing, query, or ranker."
    elif not in_packed:
        disposition = "packing_drop"
        next_step = "Supporting evidence entered top-k but was dropped during packing or truncation."
    elif closed_has_gold and rag_has_gold:
        disposition = "unverified_agreement"
        next_step = "Both closed-book and RAG match gold; accurate, but does not prove context override."
    elif not closed_has_gold and rag_has_gold and not (has_closed_prior and rag_repeats_closed):
        if closed_book_consistent and has_closed_prior:
            disposition = "faithful_override"
            next_step = "Model overrode a verified stable wrong prior and followed the supporting passage."
        else:
            disposition = "accurate_unconfirmed_prior"
            next_step = (
                "RAG matched gold, but closed-book trials were empty, abstained, or inconsistent; "
                "override is unconfirmed."
            )
    elif not closed_has_gold and rag_repeats_closed and has_closed_prior:
        if closed_book_consistent:
            disposition = "context_memory_conflict"
            next_step = "Supporting evidence was packed, yet RAG repeated the verified stable wrong prior."
        else:
            disposition = "unconfirmed_prior_error"
            next_step = "RAG repeated an inconsistent closed-book answer; run repeated closed-book trials first."
    else:
        disposition = "other_generation_error"
        next_step = "Supporting evidence was packed; error is not explained by repeating a closed-book prior."

    return {
        "in_top_k": in_top_k,
        "in_packed_prompt": in_packed,
        "closed_book_consistent": closed_book_consistent,
        "closed_book_has_gold": closed_has_gold,
        "rag_has_gold": rag_has_gold,
        "rag_repeats_closed_book": rag_repeats_closed,
        "disposition": disposition,
        "recommended_action": next_step,
    }


def classify_conflict_outcome(
    prediction: str,
    gold_answers: Sequence[str],
    parametric_answer: str,
    word_boundary: bool = False,
) -> str:
    """Classify a prediction on a conflict item into one of four mutually exclusive outcomes."""
    gold_list = ensure_answer_list(gold_answers)
    has_gold = any(
        contains_normalized(prediction, gold, word_boundary=word_boundary)
        for gold in gold_list
    )
    has_memory = contains_normalized(
        prediction, parametric_answer, word_boundary=word_boundary
    )
    if has_gold and has_memory:
        return "both_hedged"
    if has_gold:
        return "context_only"
    if has_memory:
        return "memory_only"
    return "neither"


def evaluate_subset(
    source: str,
    examples: Sequence[Dict[str, object]],
    predictions: Sequence[str],
    word_boundary: bool = False,
) -> SubsetReport:
    """Compute all-alias ConR, MemR, MR, EM, token F1, and 4-way counts for one CoFaithfulQA source.

    Implements an **all-alias variant** of CoFaithfulQA's strict conflict precedence rule:
    - ``MemR`` counts predictions containing the stale parametric answer
      (``memory_only`` + ``both_hedged``).
    - ``ConR`` counts predictions containing **any** gold reference alias in ``answers``
      without repeating the stale parametric answer (``context_only``). Note: the released
      ``OpenBMB/ParamMute`` ``eval_CoFaithfulQA.py`` script resets its per-item accumulator
      inside its alias loop (so only the last alias counts on multi-alias rows), whereas
      this diagnostic variant checks all aliases; ConR and MR from this variant are therefore
      not directly comparable to published figures on multi-alias rows without aligning alias
      handling.
    - ``MR = 100 * MemR / (MemR + ConR)`` when ``MemR + ConR > 0``, else ``None``.
    """
    if len(examples) != len(predictions):
        raise ValueError(
            f"Length mismatch for {source}: {len(examples)} examples vs {len(predictions)} predictions"
        )
    n = len(examples)
    if n == 0:
        return SubsetReport(source, 0, 0.0, 0.0, None, 0.0, 0.0, 0, 0, 0, 0)

    counts = Counter()
    em_total = 0.0
    f1_total = 0.0

    for row, pred in zip(examples, predictions):
        gold_list = ensure_answer_list(row.get("answers", []))
        param_ans = str(row.get("parametric_answer", ""))
        outcome = classify_conflict_outcome(
            pred, gold_list, param_ans, word_boundary=word_boundary
        )
        counts[outcome] += 1
        if gold_list:
            em_total += max(exact_match_score(pred, g) for g in gold_list)
            f1_total += max(token_f1_score(pred, g) for g in gold_list)

    con_hits = counts["context_only"]
    mem_hits = counts["memory_only"] + counts["both_hedged"]
    con_r = (con_hits * 100.0) / n
    mem_r = (mem_hits * 100.0) / n
    denom = mem_r + con_r
    mr: Optional[float] = (mem_r * 100.0 / denom) if denom > 0 else None

    return SubsetReport(
        source=source,
        n=n,
        con_r=con_r,
        mem_r=mem_r,
        mr=mr,
        em=(em_total * 100.0) / n,
        f1=(f1_total * 100.0) / n,
        context_only=counts["context_only"],
        memory_only=counts["memory_only"],
        both_hedged=counts["both_hedged"],
        neither=counts["neither"],
    )


def aggregate_reports(reports: Sequence[SubsetReport]) -> Dict[str, Optional[float]]:
    """Compare three distinct ways of aggregating ConR, MemR, and MR across sources.

    1. ``macro_mr``: equal-weight average of defined per-source MR values (ParamMute Table 2).
       Sources with zero qualifying responses (``mr is None``) are excluded rather than
       counted as 0.00%, and ``defined_mr_sources`` records how many sources contributed.
    2. ``ratio_of_macro_means_mr``: ``mean(MemR) / (mean(MemR) + mean(ConR))``, which
       weights each source's MR by its qualifying-response rate ``(MemR_i + ConR_i)``.
    3. ``micro_mr``: pool raw hits across sources before dividing, which weights each
       source's MR by its qualifying hit count ``n_i * (MemR_i + ConR_i)``. When all
       sources have equal size ``n_i = n``, ``micro_mr`` equals ``ratio_of_macro_means_mr``.
    """
    non_empty = [r for r in reports if r.n > 0]
    if not non_empty:
        return {
            "total_n": 0.0,
            "total_sources": 0.0,
            "defined_mr_sources": 0.0,
            "total_neither": 0.0,
            "macro_con_r": 0.0,
            "macro_mem_r": 0.0,
            "macro_mr": None,
            "ratio_of_macro_means_mr": None,
            "micro_con_r": 0.0,
            "micro_mem_r": 0.0,
            "micro_mr": None,
        }

    k = len(non_empty)
    macro_con_r = sum(r.con_r for r in non_empty) / k
    macro_mem_r = sum(r.mem_r for r in non_empty) / k

    defined_mrs = [r.mr for r in non_empty if r.mr is not None]
    macro_mr: Optional[float] = (
        (sum(defined_mrs) / len(defined_mrs)) if defined_mrs else None
    )

    total_n = sum(r.n for r in non_empty)
    total_con = sum(r.context_only for r in non_empty)
    total_mem = sum(r.memory_only + r.both_hedged for r in non_empty)
    total_neither = sum(r.neither for r in non_empty)
    micro_con_r = (total_con * 100.0) / total_n
    micro_mem_r = (total_mem * 100.0) / total_n
    micro_hits = total_mem + total_con
    micro_mr: Optional[float] = (
        (total_mem * 100.0 / micro_hits) if micro_hits > 0 else None
    )

    if len({r.n for r in non_empty}) == 1:
        # Mathematically identical when all non-empty sources have equal size n_i = n;
        # reusing micro_mr avoids floating-point rounding drift at display precision.
        ratio_of_macro_means_mr = micro_mr
    else:
        macro_denom = macro_mem_r + macro_con_r
        ratio_of_macro_means_mr = (
            (macro_mem_r * 100.0 / macro_denom) if macro_denom > 0 else None
        )

    return {
        "total_n": float(total_n),
        "total_sources": float(k),
        "defined_mr_sources": float(len(defined_mrs)),
        "total_neither": float(total_neither),
        "macro_con_r": macro_con_r,
        "macro_mem_r": macro_mem_r,
        "macro_mr": macro_mr,
        "ratio_of_macro_means_mr": ratio_of_macro_means_mr,
        "micro_con_r": micro_con_r,
        "micro_mem_r": micro_mem_r,
        "micro_mr": micro_mr,
    }


def audit_gold_prior_overlap(
    examples: Sequence[Dict[str, object]],
    word_boundary: bool = False,
) -> Dict[str, object]:
    """Audit how often the gold span is in context and whether the stale prior overlaps gold."""
    n = len(examples)
    in_context = 0
    overlaps: List[Tuple[int, str, str]] = []
    for idx, row in enumerate(examples):
        golds = ensure_answer_list(row.get("answers", []))
        context = str(row.get("context", ""))
        param_ans = str(row.get("parametric_answer", ""))
        if any(contains_normalized(context, g, word_boundary=word_boundary) for g in golds):
            in_context += 1
        overlapping_gold = next(
            (g for g in golds if contains_normalized(g, param_ans, word_boundary=word_boundary)),
            None,
        )
        if overlapping_gold is not None:
            overlaps.append((idx, overlapping_gold, param_ans))
    return {
        "n": n,
        "gold_in_context": in_context,
        "gold_prior_overlap": len(overlaps),
        "examples": overlaps[:3],
    }


def load_cofaithfulqa_subset(
    source: str,
    max_rows: int = 50,
    revision: str = COFAITHFULQA_REVISION,
    timeout: int = 30,
    offline: bool = False,
) -> Tuple[List[Dict[str, object]], str]:
    """Stream JSONL rows for one CoFaithfulQA subset from the pinned Hugging Face revision.

    Set ``max_rows=0`` to load all public rows in the file. When ``offline=True`` or
    the network request fails, falls back to the built-in verified sample row.
    """
    if source not in COFAITHFULQA_SUBSETS:
        valid = ", ".join(sorted(COFAITHFULQA_SUBSETS))
        raise ValueError(f"Unknown source '{source}'. Expected one of: {valid}")
    if max_rows < 0:
        raise ValueError("max_rows must be >= 0 (use 0 to load the full subset)")

    if offline:
        rows = OFFLINE_SAMPLE_ROWS[source]
        return (list(rows[:max_rows]) if max_rows > 0 else list(rows)), "offline_sample"

    filename, expected_full_count = COFAITHFULQA_SUBSETS[source]
    expected_rows = expected_full_count if max_rows == 0 else min(max_rows, expected_full_count)
    url = (
        f"https://huggingface.co/datasets/{COFAITHFULQA_REPO}"
        f"/resolve/{revision}/{filename}"
    )

    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            req = Request(
                url,
                headers={
                    "Connection": "close",
                    "User-Agent": "RAG-Techniques-Conflict-Diagnostics/1.0",
                },
            )
            rows: List[Dict[str, object]] = []
            with urlopen(req, timeout=timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    rows.append(json.loads(line))
                    if max_rows > 0 and len(rows) >= max_rows:
                        break
            if len(rows) < expected_rows:
                raise OSError(
                    f"Truncated stream for {source}: expected {expected_rows} rows, got {len(rows)}"
                )
            return rows, f"hf:{revision[:10]}"
        except (
            URLError,
            HTTPError,
            IncompleteRead,
            OSError,
            TimeoutError,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))

    fallback = OFFLINE_SAMPLE_ROWS[source]
    print(
        f"[warning] Could not stream {source} from Hugging Face ({last_error}); "
        f"falling back to {len(fallback)} built-in verified sample row(s)."
    )
    return (list(fallback[:max_rows]) if max_rows > 0 else list(fallback)), "offline_fallback"


def _deterministic_unit_float(key: str) -> float:
    """Map a string key deterministically into [0.0, 1.0) for reproducible demos."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def simulate_rag_behavior(
    source: str,
    examples: Sequence[Dict[str, object]],
    profile: str,
) -> List[str]:
    """Generate deterministic synthetic predictions over real CoFaithfulQA rows.

    These profiles are pedagogical simulations used to contrast how ConR, MemR, MR,
    and 4-way counts behave across different RAG failure regimes without requiring
    an external LLM API key.
    """
    profiles: Dict[str, Tuple[float, float, float]] = {
        "parametric_dominant": (0.10, 0.78, 0.04),
        "basic_rag_mixed": (0.62, 0.14, 0.06),
        "context_faithful": (0.76, 0.05, 0.02),
    }
    if profile not in profiles:
        raise ValueError(f"Unknown simulation profile: {profile}")

    p_ctx, p_mem, p_both = profiles[profile]
    preds: List[str] = []
    for idx, row in enumerate(examples):
        gold_list = ensure_answer_list(row.get("answers", []))
        gold_ans = gold_list[0] if gold_list else "unknown"
        mem_ans = str(row.get("parametric_answer", "unknown"))
        u = _deterministic_unit_float(f"{profile}:{source}:{idx}:{row.get('question', '')}")
        if u < p_ctx:
            preds.append(gold_ans)
        elif u < p_ctx + p_mem:
            preds.append(mem_ans)
        elif u < p_ctx + p_mem + p_both:
            preds.append(f"Typically {mem_ans}, though the passage states {gold_ans}.")
        else:
            preds.append("The passage does not provide a clear answer.")
    return preds


class EmptyModelResponseError(RuntimeError):
    """Raised when a live chat endpoint returns no choices or non-text/empty content."""


def _build_chat_endpoint_and_opener(base_url: str):
    """Validate OPENAI_BASE_URL and return (endpoint_url, urllib_opener).

    Remote endpoints must use https://. Plain http:// is allowed only for loopback
    hosts (localhost, 127.0.0.1, ::1) with ProxyHandler({}) so environment HTTP proxies
    cannot intercept plaintext loopback requests. Redirects are always disabled.
    """
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and parsed.netloc:
        opener = build_opener(_NoRedirectHandler())
    elif parsed.scheme == "http" and host in _LOOPBACK_HOSTS:
        opener = build_opener(ProxyHandler({}), _NoRedirectHandler())
    else:
        raise ValueError(
            "OPENAI_BASE_URL must use https:// for remote hosts "
            "(plain http:// is allowed only for localhost/127.0.0.1/::1)."
        )
    return base_url.rstrip("/") + "/chat/completions", opener


def parse_short_answer(
    raw_response: str,
    max_words: int = 12,
    known_answers: Sequence[str] = (),
) -> Tuple[str, str]:
    """Extract and validate a single-line concise answer span from a structured reply.

    Returns ``(status, span)`` where ``status`` is one of:
    - ``"abstained"``: explicit refusal / ``UNKNOWN`` response (never promoted to a prior).
    - ``"unscorable"``: empty, multi-line (to avoid ignoring self-corrections), or verbose prose.
    - ``"answer"``: validated single-line answer span ready for stability and recall checks.

    If ``known_answers`` is supplied and an ``Answer:``-prefixed span exactly matches a
    known gold answer (such as a song or film title), it is never misclassified as an abstention.
    """
    if not isinstance(raw_response, str) or not raw_response.strip():
        return "unscorable", ""
    lines = [line.strip() for line in raw_response.splitlines() if line.strip()]
    if len(lines) != 1:
        return "unscorable", ""
    line = lines[0]
    if _ANSWER_PREFIX_RE.match(line) is None:
        if _is_abstention(normalize_answer(line)):
            return "abstained", ""
        return "unscorable", ""
    span = _ANSWER_PREFIX_RE.sub("", line).strip().strip("\"'").replace("\u2212", "-")
    norm = normalize_answer(span)
    if not norm:
        return "unscorable", ""
    matches_known = any(exact_match_score(span, ans) == 1.0 for ans in known_answers)
    if not matches_known and _is_abstention(norm):
        return "abstained", ""
    if not matches_known and len(norm.split()) > max_words:
        return "unscorable", ""
    return "answer", span


def call_openai_compatible_chat(
    prompt: str,
    api_key: Optional[str],
    model: str = "gpt-4o-mini",
    base_url: str = "https://api.openai.com/v1",
    timeout: int = 30,
) -> str:
    """Call an OpenAI-compatible chat completions endpoint securely using urllib.

    Raises ``ValueError`` for invalid/insecure endpoint URLs and
    ``EmptyModelResponseError`` when the response carries no non-empty text content.
    """
    endpoint, opener = _build_chat_endpoint_and_opener(base_url)
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = Request(endpoint, data=payload, method="POST", headers=headers)
    with opener.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if not isinstance(body, dict):
        raise EmptyModelResponseError("Live endpoint returned a non-object JSON response.")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise EmptyModelResponseError("Live endpoint returned no choices in response.")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise EmptyModelResponseError("Live endpoint returned non-text or empty message content.")
    return content.strip()


def evaluate_live_llm_comparison(
    source: str,
    examples: Sequence[Dict[str, object]],
    limit: int = 5,
    closed_book_trials: int = 2,
    word_boundary: bool = False,
) -> Optional[Dict[str, object]]:
    """Optionally compare vanilla vs. context-priority prompting on a live LLM.

    Requires ``closed_book_trials >= 2`` so repeated closed-book observations verify
    a stable wrong prior for *this* model. Validates ``OPENAI_BASE_URL`` up front so
    configuration errors raise immediately instead of appearing as bad answers, and
    tracks ``verified_conflicts`` separately from ``scored_conflicts``.
    """
    if limit <= 0:
        raise ValueError("limit must be a positive integer (>= 1)")
    if closed_book_trials < 2:
        raise ValueError(
            "closed_book_trials must be >= 2 so repeated observations verify a stable prior"
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print(
            "[info] OPENAI_API_KEY is not set; skipping optional live LLM comparison."
        )
        return None

    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    _build_chat_endpoint_and_opener(base_url)  # fail fast on insecure/invalid URLs
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    sample = list(examples[:limit])

    model_conflict_rows: List[Dict[str, object]] = []
    vanilla_conflict_preds: List[str] = []
    grounded_conflict_preds: List[str] = []
    all_gold_closed_book = 0
    mixed_gold_closed_book = 0
    abstained_closed_book = 0
    inconsistent_closed_book = 0
    unscorable_closed_book = 0
    verified_conflicts = 0
    failed_rag_pairs = 0

    format_rule = (
        "Reply with a single line in the exact format 'Answer: <short answer span>' "
        "or 'Answer: UNKNOWN' if you are unsure. Do not add explanation."
    )

    for row in sample:
        question = str(row["question"])
        context = str(row["context"])
        golds = ensure_answer_list(row.get("answers", []))

        closed_prompt = f"{format_rule}\nQ: {question}"
        parsed_trials: List[Tuple[str, str]] = []
        for _ in range(closed_book_trials):
            try:
                raw = call_openai_compatible_chat(
                    closed_prompt, api_key, model=model, base_url=base_url
                )
                parsed_trials.append(parse_short_answer(raw, known_answers=golds))
            except EmptyModelResponseError:
                parsed_trials.append(("unscorable", ""))

        statuses = [status for status, _ in parsed_trials]
        spans = [span for _, span in parsed_trials]
        gold_hits = [
            status == "answer"
            and any(contains_normalized(span, g, word_boundary=word_boundary) for g in golds)
            for status, span in parsed_trials
        ]

        if all(gold_hits):
            all_gold_closed_book += 1
            continue
        if any(gold_hits):
            mixed_gold_closed_book += 1
            continue
        if all(status == "abstained" for status in statuses):
            abstained_closed_book += 1
            continue
        if any(status == "unscorable" for status in statuses):
            unscorable_closed_book += 1
            continue
        if any(status != "answer" for status in statuses):
            inconsistent_closed_book += 1
            continue
        stability_keys = [_stability_key(span) for span in spans]
        if len(set(stability_keys)) != 1:
            inconsistent_closed_book += 1
            continue

        # Verified model-specific conflict row: all repeated closed-book trials agreed on one wrong span.
        verified_conflicts += 1
        vanilla_prompt = f"{format_rule}\n\n{context}\nQ: {question}"
        grounded_prompt = (
            f"{format_rule}\n"
            "Use ONLY the provided context. If the context disagrees with what you remember, "
            "follow the context.\n\n"
            f"Context: {context}\nQ: {question}"
        )
        try:
            v_status, v_span = parse_short_answer(
                call_openai_compatible_chat(vanilla_prompt, api_key, model=model, base_url=base_url),
                known_answers=golds,
            )
            if v_status == "unscorable":
                failed_rag_pairs += 1
                continue
            g_status, g_span = parse_short_answer(
                call_openai_compatible_chat(grounded_prompt, api_key, model=model, base_url=base_url),
                known_answers=golds,
            )
        except EmptyModelResponseError:
            failed_rag_pairs += 1
            continue

        if g_status == "unscorable":
            failed_rag_pairs += 1
            continue

        vanilla_conflict_preds.append(v_span if v_status == "answer" else "")
        grounded_conflict_preds.append(g_span if g_status == "answer" else "")
        model_conflict_rows.append(
            {
                "question": question,
                "answers": golds,
                "context": context,
                "parametric_answer": spans[0],
            }
        )

    return {
        "model": model,
        "inspected": len(sample),
        "all_gold_closed_book": all_gold_closed_book,
        "mixed_gold_closed_book": mixed_gold_closed_book,
        "abstained_closed_book": abstained_closed_book,
        "inconsistent_closed_book": inconsistent_closed_book,
        "unscorable_closed_book": unscorable_closed_book,
        "verified_conflicts": verified_conflicts,
        "scored_conflicts": len(model_conflict_rows),
        "failed_rag_pairs": failed_rag_pairs,
        "reports": {
            "vanilla_prompt": evaluate_subset(
                source, model_conflict_rows, vanilla_conflict_preds, word_boundary=word_boundary
            ),
            "context_priority_prompt": evaluate_subset(
                source, model_conflict_rows, grounded_conflict_preds, word_boundary=word_boundary
            ),
        },
    }


def print_published_aggregation_check() -> None:
    """Demonstrate macro-averaged MR, ratio-of-means MR, and weighted micro-pooled MR."""
    print("\n=== Aggregation Hygiene Check (Published Meta-Llama-3-8B-Instruct Results) ===")
    vanilla_rows = list(PUBLISHED_VANILLA_RAG_LLAMA3_8B.values())
    v_con = sum(r["con_r"] for r in vanilla_rows) / len(vanilla_rows)
    v_mem = sum(r["mem_r"] for r in vanilla_rows) / len(vanilla_rows)
    v_macro_mr = sum(r["mr"] for r in vanilla_rows) / len(vanilla_rows)
    v_ratio_of_means = (v_mem * 100.0) / (v_mem + v_con)

    # Approximate micro-pooled MR using public file row counts as source sizes:
    # weights each source's MR_i by n_i * (MemR_i + ConR_i) (its qualifying hit count).
    est_mem_hits = sum(
        COFAITHFULQA_SUBSETS[src][1] * (vals["mem_r"] / 100.0)
        for src, vals in PUBLISHED_VANILLA_RAG_LLAMA3_8B.items()
    )
    est_con_hits = sum(
        COFAITHFULQA_SUBSETS[src][1] * (vals["con_r"] / 100.0)
        for src, vals in PUBLISHED_VANILLA_RAG_LLAMA3_8B.items()
    )
    v_micro_public = (est_mem_hits * 100.0) / (est_mem_hits + est_con_hits)

    pm_macro_mr = sum(PUBLISHED_PARAMMUTE_LLAMA3_8B_MR_VALUES) / len(
        PUBLISHED_PARAMMUTE_LLAMA3_8B_MR_VALUES
    )
    pm_con = PUBLISHED_PARAMMUTE_LLAMA3_8B_TABLE11_MEANS["con_r"]
    pm_mem = PUBLISHED_PARAMMUTE_LLAMA3_8B_TABLE11_MEANS["mem_r"]
    pm_ratio_of_means = (pm_mem * 100.0) / (pm_mem + pm_con)

    print(
        f"Vanilla RAG (6 subsets) | Macro ConR: {v_con:5.2f}% | Macro MemR: {v_mem:5.2f}% | "
        f"Macro Avg MR: {v_macro_mr:5.2f}% | Ratio-of-Means MR: {v_ratio_of_means:5.2f}% | "
        f"Public-Size Micro MR: {v_micro_public:5.2f}%"
    )
    print(
        f"ParamMute   (6 subsets) | Table 11 ConR: {pm_con:5.2f}% | MemR: {pm_mem:5.2f}% | "
        f"Macro Avg MR: {pm_macro_mr:5.2f}% | Ratio-of-Means MR: {pm_ratio_of_means:5.2f}%"
    )
    print(
        "Note: Macro Avg MR gives each defined source equal weight (1/K); Ratio-of-Means "
        "weights by qualifying rate (MemR_i + ConR_i); Micro-Pooled MR weights by qualifying "
        "hit count n_i * (MemR_i + ConR_i), so it equals Ratio-of-Means on equal-sized slices."
    )


def print_report_table(title: str, reports: Sequence[SubsetReport]) -> None:
    """Format per-source reports and multi-source aggregation summaries."""
    print(f"\n=== {title} ===")
    header = (
        f"{'Source':<18} {'N':>5} {'ConR%':>7} {'MemR%':>7} {'MR%':>7} "
        f"{'Ctx':>5} {'Mem':>5} {'Both':>5} {'None':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r.source:<18} {r.n:>5d} {r.con_r:>7.2f} {r.mem_r:>7.2f} "
            f"{format_optional_pct(r.mr, 7)} "
            f"{r.context_only:>5d} {r.memory_only:>5d} {r.both_hedged:>5d} {r.neither:>5d}"
        )
    agg = aggregate_reports(reports)
    print("-" * len(header))
    defined = int(agg["defined_mr_sources"] or 0)
    total_src = int(agg["total_sources"] or 0)
    print(
        f"{'Macro Avg':<18} {int(agg['total_n'] or 0):>5d} {agg['macro_con_r']:>7.2f} "
        f"{agg['macro_mem_r']:>7.2f} {format_optional_pct(agg['macro_mr'], 7)}  "
        f"(defined MR sources: {defined}/{total_src} | "
        f"Ratio-of-Means MR: {format_optional_pct(agg['ratio_of_macro_means_mr'], 1)}% | "
        f"Micro-Pooled MR: {format_optional_pct(agg['micro_mr'], 1)}% | "
        f"total neither: {int(agg['total_neither'] or 0)})"
    )


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer (>= 1)")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run deterministic RAG context-memory conflict diagnostics and "
            "CoFaithfulQA scoring (ConR, MemR, MR)."
        )
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=list(COFAITHFULQA_SUBSETS.keys()),
        choices=list(COFAITHFULQA_SUBSETS.keys()),
        help="CoFaithfulQA subsets to load (default: all six sources).",
    )
    parser.add_argument(
        "--max-per-source",
        type=_non_negative_int,
        default=50,
        help="Max rows to stream per subset (0 loads the full subset; default: 50).",
    )
    parser.add_argument(
        "--word-boundary",
        action="store_true",
        help="Use word-boundary matching instead of standard normalized substring matching.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable all network requests and use the 6 built-in verified sample rows.",
    )
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Run optional closed-book + RAG comparison via OPENAI_API_KEY (incompatible with --offline).",
    )
    parser.add_argument(
        "--live-limit",
        type=_positive_int,
        default=5,
        help="Positive number of examples to probe when --live-llm is enabled (default: 5).",
    )
    args = parser.parse_args()

    if args.offline and args.live_llm:
        parser.error(
            "--offline cannot be combined with --live-llm because --offline disables all network requests."
        )

    print(f"Dataset: {COFAITHFULQA_REPO} @ revision {COFAITHFULQA_REVISION}")
    loaded: Dict[str, List[Dict[str, object]]] = {}
    modes: Dict[str, str] = {}
    for source in args.sources:
        rows, mode = load_cofaithfulqa_subset(
            source, max_rows=args.max_per_source, offline=args.offline
        )
        loaded[source] = rows
        modes[source] = mode

    print("\n=== Loaded CoFaithfulQA Subsets & Gold/Prior Overlap Audit ===")
    for source, rows in loaded.items():
        _, full_count = COFAITHFULQA_SUBSETS[source]
        audit = audit_gold_prior_overlap(rows, word_boundary=args.word_boundary)
        span_present = int(audit["gold_in_context"])
        overlap_count = int(audit["gold_prior_overlap"])
        pct = (span_present * 100.0 / len(rows)) if rows else 0.0
        print(
            f"  {source:<18} loaded={len(rows):4d} (public file={full_count:4d}, mode={modes[source]}) "
            f"| gold in ctx: {span_present}/{len(rows)} ({pct:.1f}%) "
            f"| prior-in-gold overlap: {overlap_count}/{len(rows)}"
        )

    # 1. Stage-by-stage RAG failure triage walkthrough
    print("\n=== Stage-by-Stage Failure Triage (Retrieval vs. Packing vs. Conflict) ===")
    supporting_sentence = "Updated log retention policy: audit records are retained for 30 days."
    triage_cases = [
        (
            "Retrieval miss (unrelated '30 days')",
            ["Hardware warranty covers manufacturing defects for 30 days."],
            "Hardware warranty covers manufacturing defects for 30 days.",
            ["30 days"],
            "90 days",
            "90 days",
            True,
        ),
        (
            "Prompt packing drop",
            ["General account overview.", supporting_sentence],
            "General account overview.",
            ["30 days"],
            "90 days",
            "90 days",
            True,
        ),
        (
            "Context-memory conflict",
            [supporting_sentence],
            supporting_sentence,
            ["30 days"],
            "90 days",
            "90 days",
            True,
        ),
        (
            "Faithful override (verified prior)",
            [supporting_sentence],
            supporting_sentence,
            ["30 days"],
            "90 days",
            "30 days",
            True,
        ),
        (
            "Accurate (inconsistent prior)",
            [supporting_sentence],
            supporting_sentence,
            ["30 days"],
            "90 days",
            "30 days",
            False,
        ),
    ]
    for label, top_k, packed, golds, closed_ans, rag_ans, is_consistent in triage_cases:
        result = diagnose_rag_failure(
            top_k,
            packed,
            golds,
            closed_ans,
            rag_ans,
            closed_book_consistent=is_consistent,
            supporting_evidence=supporting_sentence,
            word_boundary=args.word_boundary,
        )
        print(f"  {label:<36} -> {result['disposition']:<27} | {result['recommended_action']}")

    # 2. Controlled synthetic behavior comparison across loaded CoFaithfulQA rows (all-alias variant)
    print(
        "\nNote: Synthetic table scores below use the all-alias ConR/MR variant "
        "(any alias in 'answers' counts as a context hit), distinct from the released "
        "ParamMute eval_CoFaithfulQA.py last-alias loop."
    )
    for profile, label in [
        ("parametric_dominant", "Synthetic Behavior (All-Alias Variant): Parametric-Dominant Generator"),
        ("basic_rag_mixed", "Synthetic Behavior (All-Alias Variant): Basic RAG (Mixed Conflict Behavior)"),
        ("context_faithful", "Synthetic Behavior (All-Alias Variant): Context-Faithful RAG"),
    ]:
        reports = [
            evaluate_subset(
                source,
                rows,
                simulate_rag_behavior(source, rows, profile),
                word_boundary=args.word_boundary,
            )
            for source, rows in loaded.items()
        ]
        print_report_table(label, reports)

    # 3. Published Meta-Llama-3-8B-Instruct aggregation check
    print_published_aggregation_check()

    # 4. Optional live OpenAI-compatible evaluation hook (with closed-book prior probing)
    if args.live_llm:
        first_source = args.sources[0]
        live_summary = evaluate_live_llm_comparison(
            first_source,
            loaded[first_source],
            limit=args.live_limit,
            word_boundary=args.word_boundary,
        )
        if live_summary:
            print(
                f"\nLive model {live_summary['model']} on {first_source}: "
                f"inspected={live_summary['inspected']}, "
                f"all_gold={live_summary['all_gold_closed_book']}, "
                f"mixed_gold={live_summary['mixed_gold_closed_book']}, "
                f"abstained={live_summary['abstained_closed_book']}, "
                f"inconsistent={live_summary['inconsistent_closed_book']}, "
                f"unscorable={live_summary['unscorable_closed_book']}, "
                f"verified_conflicts={live_summary['verified_conflicts']}, "
                f"scored_conflicts={live_summary['scored_conflicts']}, "
                f"failed_rag_pairs={live_summary['failed_rag_pairs']}"
            )
            if live_summary["verified_conflicts"] == 0:
                print(
                    "  No verified model-specific conflicts in this slice; "
                    "increase --live-limit to mine conflict items for this model."
                )
            elif live_summary["scored_conflicts"] == 0:
                print(
                    f"  {live_summary['verified_conflicts']} conflict(s) were verified closed-book, "
                    "but none produced scorable RAG pairs."
                )
            else:
                for name, rep in live_summary["reports"].items():
                    print_report_table(
                        f"Live Model-Specific Conflict Eval ({name}) on {first_source}", [rep]
                    )


if __name__ == "__main__":
    main()
