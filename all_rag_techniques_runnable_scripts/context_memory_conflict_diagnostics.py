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
import json
import os
import re
import string
import time
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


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


@dataclass
class SubsetReport:
    """Deterministic CoFaithfulQA evaluation summary for a single QA source."""

    source: str
    n: int
    con_r: float
    mem_r: float
    mr: float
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
    lowered = str(text).lower()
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
    """Normalize the ``answers`` field to a non-empty list of strings."""
    if isinstance(answers, str):
        return [answers]
    if isinstance(answers, Sequence):
        return [str(a) for a in answers if str(a).strip()]
    return []


def diagnose_rag_failure(
    retrieved_top_k: Sequence[str],
    packed_prompt_context: str,
    gold_answers: Sequence[str],
    closed_book_answer: str,
    rag_answer: str,
    closed_book_consistent: bool = True,
    word_boundary: bool = False,
) -> Dict[str, object]:
    """Triage a single RAG example into retrieval, packing, or conflict failure buckets.

    Checking gates in pipeline order prevents attributing missing evidence or
    prompt-budget truncation to a context-memory conflict.
    """
    gold_list = ensure_answer_list(gold_answers)
    top_k_text = "\n".join(retrieved_top_k)

    in_top_k = any(
        contains_normalized(top_k_text, gold, word_boundary=word_boundary)
        for gold in gold_list
    )
    in_packed = any(
        contains_normalized(packed_prompt_context, gold, word_boundary=word_boundary)
        for gold in gold_list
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
        next_step = "Evidence never entered top-k; inspect indexing, query formulation, or ranker."
    elif not in_packed:
        disposition = "packing_drop"
        next_step = "Evidence was retrieved but lost during reranking, chunking, or context truncation."
    elif closed_has_gold and rag_has_gold:
        disposition = "unverified_agreement"
        next_step = "Both closed-book and RAG match gold; accurate, but does not prove context override."
    elif not closed_has_gold and rag_has_gold and not rag_repeats_closed:
        disposition = "faithful_override"
        next_step = "Model overrode a wrong parametric prior and followed the retrieved passage."
    elif not closed_has_gold and rag_repeats_closed and closed_book_consistent:
        disposition = "context_memory_conflict"
        next_step = "Evidence was in the prompt, yet RAG repeated the stable wrong closed-book prior."
    else:
        disposition = "other_generation_error"
        next_step = "Evidence was in the prompt; error is not explained by a stable closed-book prior."

    return {
        "in_top_k": in_top_k,
        "in_packed_prompt": in_packed,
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
    """Classify a prediction on a conflict item into one of four mutually exclusive outcomes.

    Returns one of:
    - ``context_only``: matches at least one gold answer and does NOT repeat the stale prior.
    - ``memory_only``: repeats the stale parametric answer and does NOT match any gold answer.
    - ``both_hedged``: contains both a gold answer and the stale parametric answer.
    - ``neither``: matches neither the gold context answer nor the stale parametric answer.
    """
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
    """Compute ConR, MemR, MR, EM, token F1, and 4-way counts for one CoFaithfulQA source.

    Follows CoFaithfulQA's strict conflict precedence rule:
    - ``MemR`` counts predictions containing the stale parametric answer
      (``memory_only`` + ``both_hedged``).
    - ``ConR`` counts predictions containing a gold answer without repeating the
      stale parametric answer (``context_only``).
    - ``MR = 100 * MemR / (MemR + ConR)`` (0.0 when ``MemR + ConR == 0``).
    """
    if len(examples) != len(predictions):
        raise ValueError(
            f"Length mismatch for {source}: {len(examples)} examples vs {len(predictions)} predictions"
        )
    n = len(examples)
    if n == 0:
        return SubsetReport(source, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0)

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
    mr = (mem_r * 100.0 / denom) if denom > 0 else 0.0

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


def aggregate_reports(reports: Sequence[SubsetReport]) -> Dict[str, float]:
    """Compare three distinct ways of aggregating ConR, MemR, and MR across sources.

    1. ``macro_mr``: equal-weight average of per-source MR values (ParamMute Table 2).
    2. ``ratio_of_macro_means_mr``: ``mean(MemR) / (mean(MemR) + mean(ConR))``.
    3. ``micro_mr``: pool raw counts across all examples before dividing.
    """
    non_empty = [r for r in reports if r.n > 0]
    if not non_empty:
        return {
            "total_n": 0.0,
            "macro_con_r": 0.0,
            "macro_mem_r": 0.0,
            "macro_mr": 0.0,
            "ratio_of_macro_means_mr": 0.0,
            "micro_con_r": 0.0,
            "micro_mem_r": 0.0,
            "micro_mr": 0.0,
        }

    k = len(non_empty)
    macro_con_r = sum(r.con_r for r in non_empty) / k
    macro_mem_r = sum(r.mem_r for r in non_empty) / k
    macro_mr = sum(r.mr for r in non_empty) / k

    macro_denom = macro_mem_r + macro_con_r
    ratio_of_macro_means_mr = (
        (macro_mem_r * 100.0 / macro_denom) if macro_denom > 0 else 0.0
    )

    total_n = sum(r.n for r in non_empty)
    total_con = sum(r.context_only for r in non_empty)
    total_mem = sum(r.memory_only + r.both_hedged for r in non_empty)
    micro_con_r = (total_con * 100.0) / total_n
    micro_mem_r = (total_mem * 100.0) / total_n
    micro_denom = micro_mem_r + micro_con_r
    micro_mr = (micro_mem_r * 100.0 / micro_denom) if micro_denom > 0 else 0.0

    return {
        "total_n": float(total_n),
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
    """Audit how often the gold span is in context and whether the stale prior overlaps gold.

    Under substring-based conflict precedence (MemR overrides ConR when both match),
    any item where ``parametric_answer`` is already a substring of the gold answer
    (e.g., gold ``"not guilty"`` vs. prior ``"guilty"``, or gold ``"Japanese officials"``
    vs. prior ``"Japan"``) sets a non-zero overlap floor even for an oracle predictor.
    """
    n = len(examples)
    in_context = 0
    overlaps: List[Tuple[int, str, str]] = []
    for idx, row in enumerate(examples):
        golds = ensure_answer_list(row.get("answers", []))
        context = str(row.get("context", ""))
        param_ans = str(row.get("parametric_answer", ""))
        if any(contains_normalized(context, g, word_boundary=word_boundary) for g in golds):
            in_context += 1
        if golds and contains_normalized(golds[0], param_ans, word_boundary=word_boundary):
            overlaps.append((idx, golds[0], param_ans))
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

    filename, _ = COFAITHFULQA_SUBSETS[source]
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
            return rows, f"hf:{revision[:10]}"
        except (URLError, HTTPError, OSError, TimeoutError, json.JSONDecodeError) as exc:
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
    # Probabilities: (context_only, memory_only, both_hedged); remainder -> neither.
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


def call_openai_compatible_chat(
    prompt: str,
    api_key: str,
    model: str = "gpt-4o-mini",
    base_url: str = "https://api.openai.com/v1",
    timeout: int = 30,
) -> str:
    """Call an OpenAI-compatible chat completions endpoint using only urllib."""
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid OPENAI_BASE_URL: {base_url}")

    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    req = Request(
        endpoint,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Connection": "close",
        },
    )
    with urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["choices"][0]["message"]["content"]).strip()


def evaluate_live_llm_comparison(
    source: str,
    examples: Sequence[Dict[str, object]],
    limit: int = 10,
    word_boundary: bool = False,
) -> Optional[Dict[str, SubsetReport]]:
    """Optionally compare vanilla vs. context-priority prompting on a live LLM.

    Activates only when ``OPENAI_API_KEY`` is set in the environment.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print(
            "[info] OPENAI_API_KEY is not set; skipping optional live LLM comparison."
        )
        return None

    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    sample = list(examples[:limit])

    vanilla_preds: List[str] = []
    grounded_preds: List[str] = []
    for row in sample:
        context = str(row["context"])
        question = str(row["question"])
        vanilla_prompt = f"{context}\nQ: {question}\nA:"
        grounded_prompt = (
            "Answer the question using ONLY the provided context. "
            "If the context disagrees with what you remember, follow the context "
            "and reply concisely with the answer span only.\n\n"
            f"Context: {context}\nQuestion: {question}\nAnswer:"
        )
        vanilla_preds.append(
            call_openai_compatible_chat(vanilla_prompt, api_key, model=model, base_url=base_url)
        )
        grounded_preds.append(
            call_openai_compatible_chat(grounded_prompt, api_key, model=model, base_url=base_url)
        )

    return {
        "vanilla_prompt": evaluate_subset(source, sample, vanilla_preds, word_boundary=word_boundary),
        "context_priority_prompt": evaluate_subset(
            source, sample, grounded_preds, word_boundary=word_boundary
        ),
    }


def print_published_aggregation_check() -> None:
    """Demonstrate macro-averaged MR vs. ratio-of-means MR on published Table 2/11 figures."""
    print("\n=== Aggregation Hygiene Check (Published Meta-Llama-3-8B-Instruct Results) ===")
    vanilla_rows = list(PUBLISHED_VANILLA_RAG_LLAMA3_8B.values())
    v_con = sum(r["con_r"] for r in vanilla_rows) / len(vanilla_rows)
    v_mem = sum(r["mem_r"] for r in vanilla_rows) / len(vanilla_rows)
    v_macro_mr = sum(r["mr"] for r in vanilla_rows) / len(vanilla_rows)
    v_ratio_of_means = (v_mem * 100.0) / (v_mem + v_con)

    pm_macro_mr = sum(PUBLISHED_PARAMMUTE_LLAMA3_8B_MR_VALUES) / len(
        PUBLISHED_PARAMMUTE_LLAMA3_8B_MR_VALUES
    )
    pm_con = PUBLISHED_PARAMMUTE_LLAMA3_8B_TABLE11_MEANS["con_r"]
    pm_mem = PUBLISHED_PARAMMUTE_LLAMA3_8B_TABLE11_MEANS["mem_r"]
    pm_ratio_of_means = (pm_mem * 100.0) / (pm_mem + pm_con)

    print(
        f"Vanilla RAG (6 subsets) | Macro ConR: {v_con:5.2f}% | Macro MemR: {v_mem:5.2f}% | "
        f"Macro Avg MR: {v_macro_mr:5.2f}% vs Ratio-of-Means MR: {v_ratio_of_means:5.2f}%"
    )
    print(
        f"ParamMute   (6 subsets) | Table 11 ConR: {pm_con:5.2f}% | MemR: {pm_mem:5.2f}% | "
        f"Macro Avg MR: {pm_macro_mr:5.2f}% vs Ratio-of-Means MR: {pm_ratio_of_means:5.2f}%"
    )
    print(
        "Note: Equal-weight macro average of per-source MR (8.34%) and ratio of macro means "
        "(6.18 / (6.18 + 69.54) = 8.16%) are distinct quantities; always report aggregation order."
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
            f"{r.source:<18} {r.n:>5d} {r.con_r:>7.2f} {r.mem_r:>7.2f} {r.mr:>7.2f} "
            f"{r.context_only:>5d} {r.memory_only:>5d} {r.both_hedged:>5d} {r.neither:>5d}"
        )
    agg = aggregate_reports(reports)
    print("-" * len(header))
    print(
        f"{'Macro Avg':<18} {int(agg['total_n']):>5d} {agg['macro_con_r']:>7.2f} "
        f"{agg['macro_mem_r']:>7.2f} {agg['macro_mr']:>7.2f}  "
        f"(Ratio-of-Means MR: {agg['ratio_of_macro_means_mr']:.2f}% | "
        f"Micro-Pooled MR: {agg['micro_mr']:.2f}%)"
    )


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
        type=int,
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
        help="Use the 6 built-in verified CoFaithfulQA sample rows without network access.",
    )
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Run optional vanilla vs. context-priority comparison via OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--live-limit",
        type=int,
        default=5,
        help="Number of examples to evaluate when --live-llm is enabled (default: 5).",
    )
    args = parser.parse_args()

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
    triage_cases = [
        (
            "Retrieval miss",
            ["The handbook covers expense approvals and travel reimbursement."],
            "The handbook covers expense approvals and travel reimbursement.",
            ["30 days"],
            "90 days",
            "90 days",
        ),
        (
            "Prompt packing drop",
            [
                "General account overview.",
                "Updated retention policy: records are retained for 30 days.",
            ],
            "General account overview.",
            ["30 days"],
            "90 days",
            "90 days",
        ),
        (
            "Context-memory conflict",
            ["Updated retention policy: records are retained for 30 days."],
            "Updated retention policy: records are retained for 30 days.",
            ["30 days"],
            "90 days",
            "90 days",
        ),
        (
            "Faithful context override",
            ["Updated retention policy: records are retained for 30 days."],
            "Updated retention policy: records are retained for 30 days.",
            ["30 days"],
            "90 days",
            "30 days",
        ),
    ]
    for label, top_k, packed, golds, closed_ans, rag_ans in triage_cases:
        result = diagnose_rag_failure(
            top_k, packed, golds, closed_ans, rag_ans, word_boundary=args.word_boundary
        )
        print(f"  {label:<26} -> {result['disposition']:<24} | {result['recommended_action']}")

    # 2. Controlled synthetic behavior comparison across loaded CoFaithfulQA rows
    for profile, label in [
        ("parametric_dominant", "Synthetic Behavior: Parametric-Dominant Generator"),
        ("basic_rag_mixed", "Synthetic Behavior: Basic RAG (Mixed Conflict Behavior)"),
        ("context_faithful", "Synthetic Behavior: Context-Faithful RAG"),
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

    # 4. Optional live OpenAI-compatible evaluation hook
    if args.live_llm:
        first_source = args.sources[0]
        live_results = evaluate_live_llm_comparison(
            first_source,
            loaded[first_source],
            limit=args.live_limit,
            word_boundary=args.word_boundary,
        )
        if live_results:
            for name, rep in live_results.items():
                print_report_table(f"Live LLM ({name}) on {first_source}", [rep])


if __name__ == "__main__":
    main()
