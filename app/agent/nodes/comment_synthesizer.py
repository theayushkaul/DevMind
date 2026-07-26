"""
app/agent/nodes/comment_synthesizer.py
─────────────────────────────────────────
The CommentSynthesizerNode: the last processing step before GitHubPosterNode.

Reads:  state["security_findings"]  (from SecurityCheckerNode)
        state["bug_findings"]       (from LogicBugDetectorNode)
        state["style_findings"]     (from StyleCheckerNode)
Writes: state["final_comments"]
        state["error"]              (on failure, without raising)

No LLM call — pure Python logic, per the project plan. This node's job is
entirely mechanical: merge three lists, remove true duplicates, prioritize,
and cap. That mechanical nature is exactly why it's NOT an LLM node — this
kind of deterministic list processing is something plain Python does more
reliably, more cheaply, and more testably than an LLM call ever would.

Pipeline position:
    [SecurityCheckerNode]  ─┐
    [LogicBugDetectorNode] ─┼──► [CommentSynthesizerNode] ──► [GitHubPosterNode]
    [StyleCheckerNode]     ─┘

Four responsibilities, applied in this order:

1. DEDUPLICATE (exact) — "overlapping comments on the same line" (project
   plan, Section 5). We interpret "overlapping" as same file_path +
   line_number + category (ReviewFinding.dedup_key). Two checkers can
   legitimately flag DIFFERENT issues on the same line (e.g. SecurityChecker
   flags a SQL injection on line 42 while BugDetector flags a missing null
   check on the same line) — those are not duplicates and both should
   survive. But if SecurityChecker and BugDetector both happen to flag the
   SAME category of issue on the same line (rare, but possible when two
   prompts overlap in scope), that genuinely is the same finding seen twice,
   and only the higher-confidence version should be kept.

2. SUPPRESS CROSS-CATEGORY NEAR-DUPLICATES — the step above only catches
   EXACT collisions (same category). It deliberately leaves cross-category
   overlaps alone, on the assumption that each checker stays in its lane.
   Each checker's system prompt is told what NOT to report (e.g.
   style_checker is told not to re-report security findings) — but that's a
   request, not a guarantee: a non-reasoning model doesn't reliably honor
   negative instructions buried in a checklist, and this WAS observed to leak
   in practice during eval tuning (style_checker re-flagging an
   already-caught hardcoded secret, worded differently, despite an explicit
   "do not report hardcoded secrets" instruction). This step is the
   deterministic backstop: it does not trust the prompts to have worked and
   independently checks whether two findings from DIFFERENT categories, close
   together in the same file, are — in substance — the same underlying issue.
   Together, the prompt instructions and this step form a hybrid: prompting
   reduces how often the model produces the duplicate in the first place;
   this step guarantees that any duplicate that gets through never reaches
   the PR regardless of prompt compliance. See
   suppress_cross_category_duplicates() below for the matching heuristic.

3. PRIORITIZE — sort by severity (critical > warning > suggestion) per the
   project plan, with confidence as the tiebreaker within a severity tier.
   This ordering matters because of the cap below: when there are more than
   15 findings, we want the cap to discard the WEAKEST ones, not an
   arbitrary slice. Confidence as a secondary sort key is also why the
   per-checker confidence calibration in security_checker.py / bug_detector.py
   / style_checker.py exists — see style_checker.py's module docstring for
   why a "critical" style finding is calibrated below a "critical" security
   finding. That calibration is invisible until this node sorts by it.

4. CAP — hard limit of MAX_COMMENTS_PER_PR (15, matching the project plan's
   env var default). Applied AFTER dedup and sort, so it always drops the
   least valuable findings, never an arbitrary subset.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Set

from app.agent.state import AgentState, ReviewFinding

logger = logging.getLogger(__name__)

NODE_LABEL = "CommentSynthesizerNode"

# Matches the project plan's MAX_COMMENTS_PER_PR env var default (Section 12).
MAX_COMMENTS_PER_PR: int = 15


# ---------------------------------------------------------------------------
# Public node entry point
# ---------------------------------------------------------------------------

def run(state: AgentState) -> AgentState:
    """
    LangGraph node entry point for the comment synthesizer.

    Merges security_findings + bug_findings + style_findings, deduplicates,
    sorts by priority, and caps the result. Never raises — if all three
    input lists are empty or missing, this simply produces an empty
    final_comments list rather than treating that as an error (an empty
    review is a valid, if uneventful, outcome).
    """
    security_findings: List[ReviewFinding] = state.get("security_findings", [])
    bug_findings: List[ReviewFinding] = state.get("bug_findings", [])
    style_findings: List[ReviewFinding] = state.get("style_findings", [])

    all_findings = [*security_findings, *bug_findings, *style_findings]

    if not all_findings:
        logger.info("%s: no findings from any checker, nothing to synthesize", NODE_LABEL)
        return {"final_comments": []}  # type: ignore[return-value]

    deduped = deduplicate(all_findings)
    cross_deduped = suppress_cross_category_duplicates(deduped)
    prioritized = sort_by_priority(cross_deduped)
    capped = cap_at_limit(prioritized, limit=MAX_COMMENTS_PER_PR)

    logger.info(
        "%s: merged %d raw findings (security=%d, bug=%d, style=%d) -> "
        "%d after exact dedup -> %d after cross-category dedup -> %d after cap",
        NODE_LABEL, len(all_findings),
        len(security_findings), len(bug_findings), len(style_findings),
        len(deduped), len(cross_deduped), len(capped),
    )

    return {"final_comments": capped}  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Step 1: Deduplication
# ---------------------------------------------------------------------------

def deduplicate(findings: List[ReviewFinding]) -> List[ReviewFinding]:
    """
    Remove true duplicates — findings that collide on
    ReviewFinding.dedup_key (file_path + line_number + category).

    When two findings collide, the higher-confidence one is kept. If
    confidence is tied, the first one encountered wins (stable behaviour —
    input order is security, then bug, then style, so ties favour whichever
    checker ran first; this is an arbitrary but deterministic tiebreak,
    which is what matters for reproducible output).

    This does NOT deduplicate across categories: a security finding and a
    bug finding on the same line are, by default, different issues (they
    came from checkers looking for different things) and both survive here.
    Cross-category collisions that turn out to be the SAME underlying issue
    are handled separately by suppress_cross_category_duplicates() below —
    kept as a distinct step because it's a heuristic similarity match, not an
    exact key collision, and deserves its own scrutiny/tests.
    """
    best_by_key: Dict[str, ReviewFinding] = {}

    for finding in findings:
        key = finding.dedup_key
        existing = best_by_key.get(key)

        if existing is None or finding.confidence > existing.confidence:
            best_by_key[key] = finding

    # Dict preserves insertion order in Python 3.7+, but insertion order
    # here reflects "first time this key was seen," not necessarily the
    # winning finding's original position. That's fine — sort_by_priority()
    # imposes the real ordering next; dedup's job is only to pick winners.
    return list(best_by_key.values())


# ---------------------------------------------------------------------------
# Step 2: Cross-category near-duplicate suppression
# ---------------------------------------------------------------------------

# A cross-category pair is only compared when their lines are this close.
# Matches the eval harness's own line-match tolerance (tests/eval/run_evals.py)
# so "same issue" means the same thing on both sides of the pipeline.
CROSS_CATEGORY_LINE_TOLERANCE: int = 3

# Jaccard similarity (on normalized comment tokens) above which two
# differently-categorized findings are treated as the same underlying issue.
# Calibrated against real cross-category pairs collected across eval runs:
# genuinely distinct findings on nearby lines score in the 0.03-0.16 range
# (e.g. a SQL injection finding on line 6 vs. a same-file SRP suggestion
# about the surrounding function scored 0.033; a JWT-bypass security finding
# vs. a style finding about extracting its options dict scored ~0.16), while
# real duplicates — same issue restated by a different checker — score
# 0.22-0.30 (e.g. bug_detector's "profile is not checked for None" vs.
# style_checker independently reporting the exact same AttributeError risk
# scored 0.217 on real eval-generated text, even though hand-authored test
# fixtures for the same scenario scored higher at 0.259). That eval-observed
# 0.217 case was originally missed at the old 0.25 threshold (it survived as
# an uncaught duplicate, hurting eval precision) — 0.20 was chosen to catch
# it while keeping over 15 points of margin above the highest genuinely-
# distinct score observed (0.16). See
# test_comment_synthesizer.py::TestSuppressCrossCategoryDuplicates for the
# worked examples this was tuned against.
CROSS_CATEGORY_SIMILARITY_THRESHOLD: float = 0.20

# When a cluster of cross-category near-duplicates collapses to one survivor,
# this is the authoritative category for that issue — not just "whichever has
# higher confidence" (a mislabeled category with an inflated confidence score
# would otherwise win). security_checker and bug_detector should always win
# over style_checker for the same underlying issue.
_CATEGORY_PRIORITY: Dict[str, int] = {"security": 0, "bug": 1, "style": 2, "performance": 3}

# Jaccard on very short comments is unreliable in both directions, but
# especially prone to false positives: two unrelated terse comments only need
# ONE shared generic word (e.g. both happen to say "...issue") to clear the
# similarity threshold, since the union is tiny. Real checker output is
# always a full explanatory sentence (every real comment captured during eval
# tuning had 10+ significant tokens on each side) — below this floor there
# isn't enough signal to trust the heuristic either way, so such pairs are
# treated as NOT a match rather than risk conflating unrelated short findings.
_MIN_SIGNIFICANT_TOKENS = 5

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")

# Generic English function words plus generic code-review filler ("consider",
# "use", "code") that carry no topical signal — stripping them so similarity
# is driven by the content words (identifiers, domain terms) that actually
# distinguish one finding's subject from another's.
_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "for", "and", "or", "but", "if", "this", "that",
    "these", "those", "it", "its", "as", "by", "with", "from", "into",
    "not", "no", "than", "then", "so", "such", "also", "can", "could",
    "may", "might", "should", "would", "will", "at", "which", "who",
    "consider", "use", "using", "used", "instead", "code",
})


def _significant_tokens(comment: str) -> Set[str]:
    """
    Normalize a comment into the set of tokens that carry topical meaning.

    Keeps underscores (not just letters/digits) so identifier names like
    `verify_signature` or `customer_id` survive intact — those are often the
    single most discriminative signal that two comments are about the same
    piece of code, more so than the surrounding English prose.
    """
    tokens = (t.lower() for t in _TOKEN_PATTERN.findall(comment))
    return {t for t in tokens if len(t) > 2 and t not in _STOPWORDS}


def _jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union else 0.0


def _is_cross_category_duplicate(a: ReviewFinding, b: ReviewFinding) -> bool:
    """True if `a` and `b` are different-category findings for the same issue."""
    if a.category == b.category:
        return False
    if a.file_path != b.file_path:
        return False
    if abs(a.line_number - b.line_number) > CROSS_CATEGORY_LINE_TOLERANCE:
        return False
    tokens_a = _significant_tokens(a.comment)
    tokens_b = _significant_tokens(b.comment)
    if len(tokens_a) < _MIN_SIGNIFICANT_TOKENS or len(tokens_b) < _MIN_SIGNIFICANT_TOKENS:
        return False
    similarity = _jaccard_similarity(tokens_a, tokens_b)
    return similarity >= CROSS_CATEGORY_SIMILARITY_THRESHOLD


def suppress_cross_category_duplicates(findings: List[ReviewFinding]) -> List[ReviewFinding]:
    """
    Collapse findings from different categories that describe the same
    underlying issue, keeping only the one from the most authoritative
    checker for that issue (security > bug > style > performance).

    Findings are clustered via union-find rather than compared purely
    pairwise, so the "same issue" relation applies transitively: if A and B
    are judged the same issue, and B and C are too, all three collapse into
    one surviving finding even if A and C weren't directly similar enough on
    their own (phrasing drift between three independent model calls can do
    that) — this keeps the result independent of comparison order, which is
    what "hybrid, not prompt-only, enforcement" requires: a guarantee, not a
    best-effort pass.
    """
    n = len(findings)
    if n <= 1:
        return list(findings)

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            if _is_cross_category_duplicate(findings[i], findings[j]):
                union(i, j)

    clusters: Dict[int, List[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)

    suppressed_count = 0
    survivors: List[ReviewFinding] = []
    for indices in clusters.values():
        if len(indices) == 1:
            survivors.append(findings[indices[0]])
            continue
        winner = min(
            indices,
            key=lambda i: (_CATEGORY_PRIORITY.get(findings[i].category, 99), -findings[i].confidence),
        )
        survivors.append(findings[winner])
        suppressed_count += len(indices) - 1

        # Logged per-cluster (not just a total count) so a suppressed finding
        # that turns out to be a genuinely distinct issue — as happened for
        # two samples in the 2026-07-26 eval run, where only the survivor
        # count was visible and the suppressed comment text couldn't be
        # inspected after the fact — can be diagnosed from logs alone.
        for i in indices:
            if i == winner:
                continue
            loser = findings[i]
            logger.info(
                "%s: suppressed %s:%d [%s] %r as duplicate of %s:%d [%s] %r",
                NODE_LABEL,
                loser.file_path, loser.line_number, loser.category, loser.comment[:120],
                findings[winner].file_path, findings[winner].line_number,
                findings[winner].category, findings[winner].comment[:120],
            )

    if suppressed_count:
        logger.info(
            "%s: suppressed %d cross-category near-duplicate finding(s) total",
            NODE_LABEL, suppressed_count,
        )

    return survivors


# ---------------------------------------------------------------------------
# Step 3: Prioritization
# ---------------------------------------------------------------------------

def sort_by_priority(findings: List[ReviewFinding]) -> List[ReviewFinding]:
    """
    Sort findings by severity (critical first), then by confidence
    descending within the same severity tier.

    Uses ReviewFinding.severity_rank (lower = higher priority: critical=0,
    warning=1, suggestion=2) so this stays in sync with that property's
    definition rather than re-encoding the severity ordering here.

    Stable sort (Python's sort always is) means findings that are equal on
    both keys retain their relative input order — deterministic output for
    identical input, which matters for testing and for not having review
    comments shuffle randomly between runs on an unchanged diff.
    """
    return sorted(
        findings,
        key=lambda f: (f.severity_rank, -f.confidence),
    )


# ---------------------------------------------------------------------------
# Step 4: Capping
# ---------------------------------------------------------------------------

def cap_at_limit(findings: List[ReviewFinding], limit: int) -> List[ReviewFinding]:
    """
    Truncate to at most `limit` findings.

    Assumes `findings` is already sorted by priority (sort_by_priority) —
    this function just takes the first `limit` items. Kept as a separate
    function (rather than inlined as findings[:limit] in run()) so the
    "what gets dropped and why" decision is named and independently testable.
    """
    if limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    return findings[:limit]
