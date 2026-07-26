"""
tests/unit/test_comment_synthesizer.py
─────────────────────────────────────────
Unit tests for app/agent/nodes/comment_synthesizer.py.

No mocking needed — the synthesizer is pure Python with no external
dependencies. Tests are therefore fast, hermetic, and exhaustive.

Test structure:
- TestDeduplicate                     — collision handling, confidence tiebreaking
- TestSuppressCrossCategoryDuplicates — the hybrid enforcement backstop (Step 2)
- TestSortByPriority                  — severity ordering, confidence as tiebreaker
- TestCapAtLimit                      — edge cases around the cap
- TestRunNode                         — full node orchestration via AgentState
- TestCrossCheckerDedup                — verifies the reasoning for *when* to dedup vs. not
"""

import pytest

from app.agent.nodes.comment_synthesizer import (
    MAX_COMMENTS_PER_PR,
    cap_at_limit,
    deduplicate,
    run,
    sort_by_priority,
    suppress_cross_category_duplicates,
)
from app.agent.state import ReviewFinding, initial_state


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def _finding(
    file_path: str = "src/api.py",
    line_number: int = 10,
    category: str = "security",
    severity: str = "warning",
    comment: str = "test comment",
    confidence: float = 0.8,
    source_node: str = "security_checker",
) -> ReviewFinding:
    return ReviewFinding(
        file_path=file_path,
        line_number=line_number,
        category=category,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        comment=comment,
        confidence=confidence,
        source_node=source_node,
    )


# ---------------------------------------------------------------------------
# Tests: deduplicate()
# ---------------------------------------------------------------------------

class TestDeduplicate:

    def test_empty_list_returns_empty(self):
        assert deduplicate([]) == []

    def test_single_finding_passes_through(self):
        f = _finding()
        assert deduplicate([f]) == [f]

    def test_no_duplicates_returns_all(self):
        findings = [
            _finding(line_number=1),
            _finding(line_number=2),
            _finding(line_number=3),
        ]
        assert len(deduplicate(findings)) == 3

    def test_exact_duplicate_keeps_one(self):
        f1 = _finding(line_number=10, category="security", confidence=0.8)
        f2 = _finding(line_number=10, category="security", confidence=0.8)
        result = deduplicate([f1, f2])
        assert len(result) == 1

    def test_keeps_higher_confidence_on_collision(self):
        low  = _finding(line_number=10, category="security", confidence=0.5, comment="low")
        high = _finding(line_number=10, category="security", confidence=0.9, comment="high")
        result = deduplicate([low, high])
        assert len(result) == 1
        assert result[0].comment == "high"

    def test_keeps_higher_confidence_regardless_of_input_order(self):
        """Input order must not determine the winner — confidence does."""
        high = _finding(line_number=10, category="security", confidence=0.9, comment="high")
        low  = _finding(line_number=10, category="security", confidence=0.5, comment="low")
        result = deduplicate([high, low])
        assert result[0].comment == "high"

    def test_same_line_different_category_both_survive(self):
        """
        A security finding and a bug finding on the same line are NOT
        duplicates — they flag different categories of issue.
        """
        security = _finding(line_number=42, category="security", comment="SQL injection")
        bug      = _finding(line_number=42, category="bug",      comment="null check missing")
        result = deduplicate([security, bug])
        assert len(result) == 2

    def test_same_line_same_category_different_files_both_survive(self):
        """dedup key includes file_path — same line in different files is not a duplicate."""
        f1 = _finding(file_path="src/a.py", line_number=10, category="security")
        f2 = _finding(file_path="src/b.py", line_number=10, category="security")
        result = deduplicate([f1, f2])
        assert len(result) == 2

    def test_three_way_collision_keeps_highest_confidence(self):
        f1 = _finding(line_number=10, category="security", confidence=0.5, comment="f1")
        f2 = _finding(line_number=10, category="security", confidence=0.95, comment="f2")
        f3 = _finding(line_number=10, category="security", confidence=0.7, comment="f3")
        result = deduplicate([f1, f2, f3])
        assert len(result) == 1
        assert result[0].comment == "f2"

    def test_confidence_tie_keeps_first_encountered(self):
        """When confidence is equal, input order determines the winner (stable)."""
        f1 = _finding(line_number=10, category="security", confidence=0.8, comment="first")
        f2 = _finding(line_number=10, category="security", confidence=0.8, comment="second")
        result = deduplicate([f1, f2])
        assert result[0].comment == "first"


# ---------------------------------------------------------------------------
# Tests: suppress_cross_category_duplicates()
# ---------------------------------------------------------------------------

class TestSuppressCrossCategoryDuplicates:

    def test_empty_and_single_pass_through(self):
        assert suppress_cross_category_duplicates([]) == []
        f = _finding()
        assert suppress_cross_category_duplicates([f]) == [f]

    def test_real_leaked_duplicate_is_suppressed(self):
        """
        Regression test for a duplicate actually observed during eval tuning:
        security_checker correctly caught a hardcoded Stripe secret; despite
        an explicit "do not report hardcoded secrets" instruction,
        style_checker re-flagged the same line, worded differently. Only the
        security finding should survive.
        """
        security = _finding(
            file_path="src/integrations/stripe.py", line_number=3,
            category="security", severity="critical", confidence=0.9,
            comment=(
                "Hardcoded secret: Stripe secret key is hardcoded in the "
                "source code. This exposes sensitive credentials if the code "
                "is committed to version control. Use environment variables "
                "or a secrets manager instead."
            ),
        )
        style_dupe = _finding(
            file_path="src/integrations/stripe.py", line_number=3,
            category="style", severity="suggestion", confidence=0.5,
            comment=(
                "Hardcoded API keys should be loaded from environment "
                "variables or a secrets manager, not defined as constants "
                "in source code."
            ),
        )

        result = suppress_cross_category_duplicates([security, style_dupe])

        assert result == [security]

    def test_second_real_leaked_duplicate_is_suppressed(self):
        """
        Regression test for a second real duplicate observed in a later eval
        run: bug_detector correctly flagged a missing null check; style_checker
        independently restated the same AttributeError risk in different
        words. This pair originally scored 0.259 on the similarity metric —
        below the initial 0.3 threshold — which is why the threshold was
        tightened to 0.25 (see CROSS_CATEGORY_SIMILARITY_THRESHOLD).
        """
        bug = _finding(
            file_path="src/auth.py", line_number=8,
            category="bug", severity="warning", confidence=0.75,
            comment=(
                "Potential AttributeError: 'profile' is not checked for None "
                "before accessing 'profile.role'. If db.find_profile returns "
                "None, this will raise an AttributeError."
            ),
        )
        style_dupe = _finding(
            file_path="src/auth.py", line_number=7,
            category="style", severity="suggestion", confidence=0.5,
            comment=(
                "Potential AttributeError if `profile` is None. While not a "
                "security bug, the lack of a null check for `profile` before "
                "accessing `.role` makes the function fragile and "
                "inconsistent with the explicit `user is None` check above. "
                "Consider adding a check or using "
                "`getattr(profile, 'role', 'anonymous')`."
            ),
        )

        result = suppress_cross_category_duplicates([bug, style_dupe])

        assert result == [bug]

    def test_real_eval_null_check_duplicate_is_suppressed(self):
        """
        Regression test for a false positive observed in the 2026-07-26 eval
        run (sample missing_null_check): bug_detector and style_checker each
        independently flagged the same missing-null-check AttributeError risk,
        but on the *actual LLM-generated wording* (not a hand-authored
        fixture) they scored 0.217 on the similarity metric — just under the
        old 0.25 threshold — so both survived and eval precision took a hit.
        This is why the threshold was lowered to 0.20; see
        CROSS_CATEGORY_SIMILARITY_THRESHOLD's docstring for the full
        before/after score comparison.
        """
        bug = _finding(
            file_path="src/auth.py", line_number=8,
            category="bug", severity="warning", confidence=0.75,
            comment=(
                "Potential AttributeError: If db.find_profile(user_id) returns "
                "None (e.g., user exists but has no profile), accessing "
                "profile.role will raise an AttributeError. The code only "
                "checks if user is None, not if profile is None."
            ),
        )
        style_dupe = _finding(
            file_path="src/auth.py", line_number=7,
            category="style", severity="suggestion", confidence=0.5,
            comment=(
                "Potential AttributeError if profile is None; consider adding "
                "a null check or default value for profile.role to improve "
                "robustness and readability."
            ),
        )

        result = suppress_cross_category_duplicates([bug, style_dupe])

        assert result == [bug]

    def test_genuinely_distinct_findings_on_nearby_lines_both_survive(self):
        """
        Different categories, same file, lines within tolerance, but about
        unrelated concerns — must NOT be merged just because they're close
        together (e.g. a security finding on the vulnerable line and an SRP
        suggestion about the surrounding function).
        """
        security = _finding(
            file_path="src/api/routes.py", line_number=6, category="security",
            comment=(
                "SQL injection risk: user input 'user_id' is directly "
                "interpolated into the SQL query string using an f-string. "
                "Use parameterized queries to prevent injection attacks."
            ),
        )
        style = _finding(
            file_path="src/api/routes.py", line_number=4, category="style",
            comment=(
                "The function `get_user` performs both query construction "
                "and database execution. Consider extracting the database "
                "logic into a separate service layer to adhere to the "
                "Single Responsibility Principle."
            ),
        )

        result = suppress_cross_category_duplicates([security, style])

        assert len(result) == 2

    def test_same_category_near_duplicates_are_not_touched(self):
        """
        This function only suppresses CROSS-category collisions. Two style
        findings that happen to say similar things stay out of scope here —
        that's deduplicate()'s (exact-key) job, not this heuristic one.
        """
        f1 = _finding(
            file_path="src/x.py", line_number=1, category="style",
            comment="Missing docstring for public function process_items.",
        )
        f2 = _finding(
            file_path="src/x.py", line_number=2, category="style",
            comment="Missing docstring for public function transform.",
        )

        result = suppress_cross_category_duplicates([f1, f2])

        assert len(result) == 2

    def test_different_files_never_merge(self):
        a = _finding(
            file_path="src/a.py", line_number=3, category="security",
            comment="Hardcoded secret key exposed in source code, use env vars.",
        )
        b = _finding(
            file_path="src/b.py", line_number=3, category="style",
            comment="Hardcoded secret key exposed in source code, use env vars.",
        )

        result = suppress_cross_category_duplicates([a, b])

        assert len(result) == 2

    def test_lines_outside_tolerance_never_merge(self):
        a = _finding(
            file_path="src/a.py", line_number=1, category="security",
            comment="Hardcoded secret key exposed in source code, use env vars.",
        )
        b = _finding(
            file_path="src/a.py", line_number=50, category="style",
            comment="Hardcoded secret key exposed in source code, use env vars.",
        )

        result = suppress_cross_category_duplicates([a, b])

        assert len(result) == 2

    def test_security_wins_over_bug_and_style_regardless_of_confidence(self):
        """
        Category authority (security > bug > style) decides the winner, not
        raw confidence — a mislabeled duplicate with a higher confidence score
        must not beat the correctly-categorized original.
        """
        security = _finding(
            line_number=10, category="security", confidence=0.6, comment="A shared secret token is hardcoded here in the config",
        )
        bug = _finding(
            line_number=10, category="bug", confidence=0.95, comment="A shared secret token is hardcoded here in the config",
        )
        style = _finding(
            line_number=10, category="style", confidence=0.95, comment="A shared secret token is hardcoded here in the config",
        )

        result = suppress_cross_category_duplicates([style, bug, security])

        assert len(result) == 1
        assert result[0].category == "security"

    def test_bug_wins_over_style(self):
        bug = _finding(
            line_number=3, category="bug", confidence=0.75,
            comment="Off-by-one error: range(len(items) - 1) skips the last element of the list",
        )
        style = _finding(
            line_number=3, category="style", confidence=0.5,
            comment="Off-by-one error: range(len(items) - 1) skips the last element of the list",
        )

        result = suppress_cross_category_duplicates([style, bug])

        assert len(result) == 1
        assert result[0].category == "bug"

    def test_transitive_cluster_collapses_to_one_survivor(self):
        """
        A~B and B~C but A and C aren't directly similar enough (phrasing
        drift across three independent model calls) — all three must still
        collapse into a single survivor via the union-find transitive closure.
        """
        shared_vocab_ab = "hardcoded api secret key stored directly in source"
        shared_vocab_bc = "api secret key credential embedded plaintext config"

        a = _finding(line_number=5, category="security", confidence=0.9, comment=shared_vocab_ab)
        b = _finding(
            line_number=5, category="bug", confidence=0.7,
            comment=f"{shared_vocab_ab} {shared_vocab_bc}",
        )
        c = _finding(line_number=5, category="style", confidence=0.5, comment=shared_vocab_bc)

        result = suppress_cross_category_duplicates([a, b, c])

        assert len(result) == 1
        assert result[0].category == "security"

    def test_result_order_independent_of_input_order(self):
        security = _finding(
            file_path="src/integrations/stripe.py", line_number=3,
            category="security", confidence=0.9,
            comment=(
                "Hardcoded secret: Stripe secret key is hardcoded in the "
                "source code. This exposes sensitive credentials if the code "
                "is committed to version control. Use environment variables "
                "or a secrets manager instead."
            ),
        )
        style_dupe = _finding(
            file_path="src/integrations/stripe.py", line_number=3,
            category="style", confidence=0.5,
            comment=(
                "Hardcoded API keys should be loaded from environment "
                "variables or a secrets manager, not defined as constants "
                "in source code."
            ),
        )

        forward = suppress_cross_category_duplicates([security, style_dupe])
        backward = suppress_cross_category_duplicates([style_dupe, security])

        assert forward == [security]
        assert backward == [security]


# ---------------------------------------------------------------------------
# Tests: sort_by_priority()
# ---------------------------------------------------------------------------

class TestSortByPriority:

    def test_empty_list_returns_empty(self):
        assert sort_by_priority([]) == []

    def test_critical_before_warning_before_suggestion(self):
        suggestion = _finding(severity="suggestion")
        warning    = _finding(severity="warning")
        critical   = _finding(severity="critical")
        result = sort_by_priority([suggestion, warning, critical])
        assert [f.severity for f in result] == ["critical", "warning", "suggestion"]

    def test_confidence_tiebreaker_within_same_severity(self):
        """Higher confidence ranks before lower confidence at the same severity."""
        low  = _finding(severity="warning", confidence=0.5, comment="low")
        high = _finding(severity="warning", confidence=0.9, comment="high")
        result = sort_by_priority([low, high])
        assert result[0].comment == "high"

    def test_severity_beats_confidence_across_tiers(self):
        """A low-confidence critical outranks a high-confidence warning."""
        low_conf_critical  = _finding(severity="critical",   confidence=0.1, comment="crit")
        high_conf_warning  = _finding(severity="warning",    confidence=0.99, comment="warn")
        result = sort_by_priority([high_conf_warning, low_conf_critical])
        assert result[0].comment == "crit"

    def test_sort_is_stable_for_equal_keys(self):
        """Equal severity and confidence — original order preserved."""
        f1 = _finding(severity="warning", confidence=0.8, comment="first")
        f2 = _finding(severity="warning", confidence=0.8, comment="second")
        result = sort_by_priority([f1, f2])
        assert result[0].comment == "first"

    def test_all_three_categories_mixed(self):
        findings = [
            _finding(severity="suggestion", confidence=0.9, category="style"),
            _finding(severity="critical",   confidence=0.6, category="security"),
            _finding(severity="warning",    confidence=0.8, category="bug"),
            _finding(severity="critical",   confidence=0.9, category="security"),
            _finding(severity="warning",    confidence=0.5, category="style"),
        ]
        result = sort_by_priority(findings)
        severities = [f.severity for f in result]
        # All criticals must come before all warnings, which come before suggestions
        assert severities.index("warning") > severities.index("critical")
        assert severities.index("suggestion") > severities.index("warning")

    def test_does_not_mutate_input_list(self):
        findings = [
            _finding(severity="suggestion"),
            _finding(severity="critical"),
        ]
        original_order = [f.severity for f in findings]
        sort_by_priority(findings)
        assert [f.severity for f in findings] == original_order


# ---------------------------------------------------------------------------
# Tests: cap_at_limit()
# ---------------------------------------------------------------------------

class TestCapAtLimit:

    def test_empty_list_returns_empty(self):
        assert cap_at_limit([], limit=15) == []

    def test_fewer_than_limit_returns_all(self):
        findings = [_finding() for _ in range(5)]
        assert cap_at_limit(findings, limit=15) == findings

    def test_exact_limit_returns_all(self):
        findings = [_finding() for _ in range(15)]
        assert cap_at_limit(findings, limit=15) == findings

    def test_exceeds_limit_truncates_to_limit(self):
        findings = [_finding(comment=str(i)) for i in range(30)]
        result = cap_at_limit(findings, limit=15)
        assert len(result) == 15

    def test_truncates_from_the_end(self):
        """First `limit` items are kept — list must be sorted by priority before capping."""
        findings = [_finding(comment=str(i)) for i in range(20)]
        result = cap_at_limit(findings, limit=5)
        assert [f.comment for f in result] == ["0", "1", "2", "3", "4"]

    def test_zero_limit_returns_empty(self):
        findings = [_finding() for _ in range(10)]
        assert cap_at_limit(findings, limit=0) == []

    def test_negative_limit_raises(self):
        with pytest.raises(ValueError, match="limit must be >= 0"):
            cap_at_limit([_finding()], limit=-1)


# ---------------------------------------------------------------------------
# Tests: run() — full node orchestration
# ---------------------------------------------------------------------------

class TestRunNode:

    def test_returns_empty_when_all_input_lists_empty(self):
        state = initial_state(raw_diff="", repo_full_name="a/b", pr_number=1, head_sha="x")
        result = run(state)
        assert result["final_comments"] == []

    def test_merges_findings_from_all_three_nodes(self):
        """
        Three genuinely unrelated issues (distinct topics, not just distinct
        line numbers) — cross-category dedup must not merge them just because
        they came from three different checkers.
        """
        state = initial_state(raw_diff="", repo_full_name="a/b", pr_number=1, head_sha="x")
        state["security_findings"] = [
            _finding(category="security", line_number=1, comment="SQL injection via f-string")
        ]
        state["bug_findings"] = [
            _finding(category="bug", line_number=2, comment="Off-by-one in range(len(items) - 1)")
        ]
        state["style_findings"] = [
            _finding(category="style", line_number=3, comment="Naming inconsistency: camelCase mixed with snake_case")
        ]

        result = run(state)
        assert len(result["final_comments"]) == 3

    def test_output_is_sorted_critical_first(self):
        state = initial_state(raw_diff="", repo_full_name="a/b", pr_number=1, head_sha="x")
        state["security_findings"] = [
            _finding(severity="suggestion", line_number=1, comment="s"),
            _finding(severity="critical",   line_number=2, comment="c"),
        ]
        state["bug_findings"]   = []
        state["style_findings"] = []

        result = run(state)
        assert result["final_comments"][0].severity == "critical"

    def test_deduplication_runs_before_cap(self):
        """
        If 20 findings exist but 10 are duplicates, the cap should see 10
        unique findings, not 20 — dedup must happen before cap.
        """
        state = initial_state(raw_diff="", repo_full_name="a/b", pr_number=1, head_sha="x")

        # 16 unique findings + 4 duplicates of line 1, category security
        unique = [_finding(line_number=i, category="security") for i in range(2, 18)]
        duplicates = [
            _finding(line_number=1, category="security", confidence=0.9, comment="winner"),
            _finding(line_number=1, category="security", confidence=0.5, comment="loser_a"),
            _finding(line_number=1, category="security", confidence=0.4, comment="loser_b"),
            _finding(line_number=1, category="security", confidence=0.3, comment="loser_c"),
        ]
        state["security_findings"] = unique + duplicates
        state["bug_findings"]      = []
        state["style_findings"]    = []

        result = run(state)
        # 16 unique + 1 winner from dedup = 17, then capped at 15
        assert len(result["final_comments"]) == 15

        # The winner from the dedup collision must be in the output
        comments = [f.comment for f in result["final_comments"]]
        assert "winner" in comments
        assert "loser_a" not in comments

    def test_cap_applied_at_max_comments_per_pr(self):
        state = initial_state(raw_diff="", repo_full_name="a/b", pr_number=1, head_sha="x")
        # 30 unique findings (no duplicates)
        state["security_findings"] = [
            _finding(line_number=i, category="security") for i in range(30)
        ]
        state["bug_findings"]   = []
        state["style_findings"] = []

        result = run(state)
        assert len(result["final_comments"]) == MAX_COMMENTS_PER_PR

    def test_cross_checker_dedup_same_category_same_line(self):
        """
        SecurityChecker and BugDetector both flag a security issue on the
        same line — only the higher-confidence one should survive.
        """
        state = initial_state(raw_diff="", repo_full_name="a/b", pr_number=1, head_sha="x")
        state["security_findings"] = [
            _finding(line_number=42, category="security", confidence=0.9, comment="from_security")
        ]
        state["bug_findings"] = [
            _finding(line_number=42, category="security", confidence=0.6, comment="from_bug")
        ]
        state["style_findings"] = []

        result = run(state)
        assert len(result["final_comments"]) == 1
        assert result["final_comments"][0].comment == "from_security"

    def test_cross_checker_different_category_same_line_both_survive(self):
        """
        SecurityChecker flags SQL injection (security) on line 42.
        BugDetector flags a logic error (bug) on the same line.
        Different categories — both are real issues and both must survive.
        """
        state = initial_state(raw_diff="", repo_full_name="a/b", pr_number=1, head_sha="x")
        state["security_findings"] = [
            _finding(line_number=42, category="security", comment="SQL injection")
        ]
        state["bug_findings"] = [
            _finding(line_number=42, category="bug", comment="null check missing")
        ]
        state["style_findings"] = []

        result = run(state)
        assert len(result["final_comments"]) == 2

    def test_run_never_raises(self):
        """Fuzz-style: no input state should cause an exception."""
        bad_states = [
            initial_state(raw_diff="", repo_full_name="a/b", pr_number=1, head_sha="x"),
        ]
        for state in bad_states:
            try:
                result = run(state)
                assert "final_comments" in result
            except Exception as exc:
                pytest.fail(f"run() raised {type(exc).__name__}: {exc}")

    def test_final_comments_are_reviewfinding_instances(self):
        state = initial_state(raw_diff="", repo_full_name="a/b", pr_number=1, head_sha="x")
        state["security_findings"] = [_finding()]
        state["bug_findings"]      = []
        state["style_findings"]    = []

        result = run(state)
        for f in result["final_comments"]:
            assert isinstance(f, ReviewFinding)

    def test_style_checker_lower_confidence_ranked_below_security(self):
        """
        Verifies that the cross-checker confidence calibration from
        style_checker.py (critical=0.7) ranks below security_checker.py's
        critical (confidence=0.9) when both are present.
        Sort key is (severity_rank, -confidence), so same severity tier
        ranks by confidence descending.
        """
        state = initial_state(raw_diff="", repo_full_name="a/b", pr_number=1, head_sha="x")
        state["security_findings"] = [
            _finding(severity="critical", confidence=0.9,
                     line_number=1, category="security", comment="security_crit")
        ]
        state["bug_findings"] = []
        state["style_findings"] = [
            _finding(severity="critical", confidence=0.7,
                     line_number=2, category="style", comment="style_crit")
        ]

        result = run(state)
        assert result["final_comments"][0].comment == "security_crit"
        assert result["final_comments"][1].comment == "style_crit"
