"""Comprehensive tests for the Wordle solver bot."""

import pytest
import numpy as np

from game import Wordle, compute_feedback
from solver import (
    Solver,
    pattern_to_int,
    int_to_pattern,
    _compute_pattern_matrix,
    FIRST_GUESS,
    N_PATTERNS,
)
from words import ANSWERS, VALID_GUESSES


# ── compute_feedback ──────────────────────────────────────────────────


class TestComputeFeedback:
    def test_all_green(self):
        assert compute_feedback("hello", "hello") == (2, 2, 2, 2, 2)

    def test_all_gray(self):
        assert compute_feedback("brick", "found") == (0, 0, 0, 0, 0)

    def test_all_yellow(self):
        assert compute_feedback("abcde", "edbca") == (1, 1, 1, 1, 1)

    def test_mixed(self):
        # s=gray, t=gray, a=green (pos2 matches), r=yellow, e=green
        assert compute_feedback("stare", "crane") == (0, 0, 2, 1, 2)

    def test_green_and_yellow(self):
        assert compute_feedback("crane", "crate") == (2, 2, 2, 0, 2)

    def test_duplicate_letter_one_green(self):
        # Guess "speed", answer "creep": s=gray, p=yellow, e=green(pos2 e==e), e=green(pos3 e==e), d=gray
        result = compute_feedback("speed", "creep")
        assert result == (0, 1, 2, 2, 0)

    def test_duplicate_letter_one_in_word(self):
        # Guess "spell", answer "cream": s=gray, p=gray, e=green(pos2 e==e), l=gray, l=gray
        result = compute_feedback("spell", "cream")
        assert result == (0, 0, 2, 0, 0)

    def test_duplicate_guess_single_answer(self):
        # Guess "llama", answer "clock": first l=gray, second l=yellow, rest gray
        # l is at position 1 in "clock", guess has l at 0 and 1
        # Position 0: l, answer[0]=c, not green. l in remaining [c,l,o,c,k] -> yellow
        # Position 1: l, answer[1]=l, green!
        # Actually let me recompute: guess=llama, answer=clock
        # Green pass: pos1 l==l -> green. answer_chars = [c, None, o, c, k]
        # Yellow pass: pos0 l not in [c, None, o, c, k] -> gray
        result = compute_feedback("llama", "clock")
        assert result == (0, 2, 0, 0, 0)

    def test_duplicate_both_green_and_yellow(self):
        # Guess "teeth", answer "sheet"
        # Green: pos0 t!=s, pos1 e==h? no, pos2 e==e yes, pos3 t==e? no, pos4 h==t? no
        # Actually: t,e,e,t,h vs s,h,e,e,t
        # Green: pos2 e==e -> green. answer_chars=[s,h,None,e,t]
        # Yellow: pos0 t in [s,h,None,e,t]? yes -> yellow. answer_chars=[s,h,None,e,None]
        # Yellow: pos1 e in [s,h,None,e,None]? yes -> yellow. answer_chars=[s,h,None,None,None]
        # Yellow: pos3 t in [s,h,None,None,None]? no -> gray
        # Yellow: pos4 h in [s,h,None,None,None]? yes -> yellow.
        result = compute_feedback("teeth", "sheet")
        assert result == (1, 1, 2, 0, 1)

    def test_triple_letter(self):
        # Guess "eerie", answer "creep"
        # e,e,r,i,e vs c,r,e,e,p
        # Green: pos2 r!=e no. pos3 i!=e no. Check all:
        # pos0 e!=c, pos1 e!=r, pos2 r!=e, pos3 i!=e, pos4 e!=p -> no greens
        # Yellow: answer_chars = [c,r,e,e,p]
        # pos0 e in [c,r,e,e,p]? yes -> yellow. chars=[c,r,None,e,p]
        # pos1 e in [c,r,None,e,p]? yes -> yellow. chars=[c,r,None,None,p]
        # pos2 r in [c,r,None,None,p]? yes -> yellow. chars=[c,None,None,None,p]
        # pos3 i in [c,None,None,None,p]? no -> gray
        # pos4 e in [c,None,None,None,p]? no -> gray
        result = compute_feedback("eerie", "creep")
        assert result == (1, 1, 1, 0, 0)

    def test_symmetry_not_assumed(self):
        # feedback(a, b) != feedback(b, a) in general
        fb1 = compute_feedback("crane", "stare")
        fb2 = compute_feedback("stare", "crane")
        assert fb1 != fb2

    def test_returns_tuple(self):
        result = compute_feedback("crane", "slate")
        assert isinstance(result, tuple)
        assert len(result) == 5
        assert all(v in (0, 1, 2) for v in result)


# ── pattern encoding ─────────────────────────────────────────────────


class TestPatternEncoding:
    def test_all_gray(self):
        assert pattern_to_int((0, 0, 0, 0, 0)) == 0

    def test_all_green(self):
        assert pattern_to_int((2, 2, 2, 2, 2)) == 242

    def test_roundtrip(self):
        for n in range(N_PATTERNS):
            assert pattern_to_int(int_to_pattern(n)) == n

    def test_specific_value(self):
        # (1, 0, 0, 0, 0) = 1*1 = 1
        assert pattern_to_int((1, 0, 0, 0, 0)) == 1
        # (0, 1, 0, 0, 0) = 1*3 = 3
        assert pattern_to_int((0, 1, 0, 0, 0)) == 3
        # (2, 1, 0, 0, 0) = 2 + 3 = 5
        assert pattern_to_int((2, 1, 0, 0, 0)) == 5


# ── Wordle game engine ───────────────────────────────────────────────


class TestWordleGame:
    def test_solve_in_one(self):
        game = Wordle("crane")
        pattern = game.guess("crane")
        assert pattern == (2, 2, 2, 2, 2)
        assert game.solved
        assert not game.failed

    def test_wrong_guesses(self):
        game = Wordle("crane")
        p = game.guess("brick")
        assert p != (2, 2, 2, 2, 2)
        assert not game.solved
        assert not game.failed

    def test_six_wrong_guesses_fails(self):
        game = Wordle("crane")
        for _ in range(6):
            game.guess("brick")
        assert not game.solved
        assert game.failed

    def test_solve_on_sixth(self):
        game = Wordle("crane")
        for _ in range(5):
            game.guess("brick")
        game.guess("crane")
        assert game.solved
        assert not game.failed

    def test_case_insensitive(self):
        game = Wordle("CRANE")
        pattern = game.guess("crane")
        assert pattern == (2, 2, 2, 2, 2)
        assert game.solved

    def test_tracks_guesses(self):
        game = Wordle("crane")
        game.guess("stare")
        game.guess("crane")
        assert len(game.guesses) == 2
        assert game.guesses[0] == "stare"


# ── Word lists ────────────────────────────────────────────────────────


class TestWordLists:
    def test_answers_not_empty(self):
        assert len(ANSWERS) > 2000

    def test_valid_guesses_includes_answers(self):
        answer_set = set(ANSWERS)
        guess_set = set(VALID_GUESSES)
        assert answer_set.issubset(guess_set)

    def test_all_five_letters(self):
        for w in ANSWERS:
            assert len(w) == 5, f"Answer '{w}' is not 5 letters"
        for w in VALID_GUESSES:
            assert len(w) == 5, f"Guess '{w}' is not 5 letters"

    def test_all_lowercase_alpha(self):
        for w in ANSWERS:
            assert w.isalpha() and w.islower(), f"Bad answer: '{w}'"

    def test_no_duplicates_in_answers(self):
        assert len(ANSWERS) == len(set(ANSWERS))

    def test_first_guess_in_valid(self):
        assert FIRST_GUESS in set(VALID_GUESSES)

    def test_common_words_present(self):
        answer_set = set(ANSWERS)
        for word in ["crane", "slate", "stare", "house", "music"]:
            assert word in answer_set, f"'{word}' not in answers"


# ── Pattern matrix precomputation ─────────────────────────────────────


class TestPatternMatrix:
    @pytest.fixture
    def small_matrix(self):
        guesses = ["crane", "slate", "stare"]
        answers = ["crane", "slate", "stare", "house", "jazzy"]
        return guesses, answers, _compute_pattern_matrix(guesses, answers)

    def test_shape(self, small_matrix):
        guesses, answers, matrix = small_matrix
        assert matrix.shape == (len(guesses), len(answers))

    def test_diagonal_all_green(self, small_matrix):
        guesses, answers, matrix = small_matrix
        all_green = pattern_to_int((2, 2, 2, 2, 2))
        for i, g in enumerate(guesses):
            if g in answers:
                j = answers.index(g)
                assert matrix[i, j] == all_green, f"{g} vs {g} should be all green"

    def test_matches_direct_computation(self, small_matrix):
        guesses, answers, matrix = small_matrix
        for i, g in enumerate(guesses):
            for j, a in enumerate(answers):
                expected = pattern_to_int(compute_feedback(g, a))
                assert matrix[i, j] == expected, (
                    f"Mismatch: {g} vs {a}: matrix={matrix[i,j]}, expected={expected}"
                )

    def test_matches_direct_on_larger_sample(self):
        """Verify matrix matches direct computation on a larger random sample."""
        import random
        random.seed(123)
        guesses = random.sample(list(VALID_GUESSES), 50)
        answers = random.sample(list(ANSWERS), 100)
        matrix = _compute_pattern_matrix(guesses, answers)

        for i, g in enumerate(guesses):
            for j, a in enumerate(answers):
                expected = pattern_to_int(compute_feedback(g, a))
                assert matrix[i, j] == expected, f"Mismatch: {g} vs {a}"


# ── Solver ────────────────────────────────────────────────────────────


class TestSolver:
    def test_first_guess_is_salet(self):
        solver = Solver()
        assert solver.best_guess() == FIRST_GUESS

    def test_solves_word(self):
        solver = Solver()
        target = "crane"
        game = Wordle(target)
        while not game.solved and not game.failed:
            guess = solver.best_guess()
            pattern = game.guess(guess)
            solver.filter(guess, pattern)
        assert game.solved
        assert len(game.guesses) <= 6

    def test_filter_reduces_candidates(self):
        solver = Solver()
        initial = len(solver.remaining_indices)
        pattern = compute_feedback(FIRST_GUESS, "crane")
        solver.filter(FIRST_GUESS, pattern)
        assert len(solver.remaining_indices) < initial
        assert "crane" in solver.remaining

    def test_filter_keeps_consistent_words(self):
        solver = Solver()
        target = "stare"
        pattern = compute_feedback(FIRST_GUESS, target)
        solver.filter(FIRST_GUESS, pattern)
        # Every remaining word must produce the same pattern
        for word in solver.remaining:
            assert compute_feedback(FIRST_GUESS, word) == pattern

    def test_reset(self):
        solver = Solver()
        solver.filter(FIRST_GUESS, compute_feedback(FIRST_GUESS, "crane"))
        assert len(solver.remaining_indices) < len(ANSWERS)
        solver.reset()
        assert len(solver.remaining_indices) == len(ANSWERS)

    def test_single_remaining_returns_it(self):
        solver = Solver()
        solver.remaining_indices = [0]
        assert solver.best_guess() == solver.answers[0]

    def test_two_remaining_returns_first(self):
        solver = Solver()
        solver.remaining_indices = [0, 1]
        result = solver.best_guess()
        assert result == solver.answers[0]

    @pytest.mark.parametrize("target", ["crane", "jazzy", "queue", "mummy", "vivid"])
    def test_solves_tricky_words(self, target):
        solver = Solver()
        game = Wordle(target)
        while not game.solved and not game.failed:
            guess = solver.best_guess()
            pattern = game.guess(guess)
            solver.filter(guess, pattern)
        assert game.solved, f"Failed to solve '{target}' in 6 guesses"

    def test_precompute_mode_matches_direct(self):
        """Solver with precompute=True should produce same results as without."""
        solver_direct = Solver(precompute=False)
        solver_precomp = Solver(precompute=True)
        target = "humor"

        game1 = Wordle(target)
        game2 = Wordle(target)

        for _ in range(6):
            g1 = solver_direct.best_guess()
            g2 = solver_precomp.best_guess()
            assert g1 == g2, f"Guess mismatch: direct={g1}, precomp={g2}"

            p1 = game1.guess(g1)
            p2 = game2.guess(g2)
            solver_direct.filter(g1, p1)
            solver_precomp.filter(g2, p2)

            if game1.solved:
                break

        assert game1.solved and game2.solved


# ── Integration / end-to-end ──────────────────────────────────────────


class TestEndToEnd:
    def test_solve_20_random_words(self):
        """Solve 20 random answer words, all must succeed in ≤6."""
        import random
        random.seed(42)
        targets = random.sample(list(ANSWERS), 20)
        solver = Solver()

        for target in targets:
            solver.reset()
            game = Wordle(target)
            while not game.solved and not game.failed:
                guess = solver.best_guess()
                pattern = game.guess(guess)
                solver.filter(guess, pattern)
            assert game.solved, f"Failed to solve '{target}'"
            assert len(game.guesses) <= 6, (
                f"Took {len(game.guesses)} guesses for '{target}'"
            )

    def test_average_guesses_reasonable(self):
        """Solve 100 random words, average should be < 4.0."""
        import random
        random.seed(99)
        targets = random.sample(list(ANSWERS), 100)
        solver = Solver()
        total = 0

        for target in targets:
            solver.reset()
            game = Wordle(target)
            while not game.solved and not game.failed:
                guess = solver.best_guess()
                pattern = game.guess(guess)
                solver.filter(guess, pattern)
            assert game.solved, f"Failed: {target}"
            total += len(game.guesses)

        avg = total / len(targets)
        assert avg < 4.0, f"Average {avg:.2f} is too high (expected < 4.0)"
