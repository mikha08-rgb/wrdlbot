"""Wordle solver using entropy maximization."""

import math
from collections import Counter

import numpy as np

from game import compute_feedback
from words import ANSWERS, VALID_GUESSES

# Optimal first guess (precomputed)
FIRST_GUESS = "salet"

# Number of possible feedback patterns (3^5)
N_PATTERNS = 243


def pattern_to_int(pattern: tuple[int, ...]) -> int:
    """Encode a 5-tile pattern as a base-3 integer (0–242)."""
    return sum(v * (3 ** i) for i, v in enumerate(pattern))


def int_to_pattern(n: int) -> tuple[int, ...]:
    """Decode a base-3 integer back to a pattern tuple."""
    pattern = []
    for _ in range(5):
        pattern.append(n % 3)
        n //= 3
    return tuple(pattern)


def _compute_pattern_matrix(guesses: list[str], answers: list[str]) -> np.ndarray:
    """Compute pattern matrix using numpy vectorization.

    For each guess, vectorizes across all answers simultaneously.
    Returns matrix of shape (len(guesses), len(answers)) with pattern ints (0-242).
    """
    ng, na = len(guesses), len(answers)
    powers = np.array([1, 3, 9, 27, 81], dtype=np.int16)

    # Convert to numpy char arrays
    g = np.array([[ord(c) for c in w] for w in guesses], dtype=np.uint8)
    a = np.array([[ord(c) for c in w] for w in answers], dtype=np.uint8)

    matrix = np.zeros((ng, na), dtype=np.uint8)

    for i in range(ng):
        gi = g[i]  # shape (5,)

        # Green mask: (na, 5)
        greens = a == gi
        patterns = greens.astype(np.uint8) * 2

        # Build remaining letter counts per answer (after removing greens)
        # Use a (na, 256) array indexed by char code
        remaining = np.zeros((na, 256), dtype=np.int8)
        for k in range(5):
            not_green = ~greens[:, k]
            idx = np.where(not_green)[0]
            if len(idx) > 0:
                np.add.at(remaining, (idx, a[idx, k]), 1)

        # Process yellows position by position (handles guess letter duplicates)
        for k in range(5):
            not_green_k = ~greens[:, k]
            c = gi[k]
            has_letter = remaining[:, c] > 0
            yellow = not_green_k & has_letter
            patterns[yellow, k] = 1
            remaining[yellow, c] -= 1

        matrix[i] = (patterns * powers).sum(axis=1).astype(np.uint8)

        if (i + 1) % 2000 == 0:
            print(f"  Precomputing: {i + 1}/{ng}", flush=True)

    return matrix


class Solver:
    """Entropy-maximizing Wordle solver."""

    def __init__(self, precompute: bool = False):
        self.all_guesses = list(VALID_GUESSES)
        self.answers = list(ANSWERS)
        self.remaining_indices: list[int] = list(range(len(self.answers)))
        self._answer_index = {w: i for i, w in enumerate(self.answers)}
        self._guess_index = {w: i for i, w in enumerate(self.all_guesses)}

        self._pattern_matrix: np.ndarray | None = None
        if precompute:
            self._precompute()

    def _precompute(self):
        """Precompute pattern matrix for all valid guesses × answers."""
        print("Precomputing pattern matrix...", flush=True)
        self._pattern_matrix = _compute_pattern_matrix(self.all_guesses, self.answers)
        print("Done.", flush=True)

    def reset(self):
        """Reset solver for a new game."""
        self.remaining_indices = list(range(len(self.answers)))

    @property
    def remaining(self) -> list[str]:
        return [self.answers[i] for i in self.remaining_indices]

    def _entropy_from_matrix(self, guess_idx: int, remaining_arr: np.ndarray) -> float:
        """Compute entropy using precomputed pattern matrix."""
        patterns = self._pattern_matrix[guess_idx, remaining_arr]
        counts = np.bincount(patterns, minlength=N_PATTERNS)
        counts = counts[counts > 0]
        total = len(remaining_arr)
        probs = counts / total
        return float(-np.sum(probs * np.log2(probs)))

    def _entropy_direct(self, guess: str, remaining_words: list[str]) -> float:
        """Compute entropy by direct computation (no precomputed matrix)."""
        pattern_counts: Counter[int] = Counter()
        for answer in remaining_words:
            p = pattern_to_int(compute_feedback(guess, answer))
            pattern_counts[p] += 1
        total = len(remaining_words)
        entropy = 0.0
        for count in pattern_counts.values():
            prob = count / total
            entropy -= prob * math.log2(prob)
        return entropy

    def best_guess(self) -> str:
        """Select the best guess by maximizing expected information gain."""
        n = len(self.remaining_indices)

        if n <= 2:
            return self.answers[self.remaining_indices[0]]

        # Use precomputed optimal opener
        if n == len(self.answers):
            return FIRST_GUESS

        best_word = None
        best_entropy = -1.0
        remaining_set = set(self.remaining_indices)

        if self._pattern_matrix is not None:
            remaining_arr = np.array(self.remaining_indices)

            if n <= 5:
                candidate_indices = list(remaining_set)
            else:
                candidate_indices = range(len(self.all_guesses))

            for gi in candidate_indices:
                entropy = self._entropy_from_matrix(gi, remaining_arr)
                if gi < len(self.answers) and gi in remaining_set:
                    entropy += 1e-5
                if entropy > best_entropy:
                    best_entropy = entropy
                    best_word = self.all_guesses[gi]
        else:
            remaining_words = self.remaining
            if n <= 5:
                candidates = remaining_words
            else:
                candidates = self.all_guesses

            for guess in candidates:
                entropy = self._entropy_direct(guess, remaining_words)
                if guess in remaining_words:
                    entropy += 1e-5
                if entropy > best_entropy:
                    best_entropy = entropy
                    best_word = guess

        return best_word

    def filter(self, guess: str, pattern: tuple[int, ...]):
        """Filter remaining words to those consistent with the feedback."""
        pattern_int = pattern_to_int(pattern)

        if self._pattern_matrix is not None:
            gi = self._guess_index.get(guess)
            if gi is not None:
                self.remaining_indices = [
                    i for i in self.remaining_indices
                    if self._pattern_matrix[gi, i] == pattern_int
                ]
                return

        self.remaining_indices = [
            i for i in self.remaining_indices
            if compute_feedback(guess, self.answers[i]) == pattern
        ]
