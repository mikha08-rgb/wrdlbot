"""Wordle game engine."""


class Wordle:
    """Simulates a Wordle game with a target word."""

    def __init__(self, target: str):
        self.target = target.lower()
        self.guesses: list[str] = []
        self.max_guesses = 6

    def guess(self, word: str) -> tuple[int, ...]:
        """Submit a guess and get feedback.

        Returns a tuple of 5 values:
            0 = gray  (letter not in word)
            1 = yellow (letter in word, wrong position)
            2 = green  (letter in correct position)
        """
        word = word.lower()
        self.guesses.append(word)
        return compute_feedback(word, self.target)

    @property
    def solved(self) -> bool:
        return bool(self.guesses) and self.guesses[-1] == self.target

    @property
    def failed(self) -> bool:
        return len(self.guesses) >= self.max_guesses and not self.solved


def compute_feedback(guess: str, answer: str) -> tuple[int, ...]:
    """Compute Wordle feedback for a guess against an answer.

    Handles duplicate letters correctly:
    - Green matches are assigned first
    - Yellow matches use remaining unmatched letters
    """
    pattern = [0] * 5
    answer_chars = list(answer)

    # First pass: greens
    for i in range(5):
        if guess[i] == answer[i]:
            pattern[i] = 2
            answer_chars[i] = None

    # Second pass: yellows
    for i in range(5):
        if pattern[i] == 0 and guess[i] in answer_chars:
            pattern[i] = 1
            answer_chars[answer_chars.index(guess[i])] = None

    return tuple(pattern)
