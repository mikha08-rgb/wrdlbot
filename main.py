"""Wordle auto-solver entry point."""

import argparse
import random
import sys
from collections import Counter

from game import Wordle
from solver import Solver
from words import ANSWERS

# ANSI color codes
GREEN = "\033[97;42m"
YELLOW = "\033[97;43m"
GRAY = "\033[97;40m"
RESET = "\033[0m"

TILE_COLORS = {0: GRAY, 1: YELLOW, 2: GREEN}
TILE_EMOJI = {0: "⬛", 1: "🟨", 2: "🟩"}


def format_guess(word: str, pattern: tuple[int, ...], use_emoji: bool = False) -> str:
    """Format a guess with colored feedback."""
    if use_emoji:
        letters = " ".join(f"{TILE_COLORS[p]} {c.upper()} {RESET}" for c, p in zip(word, pattern))
        emoji = "".join(TILE_EMOJI[p] for p in pattern)
        return f"{letters}  {emoji}"
    return " ".join(f"{TILE_COLORS[p]} {c.upper()} {RESET}" for c, p in zip(word, pattern))


def solve_one(target: str, solver: Solver, verbose: bool = True) -> int:
    """Solve a single Wordle game. Returns number of guesses (7 = failure)."""
    game = Wordle(target)
    solver.reset()

    if verbose:
        print(f"\nTarget: {'?' * 5} (hidden)")
        print("-" * 30)

    while not game.solved and not game.failed:
        word = solver.best_guess()
        pattern = game.guess(word)
        solver.filter(word, pattern)

        if verbose:
            n = len(game.guesses)
            remaining = len(solver.remaining_indices)
            print(f"  {n}/6  {format_guess(word, pattern)}  ({remaining} left)")

    if verbose:
        if game.solved:
            print(f"Solved '{target}' in {len(game.guesses)}/6!")
        else:
            print(f"FAILED to solve '{target}'!")

    return len(game.guesses) if game.solved else 7


def batch_solve(solver: Solver):
    """Solve all answer words and print statistics."""
    print(f"Solving all {len(ANSWERS)} words...\n")

    distribution: Counter[int] = Counter()
    failures: list[str] = []
    total_guesses = 0

    for i, target in enumerate(ANSWERS):
        n = solve_one(target, solver, verbose=False)
        if n <= 6:
            distribution[n] += 1
            total_guesses += n
        else:
            distribution[7] += 1
            failures.append(target)

        if (i + 1) % 500 == 0:
            print(f"  Progress: {i + 1}/{len(ANSWERS)}")

    solved = len(ANSWERS) - len(failures)
    avg = total_guesses / solved if solved else 0

    print(f"\n{'='*40}")
    print(f"Results: {solved}/{len(ANSWERS)} solved ({100*solved/len(ANSWERS):.1f}%)")
    print(f"Average guesses: {avg:.4f}")
    print(f"\nDistribution:")
    for n in sorted(distribution):
        label = str(n) if n <= 6 else "X"
        bar = "█" * distribution[n]
        print(f"  {label}: {distribution[n]:4d}  {bar}")

    if failures:
        print(f"\nFailed words ({len(failures)}): {', '.join(failures)}")


def main():
    parser = argparse.ArgumentParser(description="Wordle auto-solver")
    parser.add_argument("word", nargs="?", help="Target word to solve (random if omitted)")
    parser.add_argument("--batch", action="store_true", help="Solve all words and show stats")
    parser.add_argument("--seed", type=int, help="Random seed")
    args = parser.parse_args()

    solver = Solver(precompute=args.batch)

    if args.batch:
        batch_solve(solver)
    else:
        if args.seed is not None:
            random.seed(args.seed)
        target = args.word if args.word else random.choice(ANSWERS)
        target = target.lower()
        if target not in ANSWERS:
            print(f"Warning: '{target}' is not in the answer list")
        solve_one(target, solver)


if __name__ == "__main__":
    main()
