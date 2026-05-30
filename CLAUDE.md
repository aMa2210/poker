# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A **learning/research** project for reimplementing GTO (game-theoretic optimal) solvers
from scratch on toy imperfect-information games. The author works through the algorithms
themselves — there is no production system here, no online play, no bot deployment.
`ROADMAP.md` is the source of truth for direction and contains a 7-stage technical ladder
(vanilla CFR → CFR+/DCFR → Leduc → MCCFR → abstraction → Deep CFR → real-time search → ReBeL).
Comments, docstrings, and the roadmap are written in Chinese — match that language when
editing them.

## Running

```bash
python kuhn_cfr.py
```

Runs 200k CFR iterations on Kuhn poker and prints the average strategy per infoset.
The script self-validates: it asserts the computed P1 game value is within 0.01 of the
exact solution −1/18 ≈ −0.0556. **This invariant is the only correctness signal** — any
change to the CFR core must keep this check passing. There is no separate test suite or
linter; the validation print at the end of `main()` is the test.

Environment: Python 3.11, numpy 1.26 (the only dependency).

## Architecture notes that aren't obvious from one file

`kuhn_cfr.py` is intentionally a self-contained implementation of vanilla CFR. The pieces
that are subtle and that future stages must preserve:

- **Average strategy, not last-iterate, converges to Nash.** `Node.strategy_sum`
  accumulates the reach-weighted strategy each iteration; `average_strategy()` normalizes
  it. The single most common CFR bug is reporting `regret_matching` from the final
  iteration instead of this average — do not "simplify" by dropping `strategy_sum`.
- **Two different reach probabilities do two different jobs.** The current strategy is
  weighted by the acting player's own reach (`p_reach[player]`) when accumulating into
  `strategy_sum`; counterfactual regret is weighted by the *opponent's* reach
  (`p_reach[opponent]`). Swapping these breaks convergence silently (game value drifts).
- **Sign flip on recursion.** `cfr` returns utility from the *acting* player's perspective,
  so the recursive call result is negated (`action_util[a] = -cfr(...)`).
- **Infoset key = own card + history** (e.g. `"1pb"`), so a player never keys on the
  opponent's private card — this is what makes it imperfect-information.

## When extending (per ROADMAP.md)

The roadmap's stage 2 calls for abstracting the game behind a generic interface
(`legal_actions / next_state / is_terminal / returns / information_state`, mirroring
OpenSpiel) so the CFR loop decouples from Kuhn-specific logic. Before adding CFR+, Leduc,
or MCCFR, expect to introduce that interface rather than copy-pasting `kuhn_cfr.py`.
Per the roadmap, the recommended next step is a **best-response / exploitability calculator**
— that is the measuring stick for every later stage, so prioritize it over new solvers.

Scope boundaries the author has set (from ROADMAP.md §3): two-player zero-sum only until
everything works (multiplayer Nash has no strong guarantees); rake must enter the game
definition if modeling real profitability; this project does not cover automated play on
live platforms.
