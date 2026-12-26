# Ascendance: research question, inventory, plan

Working doc for the `backup` line of this fork. It maps what already exists,
what the existing results actually show, and a plan for the next experiments.
Numbers below are read from files in this branch (paths given) and are
preliminary; nothing here is a published result.

Credit: this repo is a fork of
[jain18ayush/alphazero](https://github.com/jain18ayush/alphazero) (Ayush Jain),
itself built on [t0m1ab/alphazero](https://github.com/t0m1ab/alphazero)
(Tom Labiausse et al.). [Pentobi](https://github.com/enz/pentobi) (Markus
Enzenberger, GPL-3.0) is the planned reference engine; see "Pentobi" below
for how to use it without copying its code.

## Research question

> Do AlphaZero-style agents learn different kinds of strategic concepts in a
> territory game (Go) and a placement/blocking game (Blokus), and can those
> concepts be made legible to people?

Sub-questions, in the order they can be answered:

1. **Are the discovered concept vectors causal?** Amplifying a vector should
   change play in its direction, and do so more than a random vector of the
   same norm. (Othello pipeline exists; the control is missing.)
2. **Does the pipeline transfer?** The same discovery → novelty →
   teachability → amplification chain should run unchanged on Blokus Duo and
   9×9 Go networks.
3. **How do the games differ?** For networks of comparable strength: how many
   concepts survive each filter, how concentrated they are across layers, and
   how much amplification moves play.
4. **Are they teachable?** The quiz app (`quiz_app.py`) measures whether
   people improve on held-out puzzles after seeing a concept's examples.

## What exists (inventory)

| Area | Where | State |
| --- | --- | --- |
| AlphaZero core (MCTS, self-play trainer, arena) | `alphazero/` | Upstream code, works for Othello/TicTacToe/Connect4 |
| Othello network | `models/` (via `alphazero --download`) | Trained upstream; all concept work uses it |
| Static concept probing | `static_pipeline.py`, `src/` | Working ("has corner" etc.) |
| Dynamic concept discovery (MCTS chosen vs rejected paths, convex optimisation) | `rollout_pipeline.py`, `spine_pipeline.py`, `src/optimizers/` | Working; `runs/novel/` holds vectors for 11 positions (BasicVector), 2 (Teachable), 1 (Speed). `docs/plan.md` cites 3,400+ vectors at `bn2` |
| Novelty filter (vs human Kaggle games and AZ self-play) | `src/novelty/`, `configs/novelty_V_*.npy` | Working |
| Teachability pipeline + cache | `teachability_pipeline.py`, tests in `tests/test_teachability_*` | Working per commit history |
| Amplification (activation patching during MCTS) | `amplification_pipeline.py`, `src/amplification/` | Ran on one position (pos_2812); results below |
| Human quiz | `quiz_app.py`, `quiz_data.json`, `generate_quiz_data.py` | Prototype |
| Blokus Duo (2-player, 14×14) board, net, registration | `alphazero/games/blokus.py`, `registers.py` | Implemented; rule tests in `tests/test_blokus_rules.py` |
| Blokus Classic (4-player, 20×20) board + ResNet | same file | Implemented, untrained |
| Blokus Duo model v1 | `models/alphazero-blokus-v1/` | 10 iterations, 25 sims, CPU. See results below |
| Blokus game dataset | none committed | The empty root `blokus_games_10k_merged.jsonl` was removed 2026-12-16; generation scripts in `scripts/` write to `outputs/` |
| Go | none | **Not started**: no board, network or config |
| Pentobi | not in the repo | Broken gitlink (no `.gitmodules`) removed 2026-12-16; build `pentobi-gtp` separately (see "Pentobi") |

Supporting docs: `CONCEPT_AMPLIFICATION_PROGRESS.md`, `BLOKUS_TRAINING_STATUS.md`,
`README_BLOKUS_CLASSIC.md`, `README_BLOKUS_TRAINING.md`, `docs/` (pipeline
guide, teachability spec, `plan.md`).

## What the existing results show

### Amplification on Othello pos_2812 (`runs/amplification_pos_2812_final/20260303_101459/results.json`)

Two concept vectors (BasicVector and Teachable, both layer `bn2`), 50
positions for move change, 20 positions for accuracy:

| α | −0.2 | −0.1 | 0.0 | 0.1 | 0.2 | 0.3 |
| --- | --- | --- | --- | --- | --- | --- |
| Move change, BasicVector | 0.24 | 0.18 | 0.02 | 0.20 | 0.42 | 0.38 |
| Move change, Teachable | 0.22 | 0.18 | 0.02 | 0.20 | 0.40 | 0.38 |
| Accuracy, BasicVector (baseline 0.90) | 0.75 | 0.80 | 0.85 | 0.60 | 0.55 | 0.45 |
| Accuracy, Teachable (baseline 0.85) | 0.75 | 0.85 | 0.85 | 0.60 | 0.55 | 0.45 |

Reading:
- Patching does change play (2% at α = 0 vs 18–42% otherwise).
- Accuracy drops at **every** non-zero α, in both directions.
- The two different vectors give almost identical curves. That pattern is
  what you'd expect from a generic perturbation of `bn2`, not from a
  concept-specific effect. Without a random-direction control at matched
  norm, the result can't distinguish the two. (`amplification_pipeline.py`
  has no random control today.)
- n = 20 for accuracy, one source position, one seed: a 0.05 step is one
  position.

**Controls run 2026-12-21 (milestone 1).** Two findings explain the
pattern above, and the controls show no concept-specific effect yet:
- The "two vectors" are one vector. `runs/novel/{BasicVector,Teachable}/pos_2812/layer=bn2/concept_vector.npy`
  are byte-identical (same MD5), as are BasicVector/Teachable/Speed for
  pos_2165. The folders look like filter stages that one concept passed, not
  different concepts. Only 3 distinct vectors exist across the 14 files used
  here (pos_2812, pos_2165, pos_0001). The differences between the two curves
  in the table are MCTS run-to-run noise.
- At β = 0.01 the direction barely enters. `amplify_activation` computes
  `(1 − α)·z + α·β·(‖z‖/‖v‖)·v`, so the concept term is α·1% of ‖z‖ while
  `z` itself is scaled by (1 − α). A rescale-only control (β = 0, so
  `z' = (1 − α)·z`) and 2 random directions at matched norm reproduce the
  concept's numbers: across 6 runs (3 distinct vectors), concept minus random
  is within ±0.04 for move change (2 of 50 positions) and within ±0.07 for
  accuracy (about 1 of 20). With the hook off (α = 0), repeated runs already
  change 2–6% of moves vs. the baseline run and accuracy varies between
  0.85 and 0.90.
- At β = 1 (concept term α·‖z‖), direction does matter: concept and random
  directions both change more moves than rescale-only (e.g. α = 0.2: 0.36–0.46
  and 0.39–0.47 vs 0.24). But concept minus random has mixed sign: −0.14 to
  +0.09 for move change, −0.20 to +0.18 for accuracy, over 4 runs (3 distinct
  vectors). No concept beats random directions.

So: one seed, 2 random directions, 50/20 positions. Not enough to call it, but
nothing here supports a concept-specific causal effect. Results:
`runs/amplification_controls_2026-12-21/` (β = 0.01) and
`runs/amplification_controls_beta1_2026-12-21/` (β = 1); table via
`python scripts/summarize_amplification_controls.py <dir>`. In the β = 0.01
run every concept got the same 2 random directions (seeded by concept index,
one concept per process); fixed since (seeded by concept name).

**Additive intervention, 5 distinct concepts × 5 random × 3 seeds (run
2026-12-26).** Following the 2026-12-24 decision, the default is now
`z' = z + α·‖z‖·v̂` (no rescaling of z; the old formula is
`intervention: convex`). Concepts: the BasicVector vectors for pos_0001,
pos_1449, pos_2165, pos_2549, pos_2812 (all distinct by MD5; layer bn2). Per
seed: 50 self-play positions (move change), the 20-position STS eval set
(accuracy), α ∈ {−0.5, −0.2, 0, 0.2, 0.5, 1}, 100 sims, 5 random directions at
matched norm. 15 runs, ~34 min on 4 CPUs in the cloud. Results:
`runs/amplification_additive_2026-12-26/`; table via
`python scripts/summarize_amplification_controls.py --aggregate runs/amplification_additive_2026-12-26`
(per concept/α: concept mean over seeds vs. all 15 random runs, and the share
of random runs the concept beats).

- **No concept makes play better.** Unamplified accuracy is 0.85–0.92
  (17–18 of 20). Every concept at every α ≠ 0 is lower; the best is 0.70
  (pos_0001 at −0.2, pos_2812 at +0.2).
- **Move change is not concept-specific.** Concept and random change about
  the same share of moves at every α (e.g. α = 0.5: concepts 0.47–0.59,
  random means 0.52–0.59 ± 0.05–0.08). The concept mean sits inside the
  random spread in nearly every cell.
- **But direction now matters for accuracy, in both directions.** pos_2165 at
  α = 0.5 gets 1 of 20 right (0.05) in every seed, while its 15 random
  directions get 0.20–0.70: this direction is specifically destructive.
  pos_2812 at α = 1 keeps 0.35 vs. random 0.05–0.30 (beats all 15), and at
  α = 0.2 keeps 0.70 vs. 0.40–0.70. So some concept directions hurt *less*
  than random and one hurts far more. Under the convex formula at β = 0.01,
  none of this was visible.
- Caveats. The 20 eval positions are the same in every seed and the
  concept's accuracy came out identical across seeds, so seeds replicate the
  random directions and the move-change positions, not the concept's
  accuracy; that is one 20-position measurement (one position = 0.05). 30
  concept/α cells × 2 metrics, so a few "beats 100%" cells are expected by
  chance; pos_2165 at 0.5 is far outside the random range, the rest are near
  its edge. α = 0 still changes 2–3% of moves (MCTS run-to-run noise).

Reading: amplifying these vectors is a perturbation that degrades play, not
a "teach the concept" knob. Whether a concept direction hurts more or less
than random could still be informative (pos_2165 might point at something
the net relies on), but the obvious next control is the net's own
high-variance directions (top principal components of bn2 activations at
the same norm): if those do what pos_2165 does, the effect is variance, not
concept. A larger eval set (only 20 positions exist in
`data/STS_concept_eval.jsonl`) would tighten every accuracy number.

### Blokus Duo v1 vs random (`models/alphazero-blokus-v1/eval.json`)

10 games per iteration against `RandomPlayer`:

| Iteration | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W–L–D | 5–5–0 | 5–5–0 | 1–9–0 | 5–5–0 | 3–6–1 | 4–6–0 | 3–7–0 | 2–8–0 | 4–5–1 | 6–4–0 |

38 wins, 60 losses, 2 draws overall: **v1 does not beat a random player**.
Concepts extracted from it would describe noise, so a stronger Blokus
network is the first blocker for the comparison. Likely causes, in order of
cheapness to check: `BlokusNet` is a placeholder (its docstring says so):
one linear layer from the 14×14 grid to each head, so it can't represent
much; 25 simulations over a very large action space
(`n² × orientations + 1`); 10 iterations; and whether the policy target
lines up with the move encoding.

## Pentobi

Use Pentobi as an **external program** over GTP (`pentobi-gtp`, built from
its repo or a distro package), never as copied code:

- **Opponent / evaluator:** a small `alphazero/players.py` player that starts
  `pentobi-gtp` as a subprocess, sends `play` / `genmove`, and maps
  coordinates to our `(piece, orientation, row, col)` moves. Arena runs
  against fixed Pentobi levels give a strength ladder for each Blokus net
  (check the exact CLI flags for game variant and level against the version
  you build).
- **Teacher signal (optional):** Pentobi's move choice on our positions as a
  label for "expert move", the way the Kaggle games are used for Othello.
- **Licensing:** keep Pentobi out of this repo's source; install it
  separately (`git clone https://github.com/enz/pentobi` and build
  `pentobi_gtp` per its README, or a distro package) into the git-ignored
  `pentobi/` folder or anywhere on `PATH`. Resolved 2026-12-16 (decision
  delegated by Sahith, 2026-12-15):
  1. The Pentobi-derived weights in `BlokusClassicHeuristics` and
     `README_BLOKUS_CLASSIC.md` were removed and replaced with a small
     hand-written prior (piece size, new corners, centre; round-number
     weights, documented in `README_BLOKUS_CLASSIC.md`). The old weights are
     still in git history; rewriting history is a separate decision.
  2. The `pentobi` gitlink (no `.gitmodules`) was removed.

## Go

Nothing exists yet. Proposal: **9×9 Go** with area scoring and simple ko
(no superko), implemented as `alphazero/games/go.py` behind the existing
`Board` interface, so the concept pipeline runs unchanged. Reference
opponent: GNU Go or KataGo over GTP, used the same way as Pentobi (external
process). 9×9 keeps self-play affordable on one machine.

## Plan

Milestones, smallest first. Each ends in something checkable.

1. **Random-direction control for amplification** (Othello, existing net).
   Add `--random_control k` to `amplification_pipeline.py`: k random unit
   vectors at the same layer and norm, same positions and α grid. Report
   concept minus random for move change and accuracy, and run ≥ 5 concepts
   × 3 seeds. Decides whether question 1 has a positive answer.
   *Status 2026-12-21:* controls implemented (`random_control: k`,
   `rescale_control: true`, `--seed`) and run once (see "Controls run" above):
   no concept beats random. Still to do: ≥ 5 **distinct** concept vectors
   (only 3 exist; dedupe by hash first), k ≥ 5 random directions, 3 seeds,
   and a β that makes the direction matter (β = 1, or an additive
   `z + α·‖z‖·v̂` that doesn't also rescale z). About 4 CPU-hours at the
   current sizes: a local run.
   *Status 2026-12-26:* additive intervention is the default
   (`intervention: additive|convex`, `--intervention`); the full run is done
   (5 distinct concepts × 5 random × 3 seeds, "Additive intervention" above).
   No concept improves play; move change is not concept-specific; accuracy
   shows direction-specific effects (pos_2165 far worse than random,
   pos_2812 less bad). There are 12 distinct BasicVector vectors, not 3; the
   "3" was the subset used on 2026-12-21. Next: a top-PC control at matched
   norm, and a larger eval set, before calling milestone 1.
2. **Blokus Duo network that beats random**, then a Pentobi ladder.
   Replace the placeholder linear `BlokusNet` with a small ResNet like
   `BlokusClassicNet`, check the policy target/encoding, raise simulations,
   train on Sahith's machine.
   Gate: ≥ 90% vs random over 100 games; then record results against
   Pentobi levels.
3. **Pentobi GTP player** (`PentobiPlayer`) + install docs; resolve the two
   licensing items above.
4. **9×9 Go board + rule tests**, train a first net, gate against random
   and GNU Go.
5. **First comparable experiment**: the same discovery → novelty →
   teachability → amplification run (with the random control) on Othello,
   Blokus Duo and 9×9 Go nets; one table of concepts surviving each stage
   and the causal effect size per game. Write-up with only measured numbers.

## Repo hygiene (before any public link)

Done 2026-12-16 on `backup` (decision delegated 2026-12-15): removed
`chat.json` (a Copilot chat export), `paper.txt` (full text of the Schut et
al. paper; cite arXiv:2310.16410 instead), the older ` 2` duplicates
(`rollout_pipeline 2.py`, `teachability_pipeline 2.py`,
`generate_quiz_data 2.py`, `pyproject 2.toml`, `uv 2.lock`,
`scratch 2.ipynb`; each was an older copy of the file without the suffix),
`amplification.pid`, the three root `amplification*.log` files,
`STS [1-13].rar` (unreferenced; `data/STS_concept_eval.jsonl` stays) and the
empty `blokus_games_10k_merged.jsonl`. `.gitignore` now covers `*.pid`, root
amplification logs and `pentobi/`.

Done 2026-12-16 (local session, approved by Sahith): the Blokus v1 `.pt`
checkpoints moved to the `blokus-v1-checkpoints` GitHub release (see
`README_BLOKUS_TRAINING.md`), and git history on all branches was rewritten to
drop them and the deleted files above. A pre-rewrite backup bundle is on
Sahith's machine (`~/ascendance-backup-2026-12-16.bundle`). No `LICENSE` file yet: `pyproject.toml` says MIT; check the
upstream repos' license and copyright lines before adding one (the routine
can't read them).

## Decisions (2026-12-15, delegated by Sahith; Ayush OK)

- Go + Blokus comparison stays the direction; public posts OK with credit to
  Ayush Jain.
- Pentobi-derived weights removed (see "Pentobi").
- 9×9 Go vs. GNU Go is fine.
- Hygiene list cleaned on `backup` (see above).
