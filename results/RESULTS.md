# Results: GEPA × GRPO on Qwen3-4B-Thinking-2507 (APPS-test)

## Setup (held fixed across all four conditions)

- **Model:** Qwen/Qwen3-4B-Thinking-2507.
- **Eval split:** a frozen sample of 500 APPS-test problems (150 introductory, 300 interview, 50 competition), with 4 samples per problem. GEPA and GRPO never saw these problems, and no decision was made on them.
- **Sampling:** temperature 0.6, top-p 0.95, top-k 20, seed 0.
- **Token limit:** `max_tokens` 8192, shared by the reasoning and the answer.
- **Strict scoring:** a sample cut off inside `<think>` has no answer and scores 0.
- **pass@1:** the mean over problems of the fraction of a problem's samples that pass every test.
- **Statistics:** `codegen.compare` gives 95% bootstrap intervals over problems (10,000 resamples), paired bootstrap intervals for differences, and McNemar's exact test on matched (problem, sample index) pairs. The output is in `comparison.json`.
- **C1's per-sample scores** are rebuilt from the budget-forced run (`:strict`), and the rebuilt score matches the original strict run exactly (0.3575).

Conditions and runs:

| | Original prompt | GEPA prompt (`gepa_v1`) |
|---|---|---|
| **Base model** | C1 (`c1-3538415`) | C2 (`c2-1147254`) |
| **GRPO LoRA, checkpoint-120** | C3 (`c3-1145976`) | C4 (`c4-1147270`) |

## Main result

pass@1 with 95% bootstrap intervals:

| | Original prompt | GEPA prompt | Prompt effect |
|---|---|---|---|
| **Base** | **0.358** [0.320, 0.397] | **0.468** [0.429, 0.508] | +0.111 [0.089, 0.132] |
| **GRPO** | **0.558** [0.518, 0.598] | **0.577** [0.538, 0.616] | +0.019 [0.003, 0.035] |
| **GRPO effect** | +0.200 [0.173, 0.228] | +0.109 [0.087, 0.132] | |

**Interaction**, (C4 − C3) − (C2 − C1) = **−0.092** [−0.118, −0.066].

Paired tests. "Only first" and "only second" count the matched sample pairs where exactly one of the two conditions passes:

| Comparison | Δ pass@1 | 95% CI | McNemar: only first / only second | p |
|---|---|---|---|---|
| C2 vs C1 (prompt, base) | +0.111 | [0.089, 0.132] | 254 / 33 | 2e-43 |
| C3 vs C1 (GRPO, original prompt) | +0.200 | [0.173, 0.228] | 420 / 20 | 1e-98 |
| C4 vs C1 (both) | +0.219 | [0.190, 0.250] | 461 / 23 | 5e-107 |
| C3 vs C2 (GRPO vs prompt) | +0.090 | [0.070, 0.110] | 236 / 57 | 5e-27 |
| C4 vs C2 (GRPO, GEPA prompt) | +0.109 | [0.087, 0.132] | 270 / 53 | 4e-36 |
| C4 vs C3 (prompt, GRPO) | +0.019 | [0.003, 0.035] | 138 / 100 | 0.016 |

**Takeaways**

1. Each method helps on its own, and GRPO helps more: +20 points, against +11 for the prompt.
2. The two gains overlap more than they add up. On the GRPO model the GEPA prompt adds only 1.9 points. That gain is still significant, but the interaction is clearly negative.
3. C4 is the best condition, though only slightly better than C3.

### pass@2 and pass@4

Each condition has 4 samples per problem, so pass@k for k ≤ 4 comes from the same runs with the unbiased estimator pass@k = 1 − C(4−c, k)/C(4, k), where c is the number of passing samples (Chen et al., 2021). pass@4 is the share of problems that at least one of the 4 samples solves. Computed by `codegen.compare` and stored under `"pass@k"` in `comparison.json`; no new generations.

| | pass@1 | pass@2 | pass@4 |
|---|---|---|---|
| C1 base + original | 0.358 [0.320, 0.397] | 0.403 [0.362, 0.444] | 0.434 [0.392, 0.478] |
| C2 base + GEPA | 0.468 [0.429, 0.508] | 0.523 [0.482, 0.565] | 0.564 [0.520, 0.608] |
| C3 GRPO + original | 0.558 [0.518, 0.598] | 0.614 [0.573, 0.653] | 0.662 [0.620, 0.702] |
| C4 GRPO + GEPA | 0.577 [0.538, 0.616] | 0.637 [0.596, 0.675] | 0.682 [0.640, 0.722] |

| Paired difference | pass@1 | pass@2 | pass@4 |
|---|---|---|---|
| C2 − C1 (prompt, base) | +0.111 [0.089, 0.132] | +0.120 [0.096, 0.145] | +0.130 [0.102, 0.160] |
| C3 − C1 (GRPO, original prompt) | +0.200 [0.173, 0.228] | +0.211 [0.180, 0.243] | +0.228 [0.192, 0.266] |
| C4 − C3 (prompt, GRPO) | +0.019 [0.003, 0.035] | +0.023 [0.006, 0.041] | +0.020 [−0.002, 0.044] |
| Interaction (C4−C3)−(C2−C1) | −0.092 [−0.118, −0.066] | −0.097 [−0.127, −0.068] | −0.110 [−0.148, −0.074] |

The gains do not shrink as k grows; they grow slightly. So neither method only sharpens the model onto problems it could already solve with more tries (a common worry with RL post-training, where pass@k gains fade at large k). Here GRPO and the prompt both turn problems that were 0/4 into solved ones, mostly by keeping the answer inside the token budget. With only 4 samples this says nothing about large k. The ordering and the negative interaction are the same at every k; at pass@4 the C4 − C3 gain is no longer significant (CI includes 0).

## No-reasoning baseline (C0, added after the presentation)

Feedback asked for a baseline with no reasoning at all. Qwen3-4B-Thinking-2507 has no way to turn thinking off. Pre-closing its think block in the prompt (`<think>\n\n</think>\n\n`) does not work: in a trial of 192 samples the model just reasoned in the visible answer ("Okay, let's try to figure out this problem step by step…"), 66% hit the token limit, and 72 opened a new `<think>`. That run was cancelled.

C0 is therefore **Qwen/Qwen3-4B-Instruct-2507**, the non-thinking model released alongside the Thinking model and built from the same base. It is run with the original prompt, the same 500 × 4 problems, the same sampling (T 0.6, top-p 0.95, top-k 20; Qwen recommends T 0.7 and top-p 0.8 for this model), the same 8192-token limit and the same scorer (run `c0-instruct-1198173`, 0.4 node-hours).

| | C0 Instruct, no reasoning | C1 Thinking, original prompt |
|---|---|---|
| pass@1 | **0.448** [0.410, 0.487] | 0.358 [0.320, 0.397] |
| pass@2 | 0.519 [0.478, 0.560] | 0.403 [0.362, 0.444] |
| pass@4 | 0.574 [0.530, 0.618] | 0.434 [0.392, 0.478] |
| Introductory / interview / competition | 0.665 / 0.383 / 0.190 | 0.608 / 0.282 / 0.060 |
| Mean completion tokens | 2,241 (median 664 when not truncated) | 6,837 |
| Truncated at 8192 tokens | 11.8% | 63.6% |

Paired against C0 (pass@1, bootstrap CI; McNemar counts are "only C0 passes / only the other passes"):

| Comparison | Δ pass@1 | 95% CI | McNemar | p |
|---|---|---|---|---|
| C1 − C0 | −0.091 | [−0.122, −0.060] | 302 / 121 | 6e-19 |
| C2 − C0 | +0.020 | [−0.011, 0.050] | 190 / 230 | 0.057 |
| C3 − C0 | +0.110 | [0.079, 0.140] | 119 / 338 | 2e-25 |
| C4 − C0 | +0.129 | [0.099, 0.159] | 103 / 360 | 2e-34 |

At pass@4 the differences are C1 −0.140 [−0.180, −0.100], C2 −0.010 [−0.050, 0.028], C3 +0.088 [0.050, 0.126] and C4 +0.108 [0.070, 0.146].

**What this adds**

1. **Under an 8192-token budget, the thinking model with the original prompt is worse than not reasoning at all** (−9 points), on every difficulty level. Most of its samples run out of tokens before answering.
2. **The GEPA prompt alone only brings the thinking model level with the no-reasoning model** (C2 vs C0: +0.020, not significant; at pass@4 slightly below).
3. **Only GRPO makes reasoning pay off within this budget**: C3 and C4 beat the no-reasoning model by 11–13 points at pass@1 and by 9–11 at pass@4.

So most of the gains in the 2×2 recover what the token limit takes from the thinking model, and only GRPO goes clearly past what the model family can do without reasoning. This reading assumes the 8192-token limit; with a larger budget C1 would do better (its budget-forced run reaches 0.601, see `C1.md`).

How the Instruct model fails: 46 syntax errors and 4 answers with no code, and the 236 truncated samples (3 pass) mostly come from hard problems where it keeps working things out in code comments. 265 samples have more than 300 words of prose before the code, so "no reasoning" means no separate thinking phase, not zero explanation.

## Figures

Made by `scripts/make_plots.py` (`uv run --no-project --with matplotlib --with numpy python scripts/make_plots.py`) from the per-sample outputs in `$WORK/gepa-grpo-runs`.

| | |
|---|---|
| ![2x2](figures/fig1_main_2x2.png) **1.** pass@1 for the four conditions | ![effects](figures/fig2_effects.png) **2.** Paired effects and the interaction |
| ![difficulty](figures/fig3_by_difficulty.png) **3.** pass@1 by difficulty | ![outcomes](figures/fig4_outcomes.png) **4.** Outcome of every sample |
| ![tokens](figures/fig5_token_use.png) **5.** Share of samples finished by each token count | ![grpo](figures/fig6_grpo_training.png) **6.** GRPO training curves |
| ![gepa](figures/fig7_gepa_search.png) **7.** GEPA search: candidates, lineage, best so far | ![dev](figures/fig8_gepa_dev_choice.png) **8.** GEPA prompts on gepa_val vs dev |
| ![compute](figures/fig9_gain_vs_compute.png) **9.** Gain over C1 vs node-hours | ![pass@k](figures/fig10_pass_at_k.png) **10.** pass@1, @2, @4 per condition (C0 dashed) |
| ![C0](figures/fig11_no_reasoning_baseline.png) **11.** pass@1 vs tokens, with the no-reasoning baseline C0 | |

Fig. 6 also shows that about 60% of GRPO groups had all 8 rewards equal throughout training (no learning signal from those problems), and that token entropy fell only slightly (0.20 → 0.18).

## Why the two gains overlap: the token budget

| | C1 | C2 | C3 | C4 |
|---|---|---|---|---|
| Out of tokens while thinking (`unfinished_think`) | 1,182 (59.1%) | 950 (47.5%) | 596 (29.8%) | 472 (23.6%) |
| Truncated at 8192 tokens (any part) | 63.6% | 48.6% | 34.3% | 25.5% |
| Mean completion tokens | 6,837 | 6,073 | 5,461 | 4,672 |
| Code ran (`ok`) | 763 | 1,039 | 1,350 | 1,502 |
| `no_code` / `syntax_error` | 40 / 15 | 1 / 10 | 35 / 19 | 4 / 22 |
| Problems all fail / mixed / all pass | 283 / 82 / 135 | 218 / 101 / 181 | 169 / 103 / 228 | 159 / 111 / 230 |

The main failure in C1 is running out of tokens while still thinking. In C1's budget-forced run, 41% of those cut-off samples pass once an answer is forced (see `C1.md`). Both methods mainly fix this:

- The GEPA prompt tells the model about the budget and asks it to reason briefly.
- GRPO is trained with a strict reward, where a truncated sample scores 0, so it learns to finish within the budget.

Once GRPO has shortened the reasoning, the prompt has less left to fix. With both, it still cuts truncation from 34% to 25%.

## By difficulty

| | C1 | C2 | C3 | C4 |
|---|---|---|---|---|
| Introductory (150) | 0.608 | 0.702 | 0.758 | 0.755 |
| Interview (300) | 0.282 | 0.403 | 0.490 | 0.525 |
| Competition (50) | 0.060 | 0.155 | 0.360 | 0.350 |

- GRPO's lead over the prompt is largest on competition problems (0.36 against 0.155). These need the most reasoning, and a prompt that asks the model to reason less can only help so much there.
- On the GRPO model, the prompt helps on interview problems (+3.5 points) and is neutral elsewhere.
- Per-difficulty numbers, especially for the 50 competition problems, have wide intervals.

## GEPA (C2 prompt search)

- **Setup:**
  - Package: `gepa` 0.1.4 with a custom adapter (`src/codegen/gepa_adapter.py`) that optimizes only the system prompt.
  - Data: `gepa_train` (100 problems) for the reflection minibatches of 5, and `gepa_val` (100 problems) for Pareto selection.
  - Scoring: the C1 sampling settings with one sample per problem, scored 1 only if every test passes.
  - Budget: 2,000 metric calls (one problem run counts as one call), with merges allowed.
- **What the reflection model saw:** Qwen/Qwen3-30B-A3B-Thinking-2507, served by vLLM on its own node. For each minibatch example it got:
  - the problem statement (up to 2,500 characters);
  - the first 1,000 and last 1,500 tokens of the reasoning;
  - the answer (up to 1,500 tokens);
  - the judge's feedback.
- **Run:** two 2-node jobs (1146293, 1146490), resuming from GEPA's `run_dir`. When the second job resumed, it re-scored the original prompt and got the same 37/100.
  - 63 iterations produced 63 proposed prompts.
  - 13 proposals beat their parent on the minibatch and were scored on the full validation set. With the original prompt, that makes 14 candidates.
  - Validation score went from 0.37 (original) to 0.53 (#1, found after 120 calls). No later candidate beat it: #3 tied at 0.53, and the rest scored 0.34–0.50.
- **Dev selection** (200 dev problems × 4 samples; GEPA never saw this split):

  | Prompt | Validation | Dev pass@1 | Dev truncated |
  |---|---|---|---|
  | original | 0.37 | 0.338 | 66.3% |
  | **#1 → `gepa_v1`** | 0.53 | **0.494** | 47.8% |
  | #2 ("Do not write any reasoning") | 0.50 | 0.460 | 52.4% |

  - #3 and #4 were not run on `dev`: they were waiting in the `gh` queue, and we picked #1 without them.
- **`gepa_v1`** (`src/codegen/prompts/gepa_v1.txt`):

  > You are an expert Python programmer with a strict token budget of 8192 tokens. Solve the programming problem by providing the correct solution in Python. Your reasoning must be extremely concise - state only the key insight and algorithm. Immediately output the code as the final answer with no extra text, explanations, or examples. The token budget is limited, so be direct and efficient. If the solution is impossible, output -1 or the appropriate answer as specified.

  - The last sentence ("output -1…") comes from training problems whose answer for impossible inputs is -1. It is mild overfitting to the training problems; we left it in rather than edit the prompt by hand after selection.
  - Every top candidate made the same move: state the budget and demand short reasoning. #2 says "Do not write any reasoning", yet still averages 6,600 tokens on `dev`, because the model thinks regardless. The instruction shortens the thinking; it does not remove it.

## GRPO (C3 weights)

- **Setup:**
  - Trainer: TRL `GRPOTrainer` with vLLM in colocate mode, a LoRA adapter of rank 32, and learning rate 1e-5.
  - Rollouts: 16 problems × 8 samples per step from the 756 `grpo_train` problems, with the original prompt and the same 8192-token limit.
  - Loss: `dr_grpo`, with no KL penalty (β 0) and no reward scaling.
- **Reward:** the fraction of tests passed. A sample that runs out of tokens is kept in the loss with reward 0.
- **Run:** 120 steps across seven jobs, ending in a long `gh` job (1140771). We stopped it during step 121 at the user's request and used checkpoint-120.
- **Dev curve:** 64 dev problems × 4 samples, every 20 steps.

  | Step | 0 | 20 | 40 | 60 | 80 | 100 | 120 |
  |---|---|---|---|---|---|---|---|
  | pass@1 | 0.363 | 0.422 | 0.484 | 0.500 | 0.539 | 0.563 | 0.605 |

  Dev pass@1 was still rising at step 120.

## Compute

All Vista runs used GH200 nodes (1 GPU each); 1 node-hour costs 1 SU.

| | Node-hours | 4B rollouts | 4B completion tokens | Other |
|---|---|---|---|---|
| **GRPO training** (7 jobs) | 24.1 | 15,360 training + 2,048 dev-eval | 99.1M (training) | — |
| **GEPA search** (2 jobs × 2 nodes) | 6.1 (3.05 per node) | 2,135 (GEPA counts 2,035; +100 from re-scoring the seed on resume) | 13.5M | Reflection LM: 63 calls, 1.00M prompt + 0.09M completion tokens, 627 s of generation |
| GEPA prompt choice on `dev` (3 prompts) | 1.3 | 2,400 | ~15M | — |
| Eval C1 | — (LS6, 3×A100, 3,957 s generation) | 2,000 | 13.7M | — |
| Eval C2 / C3 / C4 | 0.93 / 0.96 / 0.79 | 2,000 each | 12.1M / 10.9M / 9.3M | — |

- **Cost to obtain each method:** GEPA needed about a quarter of GRPO's GPU time (6.1 against 24.1 node-hours) and about 7× fewer 4B rollouts.
- **Gain per node-hour:** GEPA bought +11 points with that, GRPO +20. GEPA is cheaper per point, but GRPO reaches higher.
- **The reflection node was mostly idle.** It generated for 627 s out of about 3 hours. A smaller or shared reflection server, or an API model, would cut GEPA's cost close to 3 node-hours.
- **Inference cost:** the GEPA prompt and GRPO both shorten outputs, so they lower inference cost too. C4 uses 32% fewer tokens than C1.

## Caveats

- **One run per condition.** There is one GEPA run and one GRPO run, each with seed 0. The intervals cover variation across problems, not across training runs.
- **Weak tests can let wrong code pass.** Some APPS-test problems have only a few tests, so "passes every test" can overstate correctness. The `C1.md` spot check found real solutions.
- **The C1 strict run was on different hardware.** It ran on LS6 (A100), and the others on Vista (GH200). The sampling settings are the same, but its timing numbers are not comparable.
- **The final prompt was picked on `dev` from only part of the candidates.** It was chosen from 2 GEPA candidates plus the original prompt, not from all the top candidates.
- **C0 is a different model.** Qwen3-4B-Instruct-2507 shares the base model but had its own post-training, and it ran with the Thinking model's sampling settings rather than its own recommended ones.
- **GRPO was stopped before it plateaued.** A longer run would probably widen GRPO's lead.
