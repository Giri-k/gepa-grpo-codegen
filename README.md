# gepa-grpo-codegen

Can prompt optimization (GEPA) and weight post-training (GRPO + LoRA) improve first-attempt Python code generation together?

Course project for *Post-Training of Large Language Models* (UT Austin, Fall 2026). Target model: Qwen3-4B. Data: APPS. Training runs on TACC.

The four conditions:

| | Original prompt | GEPA prompt |
|---|---|---|
| **Base Qwen3-4B** | C1 | C2 |
| **GRPO (LoRA) Qwen3-4B** | C3 | C4 |

Primary metric: pass@1 on a fixed, prespecified APPS test sample.

## Results

Model: Qwen3-4B-Thinking-2507. 500 APPS-test problems × 4 samples, strict 8192-token budget. Brackets are 95% bootstrap intervals.

| | Original prompt | GEPA prompt |
|---|---|---|
| **Base** | C1: 0.358 [0.320, 0.397] | C2: 0.468 [0.429, 0.508] |
| **GRPO** | C3: 0.558 [0.518, 0.598] | C4: 0.577 [0.538, 0.616] |

![pass@1 for the four conditions](results/figures/fig1_main_2x2.png)

Both methods help, but their gains overlap. The interaction (C4 − C3) − (C2 − C1) is −0.092 [−0.118, −0.066], mostly because both cut the reasoning that would otherwise run past the token budget. The same ordering and the same negative interaction hold for pass@2 and pass@4 (C4: 0.637 and 0.682; C1: 0.403 and 0.434). Details, pass@k, the compute table and caveats are in [results/RESULTS.md](results/RESULTS.md).

**No-reasoning baseline (C0):** Qwen3-4B-Instruct-2507 with the same prompt and budget scores 0.448: better than C1 (the thinking model runs out of tokens), level with C2, and 11–13 points below C3/C4.

**Short vs long programs:** on problems whose official solution is short, all conditions score 0.71–0.85. On long ones the thinking model collapses (C1 0.065 vs C0 0.194), and GRPO + GEPA recovers the most (C4 0.289).

See [plan.md](plan.md) for datasets, design options, and the task list.
