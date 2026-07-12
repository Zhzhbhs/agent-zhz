# Kimi K2 Section 3 Mapping for B2/B3

This project implements a course-scale reproduction of selected ideas from
Section 3 (Post-Training) of the Kimi K2 technical report. It does not claim to
reproduce Kimi K2's model scale, full RL objective, or distributed RL system.

## Implemented and verified

- Section 3.1.1, tool specifications: B3 exports configured schemas and
  `advanced_features.py` infers parameter types from Python functions. The
  inference resolves postponed annotations, including integer, boolean,
  array, optional, and literal types.
- Section 3.1.1, agent/task/trajectory pipeline: the post-training factories
  create rubric-bearing tasks; rollouts execute the real B3-to-B2 tool path;
  reward verifiers score tool selection, arguments, execution, grounding, and
  safety; accepted records are exported as SFT and preference data.
- Hybrid execution: file, search, table, formatting, composite, and restricted
  code-execution skills provide deterministic or sandbox-grounded feedback.
- Reward-filtered SFT and preference optimization: the retained search corpus
  has real LoRA and DPO checkpoints under `outputs/`, with trainer states and
  adapter inference evidence collected in `outputs/paper_reproduction_evidence/`.
- Long-running agent recovery analogue: B1 checkpoints the user/LLM/tool stage
  boundary and can resume directly at a pending B3 tool stage without
  duplicating the user message or LLM call.

## Course-scale analogues, not exact reproduction

- The verifier is deterministic and rubric-based; it is not K2's learned,
  continuously updated self-critic model.
- DPO over generated preference pairs is used as a practical preference-
  optimization experiment. It is not the exact K1.5/K2 RL objective.
- Sequence-length limits provide a training/inference budget, but K2's
  per-domain token-budget penalty, auxiliary PTX loss, and temperature-decay
  schedule are not reproduced exactly.
- K2's colocated training/inference engines, distributed checkpoint engine,
  and cluster-scale partial-rollout infrastructure are outside this course
  project's B2/B3 scope.

## Acceptance evidence

- `code/run_post_training_lab.py`
- `code/run_search_post_training_lab.py`
- `code/post_training/`
- `code/train_tool_lora.py`
- `code/train_search_dpo.py`
- `outputs/paper_reproduction_evidence/manifest.json`

