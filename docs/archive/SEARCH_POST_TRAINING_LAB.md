# Search Evidence Post-Training Lab

This lab generates post-training trajectories for evidence-grounded answers that use `network_search` cautiously.

## Files

- `code/run_search_post_training_lab.py`: CLI entry point.
- `code/post_training/search_data_factory.py`: search task factory.
- `code/post_training/search_rollout_runner.py`: deterministic teacher rollouts and network quota guard.
- `code/post_training/search_reward_verifier.py`: citation, grounding, cache, and safety rewards.
- `code/post_training/search_sft_exporter.py`: project/OpenAI/preference SFT exports.

## Safe Mock Verification

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python run_search_post_training_lab.py \
  --provider mock \
  --top_k 2 \
  --outdir ../outputs/search_post_training_lab_mock_full
```

Mock runs never use the network. They cover latest-info, query rewrite, evidence selection, conflicting results, no-results, local-vs-network, and no-search decisions.

## SerpApi Plan Only

Run this before any real search. It only checks local cache and writes `network_usage_plan.json`.

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python run_search_post_training_lab.py \
  --provider serpapi \
  --top_k 2 \
  --outdir ../outputs/search_post_training_lab_serpapi_plan \
  --plan_only
```

## Limited Real Search

Only run after reviewing `network_usage_plan.json`. The command below caps new SerpApi calls at 5.

```bash
cd /data/shixun/zhz/agent/code
source /data/shixun/zhz/agent/.agent_search_env
../.venv-agent/bin/python run_search_post_training_lab.py \
  --provider serpapi \
  --top_k 2 \
  --limit 5 \
  --allow_network \
  --max_network_calls 5 \
  --outdir ../outputs/search_post_training_lab_serpapi_seed5
```

The API key must stay in `/data/shixun/zhz/agent/.agent_search_env`; do not write it into source files, logs, or generated datasets.

## Guard Behavior

For real providers, uncached searches are refused unless both flags are present:

- `--allow_network`
- `--max_network_calls N`

Cache hits do not count as network usage because `network_search` returns `cache_hit=true` and `network_used=false`.
