# Results

Every folder is one real run exported by the notebook (section 12), unchanged except for removing random run ids from folder names.
Each has `runtime.json`, `model_calls.json` and `golden_results.json`; synthetic sweeps add a `synthetic/` folder.

| Folder | Run | Prompt | Golden |
|---|---|---|---|
| `v37_colab_t4_qwen2.5-7b/` | A | v3.7 | 0/3 |
| `v38_1_colab_t4_qwen2.5-7b/` | B | v38.1 | 0/3 |
| `v38_2_colab_t4_qwen2.5-7b/` | C | v38.2 | 0/3 |
| `v38_3_colab_t4_qwen2.5-7b/` | D | v38.3 | 2/3 |
| `v38_4_colab_t4_qwen2.5-7b/` | E | v38.4 | 3/3 |
| `v38_4_repeat_colab_t4_qwen2.5-7b/` | F (main run repeat) | v38.4 | 3/3 |
| `v38_4_campaign_colab_t4/` | F (experiment campaign) | v38.4 | ablation, other models, thinking models, auditor |

- Read a run: `python -m tago analyze results/<folder>`; check one: `python -m tago results check results/<folder> --synthetic`.
- The tables in `docs/results_v38.md` are generated from these folders (`python tools/build_report.py`).
- Raw Colab downloads (random run ids in the folder names) are not part of the repository; the folders above are the curated copies. `node.tasks.json` is this folder's task graph.
