# Contributing

```bash
pip install -e ".[dev]"
python -m pytest -q                      # unit, architecture, notebook and end-to-end tests
python tools/build_notebook.py --check   # the notebook must match the package and notebooks/narrative.md
```

- **The notebook is generated.** Edit the package under `tago/` (cells are marked `# %% cell: <id>`) and the explanations in `notebooks/narrative.md`, then run `python tools/build_notebook.py`. Every code cell needs an explanation in the narrative.
- **Architecture.** Inner rings never import outer rings (`tests/test_architecture.py`).
- **Results are data.** Raw run artifacts go under `results/<run>/` unchanged. Tables in the README are generated from them and a test compares them; do not type numbers by hand.
- **Every fix is pinned.** A failure seen in a real run gets a test that replays the recorded model output.
- **Task graph.** Update `node.tasks.json` when a task progresses, and run `python -m tago tasks validate`.

## Repository layout

| Path | Contents |
|---|---|
| `tago/` | The package, in rings: `core`, `application`, `infrastructure`, `workflows`, `gateway` |
| `notebooks/` | The generated Colab notebook (`.ipynb` and `.py` export) and `narrative.md`, its source of explanations |
| `results/` | Real run artifacts, one folder per run (see `results/README.md`) |
| `docs/` | `v38_review.md` (run-by-run analysis), `results_v38.md` (generated table of every run) and `v39_plan.md` (what the measurements say to do next) |
| `tests/`, `tools/` | Offline test suite; generators for the notebook and the results report |
| `node.tasks.json` | Project task graph (with sub-graphs in `tago/`, `notebooks/`, `results/`) |

## Versioning

One version, three places that must agree (`tests/test_versions.py` checks them):

| What | Where | Now |
|---|---|---|
| Package version | `tago/__init__.py` `__version__` and `pyproject.toml` | `3.8.4` |
| Prompt version recorded in every run | `tago/config.py` `PROMPT_VERSION` | `v38.4` |
| Latest released entry | first `## x.y.z (prompt ...)` heading of `CHANGELOG.md` | `3.8.4 (prompt v38.4)` |

- The notebook file name carries only the lab family (`v38`), never the patch: it is regenerated, not versioned by name. Colab saves such as `tago_v38_6_...ipynb` or `... (1).ipynb` are local exports, not versions; keep them in `.legacy/`.
- Run folders under `results/` are named after the prompt version that produced them (`v38_4_...`) and are never edited.
- A change to code or prompt text bumps the version and adds a CHANGELOG entry; unreleased work goes under `## Unreleased`.

Local only and git-ignored: `.legacy/` (earlier lab versions, Colab exports, raw Colab downloads in `.legacy/colab_raw/`, sync archives), `data/`, and `results/v38-colab/` if you download raw runs there again.
