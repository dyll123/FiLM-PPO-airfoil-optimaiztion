# Pruned FiLM-PPO Airfoil Project

This folder has been reduced to the files needed for the manuscript-oriented
FiLM-PPO workflow:

1. Run or inspect the conditional PPO / FiLM pretrained-inference pipeline.
2. Regenerate or verify the figures and generated tables used by
   `../Computers_Fluids_LaTeX_edit_work/main.tex`.
3. Keep the saved JSON/CSV result sources required by those figure scripts.

## Main Entry Points

- `train_rl.py`: conditional PPO / FiLM environment, model-building,
  evaluation, few-shot adaptation, and plotting helpers.
- `post_train_analysis.py`: post-training inference and paper result-data
  generation stages.
- `scripts/paper_figures_by_chapter/build_all.py`: chapter-ordered figure/table
  manifest and runner.
- `scripts/paper_figures_by_chapter/check_latex_mapping.py`: checks that the
  active LaTeX manuscript references match the figure/table manifest.

## Expected Pretrained Model

The paper inference scripts expect:

```text
models/ppo_airfoil_conditional_film.zip
```

That model file is not present in the current workspace snapshot. The old
single-objective demo model files were removed to avoid confusing them with the
FiLM-PPO manuscript model.

## Figure Mapping

The manuscript figure/table code map is in:

```text
scripts/paper_figures_by_chapter/manifest.py
```

Run the lightweight correspondence checks from this folder with:

```powershell
python scripts\paper_figures_by_chapter\build_all.py --check
python scripts\paper_figures_by_chapter\check_latex_mapping.py
```

Use a Python environment with `requirements.txt` installed for full
regeneration.

