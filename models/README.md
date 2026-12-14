# Models

Training writes checkpoints locally. The main experiment uses
`reviewer_revision_v9_markov_fix/seed_<n>/checkpoints/`. The separate
conditioning study uses `conditioning/<architecture>/seed_<n>/checkpoints/`.
Use the checkpoint saved at step 300,000. PPO may finish the current rollout
batch after that step. Keep weights outside version control.

