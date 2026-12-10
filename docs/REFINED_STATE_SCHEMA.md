# Refined-hypothesis state

`scripts/generate_refined_hypotheses.py` creates the artifact consumed by later REFINE inference and ablation runs.
The file is atomically replaced after every support image, so an interrupted API run leaves a valid checkpoint.

Important fields:

- `schema_version`: current schema identifier.
- `task`, `provider`, `model`: run provenance.
- `initial_hypotheses`: S1 output before evidence adaptation.
- `initial_verified_hypotheses`: logic-only ablation state; it is not substituted into the main S2/S3 path.
- `evidence_memory`: S2 image-grounded observations.
- `refined_hypotheses`: latest S3 hypotheses and the default state consumed by inference.
- `verification`: S4 controlled logic rules, conflicts, backend, and repair count.
- `history`: per-support-image before/proposed/verified states and repairs.
- `config`: convergence, repair, exact support selection paths/manifest, and random-seed settings.
- `completed`: whether the command reached a clean terminal checkpoint.

The loader also accepts the older notebook shapes containing `refined_hypotheses`, top-level `hypotheses`, or the last
`history[*].new_hypotheses` list.
