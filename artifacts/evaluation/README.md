# Evaluation artifacts

`scripts/evaluate_isaac_lab_goal.py` writes measured acceptance evidence here:

- `summary.json`: aggregate and final per-scenario results;
- `attempts.csv`: every attempt, including failed retries;
- `failures.csv`: failure-only rows;
- `scenario_metrics.csv`: required final evaluation table.

These files must come from an actual Isaac Lab checkpoint run. They are absent
until remote simulation connectivity returns. Never replace missing measurements
with fabricated values.
