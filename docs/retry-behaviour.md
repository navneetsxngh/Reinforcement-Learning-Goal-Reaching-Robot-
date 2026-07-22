# Same-scenario retry behavior

Runtime proof passed in Isaac Lab on 2026-07-17.

Retry contract:

- one initial attempt plus at most three retries;
- exact start pose, goal, obstacle layout/dimensions, friction, motor strength,
  action lag, and observation bias restored;
- episode counters, velocities, action history, failure flags, and path length cleared;
- unrelated parallel environments remain unchanged;
- scenario fingerprint must match before every attempt.

Forced-invalid-state verifier produced four attempts. All four fingerprints
matched, all reset-state checks passed, unrelated worlds changed by exactly zero,
and retry bound was enforced. Evidence:
`artifacts/remote_final/verification/forced_retry_reproducibility.json`.

Deterministic evaluation produced `success_after_retry_rate = 0`. This is
expected: same deterministic policy plus same exact scenario repeats the same
outcome. Retry logic diagnoses reproducibility; it does not learn. Better results
require additional PPO training or a changed stochastic exploration policy during
training—not hidden weight updates during evaluation.
