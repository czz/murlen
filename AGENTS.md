# Operational notes

- GPU runs: `.venv/bin/python` (torch cu124, GTX 1050 Ti 4GB).
  Experiments are slow (tens of minutes to hours); run them in
  background and poll.
- When piping experiment output through `grep` for monitoring, use
  `grep --line-buffered`: grep block-buffers when writing to a file,
  so short per-day logs stay invisible until the process ends.
- Episodes stored by the gateway are vocabulary ids, not raw symbols:
  re-tensorizing them through the vocab lookup corrupts them (in
  synthetic worlds ids == symbols by luck, hiding the bug). Use a
  direct padding path for episodes (see `windows_ids` in
  tests/probe_active_reading.py).
- CUDA runs are not bitwise reproducible across processes; measured
  effects are large, but small day-to-day wiggles are noise.
- Regression: `.venv/bin/python -m pytest tests -q` — GPU tests fail
  with OOM if a long experiment holds the card; rerun when idle.
- Push over SSH (`git@github.com:czz/murlen`); HTTPS has no
  credentials.
