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
- Memory state is batched: `mem` rows follow the batch slots of
  whatever run produced them. Passing them to a forward with a
  different batch size silently discards the whole buffer
  (`len(mem0)==B` validation) — slice a single row for single-stream
  evaluation. This bug invalidated a full series of intact/emptied
  comparisons; exact cross-arm identity in measurements is a red
  flag, not a result.
- When a measurement is the reason for a design decision, save the
  model checkpoint: evaluations evolve and re-training costs hours.
- Never write checkpoints to /tmp: it is a small tmpfs (7.8GB) that
  filled up mid-save and killed a multi-hour run, and it vanishes on
  reboot. Checkpoints go to ~/murlen-checkpoints/ on real disk.
- Long experiment processes must be launched with `setsid nohup ...
  < /dev/null &`: a plain `&` (even with nohup) gets killed with the
  process group when the desktop session closes.
