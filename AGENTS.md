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
- Long experiment processes must be launched as systemd user
  services: `systemd-run --user --unit=<name> /usr/bin/bash -c
  '.venv/bin/python script > /tmp/log 2>&1'`. `setsid nohup` is
  NOT sufficient — the desktop app's shutdown cleanup kills its
  whole process tree including detached sessions; a systemd unit
  lives outside that tree (verified: service survived, detached
  process died at the same step twice).
- mem-carry training chains the backward graph across steps:
  RAM grows linearly with batch x steps-per-night. At batch 16 a
  50-step chunk needs ~25-30GB — the 15GB machine OOM-kills the
  process reproducibly mid-chunk (and memory pressure from these
  runs has crashed the desktop itself). Small batch is not just
  the healthy regime: it is the only affordable one on this
  hardware. Checkpoints and corpus copies belong on real disk.
- Mixed-length corpora (e.g. 256-long episodes beside 1024-long
  pieces) create fully-padded rows in the chunks beyond a row's
  length; a batch drawn only from short rows has zero valid
  targets and cross_entropy returns nan WITH ZERO GRADIENTS —
  no skip counter fires, the step is silently void. `_ce` now
  defines empty supervision as zero signal. A nan loss print
  with finite gnorm and skipped=0 is this signature exactly.

# Tools for future fronts

- Alphabet campaign (not yet open): detecting emergent discrete
  units in representations without choosing cluster counts by
  hand — `~/Progetti/mertens-persistence/mertens_persistence.py`
  has a verified GF(2) persistent-homology engine
  (`persistence_bars`): features persisting across scales are
  structure, short bars are noise, nothing chosen a priori.
  Needs a Vietoris-Rips construction over point clouds (the
  divisibility-complex part is RH-specific, unused); pure
  Python, cubic — fine for targeted probes of a few hundred
  activation points at a time.

