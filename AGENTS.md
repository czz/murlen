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

# Brick 3 — homeostatic night size (design registered 26 Dec)

Measured constraints: the dose bell survives mixing; WHO is
rehearsed is irrelevant (surprise-proportional allocation
REFUTED in the 40-day mixdecay arm — slightly worse than
control); only total dose matters; drift ignites at archive
saturation; its vital signature is end-of-night loss collapsing
to 0.3-0.6 in late life. Before touching code: biological
report on how sleep ENDS (adenosine homeostat, NREM/REM
termination, Tononi synaptic homeostasis — sleep as
renormalisation, not only engraving). Candidate mechanisms,
one causal line at a time: (A) night size proportional to the
day's aggregated surprise; (B) stop at the measured golden
engraving depth ~2.2 nats; (C) sparse compressed replay events,
few per episode per night; (D) slope-based closure (night ends
when loss stops descending). Measurement design: the sick
organism is already saved — `crossover_mixsel_seed0_day39.pt`
(held-out 5.664, actively drifting). 10-day continuations in
vitro, one arm per candidate + unchanged control; the right
brick must arrest or reverse the drift against the control's
+0.1/5days. Cost ~1h per arm instead of 5h in vivo. Predictions
to be registered formally when the front opens.
