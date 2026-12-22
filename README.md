![MURLEN](murlen.jpg)

# MURLEN

**Multi-Universe Learning/Reasoning Network**: a model that learns to **predict sequences of symbols**, with persistent memory on file.

MURLEN is a **multi-voice predictive engine**: universes are parallel hypotheses about the world — the mechanism of thought, simulation (imagining = running the model in idle) and comparison between interpretations (`Comm` is the "stage" of global workspace theory: every universe exposes a voice, every slot chooses whom to listen to). `z`, the state carried between blocks, is working memory: volatile, continually rewritten, with a gate that can protect slots from rewriting. The long-term fact repository is `store.py`, and `gateway.py` is the door connecting it to the scratchpad: episodes that leave traces enter the archive during sleep and return as replay during consolidation.

MURLEN does not work on raw text, audio or video. It receives **sequences of integers**, where every number is a symbol (a glyph, a sound, ...), and learns to guess the next symbol. It receives no labels: the learning signal is prediction error ("surprise").

Transforming data (text, images, audio) into symbols is **not** MURLEN's task: it must happen first, outside MURLEN.

```
sequences of symbols (integer ids)  ->  MURLEN (prediction + memory)
```

License: [BUSL 1.1](LICENSE) — free for non-commercial use (research, study, non-profit); companies that want commercial use must purchase a license. Four years after publication every version automatically becomes **GPL-3.0-or-later**: it remains open source forever.

![Architecture: symbols -> encoder -> universes (recurrent z, comm among voices) -> head; surprise writes the scratchpad and creates universes; the gateway carries episodes to the Store and during sleep presents them again as replay](architecture.jpg)

## Structure

| File | Role |
|------|------|
| `model.py` | The core: `MultiUniverse`, neural network with K universes |
| `bridge.py` | Converts symbols into tokens and trains next-symbol prediction |
| `store.py` | Persistent rule memory (append-only JSONL file) |
| `gateway.py` | The door between scratchpad and archive: episodes out, replay in |

### `model.py`: MultiUniverse

- **Shared transformer encoder**: `D=384`, `8` layers, `8` heads, maximum context `CTX=1024` symbols. Variant `branch_gain=True`: the output of each attention/FFN branch is scaled by a learned scalar gain born at zero — homeostasis of the residual stream. Without it the stream magnitude is a free gauge direction (everything downstream reads through layer_norm) and training drift can grow it geometrically across the blocks — invisible in forward, fatal in backward, where the ill-conditioned stack amplifies gradients past fp32 (measured end-to-end in the `explosion.pt` dissection, see `probe_replay`).
- **K universes**: every universe has a private latent state of `M=32` slots and its own update block (`UpdK`). The update is repeated `T=4` times.
- **Birth of universes** (`init`): how `z` is formed at the start of every forward.
  - `'learned'` (default): every universe has an inherited identity — a learned embedding `E_k`, different for each universe — plus a projection of the sequence content, identical for all. Universes are born already different.
  - `'projected'`: universes are born identical (`z=0`). Shared queries read the input and every universe has its own map `W_k` initialized to zero: diversity arises only from gradient (separate weights + jitter).
  The choice is structural: the two forms have different parameters and a checkpoint does not convert. Measured (`compare_init`, 3 seeds, both born at `K` and grown from 1 with `grow()`): equivalent loss within seed noise in both scenarios — the choice is one of design, not performance.
- **Asymmetry among universes**: during training every universe receives a slightly noisy version of the input (`JITTER=0.1`).
- **Communication** (`comm=True`): every universe exposes a summary of its state (its "voice"); only the deviation from the chorus passes through the channel — what one voice says differently from the others. Every slot of every universe reads voices by content (`Comm`, cross-attention): who listens to whom depends on context, not on a global vote. Enabled by default with `K>1`; it must be chosen when creating the model.
- **Recurrent mode** (`block_size=N`): the sequence is processed in blocks of N symbols; universe state passes from one block to the next — both through `zinj` (broadcast) and `zread` (content reading: every position queries the slots of `z`). Every slot has its own gate that can slow rewriting down to protecting it. Default is `block_size=64` with `K>1` (`UNIVERSE_BLOCK_SIZE`) and `block_size=0` with `K=1`. Recurrence homeostasis is **inside** the loop: `z` is normalized at every update iteration, not only at the end of a block — the `z→upd/comm→z` feedback can have gain greater than one and without the bound `z` diverges geometrically inside a single forward pass (measured 20→1.5×10⁷ in 4 iterations, masked at output by the final layer_norm), and the backward through those intermediates overflows into NaN, freezing training as an absorbing state.
- **Scratchpad** (`mem`, active when `block_size>0`): content-addressed episodic memory. After every window `annotate(h, surprise, pad)` consolidates positions whose symbol was unexpected (quartile fence over the surprise distribution, plus the episode boundary): they leave a snapshot trace that later positions query by content, even beyond the context. The channel lives on `scratchpad.lam` like `comm`. State is passed between windows with `mem0` — distinct from `z0`: they can be ablated separately. In `learn_prediction` writing happens inside `forward`, at every `block_size` block: the organ trains even inside a single window. Capacity `MEM_CAP=256` traces. Variant `mem_gate=True`: what to write is learned by a sigmoid gate instead of the quartile fence — measured as learnable on the two-fact probe (`tests/universes_gate.py`, first junction below chance on two seeds). Measured: it carries a discrete fact beyond ~500 symbols (where `z` cannot); binding two facts together is only partially learned. Variant `pair=True`: the trace is indexed by the discrete binding of the symbol pair `(s_{p-1}, s_p)` — every distinct pair leaves a trace only once (repetitions do not), the row is `(2d key, h)` and reading projects `h` into key space with `qpair`; `lam` starts at 1.0 because silent init closes by itself (random reads worsen loss → the gate lowers → no gradient on addressing). Sub-variant `anchor=True`: the left half of the query is the embedding of the current symbol (a family filter without learning); only the right half is learned, zero-init. Sub-variant `symbol=True`: the row value is `emb(s_p)` instead of `h` — the recalled content is the symbol itself (already the right half of the key), not the state that predicted it: the trace answers in vocabulary space and the head, being linear, acts as a learned un-embedding.
- **Growth** (`grow()`): adds a universe with an initially silent "voice" (zero weights). Moving from 1 to 2 universes automatically enables communication (also silent at first) and `block_size=64`, if they were not chosen at creation. It works with both `init` modes (`'learned'` and `'projected'`). It can fire by itself during training: see `vigilance` in `learn_prediction`.
- **Compatibility**: old checkpoints, with a single shared update block, are loaded by copying that block into every universe.

`forward(ids, pad, causal=False, z0=None, mem0=None, write=None)` returns `(z, h)`:
- `z`: final universe state, shape `(B, K, M, D)`;
- `h`: sequence representation, shape `(B, N, D)`.

`z0` and `mem0` carry state from one call to the next: if malformed they are discarded and the model restarts from zero, without errors. `annotate(...)` returns the traces to pass to the next call as `mem0` — but only in window mode: in block mode `forward` itself calls it and the returns are lost in the flow, so state is read with the `core.mem` property — there is no need to touch `_mem`. `write` is the hook used by `learn_prediction` to consolidate the scratchpad inside forward; leaving it `None` keeps window behavior.

`z` and traces are **not** in the `state_dict`: they are runtime state, not learned weights. `torch.save(m.state_dict())` saves knowledge but not "where thought had arrived" — at load time `z` restarts from zero and the scratchpad is empty (like waking up). To resume continuously, pass `z` and `mem` to `save_safe` (see `bridge.py`), which detaches them from the graph by itself.

Dimensions are chosen when creating the model; if unspecified, the constants at the top of `model.py` apply:

```python
core = MultiUniverse(vocab, K=3, comm=True, init='projected',
                     d=512, m=32, nhead=8, ctx=1024,
                     enc_layers=12, T=4, jitter=0.1)
```

`d` must be divisible by `nhead`. A checkpoint must be reloaded into a model created with the same dimensions.

### `bridge.py`: symbols -> prediction

- `vocab_from_sequences(seqs)`: maps seen symbols onto contiguous ids (ids `0` and `1` remain reserved, `1`=PAD).
- `tensorize(seqs, vocab, ctx)`: creates id tensors and the padding mask.
- `learn_prediction(core, seqs, vocab, steps, ..., batch=None, seed=0)`: trains the model to predict the next symbol (cross-entropy, AdamW, gradient clipping). Returns loss history and the prediction head.
  - `ctx`: symbols per sequence; `None` = model context (it cannot exceed it).
  - `head`: the head returned by a previous call, to continue training it instead of restarting from zero (useful for training in installments, for example before and after `grow()`).
  - `warmup`: in the first steps `lr` rises gradually to the chosen value (`None` = one fifth of steps, at most 200; `0` = fixed `lr`). It prevents training from stalling at the beginning with high `lr`.
  - `batch`: maximum sequences per step (mini-batches, shuffled with `seed`); `None` = all together.
  - `vigilance`: absolute surprise threshold — if loss stays above it for `patience` consecutive steps, the existing universes do not explain the data and `grow()` fires by itself (the optimizer is recreated with the current lr). `max_universes` stops growth (`8` by default). `None` = manual growth only.
  - `stall`: growth by slope instead of absolute level — if the loss shows no net descent over the last `patience` steps, learning has stalled and `grow()` fires; after a birth the window restarts. The measured blindness of the absolute threshold motivated it (`probe_vigilance`: loss falls below the warmup median and stays there). Strict best-tracking would never fire — on a finite corpus the loss keeps descending slowly by memorisation — so what matters is whether the window as a whole still descends. Honest limit: the stall cannot distinguish saturation from a task already learned — in the second case the extra universes are wasted capacity, capped by `max_universes`. The two modes can coexist.
  - `curriculum`: number of exposure phases (`None`/`1` = off). Cold-start on wide vocabularies is a measured failure and random subsets are worse than no curriculum (`check_decode` at N=256); the cure measured there is gradual exposure in a meaningful order. Symbols are ranked by first occurrence — the only order the data carry — phase *p* exposes the first `ceil(nsyms·p/P)` ranks, a sequence enters the phase when all its symbols are exposed, the last phase is always the whole corpus. Head, optimizer and loss history continue across phases: one training, not many.
  - `rebind`: anti-memorisation pressure (`False` = off). Every sequence is renamed by a fresh random bijection of the alphabet at every sampling — ids 0/1 fixed, structure preserved exactly, content impossible to memorise even within one step. Measured in `probe_replay`: static material is always memorised within a night, however transformed; with rebind the loss never collapses. Pressure is necessary but not sufficient — it does not by itself form the retrieval circuit, which has its own bootstrap requirements (see the `probe_replay` entry).
  - `diversity`: weight of repulsion among voices (`0` = off). If `>0`, voices too similar to each other pay in loss — pressure for every universe to say something different, so talking to each other is worthwhile.
  - On GPU the batch is adaptive: at every step it fills the VRAM free at that moment, decreases if other programs (browser, desktop) occupy it and rises when they release it. If memory is rejected mid-step, the step is repeated with the sequences that fit; if not even one fits, it waits for VRAM to be released (`MAX_WAIT`, 5 minutes). A 5% margin always remains free (`MARGIN`).
  - Padding reaches only the longest sequence in the group, not `ctx`; tensors are created per-batch, not over the whole corpus.
  - Sequences shorter than two symbols are skipped (they have no input→target); if none remain it raises `ValueError`.
  - With `block_size=0` (or `block_size` greater than sequence length) universes do not affect prediction and are not computed.
- `save_safe(core, path, head=None, z=None, mem=None)` / `load_safe(core, path, head=None)`: checkpoint with guarantees — every tensor must be finite (never NaN on disk; if it is not, saving is rejected and the previous file remains intact), writing is atomic (`.tmp` + `os.replace`: never half a file), and the previous file becomes `path+'.prev'` — the last healthy one always remains. At load time a corrupted/truncated/non-finite file falls back to `.prev`. Returns `True`/`False` (save) and the dict with `z`/`mem` or `None` (load). `z` and `mem` are detached from the graph automatically.
- `extend_optimizer(opt, core, head)`: after a manual `grow()` outside `learn_prediction`, adds the newborn universe's parameters to an existing optimizer as a new group with the same hyperparameters — without it they stay frozen and training is in vain. Returns the number of parameters added.

### `store.py`: memory

Append-only JSONL file: nothing is overwritten, every change adds a row. Every rule follows a lifecycle:

```
candidate --(>= consolidation_threshold confirmations after the first observation, default 2)--> consolidated
    |                              |
    +------ counterexample --------+--> demoted
candidate never confirmed and old --> forgotten
```

The threshold is chosen for each memory and can be changed at any time: `Store('listen.jsonl', consolidation_threshold=4)`, then `st.consolidation_threshold = 3`. Thus every channel (reading, listening, vision) can have its own.

Main methods: `add`, `confirm`, `contradict`, `revise`, `similar`, `active`, `consolidated`, `forget`, `audit`, `close`. A demoted or forgotten rule observed again in the world returns `candidate` — re-observation is evidence for the rule, not noise — and must re-earn consolidation; the counterevidence stays in its history. Note on `active`: without a family it returns only records with `kind='rule'`; with a family it returns all kinds — `forget` needs it to decay episodes too. `similar` recalls by equal fields among parameters, only on the current state of every rule (historical versions do not count), with a small reinforcement for rules already confirmed; the inverted index over fields avoids scanning the whole store.
The store keeps a persistent append handle (`close()` releases it, otherwise it closes at process end). Queries use RAM indexes (`_by_id` current state, `_inv` fields, `_by_n` confirmations per family); the file is reread only at startup.
If the process is interrupted mid-write, the incomplete row is removed at load time.

The current schema is English (`mem_schema_v2`).

### `gateway.py`: the episodes <-> archive door

Bidirectional message broker between scratchpad traces and the Store. Traces are `h` vectors without symbols: the archivable episode is the window that produced them, captured at the boundary.

- `Gateway(store)` — the broker is built over an existing Store.
- `wake(ids, surprise, pad, scratchpad, h=None)` — records as episodes of the day the lived windows that left traces beyond the episode boundary (always traced). The choice "what deserves memory" remains the scratchpad's: the quartile fence over surprise when writing is statistical, the gate's own decision (weight above the sigmoid midpoint, computed from `h` — required) when writing is learned (`mem_gate`): the fence is the surrogate for when nothing is learned, and on the smooth bounded distribution of a sigmoid it would never fire. Episodes are raw symbols, no interpretation.
- `sleep(recent=None, replay='verbatim')` — delivers episodes to the archive (`kind='episode'` records; observing the same symbols again in the world is a true confirmation, decided by identity), decays never-reinforced episodes (`forget`), and returns **replay** material: active episodes in birth order, ready to be reshuffled into the `seqs` of `learn_prediction`. Replay is the path that densifies address reads — the load required by the episodic channel (see `probe_scaling_n32`). `replay='interrogate'` returns every episode re-proposed from each of its entry points — all its suffixes of length > 1, longest first: position no longer identifies the content. `replay='rebind'` returns every episode under a fresh random renaming of the alphabet: structure preserved exactly, content unmemorisable in the weights — the only answering path is the trace. Verbatim replay is measured as harmful (`probe_replay`: memorization in the weights); re-interrogation helps the mechanism in isolation (`probe_interrogate`) but NOT at organ scale — content-keyed memorisation is even more robust than position-keyed (`first` 10.3 vs 6.2 for verbatim, both catastrophic against chance 3.0); `rebind` answers that diagnosis and produces the first real ablation separation of the series (the scratchpad is genuinely used), but the absolute level stays catastrophic — static replay material can always be memorised within a night, however transformed (see `probe_replay`).

The day buffer is persisted as it is captured: every episode is appended at once to a sidecar file (`store path + '.day'`, one JSON row per episode), recovered by the next gateway on the same store if the process dies before sleep, and emptied after delivery — the worst case of a crash mid-delivery is one more spurious confirmation, never a lost episode. The wake/sleep rhythm (when to sleep) is not this module's task: it lives in the organism (`mimo/cervello/`).

## Requirements

- Python 3.8+
- [PyTorch](https://pytorch.org/get-started/locally/)

```bash
pip install torch
```

### GPU

With an NVIDIA card it is enough to pass `device='cuda'` to `learn_prediction`. You need a PyTorch build with CUDA appropriate for the driver and card, for example for a GTX 1050 Ti with CUDA 12.4 driver:

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

The batch adapts by itself to free VRAM (see `learn_prediction`): there is no need to choose it by hand.

## Usage example

Run from the directory that **contains** `murlen/`:

```python
from murlen.model import MultiUniverse, param_count
from murlen.bridge import vocab_from_sequences, learn_prediction

# symbol sequences
seqs = [[12, 40, 40, 7, 3], [12, 40, 9, 7], [5, 3, 12, 40]]

vocab, n_vocab = vocab_from_sequences(seqs)
core = MultiUniverse(n_vocab, K=3, comm=True)
print(param_count(core), "parameters")

history, head = learn_prediction(core, seqs, vocab, steps=50, batch=2)
print("initial loss", history[0], "-> final", history[-1])
```

Memory:

```python
from murlen.store import Store

st = Store("memory.jsonl")
r = st.add("transformation", "alternation", {"from": 9, "to": 1}, "observation")
st.confirm(r)
st.confirm(r)  # -> consolidated
print(st.audit())
```

## Tests

From the directory containing `murlen/`:

```bash
pip install pytest
python -m pytest murlen/tests          # tests
python murlen/tests/bench.py [cuda]    # time per training step (CPU or GPU)
```

`tests/data/reference_bridge.json` contains the loss history of the code before optimizations: `test_same_result_as_before` verifies that learning has not changed. Tests in `test_gpu.py` are skipped if CUDA is not available.

The `tests/universes_*.py` scripts and `compare_init.py` are not regression tests but **measurement experiments** with ablations (they are slow and run on GPU): `universes_dialogue.py` cooperation (curriculum on dialogue; muting comm must cost), `universes_key.py` long-range memory, `universes_chain.py` chain reasoning, `universes_gate.py` learned-gate scratchpad writing, `universes_roles.py` specialization, `universes_book.py` and `universes_book_windows.py` measurement on real books, `universes_talk.py` and `universes_beyond_window.py` the synthetic variants, `compare_init.py` the `learned`/`projected` comparison. `universes_continue.py` and `universes_dialogue_continue.py` continue training from a saved checkpoint; `probe_text_bridge.py` measures the curriculum→real-text bridge (channel formation on synthetic facts, then continuation on books: channel survival and ablation deltas); `dissect_explosion.py` rereads offline the frozen batch of a gradient explosion captured in training; `reference.py` regenerates the regression baseline (only on reference code). Experiments print measurements to stdout; checkpoints and artifacts are written under `tests/data/`.

## What MURLEN does not do

- It does not read audio, image or video files: symbols must already be extracted.
- It does not generate text, audio or video: it only predicts the next symbol.
- It does not segment sequences into words and does not discover rules automatically: `store.py` provides memory and `gateway.py` fills it with **episodes** (the windows that left traces); *rules* remain to be written from outside.

## Known issues

- **`grow()` and optimizer**: after a manually called `grow()` the existing optimizer does not know the new parameters — pass it through `extend_optimizer(opt, core, head)` (in `bridge.py`) and they are added as a new group with the same hyperparameters, preserving the state of the old ones. With `vigilance`, `learn_prediction` recreates the optimizer by itself.
- **Universes and training**: with `block_size=0`, `learn_prediction` does not train universes (they would see the symbol to guess). With `K>1` the default is already `block_size=64`; a model created with `K=1` obtains them with `grow()`, unless `comm=False`/`block_size=0` were chosen at creation.
- **Communication among universes**: on pure next-symbol prediction (synthetic data and real books in 3 languages) `lam` learns to decrease and muting it does not change loss — the channel exists but is not needed (`tests/universes_book.py`, `universes_talk.py`). On the chain task — every junction updates the state needed by the next one — muting it **more than doubles** error on junctions (0.17→0.42): when state evolves and must be passed between inference steps, cooperation is the load-bearing channel, not an option (`tests/universes_chain.py`).
- **`z` does not carry discrete facts**: state carries local continuity beyond the context, but not long-range discrete information — measured on key, mark and dialogue tasks. `z` is working memory, not an archive: fact transport belongs to the **scratchpad**, measured on one and two facts bound together (dialogue: first junction of window 2 below chance only with the scratchpad — 1.27 vs 1.39 for a single fact, 2.61 vs 2.77 with two-fact binding; forgetting it or turning off its `lam` brings it back above chance). Curriculum training and sufficient steps are needed (`tests/universes_dialogue.py` — single fact, `tests/universes_dialogue_continue.py` — two-fact binding). With learned-gate writing (`mem_gate`) the positive result replicates on two seeds: first junction 2.09–2.60 against chance 2.773, and turning off the scratchpad brings it back to ~3.0-3.2 (`tests/universes_gate.py`).
- **Universe roles**: no clean specialization (neither by language nor by party), but on dialogue selective effects appear by response type — for example muting one universe halves loss on a specific junction and worsens it on another. Embryonic functional differentiation, not roles (`tests/universes_roles.py`).
- **The channel does not transfer to real text by itself**: formed on synthetic facts with the prefix curriculum (`probe_text_bridge`), the scratchpad reaches oracle-level addressing (`first` 0.024 over ~1400 keys, correct separation in ablations) — but continuing training on real books kills the channel (0.024→8.7, catastrophic forgetting of addressing) and ablations on text show null deltas: next-symbol prediction is almost always locally determined, and positions where retrieval would be needed are too sparse to sustain the signal. Episodic memory works mechanically, but demand for retrieval must be built — it does not emerge from passive reading. Side note: in that task `z` is irrelevant (`without-z` identical to intact) — transport is entirely the scratchpad's.
- **Chain reasoning**: measured positive — every junction produces state for the next one; the scratchpad carries the *computed* state beyond the boundary (first junction of window 2: 2.24 vs chance 2.77; forgotten: 3.2-3.8) and the chain continues in window 2 (junctions 0.17). It is the lowest level of multi-step inference, but it is verified (`tests/universes_chain.py`, `universes_continue.py`).
- **On real text the organs are not useful (yet)**: on consecutive windows of books in 3 languages (1000 steps, characters), carrying z+scratchpad does not help and indeed costs slightly (+0.005-0.02). The verdict is now solid: with the scratchpad trained inside forward, `lam` **decreases** by itself (~0.075→0.056) — where traces are redundant with respect to the encoder, the model itself closes the organ. Consistent with the picture: mechanisms activate on tasks with recurring facts; on natural text at this scale the memory signal is weak (`tests/universes_book_windows.py`, `universes_book.py`).

## Default constants

| Name | Value | Meaning |
|---|---|---|
| `D` | 384 | Every symbol is represented with 384 numbers, like a "description" of the symbol. The larger it is, the more nuance it can capture, but more memory is needed. |
| `M` | 32 | Every universe has 32 "boxes" in which it keeps its state, like 32 notes. |
| `NHEAD` | 8 | When looking at the sequence, the network observes 8 different aspects simultaneously, like 8 pairs of eyes looking for different things. |
| `CTX` | 1024 | How many symbols it sees together at most. |
| `ENC_LAYERS` | 8 | The encoder is made of 8 layers one above the other: every layer reprocesses what the one below understood. |
| `T_DEFAULT` | 4 | Every universe "rethinks" what it saw 4 times before answering. |
| `UNIVERSE_BLOCK_SIZE` | 64 | With `K>1` the sequence is processed in blocks of 64 symbols; state `z` passes from one block to the next. |
| `MEM_CAP` | 256 | How many traces the episodic scratchpad holds at most; the oldest ones fall out. Overridable with the constructor parameter `mem_cap`. |
| `JITTER` | 0.1 | During training every universe receives input with 10% different noise. Thus universes do not become identical copies (with 0 they collapse). |

## Sizing

| Data | Advice |
|---|---|
| Little (thousands or millions of symbols) | Smaller model, for example `d=256` and `enc_layers=4`. As it is, it would learn by heart instead of understanding rules. |
| Lots (hundreds of millions) | Default values are fine. |

## Capacity: measured vs declared

Sweep `tests/scale.py`: 12 axes × 3 values × 2 seeds, task with 200 facts at distance 200, L=1024, 120 steps. `ce_recall` is loss on positions of facts to recall (default 7.142). Short load: large differences count, not absolute values.

| Parameter | Measurement (`ce_recall`) | Verdict |
|---|---|---|
| `ctx` | 256→7.48, 1024→7.14, 2048→6.96 | Only clear knee: below fact distance it costs. Beyond double, modest gain |
| `K` | 1→7.01, 2→7.14, 8→6.58 | More voices help recall: best `ce_recall` of the sweep |
| `lr` | 1e-4→6.55, 3e-4→7.14, 1e-3→7.04 | Low pays on recall |
| `clip` | 0.5→6.63, 1→7.14, 4→6.84 | Tight pays. In `bridge.py` the ceiling now comes from the quartile fence over observed norms (`GRAD_NORM_HISTORY=200`), not from a number |
| `d` | 96→6.73, 384→7.14, 768→7.44 | At 120 steps the large model learns more slowly, not better. At 840 steps (`probe_vigilance`) d=96 reaches ~0.5 like d=384: slowness, not saturation |
| `enc_layers`, `m`, `nhead`, `T`, `block_size`, `jitter` | spread ~0.1–0.6 | Flat or noisy at this load |
| `MEM_CAP` | identical at every value | FIFO is verified on the writing side: 8/32/64/121 traces at the respective caps. On cost: the addressed reader now exists (probe_address_scaling, 2000 steps) — the cost measurement must be redone on that load |

Dedicated probes (`tests/probe_*.py`, measurements printed to stdout):

- **`probe_field` / `probe_book_field`** — the window boundary exists (initial positions more surprising), but on real text `z`+scratchpad fully compensate it (residual gap ~0). `ctx` remains a birth size: no growth in life justified by measurement.
- **`probe_development`** — E1: a model born K=1 learns faster than one born K=3 (1.53 vs 1.75); vigilance never fired because loss was already low. E2: the d=96/d=384 gap at 340 steps (1.07) closes at 840 — no measured structural saturation.
- **`probe_vigilance`** — absolute-threshold vigilance is blind to saturation: loss falls below the warmup median and stays there, never firing (arm A: growths 0, replicating). Stall vigilance is now implemented in `learn_prediction(stall=True)` — no net descent over the `patience` window, no number chosen by hand — and measured as arm D on the same load (200 steps, CPU): it **fires** where the absolute threshold stays blind (4 growths, K 1→5), but the final difference vs the blind control is +0.032 — noise. The honest reading: at this budget the loss is still descending at the end (slope Q1=0.13 even in the last quarter — no plateau exists), so the fires are noise-flats during ongoing learning, not saturation; the extra universes cost nothing measurable and gain nothing measurable. The detector works mechanically, but its benefit stays unproven for the deep reason already measured everywhere in this series: no body has ever shown structural saturation (`probe_true_saturation`) — a stall detector is a tool waiting for a load that needs it.
- **`probe_memcap` / `probe_reader` / `probe_reader_min` / `probe_reader_book`** — the scratchpad reader at 500 steps: **does not form** on exam tasks (flat at 1–60 facts, fence or learned gate, direct or curriculum) nor on real text at reuse positions (2.935 ≈ 2.934 ≈ 2.935). Verdict later overturned by the scaling probe: it was time, not structure (see `probe_address_scaling`).
- **`probe_reader_factors`** — when the *positional* reader is born: the decisive variable is **how many times the same fact is read per episode**. Dense use → content reading always; single use → never (intact ≈ episode-1). Curriculum irrelevant, arbitrary binding costs but does not kill.
- **`probe_reader_density`** — the knee is **low**: without curriculum, copying is already readable at 2 reads/fact (0.01 vs 1.61/4.84), arbitrary table at 4 (0.10 vs 2.71/5.69); at 1-2 reads it is flat or incipient. Conclusion: the flat book result does not depend on reuse density — at reuse positions text is predictable from local context, memory is not load-bearing and the channel receives no gradient. The reader is born only where the trace is the only path to prediction.
- **`probe_reader_many` / `probe_reader_address` / `probe_address_pressure`** — **addressed** recall (finding the fact by mark, not by position): at 500 steps it never emerges — neither with dedicated unambiguous marks, nor under maximum pressure (~63 reads/fact, half of loss on junctions). The only paths that emerge: positional slot with a single fact, in-window induction, small table in `z` (multi-fact cyclic, 0.58 without scratchpad). On **first occurrences** per window — the only load-bearing positions — chance response in every ablation.
- **`probe_address_scaling`** — **the overturning**: same addressed task at N=8, but 2000 steps instead of 500. On first occurrences: intact **0.41** vs chance 3.0, emptied 3.82, episode-1 6.81 (wrong traces → confident wrong answer: truly content-based recall), without-z 0.39 (it is the scratchpad, not z). Verdict: the addressed channel **exists** — it costs ~4× the training of positional reading; all previous "it does not emerge" results were under-trained, not structural.
- **`probe_reader_long`** — the real-world test: 14 long novels (~10.5M characters), pieces of 8 windows, d=384/8layers, **2000 steps**, 752 reuse positions beyond FIELD (87% deterministic). Result: **flat** — deterministic reuse is already predictable from weights (CE 0.78 with or without memory), and positions where the trace is the only path are too rare per fact (~1-2 reads) to train the channel. **Final verdict of the series**: the reader exists and can read by content, but the natural load of text does not train it — reuse is either predictable or does not repeat enough. For MIMO: memory is trained with behavior on text (re-readings, queries), not with text in a row.
- **`probe_true_saturation`** — no structural saturation in any body: even **d=96** forms addressed recall (first 0.86 vs chance 3.0); and at d=192 reading is almost perfect (0.003, episode-1 9.33). However an **emerging division of labor** was found: at d=96 z and scratchpad cooperate (removing z costs more than removing the scratchpad); at d≥192 the scratchpad specializes and z becomes redundant.
- **`probe_replay`** — the organ wake/sleep cycle on the N=32 wall: wake in eval + nights with replay from the Store. **Negative and instructive verdict**: verbatim replay = catastrophic forgetting + memorization (`first` 6.6, worse than chance 3.0 — the fresh control remains 3.008). Weights memorize repeated episodes and memorization *removes* pressure from the reading channel: answers come from weights, not from the trace. Measured on GPU in the organ-scale comparison of replay modes (8 days × 250 steps each, same environment, `first` against chance 2.996):

| replay | intact | emptied | episode-1 | no-z |
|---|---|---|---|---|
| verbatim | 6.233 | 6.542 | 6.229 | 6.733 |
| interrogate | 10.331 | 10.327 | 10.331 | 9.057 |
| rebind | 8.244 | **9.691** | 8.245 | 7.355 |
| rebind-train | 6.146 | 6.142 | 6.146 | 6.122 |
| combined | 6.044 | 6.214 | 6.093 | 6.109 |
| combined-bg | **0.882** | 5.894 | 8.579 | 0.879 |

Six honest verdicts. (1) Re-interrogation by suffixes is strictly WORSE than verbatim: removing position as a key leaves content as a key — the same content always has the same continuation, so the weights memorise content-keyed instead, which is even more robust. (2) `rebind` produces the **first ablation separation of the series** — emptied 9.691 vs intact 8.244: under renaming pressure the network genuinely uses the scratchpad, because weights cannot hold content that changes name — and the training signature confirms it (initial night loss rising across days, 20→29, where verbatim falls 25→13: every night the old memorisation is worthless). (3) But static material can always be memorised within a night (loss collapses to ~0.002), so the pressure was moved inside the training loop — `rebind-train`: fresh bijection at every step, the same across the windows of a row. The mechanism works exactly as designed — the night loss NEVER collapses (flat plateau at 6.17 for all 8 days, where verbatim falls to 0.008) — and the eval is the least catastrophic of the four arms (6.146). (4) Yet there is no ablation separation at all (emptied 6.142 ≈ intact): **pressure is necessary but not sufficient**. Preventing memorisation does not by itself form the retrieval circuit, because the channel has its own bootstrap problem — measured throughout the series: coverage, findable keys, open gate, time, density per fact are all necessary together. The arm ran with the basic scratchpad (lam init 0.1 — the documented bootstrap trap: random reads worsen loss, the gate lowers, no gradient reaches addressing). (5) `combined` — rebind pressure meeting the bootstrapped channel that already broke N=32 (`pair` indexing, `symbol` value format, lam init 1.0) — shows the **first positive dynamics of the series**, then dies of it. For the first four days everything moves in the right direction: lam RISES by itself (0.96 → 1.14 — the channel proving useful, the exact opposite of the absorbing trap where the gate closes), the night loss descends below the rebind floor (6.197 → 6.137, where pure rebind-train stayed flat at 6.17 for all 8 days — under renaming only retrieval can go below the unigram floor), and the eval separates in the right direction at non-catastrophic levels (emptied 6.214 vs intact 6.044, where rebind-train had 6.142 ≈ 6.146). But at lam ≈ 1.14 the gradients explode reproducibly — gnorm 1.55e6 in a single step, then every step non-finite (encoder embedding and layernorm branches), the stall guard freezes training at day ~4-5 and the eval measures a half-trained state. The dissection of `tests/data/explosion.pt` (frozen model + exact batch, saved by the guard) refutes the first guess — it explodes even at lam=0, even at L=16 where the memory path is inactive, `zclip` changes nothing, the head and every weight norm are identical to a fresh model: not memory, not the z recurrence, not the head, not degenerate weights. The real root cause: **the residual stream of the encoder grows geometrically across the 8 blocks — measured 5.5 → 5.9e7** (fresh model: 5.5 → 9.1). Everything downstream reads through layer_norm, so the stream magnitude is a free gauge direction — invisible in forward (the final ln hides it, h stays at 5.6, attention diffuse and healthy), degenerate in backward where the ill-conditioned stack amplifies the gradient 5-20× per block until the fp32 total-norm accumulation overflows and every step is skipped — the absorbing freeze. The same disease the project had already cured inside the z recurrence, this time in the encoder stream, ignited by rebind keeping the gradient signal strong and persistent where memorisation would have collapsed it. (6) `combined-bg` — same arm with `branch_gain=True` (learned per-branch scalar gains born at zero in every encoder block: the branches open only if useful and the drift cannot bootstrap) — is **the first positive result of the series**. Training fully stable for all 8 days: zero explosions, zero skipped steps, lam free to rise to 1.36 — past the fatal 1.1424 — night loss descending to **1.71**, far below the 6.17 rebind floor that pure rebind-train never left. Eval: intact `first` **0.882** against chance 2.996 — where every previous arm stayed catastrophic above 6 — with ablation separation of 5.0 points (emptied 5.894: emptying the scratchpad destroys the answers, the trace content is what carries them), episode-1 8.579, no-z 0.879 ≈ intact — the exact signature of `check_decode`: the answer comes from the trace, z irrelevant. Junctions even sharper: intact 0.225 vs emptied 1.477. Verdict: pressure + bootstrapped channel + numerical homeostasis are all three necessary — and together sufficient — for the retrieval circuit to form in the wake/sleep cycle. **Scaling verdict (N=64, same budget, cap 1024): the recipe does NOT transfer raw.** The night loss never breaks the plateau (7.24 → 7.09 drift only) and the eval is catastrophic everywhere with no ablation separation (intact/emptied/episode-1/no-z all ≈ 7.1, chance 2.996). The instructive signal is in lam: it first declines 1.0 → 0.92 over days 1-4 — the absorbing spiral starting, exactly as documented in the series — then reverses and climbs back to 1.17 by day 7: the formation is trying to ignite but the budget ends first. Density per fact is halved at N=64 (~7 reads/fact vs ~15 at N=32) and the keys competing per query double — the same wall the series already mapped in `check_decode` (cold-start needs time, density or curriculum), now measured inside the wake/sleep cycle.
- **`probe_replay` at scale (`n<N>`/`cap<N>`, curriculum `curr`)** — the combined recipe does not scale raw: at N=64 (cap 1024, same 8-day budget) everything stays catastrophic — intact `first` 7.112, emptied 7.119, no ablation separation, night loss never breaking the 7.1 plateau. lam tells the story: days 1-4 it FALLS (1.0 → 0.92 — the absorbing spiral: noisy reads worsen loss, the gate closes), days 5-7 it reverses and climbs to 1.17 — formation trying to ignite exactly as the budget ends. The same cold-start wall as `check_decode`, now measured inside the cycle. With the curriculum inside the cycle (`curr` — the world itself gets richer: the day's episodes use a growing ordered prefix of the facts, n_ep 8→16→32→64, two days per phase) the wall breaks. Night loss: 7.28→7.11 at n_ep=8, the knee at the first doubling (4.18 at n_ep=16), consolidation 1.41, and every further doubling costs only the new-material delta without returning to plateau (n_ep=32: 1.71→1.56; n_ep=64: 2.74). Eval at full N=64: intact `first` **2.408** vs chance 2.996 (was 7.112 without curriculum — same N, same budget, same architecture), emptied 6.932, episode-1 7.560, no-z 2.391 — 4.5 points of ablation separation and no-z ≈ intact: the answers come from the traces. Honest verdict: positive but partial. Junctions hold well (1.552) but first-position quality degrades with scale at fixed budget (0.882 at N=32 → 2.408 at N=64), and the day-7 night loss rising back (2.74 → 3.62) suggests interference among the 64 marks at full density — consolidation incomplete within budget. The mechanism scales; the budget does not. Doubling the budget (`days16` — 4 days per phase instead of 2) answers partially: intact `first` 2.408 → **1.478**, junctions 1.552 → **0.811** (emptied 6.839, episode-1 8.444, no-z 1.465 — separations intact). The easy phases consolidate perfectly with time (n_ep=8 night loss down to 0.98, extensions at 16/32 hold flat at ~1.0-1.6) — but at full density the night loss does NOT descend with more days, it RISES: 1.86 → 2.30 → 2.71 → 2.87 across days 12-15. The deficit is not incomplete consolidation: something at full density actively degrades. Two candidate readings, both architectural rather than channel-deep: interference among the 64 marks competing in the buffer, or dilution — the archive accumulates every episode ever lived (160 by day 15) while the night budget stays fixed at 250 steps, so per-episode exposure drops as the organism ages. Either way the honest verdict stands: time helps where the world is small, and stops helping exactly where the world is full. The discrimination arm (`rcap32` — replay subsampled to 32 episodes a night, per-episode exposure constant as the archive grows to 166, everything else identical) separates the two readings: **dilution is refuted, interference is genuine**. At full density the night loss rises anyway — 2.23 → 2.25 → 2.69 → 3.10 across days 12-15, against 1.86 → 2.87 of the uncapped arm — despite five times the per-episode density. Yet the same arm produces the best eval of the series at N=64: intact `first` **0.840**, junctions **0.493** (emptied 6.920, episode-1 9.355, no-z 0.835) — first-position quality now matches the N=32 result (0.882) at double the facts, the scaling gap essentially closed. Dense replay trains the channel better even as interference makes the mixed night material harder to predict — the two findings coexist: the cycle wants bounded dense replay, and interference among consolidated marks is a real memory phenomenon, the next object of study.
- **`probe_interrogate`** — the mechanism of re-interrogation measured directly (CPU scale, same compute budget for both arms): models trained on verbatim vs interrogated replay material, then interrogated from entry points 0/1/4/8/12/16/20 of every episode. Verbatim: entry-0 **0.04** (perfect memorisation) but deep entries **3.41** — at chance, exactly the position-keyed defect: position names the content and the answer does not survive the shift. Interrogated: deep entries **0.80**, best mid-episode (0.59) — content carries the answer from every entry point, at the measured price of entry-0 (1.24 vs 0.04): verbatim wins exactly where memorisation wins, and nowhere else. Control trained on unrelated noise over the same alphabet stays at chance everywhere (5.27) — the episodes are not self-predictable, the comparison is not vacuous.
- **`probe_scaling_n32`** — **the first measured capacity wall**: everything else equal (d=384, 2000 steps, ~480 addressed reads/episode), the reader emerges at N=8 (~63 reads/fact) but **not at N=32** (~15/fact). The constraint is **density per address**, not the aggregate: the channel trains only if the same fact is queried many times. This is exactly the geometry of books (many facts × 1-2 reads) — the deep reason natural text does not activate the reader.
- **`probe_density_n32` + `check_coverage` / `check_distinction` / `check_signatures`** — refutation of the previous diagnosis: at N=32 with ~60 reads/fact the reader remains flat (`first` 3.105 ≈ chance) — it was **not** density. The three measurements decompose the wall: the fence starves under uniform novelty (2-5 facts out of 32 traced), writing by distance-from-buffer floods (255/window vs `MEM_CAP`), and the per-fact `h` signature is real but too weak to address (4.9% vs chance 3.1%).
- **`probe_pair` / `check_pair`** — **the N=32 wall broken**: writing indexed by the symbol-pair binding `(s_{p-1}, s_p)` (130 traces/episode, complete coverage) + `lam` init 1.0 + 2000 steps → `first` **1.945** vs chance 2.996, emptied 3.624, episode-1 5.501, without-z 1.942 — clean three-way separation: the scratchpad carries fact-specific bindings by address, `z` irrelevant. The measured chain: coverage, findable keys, open gate (silent init closes by itself — bootstrap trap), time (addressing crystallizes beyond 500 steps) — **all four necessary together**: this is why every single probe saw a wall.
- **`check_decode`** — the wall map closed with oracles: perfect addressing over `h` traces **worsens** `first` (6.9–15.4 vs intact 1.464 — the bottleneck was not address), and even injected `emb(v)` does not decode (3.9): the channel is a co-learned codec, value format was the bottleneck. With `symbol=True` (value `emb(s_p)`) the wall falls almost to zero: `first` **0.030 and 0.043 on two seeds** (chance 2.996), emptied 3.8/3.4, episode-1 9.8/8.5, without-z 0.27/0.18 — and oracles remain **above** intact (0.55/0.23): learned addressing beats perfect hand-written addressing. With `branch_gain=True` (`bg` flag) the honest same-environment comparison (seed 0, 2000 steps, both arms back to back) says: **endpoint identical, cost in knee delay**. Without gains: intact `first` **0.001**, emptied 3.036, episode-1 9.962, no-z 0.163, knee at ~400 steps. With gains: intact `first` **0.001**, emptied 3.062, episode-1 9.891, no-z 0.151, knee at ~600 steps — the branches must open before contextual learning starts, then the post-knee trajectories are twins (same loss plateau 0.378, lam 1.20 vs 1.19). The 0.001 both arms reach here is far better than the 0.030 of the original series — an environment/batch effect, not a gain effect. Verdict: at benign budgets the gains are neutral insurance costing ~10% of the budget in crystallisation delay; under sustained pressure they are the difference between training and a frozen model (see `probe_replay`).
- **`check_decode` at scale (`n<N>`/`cap<N>`)** — `symbol` holds as far as the buffer holds traces: N=64 `first` **0.060**; at N=128 with `cap=256` the wall returns (`first` 3.049 ≈ chance — ~700 pairs/episode rotate the buffer three times). With `mem_cap=1024` all traces remain and oracles decode again (`oracle-emb` **0.099**, `oracle-mark` **0.121**, mark rows in all 3 streams vs 1/3), but the learned channel remains step-less (2.610, late knee started at ~1850). At **4000 steps** the knee completes: `first` **0.075**, `lam` 1.587, `oracle-emb` 0.000, `oracle-mark` 0.025 — learned addressing almost ties the oracle over ~700 keys. Verdict: at N=128 the ceiling was **capacity + training budget**, not architecture; the knee moves forward with N (increasing training cost). On real text (`universes_book_windows sim`): the scratchpad remains almost irrelevant — the transformer with carry already handles book recency.
- **`check_decode` at N=256 (`open<N>`)** — the knee does not arrive in 6000 steps, in either regime tested. With free gate (`cap=2048`): the model learns to **close it** — `lam` rises to 1.03 in the first ~1000 steps, then descends monotonically to 0.819; absorbing spiral (immature retrieval over ~1400 keys → the channel worsens loss → the gate lowers → less gradient to retrieval → irreversible state). At eval everything at chance, including `oracle-emb` 3.110: with the gate almost off even injected perfect value is suppressed. With forced-open gate (`lam_open=6000` — new `train` arg: `scratchpad.lam` locked ≥1 in the first N steps, exposed in `check_decode` as `open<N>`): identical plateau (flat loss ~6.03, `lam` fixed at 1.000), eval identical to chance, `oracle-emb` 3.210 — not even the head learned to read from the channel. Verdict: gate closure was a **symptom**, not the cause — the bottleneck at N=256 is cold-start address *formation*, not gate, capacity or budget.
- **`check_decode` with curriculum (`curr`)** — **N=256 broken, with the best number of the series**: 4 phases of 1500 steps with `n_ep` 32→64→128→256 (ordered prefix, `n_ep`/`pref` args of `make_data`: every phase is the exact task at that N inside the same space of 256 symbols) → `first` **0.025**, `lam` 1.489, emptied 4.10, episode-1 13.3, without-z 0.025 — and learned addressing **ties the oracle** (0.025) over ~1400 keys. Phase 4 enters with a spike at 17.7 (128 new marks + density per fact halved to 1×) and reabsorbs it to 3.04: incremental extension works where cold transfer fails — new embeddings are incorporated by continuous gradient. Variant with random subsets of marks (no `pref`): active failure, worse than baseline — unpredictable marks make the task different and harder. Series verdict: the scaling ceiling was **never** architectural — neither capacity, nor gate, nor addressing; it is cold-start formation, and curriculum solves it. Curriculum is now integrated in the trainer: `learn_prediction(curriculum=P)` exposes the vocabulary progressively in first-occurrence order — the only order the data carry — instead of relying on external scripts.
- **`probe_transfer` (was `symbol`)** — the channel **is not agnostic**: train at N=32 (control `first` 0.035, replication of 0.030), eval on never-seen marks (consistent but untrained embedding rows) → `first` **above** chance (N=64: 4.72, N=128: 4.93 — the learned half-query is tuned to the geometry of trained embeddings: a random embedding retrieves the *wrong* trace confidently). Binding remains tied to the identity of known symbols — the limit is in what was learned, not in scale. **Init fragility** also found: at n=1279 the channel did not form at all (plateau at 1.75, `lam` 1.04); at n=474 — same init stream as the 0.030 run — identical replication (0.035). The knee that forms the channel is the *second* one: `lam` falls below 1 in the first plateau, then rises as recall crystallizes.
- **`probe_saturation`** — on the recall task no body improves (indeed it degrades): limit of the task/channel, not of size. Structural saturation is not measurable on this load.
- **`scale_store`** — `CONSOLIDATION_THRESHOLD=2` is the measured knee: precision 1.0, all recurring facts consolidated, no noise.
