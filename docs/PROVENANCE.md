# Provenance

This note records where the code in `latmpc/` comes from, which outside sources it was written from, and the check that it contains no code from three reference repositories whose licences would conflict with Apache-2.0.

## 1. Licence and how the tree carries it

- **Licence: Apache License 2.0.** The file `LICENSE` at the root of the tree holds the canonical text, unmodified (11,358 bytes, sha256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`). That includes the standard "How to apply" appendix, with its placeholders left as they are.
- **How the canonical text was checked (2026-11-08).** The canonical URL (apache.org/licenses/LICENSE-2.0.txt) could not be fetched: the build machine's network proxy refused the host. The text was therefore taken from the Debian copy (`/usr/share/common-licenses/Apache-2.0`). That copy's sha256 matched 37 independent Apache-2.0 LICENSE files on the same machine (for example those shipped with absl-py, watchdog and google/pprof). Nobody retyped the text.
- **Copyright notice.** It is a single NOTICE-style line in [THIRD_PARTY.md](../THIRD_PARTY.md), "Copyright 2026 The TickJEPA authors" ([assume] placeholder until the author list is fixed). The licence body was not edited. There is no separate `NOTICE` file, because no dependency is vendored.
- **How the exported tree gets these files.** The release tree is built by the private repository's export script. That script first writes the allowlisted source folders, then copies every file under its `overlay/` folder to the same relative path at the root of the release tree; on a name clash the overlay file wins. As a result `overlay/LICENSE` becomes `LICENSE`, `overlay/THIRD_PARTY.md` becomes `THIRD_PARTY.md`, and `overlay/docs/PROVENANCE.md` becomes `docs/PROVENANCE.md`. The script reads both the allowlist and the overlay from the committed git HEAD, not the working tree, so these files reach a release only once they are committed. Every exported file, these included, then goes through the export's secret and private-context scan.
- **Per-file headers.** The source files carry no per-file licence headers; the root `LICENSE` covers the whole tree. [assume] Adding SPDX headers (`# SPDX-License-Identifier: Apache-2.0`) is left to the packaging step.

## 2. Sources by module

**Notation.** `[S§X]` means section X of SkyJEPA (Rao, Zhang, Balestriero, LeCun, Loianno, arXiv 2606.23444). SkyJEPA's own repository (github.com/arplaboratory/SkyJEPA, MIT) held no code when it was checked on 2026-11-04: only a README, figures and the line "code will be released soon". The JEPA, the prober and the training recipe were therefore **reimplemented from the paper's text and equations**.

**Rules for the table.**
- Equation and section numbers are given only where a module's docstring or our design notes cite them. "No external source" means the module's docstring cites none and the design is our own.
- `[assume]` marks a link to a reference that the repository does not itself document.
- Each module's docstring also lists its own `[assume]` choices: places where the paper is silent and we chose. Those choices are not repeated here.

| Module | Written from | Notes |
|---|---|---|
| `sim/quad.py` | Standard rigid-body quadrotor equations: Newton-Euler with `R' = R hat(w)`, linear body drag, an X-configuration mixer and a first-order motor lag (motor model [S§IV-E]), integrated with classical RK4. Conventions: state layout [S§III]; thrust action [S§IV-D]; randomisation ranges from Table I [S§V-B]. The Newton-Schulz polar step `R <- R (3I - R^T R)/2` is a textbook iteration. | The nominal parameters (`configs/platform_nominal.yaml`) are numbers from RotorS "hummingbird" at commit `cd813b7`, scaled to the 1.3 kg and 4:1 thrust-to-weight that [S§V-A] states. The file records the source, and no RotorS code is used (see THIRD_PARTY.md). |
| `sim/refgen.py` | GP references from sums of exp-sine-squared kernels with the periods and length scales of [S§V-B]. Exact sampling uses the Fourier (Jacobi-Anger) series of the periodic kernel. The full state and the feed-forward thrust come from differential flatness of `sim/quad.py`'s own model, propagated as Taylor jets. | [assume] The flatness map is the standard construction (Mellinger & Kumar, ICRA 2011, DOI 10.1109/ICRA.2011.5980409, is in our paper's bibliography), but the docstring does not cite it. The amplitudes are our choice (marked [assume] in the module). |
| `ctrl/geometric.py` | The SE(3) geometric tracking controller of Lee, Leok & McClamroch (CDC 2010, DOI 10.1109/CDC.2010.5717652). The control law is written out in the docstring. | Used for data generation only. Gains, feed-forward and drag handling are marked [assume] in the module. |
| `data/gen.py` | The data recipe of [S§IV-E, §V-B]: Table I randomisation, GP references and cubic-spline resampling to Δt = 0.05 s. The tracking controllers are `ctrl/geometric.py` and nominal-model MPPI. | A stated **deviation** from the paper: SkyJEPA tracks with NMPC + MPPI, and we use geometric + MPPI. The seeding scheme (one `SeedSequence` per episode and per source) is our own. |
| `data/dataset.py` | The window layout H = 10 and U = 20 [S§V-C]. | No external source for the code. |
| `models/jepa.py` | SkyJEPA [S§IV-A, §IV-B, §V-C]: state encoder (Eq. 7), action encoder, GRU predictor unrolled recursively (Eq. 8), loss `L_pred + lambda L_SIGReg` (Eq. 9, 13), and SIGReg as the Epps-Pulley statistic on random 1-D projections (Eq. 10-12). The channel sizes [8,8,16] and [4,4,8] are cited to [S§V-C] in the docstring. The GRU hidden size 24, the 17 knots and λ = 0.02 are attributed to [S§IV-A–C] in the internal design notes. M = 256 projections is our choice ([assume], open in the design notes). The docstring says "Written from the paper's equations; no third-party code". | Background references in the bibliography: Epps & Pulley 1983 (DOI 10.1093/biomet/70.3.723), LeJEPA (arXiv 2511.08544), the TCN of Bai et al. (arXiv 1803.01271) and the GRU of Cho et al. (arXiv 1406.1078). [assume] The integration domain t ∈ [0, 3] is marked [assume] in the module. It equals the default `t_max = 3` (with 17 points) of LeJEPA's `EppsPulley` class; see §3.4. Since 2026-11-09 (DESIGN v1.3) the statistic is multiplied by 2N: the sample-count factor of Epps & Pulley's statistic (1983), and the t < 0 half of the symmetric integral. The module docstring names LeJEPA's `EppsPulley` (CC BY-NC 4.0) and the le-wm-nv reimplementation (no licence) as conventions that were **read, not copied**: a one-line factor, with no shared code. |
| `models/prober.py` | SkyJEPA [S§IV-C]: the physics-inspired prober (Eq. 14), the SO(3) integrator (Eq. 15-16) and the stage-2 loss (Eq. 17), with the latents detached. | The nominal rigid-body term added to Eq. 15 is our choice (marked [assume] in the module). |
| `models/baselines.py` | The "Predictive" and "Pred. + Phys." baselines named in [S§VI-B]. The GRU follows Cho et al. 2014; `NominalPhysics` reuses `plan/mppi.py`'s exact model. | The docstring states that the exact form of the kinematic regulariser is ours ("paper not re-read for it"). |
| `models/api.py` | No external source (our `DynamicsModel` protocol). | |
| `plan/mppi.py` | MPPI: Williams et al. (ICRA 2016, DOI 10.1109/ICRA.2016.7487277; arXiv 1707.02342). S = 512, horizon T = 15, λ = 1e-4, Σ = diag(0.60, 0.15, 0.15, 0.05), Q = diag(400, 40, 20, 20) and R = diag(0.01, 0.05, 0.05, 0.10) are SkyJEPA's Table II [S§V-D]; Δt = 0.05 s is [S§V-B]. Σ and R are read per channel (collective thrust, roll, pitch, yaw) because SkyJEPA's platform takes collective-thrust and body-rate commands [S§V-A]. The literal values are kept as `configs/mppi_paper.yaml`. λ and the Σ scale are tuned (`configs/mppi_tuned.yaml`), because the units of Σ are not stated and the literal λ is a hard argmin at our cost scale. SkyJEPA's MPPI is C++; ours is Python with batched torch. | The anytime chunking, the EWMA stopping rule, the paired noise streams and the wrench-space noise mapping are our own (marked [assume] in the module). |
| `plan/sched.py` | No external source: the Fixed, Anytime, Table and Feedback budget policies are our own. | The Feedback control law is marked [assume] in the module. |
| `runtime/clock.py`, `runtime/inject.py`, `runtime/loop.py` | No external source: our own designs for the four clocks, the trace format, the synthetic traces and the closed-loop timing. The 100 Hz loop rate and the 20 Hz model step are from [S§V-B, §V-D]. | |
| `runtime/model_factory.py` | No external source. It calls the ONNX Runtime and TensorRT public APIs. | |
| `runtime/stress.py` | The ViT-S/16 neighbour is written from the published architecture (Dosovitskiy et al., 2021). The docstring says "no code copied". | Random weights; no weights are downloaded. |
| `export/onnx_export.py`, `export/calib.py`, `export/trt.py` | No external source. They use the public APIs of `torch.onnx`, ONNX Runtime and TensorRT 10. | TensorRT is not redistributed (THIRD_PARTY.md). |
| `timing/recorder.py`, `timing/cli.py`, `timing/tegrastats.py`, `timing/idle.py`, `timing/doctor.py` | No external source. The `tegrastats` and `nvpmodel` output formats are read from their observed output. | The docstring says `tegrastats.py` follows an earlier in-house recorder from the same authors (copied, not imported). |
| `analysis/timing_card.py`, `analysis/paper.py` | No external source. | |
| `train.py` | The training recipe of [S§V-C]: Adam, weight decay 1e-5, gradient clip 0.5, warm-up then cosine. | |
| `eval.py` | Open-loop RMSE metrics (no external source). | Its per-step state error e_k, compounding ratio CR_k (rollout over teacher-forced error) and error growth ER_k follow SkyJEPA Eq. 28-30 [S§VI-A], re-checked against the paper on 2026-11-09. An earlier version used different definitions of our own; it was corrected before any result was reported. |
| `utils.py`, `config.py`, `manifest.py` | SO(3) exp/log use the standard Rodrigues formulas; config hashing and the append-only manifest are no external source. | |

## 3. Similarity check against the three reference repositories

### 3.1 Why these three repositories

| Repository (commit checked) | Licence as found | Why it matters |
|---|---|---|
| github.com/arplaboratory/long-horizon-dynamics @ `a8451a1` (2024-07-22) | **No LICENSE file at HEAD.** The README's "License" section points commercial enquiries to the authors [contact e-mail addresses omitted here] and then quotes the GNU GPL v3 notice: "This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version." | GPL-3 code would make this harness GPL. It is the closest prior work: TCN/GRU quadrotor dynamics (Rao et al., arXiv 2407.12964). |
| github.com/rbalestr-lab/lejepa @ `c293d29` (2026-01-25) | `LICENSE` is **CC BY-NC 4.0** ("Attribution-NonCommercial 4.0 International"). Note: its `pyproject.toml` declares `license = "MIT"`, which conflicts with the LICENSE file. We treat the stricter CC BY-NC 4.0 as binding. | Its Epps-Pulley/SIGReg implementation is the reference implementation of the same statistic we implement. |
| github.com/Aditya1929/fly-jepa @ `0e0bbb3` (2026-07-06) | **No licence file and no licence statement**, so all rights are reserved. | A JEPA quadrotor dynamics model with TCN encoders and a GRU predictor. |

Full commit hashes: `a8451a119b9096eda980f71b55dbb05012b8c47a`, `c293d291ca87cd4fddee9d3fffe4e914c7272052`, `0e0bbb3cc76591a822b5d7fd28721c8afe833b46`.

**Rule followed.** None of the three is a dependency, and nothing in `latmpc/`, `tests/` or `configs/` imports from them or names them. A grep for `lejepa`, `fly_jepa`, `fly-jepa`, `long-horizon`, `dynamics_learning`, `rbalestr`, `arplaboratory` and `Aditya` returned 0 hits.

### 3.2 Method

The check was run on 2026-11-08 over fresh clones of the three repositories at the commits above, against the 41 `.py` files of `latmpc/` (6,911 raw lines). The script ran with Python 3.13 and is reproduced in full in §3.5.

1. **Normalisation.** Each `.py` file is tokenised with the standard `tokenize` module. Comments, docstrings (bare string statements), blank lines and indentation are dropped. One normalised line is one *logical* line, with its tokens joined by single spaces, so a statement wrapped over several lines counts once and reformatting does not hide a match.
2. **Trivial lines** are dropped: imports, lines shorter than 12 characters, and lines made only of brackets or keywords (`pass`, `return`, `else :`, `break`, ...).
3. **Two variants.**
   - *exact*: tokens as written.
   - *shape*: every non-keyword name becomes `N`, every number `0` and every string `S`. This catches copies with renamed variables.
4. **Hit.** A run of at least `MIN` consecutive normalised lines of ours that also occurs, consecutively, in a reference repository. Runs are extended greedily. The pre-registered threshold is **MIN = 6**. MIN = 4 and MIN = 3 were also run to show near-misses.
5. **Identifier check.** This lists the function and class names (`def`/`class`) found in both our code and a reference repository, plus the snake_case identifiers of 8 or more characters found in both.
6. **Positive control (the method does detect copies).**
   - LeJEPA's `epps_pulley.py`, copied verbatim, gave 1 run of 74 lines (exact) and 61 lines (shape).
   - The same file with its variables renamed gave 2 exact runs (6 and 7 lines) and 1 shape run of 61 lines.
   - fly-jepa's `train.py`, copied verbatim, gave 1 run of 105 lines (exact) and 77 lines (shape).

### 3.3 Results

Normalised non-trivial line counts:

| Code | exact variant | shape variant |
|---|---|---|
| ours | 3,532 | 2,958 |
| long-horizon-dynamics | 731 | 598 |
| lejepa | 3,694 | 2,703 |
| fly-jepa | 524 | 406 |

Runs found (one cell per variant and threshold):

| Reference | exact MIN=6 | shape MIN=6 | exact MIN=4 | shape MIN=4 | exact MIN=3 | shape MIN=3 |
|---|---|---|---|---|---|---|
| long-horizon-dynamics | **0** | **0** | 0 | 2 | 0 | 2 |
| lejepa | **0** | **0** | 0 | 0 | 0 | 0 |
| fly-jepa | **0** | **0** | 0 | 0 | 0 | 1 |

**Result at the pre-registered threshold (MIN = 6): zero runs against all three repositories in both variants.** No exact run of even 3 normalised lines exists against any of them.

Every sub-threshold hit (shape variant only), with its disposition:

| Our code | Matches | What the lines are | Disposition |
|---|---|---|---|
| `eval.py` lines 182-186 (5 lines) | long-horizon-dynamics `scripts/config.py` lines 29-31 onwards (MIN = 4 and 3) | `ap.add_argument("--K", type=int, default=60)` and four more CLI flags of the same form; theirs are `parser.add_argument('--warmup_lr', type=float, default=1e-3)` and similar | argparse boilerplate. Flag names, defaults and meaning all differ; the match exists only because every name was replaced by `N`. Not copied. |
| `runtime/stress.py` lines 379-382 (4 lines) | long-horizon-dynamics `scripts/config.py` lines 29-31 onwards (MIN = 4 and 3) | `ap.add_argument("--rate", type=float, default=30.0)` ... | Same as the row above. Not copied. |
| `runtime/stress.py` lines 383-385 (3 lines) | fly-jepa `fly_jepa/evaluate.py` line 107 (MIN = 3) | `ap.add_argument("--log-dir", default="runs/stress")` ... | Same as the row above. Not copied. |

Identifier check, every shared name, with its disposition:

| Reference | Shared `def`/`class` names | Shared long identifiers | Disposition |
|---|---|---|---|
| long-horizon-dynamics | `TCN`, `__getitem__`, `__init__`, `__len__`, `forward`, `main` | `add_argument`, `batch_size`, `create_dataset`, `in_channels`, `load_state_dict`, `model_name`, `out_channels`, `parse_args`, `state_dict`, `weight_decay` | Python and PyTorch protocol names, plus library API calls (argparse, h5py `create_dataset`, `nn.Conv1d.in_channels`). `TCN` is the generic name of the Bai et al. architecture, and the two classes differ in structure: theirs stacks `TemporalBlock`s with chomp, dropout and an MLP decoder, while ours is a plain causal conv stack with a per-layer channel list, GELU, no residual and the last-step output. Not copied. |
| lejepa | `__call__`, `__init__`, `__repr__`, `forward` | `batch_size`, `from_numpy`, `full_like`, `is_available`, `manual_seed`, `n_samples`, `ones_like`, `register_buffer`, `requires_grad_`, `weight_decay`, `zero_grad`, `zeros_like` | Python and PyTorch API names only. None of LeJEPA's own names appear in our code (`EppsPulley`, `empirical_cf`, `normal_cf`, `weight_function`, `SlicingUnivariateTest`, `all_reduce` ...). Not copied. |
| fly-jepa | `TCN`, `__init__`, `build_model`, `forward`, `main`, `train` | `add_argument`, `batch_size`, `build_model`, `clip_grad_norm_`, `csv_path`, `exist_ok`, `in_channels`, `is_available`, `latent_dim`, `load_state_dict`, `map_location`, `out_channels`, `parse_args`, `requires_grad_`, `safe_load`, `state_dict`, `store_true`, `weight_decay`, `weights_only`, `zero_grad` | Library API names (torch, argparse, PyYAML `safe_load`, `pathlib`) and generic names. `build_model` has different signatures and bodies: theirs builds `FlyJEPA` from a config dict, ours picks `JEPA`+`PIProber` or `PredictiveGRU`. fly-jepa's `TCN` uses residual blocks with LayerNorm and a 1×1 input projection, which ours has neither of. Not copied. |

### 3.4 Coincidences worth stating

- **SIGReg constants.** Our `sigreg` uses 17 knots on t ∈ [0, 3] with the trapezoid rule, the Gaussian weight `exp(-t²/2)` and the target `exp(-t²/2)`. LeJEPA's `EppsPulley` class has the same defaults (`t_max = 3`, `n_points = 17`, `"trapezoid"`).
  - The 17 knots are taken from SkyJEPA ([S§IV-A–C] per the design notes), and the weight and target follow from the Epps-Pulley statistic against a standard normal (Eq. 10-12).
  - t ∈ [0, 3] is marked `[assume]` in our module, not attributed to the paper. Since 2026-11-09 the module docstring records that it equals LeJEPA's default, and that LeJEPA's code was read, not copied, when the SIGReg scaling was checked.
  - **The 2N scaling (2026-11-09).** The factor N belongs to the Epps–Pulley statistic as published (Epps & Pulley 1983, DOI 10.1093/biomet/70.3.723). The factor 2 integrates the even integrand over the symmetric domain. LeJEPA's `EppsPulley` and le-wm-nv's SIGReg use the same convention. Both were read to diagnose the discrepancy, and neither was copied. A numerical constant and a quadrature rule are not code, and the line-level and identifier checks find no shared code. We record the overlap anyway.
  - Our implementation is about 15 vectorised lines over a `(T, B, M, K)` tensor. LeJEPA's is a class with distributed `all_reduce` and precomputed buffers.
- **Causal TCN idiom.** Left padding by `(kernel - 1) * dilation` with dilation `2 ** i` appears in all three TCNs (ours, long-horizon-dynamics, fly-jepa). This is the standard causal dilated convolution of Bai et al. (2018).

### 3.5 Script (as run)

Invocation:

```
python3 -I simcheck.py <latmpc dir> <long-horizon-dynamics> <lejepa> <fly-jepa>
SIM_MIN=4 python3 -I simcheck.py ...
SIM_MIN=3 python3 -I simcheck.py ...
```

The script, sha256 `3618a4aba77650e119a00adf4a2a3d7dafe7dbbe0af811965d6fb95f24873e22` (re-run after a docstring-only edit; the counts are unchanged):

```python
#!/usr/bin/env python3
"""Line n-gram + identifier similarity check. Usage:
  python3 -I simcheck.py <ours_dir> <ref_dir> [<ref_dir> ...]
Normalisation per .py file (tokenize): drop comments, docstrings (string statements),
NL/INDENT tokens; one normalised line = the tokens of one logical line joined by single
spaces. Trivial lines are dropped: imports, lines < 12 chars, and lines made only of
punctuation/keywords (pass, return, else:, ), ], break, continue ...).
Two variants: 'exact' (tokens as written) and 'shape' (NAME -> N unless keyword,
NUMBER -> 0, STRING -> S), the latter catches renamed copies.
A hit = a run of >= MIN consecutive normalised non-trivial lines that also occurs,
consecutively, in a reference file.
"""
import io, keyword, os, re, sys, tokenize
from collections import defaultdict
from pathlib import Path

MIN = int(os.environ.get("SIM_MIN", "6"))
TRIVIAL = re.compile(r"^[\s\)\]\}\(\[\{:,.]*$|^(pass|return|else :|try :|finally :|break|continue|return None|return self)$")


def logical_lines(path: Path, shape: bool):
    src = path.read_text(errors="replace")
    out, cur, cur_line, prev_sig = [], [], None, None
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []
    for t in toks:
        if t.type in (tokenize.COMMENT, tokenize.NL, tokenize.INDENT, tokenize.DEDENT,
                      tokenize.ENCODING, tokenize.ENDMARKER):
            continue
        if t.type == tokenize.NEWLINE:
            if cur:
                # docstring / bare string statement
                if not (len(cur) == 1 and cur[0][0] == tokenize.STRING):
                    out.append((cur_line, " ".join(s for _, s in cur)))
            cur, cur_line = [], None
            continue
        s = t.string
        if shape:
            if t.type == tokenize.NAME and not keyword.iskeyword(s):
                s = "N"
            elif t.type == tokenize.NUMBER:
                s = "0"
            elif t.type in (tokenize.STRING, getattr(tokenize, "FSTRING_START", -98)):
                s = "S"
        if t.type in (getattr(tokenize, "FSTRING_MIDDLE", -99), getattr(tokenize, "FSTRING_END", -99)) and shape:
            continue
        if cur_line is None:
            cur_line = t.start[0]
        cur.append((t.type, s))
    res = []
    for ln, text in out:
        if text.startswith(("import ", "from ")) or len(text) < 12 or TRIVIAL.match(text):
            continue
        res.append((ln, text))
    return res


def run(ours: Path, refs: list[Path], shape: bool):
    print(f"\n### variant={'shape' if shape else 'exact'} MIN={MIN}")
    for ref in refs:
        index = defaultdict(list)  # n-gram -> [(file, line)]
        nlines = 0
        for f in sorted(ref.rglob("*.py")):
            if "__pycache__" in f.parts:
                continue
            L = logical_lines(f, shape)
            nlines += len(L)
            for i in range(len(L) - MIN + 1):
                index[tuple(t for _, t in L[i:i + MIN])].append((f.relative_to(ref).as_posix(), L[i][0]))
        hits = []
        n_ours = 0
        for f in sorted(ours.rglob("*.py")):
            if "__pycache__" in f.parts:
                continue
            L = logical_lines(f, shape)
            n_ours += len(L)
            i = 0
            while i <= len(L) - MIN:
                key = tuple(t for _, t in L[i:i + MIN])
                if key in index:
                    j = i + MIN
                    while j < len(L):
                        # extend greedily while the (j-MIN+1)-window still matches somewhere
                        k2 = tuple(t for _, t in L[j - MIN + 1:j + 1])
                        if k2 not in index:
                            break
                        j += 1
                    hits.append((f.relative_to(ours).as_posix(), L[i][0], L[j - 1][0], j - i, index[key][:3],
                                 [t for _, t in L[i:j]]))
                    i = j
                else:
                    i += 1
        print(f"ref={ref.name} ref_lines={nlines} ours_lines={n_ours} ngrams_ref={len(index)} runs={len(hits)}")
        for h in hits:
            print(f"  HIT {h[0]}:{h[1]}-{h[2]} ({h[3]} lines) ~ {h[4]}")
            for t in h[5]:
                print(f"      | {t[:110]}")


def identifiers(root: Path):
    defs, names = set(), set()
    for f in root.rglob("*.py"):
        if "__pycache__" in f.parts:
            continue
        src = f.read_text(errors="replace")
        defs |= set(re.findall(r"^\s*(?:def|class)\s+([A-Za-z_]\w*)", src, re.M))
        names |= {n for n in re.findall(r"\b[A-Za-z_]\w*\b", src) if len(n) >= 8 and "_" in n.strip("_")}
    return defs, names


if __name__ == "__main__":
    ours, refs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    run(ours, refs, shape=False)
    run(ours, refs, shape=True)
    od, on = identifiers(ours)
    print("\n### identifiers (def/class names shared; long snake_case names shared)")
    for ref in refs:
        rd, rn = identifiers(ref)
        print(f"ref={ref.name} shared_defs={sorted(od & rd)}")
        print(f"ref={ref.name} shared_long_names={sorted(on & rn)}")
```

### 3.6 Limits of this check

- It compares Python files only. Configs, shell scripts and tests were not compared. Tests and configs were covered by the name grep in §3.1 only.
- Logical-line matching cannot see a copy that was restructured at the expression level, or translated, for example a loop rewritten as a vectorised expression. The identifier check and the structural comparisons in §3.3 partly cover this.
- The greedy run extension accepts a window that matches anywhere in the reference repository, so it can over-report run lengths. It cannot under-report.
- The check covers these three repositories only. It is not a general code-provenance audit, and it is not legal advice.
- The check is re-run whenever `latmpc/` changes before a release. Its result applies to the tree it was run on (2026-11-08).
