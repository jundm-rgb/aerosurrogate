# AeroSurrogate — Master Plan

*Generated at project start. This is the source of truth for all decisions made
before the first line of code was written. Do not edit retroactively — if a
decision changes, add a dated "Decision revision" section at the bottom.*

---

## Part 1 — The five architecture decisions that determine everything

### Decision 1: What problem are you actually solving in v1?

The trap here is solving "neural surrogate for CFD" — which is everything and
therefore nothing. Pick the narrowest possible v1 that still produces a
meme-worthy demo. The right answer: **2D incompressible-to-low-subsonic airfoil
aerodynamics, steady-state RANS, NACA 4-digit family + UIUC airfoils, predict
(Cl, Cd, Cm) and pressure coefficient distribution Cp(x/c) along the chord, in
under 10 ms.** That's it.

Not 3D. Not transonic. Not unsteady. Not full flow fields in v1. Not FEA. The
DeepONet paper (2302.00807) does exactly this scope (NACA 4-digit, subsonic, 2D)
and it's a published result — that's the ceiling you're aiming at, not the floor.
PhysicsX's PXTransolver does 3D automotive at 28M parameters with 20K+
simulations and a "Data Factory"; trying to compete there with one student and
Kaggle GPUs is how the project dies.

The 2D airfoil scope is also the only one where you can plausibly hit the
"1000× faster" headline number honestly. A converged 2D RANS airfoil simulation
on a fine mesh takes minutes to ~1 hour; a forward pass on an MLP/operator
network is microseconds. That's a real 1000–10,000× speedup you can defend.

---

### Decision 2: Geometry input representation

Five candidates — pick two, in this order:

**V1 — NACA 4-digit parameter vector:** `(M, P, T)` where M is max camber
percent, P is camber position in tenths of chord, T is max thickness percent,
plus the operating conditions `(α, Re, M∞)`. This is six floats. It's tiny,
it's interpretable, it's what the DeepONet paper uses, and it lets your v1
model be a small MLP that trains in minutes on a laptop. It's the "hello world"
your demo runs on.

**V2 — Signed Distance Function (SDF) sampled on a fixed grid:** typically
128×128 or 256×256 covering [-0.5c, 1.5c] × [-1c, 1c]. SDF is the right
choice over raw point clouds or images because: it generalizes beyond the NACA
family, it's translation/scale-friendly, it works with CNNs and operator
networks, and it's standard in modern geometry-aware ML. Skip meshes for v1 —
meshes mean GNNs, and that's a stack you don't want to debug while also
debugging CFD.

Do not use point clouds in v1. Point clouds force you into PCT/Transolver
territory, which is what PhysicsX does at scale. You cannot beat them with
less data and one GPU.

---

### Decision 3: Output representation

Three layers, all from the same model with separate heads:

**Scalar head:** predicts `(Cl, Cd, Cm)` — three numbers. LinkedIn-friendly
demo output.

**Surface head:** predicts `Cp(x/c)` at 200 fixed points around the airfoil
surface (100 upper, 100 lower). This gives you the curve plot. Aerospace
engineers know how to eyeball a Cp curve and tell if it's wrong — this output
is dramatically more credible than a single number.

**Flow-field head (deferred to v2):** predicts `(u, v, p)` on a 128×128 grid
around the airfoil. Matches what the DeepONet paper does (Figure 7: predicted
p, ρ, u, v fields with pointwise error). Don't build in v1.

Reason for separate heads on a shared trunk: this is exactly the PhysicsX
recipe ("efficient implementations that produce both physical fields and
integrated scalar quantities using separate network heads"). It also regularises
both heads.

---

### Decision 4: Model family

Build three models, in order:

**Model A — MLP baseline.**
- Input: 6-dim parameter vector
- Output: 3 scalars + 200 Cp points
- Architecture: 6 → 256 → 256 → 256 → 256 → 203, GELU activations, residual
  connections, LayerNorm
- Trains in minutes. **Ship the demo on this.** Do not over-engineer it.

**Model B — DeepONet.**
- Branch network encodes the geometry (NACA params or SDF)
- Trunk network encodes the query location (x/c on the surface, or (x,y) for
  flow field)
- Dot product gives the field value at the query location
- Architecture from Lu & Karniadakis (2019) — the paper is in the project
  knowledge (1910.03193v3.pdf)

**Model C — FNO (Fourier Neural Operator).**
- SDF input → 128×128 flow field prediction
- Use `neuraloperator` library (NVIDIA) — FNO in ~100 lines
- This is the v2 demo that goes viral

Do NOT build a PINN as a primary model. The Raissi et al. paper (1711.10561)
is foundational and should be cited, but pure PINNs are slow to train, brittle
on real CFD problems, and not what production surrogate work looks like in 2026.
Use the PDE residual as an *auxiliary loss term* on the FNO only.

---

### Decision 5: Data generation strategy

**Target: ~5,000 simulations for v1.**
- Not 20K (PhysicsX scale, impossible solo)
- Not 100 (won't generalise)
- 5K is achievable on Kaggle free quota over ~3 weeks

**Solver: SU2 + Gmsh** as primary CFD pipeline.
- SU2 is NASA-developed (LinkedIn-credible), Python-scriptable, easier to
  install than OpenFOAM
- Reserve OpenFOAM for one or two reference benchmark runs to demonstrate range

**Sweep design via Latin Hypercube sampling across joint space:**
- NACA params: M∈[0,9], P∈[0,9], T∈[6,24]
- α∈[-8°,16°] (avoid deep stall in v1)
- Re∈{3e5, 1e6, 3e6, 1e7}
- M∞∈{0.1, 0.2, 0.3}

**OOD test sets from day one:**
Hold out specific NACA digit combinations + all UIUC airfoils outside the NACA
family. Report ID and OOD performance separately. This is the entire point of
the PhysicsX post: random splits look great and mean nothing; OOD is what
industry cares about.

---

## Part 2 — What "AeroSurrogate v1" actually is

A Python package `aerosurrogate` on PyPI; a GitHub repo with one-command
reproduction; a Hugging Face Space; and a single demo flow that takes a user
from `pip install aerosurrogate` to predicted Cl/Cd/Cp in under 60 seconds.

**The demo experience:**
- Three sliders (NACA M, P, T digits), one AoA slider, one Re slider,
  one Mach dropdown
- On change: airfoil shape redraws, Cp curve updates, (Cl, Cd, Cm) tick
- "Validation" tab: predicted vs SU2 ground truth on 6 held-out airfoils
- Footer: "Last prediction: X ms. SU2 RANS reference: ~12 min on 8 cores."

That is the entire v1 product. It looks like nothing. That's the point —
it's small, it works, it's defensible.

---

## Part 3 — Open-source vs private

At this stage, **open-source everything.** Yes, everything. The core library,
training code, data generation scripts, trained weights, demo, benchmark results.

The mental model: "open-core, deferred." Right now there is no premium tier.
Later, the natural premium layer would be: hosted inference at scale, larger
checkpoints on proprietary multi-fidelity data, customer-specific fine-tuning.
Don't artificially withhold v1 capabilities to seed a future SaaS — it slows
adoption and makes people distrust you.

**License: MIT.** Commit to it. Don't dual-license.

---

## Part 4 — Tech stack

| Component       | Choice              | Why                                        |
|-----------------|---------------------|--------------------------------------------|
| Python          | 3.11                | Stable, supported by everything needed     |
| Package manager | uv                  | 10–100× faster than pip                    |
| ML framework    | PyTorch + Lightning | Lightning forces clean separation          |
| Config          | Hydra               | Industry standard for experiment sweeps    |
| Tracking        | Weights & Biases    | Free for individuals; recruiter-readable   |
| CFD             | SU2 (primary), OpenFOAM (one benchmark) | SU2 is NASA-branded, Python-friendlier |
| Mesh            | Gmsh via Python API | Scriptable; used in DeepONet paper         |
| Data format     | HDF5 via h5py       | Standard for scientific data               |
| Geometry        | Custom NACA + airfoils package | Avoid reinventing UIUC parsing    |
| Linting/format  | ruff + mypy         | One tool, fast, modern                     |
| Testing         | pytest + hypothesis | Hypothesis catches geometry edge cases     |
| Docs            | MkDocs + Material   | Cleaner than Sphinx for ML projects        |
| API             | FastAPI             |                                            |
| Demo            | Gradio on HF Spaces |                                            |
| Inference       | ONNX export         | CPU-only HF Spaces tier                    |
| CI              | GitHub Actions      |                                            |
| Pre-commit      | pre-commit + ruff   |                                            |

**CLAUDE.md** in repo root contains: project goal, scope, architecture diagram,
current model performance table (ID + OOD), decisions you'd reverse if forced.

---

## Part 5 — Build sequence (16 weeks)

### Week 0 — Setup, no ML yet
- Init repo, write README scaffold and CLAUDE.md
- Set up: uv, Hydra, Lightning, wandb, ruff, pytest, GitHub Actions CI
- Open a W&B project
- Register: PyPI name `aerosurrogate`, GitHub repo, HF Spaces handle
- Hard deadline: two days. If still configuring tools after week 0, stop.

### Weeks 1–2 — Geometry and one CFD case
- Implement NACA 4-digit generator with hypothesis-based tests
- Wrap Gmsh for C-grid/O-grid mesh around any NACA airfoil
- Run single SU2 case: NACA 0012, α=4°, Re=1e6, M=0.15
- Validate Cl, Cd against XFOIL / experimental published values
- Notebook: `02_cfd_validation.ipynb`

### Weeks 3–4 — Data generation pipeline
- Parameterise SU2 run as `simulate(naca, alpha, Re, M) → (Cl, Cd, Cm, Cp)`
- Latin Hypercube sampling across joint space
- Run 5K cases in parallel (Kaggle CPU instances)
- Save to single HDF5 file
- Convergence filter: drop cases without 4-order residual drop (~5–10% loss OK)
- By end of week 4: clean 5K dataset on disk

### Week 5 — Baseline MLP, end-to-end
- Smallest possible MLP in Lightning, logged to wandb
- Predicts Cl/Cd/Cm and Cp curve
- ID train/test split first
- Bar: better than predicting dataset mean

### Week 6 — Real evaluation
- ID test set + OOD-by-airfoil-family test set
- XFOIL baseline comparison
- Benchmark table: rows = models, columns = ID Cl/Cd MAE, OOD Cl/Cd MAE, ms
- MLP baseline gets a row in the table

### Weeks 7–8 — DeepONet implementation
- Branch network on NACA params + Re/Mach
- Trunk network on query coordinate (x/c)
- Train, evaluate, add row to benchmark table

### Week 9 — FastAPI + Plotly + ONNX
- Wrap best model in FastAPI endpoint
- Export to ONNX for CPU inference (HF Spaces free tier)
- Build Gradio UI with sliders
- Local end-to-end test

### Week 10 — Ship the demo ← IMMOVABLE DATE
- Deploy to Hugging Face Spaces
- Record 30-second GIF for README
- Write and post first LinkedIn post

### Weeks 11–12 — UIUC airfoils + SDF representation
- Generalise beyond NACA family with SDF branch input
- Retrain DeepONet with SDF
- OOD numbers should improve significantly
- Second LinkedIn post: OOD generalisation result

### Weeks 13–14 — FNO for flow field prediction (v2)
- Predict 128×128 (u, v, p) on SDF grid
- Visualise predicted vs ground-truth flow fields side-by-side
- Third LinkedIn post: "full flow field in 8 ms"

### Weeks 15–16 — Polish, docs, launch
- Full MkDocs site live
- Tutorial notebooks: "predict any NACA in 5 lines", "fine-tune on your data"
- Validation page: predictions vs XFOIL on standard airfoils
- Tag v0.1.0 on PyPI
- Submit to r/CFD and aerospace ML Discords
- DM 3 PhysicsX engineers: "built this, would love technical feedback"

---

## Part 6 — The v1 demo in detail

**URL:** `huggingface.co/spaces/<handle>/aerosurrogate`

**Experience:** Land on clean header. Three sliders (NACA digits), AoA slider,
Re slider, Mach dropdown. Drag camber slider → airfoil redraws instantly →
Cp curve updates in 4 ms → (Cl, Cd, Cm) tick. Validation tab shows predicted
vs pre-computed SU2 on 6 held-out airfoils (scatter plot, R² in corner).
Footer: "Last prediction: 3.8ms. SU2 RANS reference: 11min 23s. Speedup: 178,000×."

Below demo: GitHub link (README with benchmark table, 5-line code snippet,
"How it was trained" section citing Lu et al. and Raissi et al. by name).

**Week 10 LinkedIn post:**
> I trained a neural network surrogate model on 5,000 SU2 simulations of NACA
> airfoils. Given any 4-digit NACA shape and flow conditions, it predicts the
> lift and drag coefficients plus the full surface pressure distribution in under
> 4 milliseconds — about 180,000× faster than the RANS simulation it learned
> from. The model holds up out-of-distribution: tested on UIUC airfoils it never
> saw in training, the lift coefficient mean absolute error is 0.018.
> Open-source, MIT licensed, demo and code linked. Built solo over the past
> three months. [GIF of demo updating live]

---

## Part 7 — What you do not build

Do not add any of the following without a dated decision revision entry:

- Standalone PINN as primary model
- Transonic or supersonic flow prediction
- Unsteady / time-dependent flow
- 3D wings or full aircraft
- FEA / structural mechanics (v3, not now)
- Custom mesh-based GNN
- Competition with PhysicsX on automotive aerodynamics
- SaaS layer before v1 has users
- YouTube video before v1 is shipped
- Medium post "how I built this" before it works

**The discipline test:** every two weeks, look at the v1 scope statement at
the top of CLAUDE.md and ask whether the current task is on the critical path
to that Hugging Face demo. If it isn't, kill it.

---

## Part 8 — LinkedIn cadence (5 posts, 16 weeks)

| Week | Content | Visual |
|------|---------|--------|
| 4 | Data pipeline complete, CFD validation result | SU2 Cp vs experimental overlay |
| 10 | **Headline post** — demo ships | 30s GIF of demo |
| 12 | UIUC OOD generalisation result | OOD scatter plot Cl pred vs actual |
| 14 | FNO flow field prediction | Predicted vs ground truth field side-by-side |
| 16 | Benchmark table: MLP vs DeepONet vs FNO | Clean Plotly chart |

Rules: under 200 words, technical result first, no emojis, no "excited to
announce", demo or chart as the visual, GitHub link in first comment.

---

## Key references

- Lu, Jin, Karniadakis (2019). DeepONet: Learning nonlinear operators.
  arXiv:1910.03193
- Raissi, Perdikaris, Karniadakis (2017). Physics Informed Deep Learning.
  arXiv:1711.10561
- PhysicsX (2026). Scaling Physics AI for Automotive Aerodynamics.
  (PXTransolver, PXNetCar)
- Du et al. (2021). Rapid airfoil design optimisation via neural networks.
  Aerospace Science and Technology, 113:106701

---

*Decision revisions go below this line, dated.*
