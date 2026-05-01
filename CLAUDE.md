# AeroSurrogate — CLAUDE.md

Full context for any AI session working on this repo.
Read this before touching any code.

---

## What this project is

Open-source neural network surrogate models for 2D airfoil aerodynamics.
Predicts lift coefficient (Cl), drag coefficient (Cd), pitching moment (Cm),
and surface pressure distribution Cp(x/c) from airfoil geometry + flow
conditions. Target inference time: <10 ms. Target CFD equivalent: minutes
to hours (RANS). The speedup claim is real and defensible.

Built by a solo aerospace engineering student at a UK university.
Primary goals (in order): LinkedIn credibility, GitHub stars, sellability
to PhysicsX-tier acquirers. No monetization until graduation.

---

## V1 scope — hard boundary

**In scope:**
- 2D airfoil aerodynamics only
- Steady-state RANS (incompressible to low subsonic, M∞ ≤ 0.3)
- NACA 4-digit family + UIUC airfoils
- Outputs: Cl, Cd, Cm (scalars) + Cp(x/c) at 200 surface points
- CFD solver: SU2 (primary), OpenFOAM (one validation benchmark)
- Demo: Gradio UI on Hugging Face Spaces

**Not in scope for v1 (do not add, do not scope-creep):**
- 3D wings or full aircraft
- Transonic or supersonic flow
- Unsteady / time-dependent flow
- FEA / structural mechanics (planned for v3)
- GNN on raw meshes
- Full flow-field prediction (planned for v2 FNO)
- SaaS layer or any paid feature

---

## The five architecture decisions (settled — do not re-open)

**1. Geometry input**
- V1: NACA 4-digit parameter vector [M, P, T] + flow conditions [α, Re, M∞] = 6 floats
- V2: Signed Distance Function (SDF) on 128×128 grid for UIUC generalization
- Not point clouds, not raw meshes

**2. Output representation**
- Scalar head: (Cl, Cd, Cm)
- Surface head: Cp at 200 fixed chord-normalized points (100 upper, 100 lower)
- Flow-field head: deferred to v2 (128×128 u, v, p prediction via FNO)
- Shared trunk, separate heads — same pattern as PhysicsX PXTransolver

**3. Model family (build in this order)**
- Model A — MLP baseline: 6→256→256→256→256→203, GELU, residual, LayerNorm
  - Ship the demo on this. Train in minutes.
- Model B — DeepONet: branch net (geometry) + trunk net (query location)
  - Architecture from Lu & Karniadakis (2019). Cite this paper in README.
- Model C — FNO (Fourier Neural Operator): SDF input → 128×128 flow field
  - V2 showpiece. Use `neuraloperator` library (NVIDIA).
- Do NOT build a standalone PINN. Use PDE residual as auxiliary loss on FNO only.

**4. CFD + data**
- Solver: SU2 + Gmsh (Python-scriptable, NASA-branded, cleaner than OpenFOAM)
- Volume: 5,000 simulations via Latin Hypercube sampling across joint space
  - NACA params: M∈[0,9], P∈[0,9], T∈[6,24]
  - α∈[-8°,16°], Re∈{3e5,1e6,3e6,1e7}, M∞∈{0.1,0.2,0.3}
- Format: single HDF5 file
- OOD test set: held-out NACA digit families + all UIUC airfoils (not in training)
- Convergence filter: drop any case where residuals don't drop 4 orders of magnitude

**5. Evaluation (non-negotiable)**
- Always report ID and OOD metrics separately
- Benchmark table: MLP vs DeepONet vs FNO × (ID Cl MAE, ID Cd MAE, OOD Cl MAE, OOD Cd MAE, inference ms)
- Baseline comparison: XFOIL (not just "versus CFD" — XFOIL is the right 2D reference)
- This is what separates the project from a toy. Do not skip OOD evaluation.

---

## Tech stack (settled)

| Component       | Choice              | Notes                                      |
|-----------------|---------------------|--------------------------------------------|
| Python          | 3.11                |                                            |
| Package manager | uv                  | Replaces pip/poetry                        |
| ML framework    | PyTorch + Lightning | Lightning for clean model/data/train split |
| Config          | Hydra               | Experiment sweeps                          |
| Tracking        | Weights & Biases    | Free tier, recruiter-readable              |
| Linting         | ruff + mypy         | One tool, fast                             |
| Testing         | pytest + hypothesis | Hypothesis for geometry edge cases         |
| Docs            | MkDocs + Material   |                                            |
| API             | FastAPI             |                                            |
| Demo            | Gradio → HF Spaces  | CPU-only tier → must ONNX export model     |
| Data format     | HDF5 (h5py)         |                                            |
| CI              | GitHub Actions      | test + lint + docs + deploy on every push  |
| License         | MIT                 |                                            |

---

## Repo layout

```
aerosurrogate/
├── CLAUDE.md
├── README.md
├── LICENSE
├── pyproject.toml
├── src/aerosurrogate/
│   ├── geometry/       # NACA generator, SDF, UIUC loader
│   ├── data/           # dataset classes, dataloaders, splits
│   ├── cfd/            # SU2 + Gmsh wrappers, OpenFOAM benchmark
│   ├── models/         # mlp.py, deeponet.py, fno.py, base.py
│   ├── training/       # Lightning modules, callbacks, Hydra configs
│   ├── inference/      # FastAPI app, batch predict, ONNX export
│   └── viz/            # Plotly plotting utilities
├── configs/            # Hydra yaml configs
├── notebooks/          # numbered, each with explanatory markdown
├── scripts/            # generate_data.py, train.py, evaluate.py
├── tests/
├── docs/
└── .github/workflows/
```

---

## The v1 demo (target state)

URL: `huggingface.co/spaces/<handle>/aerosurrogate`

UI: Three sliders (NACA M, P, T digits), one AoA slider, one Re slider,
one Mach dropdown. On change: airfoil shape redraws, Cp curve updates,
(Cl, Cd, Cm) tick. Prediction time shown in footer. Validation tab shows
predicted vs SU2 ground truth on 6 held-out airfoils.

Footer text: "Last prediction: X ms. SU2 RANS reference: ~12 min on 8 cores."

---

## Key papers (cite these in README)

- Lu, Jin, Karniadakis (2019) — DeepONet architecture (branch/trunk)
- Raissi, Perdikaris, Karniadakis (2017) — Physics-Informed Neural Networks
- PhysicsX (2026) — Scaling Physics AI for Automotive Aerodynamics (PXTransolver)
- Du et al. (2021) — Rapid airfoil design via NN parameterization

---

## Do not build list

Do not add any of these without a explicit decision entry in this file:
- 3D geometry / mesh-based GNN
- Transonic or unsteady CFD
- FEA / structural mechanics
- Custom attention architecture (use existing libraries)
- SaaS payment layer
- YouTube / tutorial content before v1 is shipped
- Anything that isn't on the critical path to the Hugging Face demo

---

## Current state

- [ ] Repo initialized
- [ ] Week 0 tooling complete (uv, ruff, pytest, CI, wandb)
- [ ] NACA generator implemented and tested
- [ ] SU2 single-case validation complete (NACA 0012, α=4°)
- [ ] 5K dataset generated
- [ ] MLP baseline trained
- [ ] OOD evaluation suite built
- [ ] Demo deployed to HF Spaces
- [ ] DeepONet trained
- [ ] FNO (v2) trained

Update this checklist as you go. It's the ground truth on project state.
