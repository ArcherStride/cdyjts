> 🚀 **free trading signals — daily picks** — [start here](https://194-242-56-10.sslip.io/m/gh)

# Learned Diffractive Optics for Quantum-Optimal Inference

> Code and data for [arXiv:2609.08014](https://arxiv.org/abs/2609.08014)

![Overview](overview.png)

Quantum mechanics imposes the ultimate bounds on photon-limited sensing, but practical measurements that reach these bounds are known only in special cases. This is especially true for visual sensing, where the goal is to infer features of a distant object from the spatial structure of the light field it emits or reflects. Because such objects and fields can have complex structure, constructing optimal measurements for them is a challenging task. Here, we apply learned diffractive optics to state discrimination and parameter estimation for coherent and diffraction-limited incoherent light fields under a restricted photon budget. By optimizing directly for each task's figure of merit, without prior knowledge of the optimal measurement, the physically realizable diffractive optical neural networks substantially outperform standard measurements and approach the quantum limits both for a given number of photons and in the asymptotic limit.

## Usage

```bash
uv sync
```

Run each experiment with:

```bash
uv run python -m experiments.<name>.bounds    # quantum limits
uv run python -m experiments.<name>.train     # diffractive optics
uv run python -m experiments.<name>.plot      # create figure
```


| directory | figure | task |
|---|---|---|
| [`simple_example`](experiments/simple_example) | 2 | two Hermite-Gaussian superpositions |
| [`coherent_discrimination`](experiments/coherent_discrimination) | 3 | two phase-imprinted blood cells |
| [`incoherent_discrimination`](experiments/incoherent_discrimination) | 4 | two blurred handwritten digits |
| [`coherent_estimation`](experiments/coherent_estimation) | 5 | defocus (axial localization) |
| [`incoherent_estimation`](experiments/incoherent_estimation) | 6 | two-source separation |

`core/` contains the shared code: the diffractive optics simulated with TorchOptics, the figures of merit, the optimizer, file I/O, and figure styling. Experiment-specific physical settings are at the top of each `states.py`; optimizer and sampling settings are in `train.py` and `bounds.py`.

---

**📡 free trading signals — daily picks** → https://194-242-56-10.sslip.io/m/gh
