# Delay coordinates synchronization and induces abrupt transition in excitable networks

This repository contains the source code for the paper

> B. R. R. Boaretto, K. L. Rossi, L. E. Muller, E. E. Macau, and R. C. Budzinski,
> *Delay coordinates synchronization and induces abrupt transition in excitable networks*,
> [arXiv:2606.21703](https://arxiv.org/abs/2606.21703).

It is the main code of the paper and of its analyses: a network of delay-coupled
FitzHugh-Nagumo neurons, integrated with a stochastic Heun scheme, together with the
tools to compute the order parameters used throughout the manuscript.

As a starting point, `delay_induced_transitions.py` reproduces **Fig. 1c-f** (the continuation of the
coupling strength for different delays and the order parameters ⟨R⁽¹⁾⟩ and ⟨R⁽²⁾⟩).
It is meant to be the basis from which the remaining analyses of the manuscript can be
built, by changing the parameters (delay, coupling, noise, network, ...) and
post-processing the output.

![Figure 1c-f](figure.png)

## The model

A network of *N* = 100 FitzHugh-Nagumo neurons driven by white noise,

```
dx_i/dt = x_i - x_i^3/3 - y_i + ε/η (x_s - x_i) Σ_j A_ij s_j(t - τ) + D ξ_i(t)
dy_i/dt = c (x_i + a - b y_i)
s_j(t)  = 1 / (1 + exp(-λ x_j(t)))
```

with *a* = 0.7, *b* = 0.8, *c* = 0.1, *x_s* = 2, *λ* = 30, noise intensity *D* = 0.2 and
integration step *h* = 0.01. The adjacency matrix *A* is a Watts-Strogatz network
(*N* = 100, *k* = 10 neighbours on each side, rewiring probability *p* = 0.1; mean degree
η = 20). The phase of each neuron is defined from the upward crossings of *x* = 0, and the
order parameters

```
R^(m)(t) = | (1/N) Σ_j exp(i m φ_j(t)) |
```

are computed for *m* = 1 (phase synchronization) and *m* = 2 (anti-phase clusters).

### Continuation protocol

After an initial transient, the coupling ε is swept in steps of 0.01 **without
re-initialising the network**: the final state at each ε is the initial condition for the
next value.

| direction  | sweep                |
|------------|----------------------|
| `forward`  | ε = 0.00 → 0.50      |
| `backward` | ε = 0.50 → 0.00      |

At each ε the network is integrated for 10 000 time units and the order parameters are
averaged over the last 1 000 time units.

## Installation

Python ≥ 3.9 and the packages `numpy`, `matplotlib` and `numba`. We recommend installing
them in a virtual environment (this is also required on systems where Python is
"externally managed", e.g. Homebrew Python on macOS, which refuses a plain `pip install`):

```bash
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install numpy matplotlib numba
```

Run `source .venv/bin/activate` again in every new terminal before using the code.

`numba` compiles the integration loop; without it the code still runs, but around 100×
slower.

## Tested on

| | |
|---|---|
| OS | macOS 26.7 (Apple silicon, arm64) |
| Python | 3.14.6 |
| numpy / numba / matplotlib | 2.5.5 / 0.68.1 / 3.11.2 |

A full run (6 simulations in parallel) takes about 9 minutes on this machine. The code is
plain Python/numpy/numba and is expected to work on Linux and Windows, but has not been
tested there.

## Usage

Run all simulations (τ = 0, 10, 15, forward and backward) and make the figure:

```bash
python delay_induced_transitions.py
```

The six simulations run in parallel and take roughly 10 minutes on a laptop. The data are
saved in `results/` and the figure in `figure.png` (use `--out figure.pdf` for a PDF). Simulations whose
output already exists are skipped (use `--force` to re-run them).

Other options:

```bash
python delay_induced_transitions.py --plot-only                          # plot from the files in results/
python delay_induced_transitions.py --simulate-only                      # only simulate
python delay_induced_transitions.py --delays 15 --directions forward     # a single run
python delay_induced_transitions.py --run-time 500 --trans-time 400 --outdir test   # quick, low-statistics test
python delay_induced_transitions.py --help                               # all options
```

### Output files

`results/continuation_{forward|backward}_N_00100_p_0.100_D_0.200_delay_{tau}_seed_1001.dat`
has one line per ε with the columns

| column | quantity                                          |
|--------|---------------------------------------------------|
| 1      | coupling strength ε                               |
| 2      | range (max − min) of the mean field ⟨x⟩ over the run |
| 3      | mean spike duration                               |
| 4      | mean inter-spike interval                         |
| 5      | ⟨R⁽¹⁾⟩                                            |
| 6      | ⟨R⁽²⁾⟩                                            |
| 7      | delay τ                                           |

The network used is saved as `results/adjacency_N_00100_p_0.100_seed_1001.dat` (flat indices
`i*N + j`, meaning that neuron *i* receives input from neuron *j*).

## Extending the code

The parameters are defined at the top of `delay_induced_transitions.py` (`N`, `K_WS`, `P_REWIRE`, `D`,
`A_FHN`, `B_FHN`, `C_FHN`, `LAMBDA`, `DELTA_EPS`, ...). The main building blocks can be
imported and reused:

- `create_ws_connections` – Watts-Strogatz network (replace it to use other topologies);
- `run_segment` – integrates the network (Heun scheme, delayed coupling, spike detection);
- `phase_analysis` – event-based phases and ⟨R⁽¹⁾⟩, ⟨R⁽²⁾⟩;
- `simulate(delay, direction, ...)` – the full continuation protocol for one delay and one direction.

For example:

```python
from delay_induced_transitions import simulate
simulate(delay=12, direction="forward", outdir="results_tau12")
```

## Reproducibility

All random numbers (network, initial conditions and noise) are controlled by `--seed`
(default 1001), so a given seed reproduces the same data on every run. Results are
statistically equivalent across seeds; the position of the abrupt transition varies slightly
from one noise/network realization to another.

## Citation

If you use this code, please cite the paper above.
