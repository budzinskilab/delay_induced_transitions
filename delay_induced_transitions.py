#!/usr/bin/env python3
"""
Source code for the paper

    "Delay coordinates synchronization and induces abrupt transition in
     excitable networks"
    B. R. R. Boaretto, K. L. Rossi, L. E. Muller, E. E. Macau, R. C. Budzinski

This script runs the simulations and produces the plots of Fig. 1 (c-f).

Model
-----
N = 100 FitzHugh-Nagumo neurons driven by additive white noise, coupled through
delayed excitatory synapses on a Watts-Strogatz network:

    dx_i/dt = x_i - x_i^3/3 - y_i + eps/eta (x_s - x_i) sum_j A_ij s_j(t - tau) + D xi_i(t)
    dy_i/dt = c (x_i + a - b y_i)
    s_j(t)  = 1 / (1 + exp(-lambda x_j(t)))

integrated with the stochastic Heun scheme (h = 0.01).

Continuation protocol
---------------------
After an initial transient, the coupling eps is swept in steps of 0.01 WITHOUT
re-initialising the network (the final state at each eps is the initial
condition for the next one):

    forward  : eps = 0.00 -> 0.50
    backward : eps = 0.50 -> 0.00

For each eps the network is integrated for 10000 time units; the order
parameters <R1>, <R2> are averaged over the last 1000 time units.

Usage
-----
    python delay_induced_transitions.py                  # simulate (tau = 0, 10, 15; both directions) and plot
    python delay_induced_transitions.py --plot-only      # only plot, from the files already in results/
    python delay_induced_transitions.py --simulate-only  # only simulate

    python delay_induced_transitions.py --delays 15 --directions forward    # a single run

Output files (results/) have one line per eps with the columns
    eps, range of the mean field, mean spike duration, mean inter-spike interval,
    <R1>, <R2>, tau

Requires numpy and matplotlib; numba is strongly recommended (without it the
integration runs in pure Python and is ~100x slower).
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    print("WARNING: numba not found -- running in pure Python (very slow).",
          file=sys.stderr)

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
N = 100                               # number of neurons
K_WS = 20                             # Watts-Strogatz: total neighbours (K/2 on each side)
P_REWIRE = 0.1                        # Watts-Strogatz rewiring probability
D = 0.2                               # noise intensity
H = 0.01                              # integration step
A_FHN, B_FHN, C_FHN = 0.7, 0.8, 0.1   # FitzHugh-Nagumo parameters
XS = 2.0                              # synaptic reversal potential
LAMBDA = 30.0                         # steepness of the synaptic sigmoid (threshold = 0)
DELTA_EPS = 0.01                      # continuation step
N_EPS = 51                            # eps = 0, 0.01, ..., 0.50
NSPIKES = 10000                       # max. number of upward crossings stored per neuron
SEED = 1001                           # seed for the network, initial conditions and noise


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #
def create_ws_connections(n, k, p_rewire, rng):
    """Directed Watts-Strogatz network.

    A[i, j] = 1 means that neuron i RECEIVES input from neuron j.
    Each of the k links of node i is rewired with probability p_rewire to a
    random target (!= i). If the new target is already linked, the first free
    node is used instead.
    """
    if k >= n:
        raise ValueError("K must be smaller than N.")
    if k % 2 != 0:
        print(f"Warning: K should be even for symmetric connections. Using K={k}")

    A = np.zeros((n, n), dtype=np.int8)
    ctype = np.zeros((n, n), dtype=np.int8)  # 0 = regular, 1 = random

    # ring lattice (k/2 neighbours on each side)
    for i in range(n):
        for off in range(1, k // 2 + 1):
            A[i, (i + off) % n] = 1
            A[i, (i - off) % n] = 1

    # rewiring
    for i in range(n):
        for j_old in np.flatnonzero(A[i]):       # snapshot before rewiring
            if rng.random() < p_rewire:
                ctype[i, j_old] = 1
                A[i, j_old] = 0

                j_new = i
                attempts = 0
                while j_new == i and attempts < 100:
                    j_new = int(rng.integers(n))
                    attempts += 1
                if j_new == i:
                    j_new = (j_new + 1) % n

                if A[i, j_new] == 1:             # already linked -> first free node
                    for try_node in range(n):
                        if try_node != i and A[i, try_node] == 0:
                            j_new = try_node
                            break

                A[i, j_new] = 1
                ctype[i, j_new] = 1

    total = int(A.sum())
    n_random = int(np.sum((A == 1) & (ctype == 1)))
    n_regular = total - n_random
    for i in range(n):
        if A[i].sum() == 0 and A[:, i].sum() == 0:
            print(f"Warning: neuron {i} is isolated.")

    print("--- Network statistics ---")
    print(f"Total connections:   {total}")
    print(f"Regular connections: {n_regular} ({100.0 * n_regular / total:.2f}%)")
    print(f"Random connections:  {n_random} ({100.0 * n_random / total:.2f}%)")
    return A


def matrix_to_vector(A):
    """Flat indices i*N + j of all ones of A (row-major)."""
    return np.flatnonzero(A.ravel()).astype(np.int64)


# --------------------------------------------------------------------------- #
# Integration kernels
# --------------------------------------------------------------------------- #
@njit(cache=True)
def seed_numba(seed):
    np.random.seed(seed)


@njit(cache=True)
def run_segment(Y, Yr, ei, ej, eps, norm, h, noise_D, n_steps, T, ring, tail,
                k1, l, spike_act, spike_time):
    """Integrate the network for ``n_steps`` stochastic Heun steps.

    Y          (N, 2) state (x, y), updated in place (continuation).
    Yr         (N,)   delayed x used in the coupling.
    ei, ej     edge list: neuron ei[k] receives input from neuron ej[k].
    T          delay in integration steps, int(tau / h).
    ring       (T+1, N) circular buffer with the x history of this segment.
    tail       (T, N)  x history of the PREVIOUS segment, used while the delay
                       line reaches back before the start of this one.
    k1, l      upward-crossing times (in steps) of each neuron and their count.
    Returns (spike_dur, num_spikes, max_mean_field, min_mean_field, overflow).
    """
    n = Y.shape[0]
    fc = np.empty(n)
    IA = np.empty(n)
    spike_dur = 0.0
    num_spikes = 0
    max_mean_field = -10000.0
    min_mean_field = 10000.0
    overflow = False
    sqh = np.sqrt(h) * noise_D
    coef = eps / norm
    nspk = k1.shape[1]
    nring = T + 1

    for t in range(n_steps):
        # synaptic input: depends only on the delayed signal, hence identical
        # in both Heun stages
        for i in range(n):
            IA[i] = 0.0
            fc[i] = 1.0 / (1.0 + np.exp(-LAMBDA * Yr[i]))
        for k in range(ei.shape[0]):
            IA[ei[k]] += fc[ej[k]]

        mean_field = 0.0
        slot = t % nring
        for i in range(n):
            x = Y[i, 0]
            y = Y[i, 1]
            g = coef * IA[i]

            noise = sqh * np.random.normal()     # additive noise on x only

            # predictor
            k1x = x - x * x * x / 3.0 - y + g * (XS - x)
            k1y = C_FHN * (x + A_FHN - B_FHN * y)
            xa = x + h * k1x + noise
            ya = y + h * k1y
            # corrector
            k2x = xa - xa * xa * xa / 3.0 - ya + g * (XS - xa)
            k2y = C_FHN * (xa + A_FHN - B_FHN * ya)
            xn = x + 0.5 * h * (k1x + k2x) + noise
            yn = y + 0.5 * h * (k1y + k2y)

            Y[i, 0] = xn
            Y[i, 1] = yn

            # event detection: upward crossing of x = 0 starts a spike,
            # downward crossing ends it
            if xn > 0.0 and x < 0.0:
                spike_act[i] = 1
                spike_time[i] = t
                if l[i] < nspk:
                    k1[i, l[i]] = t
                    l[i] += 1
                else:
                    overflow = True
            if xn < 0.0 and x > 0.0 and spike_act[i] == 1:
                if spike_time[i] < t:
                    spike_dur += (t - spike_time[i]) * h
                    num_spikes += 1
                    spike_act[i] = 0

            # delay line: store x(t), read x(t - T)
            ring[slot, i] = xn
            if t >= T:
                Yr[i] = ring[(t - T) % nring, i]
            else:
                Yr[i] = tail[t, i]

            mean_field += xn

        mean_field /= n
        if mean_field > max_mean_field:
            max_mean_field = mean_field
        if mean_field < min_mean_field:
            min_mean_field = mean_field

    return spike_dur, num_spikes, max_mean_field, min_mean_field, overflow


@njit(cache=True)
def build_tail(ring, T, n_steps):
    """tail[s] = x[n_steps-1-T+s], s = 0..T-1, from the circular buffer."""
    n = ring.shape[1]
    tail = np.zeros((T, n))
    for s in range(T):
        a = n_steps - 1 - T + s
        tail[s, :] = ring[a % (T + 1), :]
    return tail


@njit(cache=True)
def phase_analysis(k1, l, trans, n_steps, h):
    """Event-based phases and Kuramoto order parameters <R1>, <R2>.

    The phase of each neuron grows linearly from 0 to 2*pi between two
    consecutive spikes. Averages are taken over [tmin, tmax), the window where
    all neurons have a defined phase and that lies after the transient.
    Returns (mean inter-spike interval, <R1>, <R2>); NaN if undefined.
    """
    n = k1.shape[0]
    for i in range(n):
        if l[i] < 2:
            return np.nan, np.nan, np.nan

    tmax = n_steps
    tmin = trans
    for i in range(n):
        if k1[i, l[i] - 1] < tmax:
            tmax = k1[i, l[i] - 1]
        if k1[i, 0] > tmin:
            tmin = k1[i, 0]

    spike_per = 0.0
    nwin = max(tmax - tmin, 0)
    COS = np.zeros(nwin)
    SIN = np.zeros(nwin)
    COS2 = np.zeros(nwin)
    SIN2 = np.zeros(nwin)

    for i in range(n):
        per = 0.0
        for L in range(l[i] - 1):
            k_0 = k1[i, L]
            k_1 = k1[i, L + 1]
            per += (k_1 - k_0) * h
            lo = max(k_0, tmin)
            hi = min(k_1, tmax)
            for k in range(lo, hi):
                ph = 2.0 * np.pi * (k - k_0) / (k_1 - k_0)
                COS[k - tmin] += np.cos(ph)
                SIN[k - tmin] += np.sin(ph)
                COS2[k - tmin] += np.cos(2.0 * ph)
                SIN2[k - tmin] += np.sin(2.0 * ph)
        spike_per += per / (l[i] - 1)
    spike_per /= n

    if nwin == 0:
        return spike_per, np.nan, np.nan

    rmed = 0.0
    rmed2 = 0.0
    for k in range(nwin):
        rmed += np.sqrt(COS[k] ** 2 + SIN[k] ** 2) / n
        rmed2 += np.sqrt(COS2[k] ** 2 + SIN2[k] ** 2) / n
    return spike_per, rmed / nwin, rmed2 / nwin


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def output_path(outdir, delay, direction, seed=SEED):
    return os.path.join(
        outdir,
        f"continuation_{direction}_N_{N:05d}_p_{P_REWIRE:.3f}_D_{D:.3f}"
        f"_delay_{delay}_seed_{seed:04d}.dat")


def simulate(delay, direction, seed=SEED, outdir="results", run_time=10000.0,
             trans_time=9000.0, eps_transient=0.0, matrix=None, verbose=True):
    """Run one continuation (a given delay and direction) and save the results.

    delay      transmission delay tau (number or string, e.g. 15)
    direction  "forward" (eps increasing) or "backward" (eps decreasing)
    run_time   time units integrated per eps value
    trans_time time units of each run that are discarded before averaging R
    matrix     optional file with a network (one flat index i*N+j per line)
    Returns the path of the output file.
    """
    delay = str(delay)
    tau = float(delay)
    forward = direction == "forward"

    steps_per_unit = int(round(1 / H))
    n_steps = int(run_time * steps_per_unit)
    n_trans = int(trans_time * steps_per_unit)
    T = int(tau * steps_per_unit)            # delay in steps

    os.makedirs(outdir, exist_ok=True)
    fname = output_path(outdir, delay, direction, seed)

    # ---- network ------------------------------------------------------------
    if matrix:
        vec = np.loadtxt(matrix, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        A = create_ws_connections(N, K_WS, P_REWIRE, rng)
        vec = matrix_to_vector(A)
        np.savetxt(os.path.join(outdir, f"adjacency_N_{N:05d}_p_{P_REWIRE:.3f}_seed_{seed:04d}.dat"),
                   vec, fmt="%d")
    ei = (vec // N).astype(np.int64)         # receiving neuron
    ej = (vec % N).astype(np.int64)          # sending neuron
    n_conn = len(vec)
    norm = float(n_conn // N)                # mean degree eta

    # ---- initial conditions & state -------------------------------------------
    rng_ic = np.random.default_rng(seed + 1)
    Y = np.empty((N, 2))
    Y[:, 0] = rng_ic.uniform(-2.0, 2.0, N)
    Y[:, 1] = rng_ic.uniform(-1.0, 1.0, N)
    seed_numba(seed)

    Yr = np.zeros(N)
    ring = np.zeros((T + 1, N))
    tail = np.zeros((T, N))
    k1 = np.zeros((N, NSPIKES), dtype=np.int64)
    l = np.zeros(N, dtype=np.int64)
    spike_act = np.zeros(N, dtype=np.int64)
    spike_time = np.zeros(N, dtype=np.int64)

    # ---- initial transient ----------------------------------------------------
    t0 = time.time()
    label = f"[tau={delay}, {direction}]"
    if verbose:
        print(f"{label} N = {N}, connections = {n_conn}, eta = {norm:g}; initial transient ...",
              flush=True)
    run_segment(Y, Yr, ei, ej, eps_transient, norm, H, D, n_steps, T, ring, tail,
                k1, l, spike_act, spike_time)
    tail = build_tail(ring, T, n_steps)

    # ---- continuation ---------------------------------------------------------
    with open(fname, "w") as out:
        for E in range(N_EPS):
            eps = E * DELTA_EPS if forward else 0.50 - E * DELTA_EPS

            Yr[:] = 0.0
            l[:] = 0
            spike_act[:] = 0
            spike_time[:] = 0

            spike_dur, num_spikes, max_mean_field, min_mean_field, overflow = run_segment(
                Y, Yr, ei, ej, eps, norm, H, D, n_steps, T, ring, tail,
                k1, l, spike_act, spike_time)
            if overflow:
                raise RuntimeError(
                    f"more than NSPIKES={NSPIKES} upward crossings for one neuron at "
                    f"eps={eps:.3f}; increase NSPIKES")
            tail = build_tail(ring, T, n_steps)

            spike_per, R1, R2 = phase_analysis(k1, l, n_trans, n_steps, H)
            mean_dur = spike_dur / num_spikes if num_spikes > 0 else np.nan

            row = (eps, abs(max_mean_field - min_mean_field), mean_dur, spike_per, R1, R2, tau)
            out.write(" ".join(f"{v:.6f}" for v in row) + "\n")
            out.flush()
            if verbose:
                print(f"{label} eps = {eps:.3f}  <R1> = {R1:.4f}  <R2> = {R2:.4f}"
                      f"   [{time.time() - t0:.0f} s]", flush=True)

    return fname


def _run(job):
    return simulate(**job)


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
EPS, RANGE_X, SPIKE_DUR, SPIKE_PER, R1, R2, TAU = range(7)   # columns of the .dat files


def load(outdir, delay, direction, seed=SEED):
    """Data for a given delay and direction, sorted by eps (None if missing)."""
    path = output_path(outdir, str(delay), direction, seed)
    if not os.path.exists(path):
        print(f"  [missing] {path}")
        return None
    data = np.atleast_2d(np.loadtxt(path))
    return data[np.argsort(data[:, EPS])]


def plot(outdir="results", seed=SEED, out="figure.png"):
    import matplotlib.pyplot as plt

    blue, red = "tab:blue", "tab:red"
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 10,
        "mathtext.fontset": "cm",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 6, hspace=0.55, wspace=1.6)
    ax_c = fig.add_subplot(gs[0, 0:2])
    ax_d = fig.add_subplot(gs[0, 2:4], sharey=ax_c)
    ax_e = fig.add_subplot(gs[0, 4:6], sharey=ax_c)
    ax_f = fig.add_subplot(gs[1, 1:5])

    # <R1> vs eps for tau = 0, 10, 15; forward and backward continuation
    for ax, delay in ((ax_c, "0"), (ax_d, "10"), (ax_e, "15")):
        fwd = load(outdir, delay, "forward", seed)
        bwd = load(outdir, delay, "backward", seed)
        if fwd is not None:
            ax.plot(fwd[:, EPS], fwd[:, R1], "-o", color=blue, ms=2.5, lw=1.0,
                    label="forward")
        if bwd is not None:
            ax.plot(bwd[:, EPS], bwd[:, R1], "--v", color=red, ms=2.5, lw=1.0,
                    label="backward")
        ax.set_xlim(0, 0.5)
        ax.set_ylim(0, 0.9)
        ax.set_xticks([0, 0.25, 0.5])
        ax.set_xlabel(r"$\varepsilon$")
        ax.set_title(rf"$\tau = {delay}$", fontsize=10)
        if ax is not ax_c:
            plt.setp(ax.get_yticklabels(), visible=False)
    ax_c.set_ylabel(r"$\langle R^{(1)} \rangle$")
    ax_d.legend(frameon=False, loc="upper left", fontsize=8, handlelength=1.8)

    # <R1> and <R2> vs eps for tau = 15 (forward continuation)
    fwd = load(outdir, "15", "forward", seed)
    if fwd is not None:
        ax_f.plot(fwd[:, EPS], fwd[:, R2], "--D", color=red, ms=3, lw=1.0,
                  label=r"$\langle R^{(2)} \rangle$")
        ax_f.plot(fwd[:, EPS], fwd[:, R1], "-o", color="k", ms=4, lw=1.5,
                  label=r"$\langle R^{(1)} \rangle$")
    ax_f.set_xlim(0, 0.5)
    ax_f.set_ylim(0, 1.0)
    ax_f.set_xlabel(r"$\varepsilon$")
    ax_f.set_ylabel(r"$\langle R^{(1)} \rangle,\ \langle R^{(2)} \rangle$")
    ax_f.legend(frameon=False, loc="upper left", fontsize=9)
    ax_f.set_title(r"$\tau = 15$", fontsize=10)

    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"saved {out}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Simulations and plots for Fig. 1 (c-f).")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", action="store_true",
                      help="only plot, using the files already in --outdir")
    mode.add_argument("--simulate-only", action="store_true", help="only run the simulations")
    ap.add_argument("--delays", nargs="+", default=["0", "10", "15"],
                    help="delays tau to simulate (default: 0 10 15)")
    ap.add_argument("--directions", nargs="+", default=["forward", "backward"],
                    choices=["forward", "backward"], help="continuation directions")
    ap.add_argument("--seed", type=int, default=SEED, help="seed (network, ICs, noise)")
    ap.add_argument("--outdir", default="results", help="folder for the simulation output")
    ap.add_argument("--out", default="figure.png",
                    help="figure file name; the extension sets the format, e.g. figure.pdf")
    ap.add_argument("--jobs", type=int, default=None,
                    help="number of simulations run in parallel (default: all of them, up to the CPU count)")
    ap.add_argument("--force", action="store_true", help="re-run simulations whose output exists")
    ap.add_argument("--matrix", default=None,
                    help="load the network from a file (one flat index i*N+j per line)")
    ap.add_argument("--run-time", type=float, default=10000.0,
                    help="time units integrated per eps value (default 10000)")
    ap.add_argument("--trans-time", type=float, default=9000.0,
                    help="time units discarded before averaging R (default 9000)")
    ap.add_argument("--eps-transient", type=float, default=0.0,
                    help="coupling during the initial transient run (default 0)")
    args = ap.parse_args()

    if not args.plot_only:
        jobs = []
        for delay in args.delays:
            for direction in args.directions:
                path = output_path(args.outdir, delay, direction, args.seed)
                if not args.force and os.path.exists(path):
                    with open(path) as f:
                        if sum(1 for _ in f) >= N_EPS:
                            print(f"skipping tau={delay}, {direction} (found {path})")
                            continue
                jobs.append(dict(delay=delay, direction=direction, seed=args.seed,
                                 outdir=args.outdir, run_time=args.run_time, trans_time=args.trans_time,
                                 eps_transient=args.eps_transient, matrix=args.matrix))
        if jobs:
            n_workers = args.jobs or min(len(jobs), os.cpu_count() or 1)
            if n_workers == 1:
                for job in jobs:
                    _run(job)
            else:
                with ProcessPoolExecutor(max_workers=n_workers) as ex:
                    list(ex.map(_run, jobs))

    if not args.simulate_only:
        plot(args.outdir, args.seed, args.out)


if __name__ == "__main__":
    main()
