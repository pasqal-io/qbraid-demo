"""CO2 injection site selection: the largest set of sites that are all at least D apart.

This is a maximum independent set (MIS) problem on the site "conflict graph" (an edge joins
two sites closer than the minimum distance), solved as a QUBO with Pasqal's qubo-solver:

    minimise   -sum_i x_i  +  P * sum_{(i,j) conflict} x_i x_j        (P = 2 > 1)

x_i = 1 means drill at site i. With P > 1, dropping one site of a conflicting pair always
lowers the cost, so every optimum is a conflict-free set of maximum size.

Pipeline (qubo-solver 0.10.1 Solver steps, called directly; no decomposition):
  trivial check -> preprocessing (recursive variable fixing, negative bit-flip)
  -> zeroing if negative couplings remain -> solve the reduced QUBO
  -> unwind preprocessing -> post-processing (single-bit-flip local search)

The reduced QUBO is solved either classically (--solver tabu) or on Pasqal's FRESNEL_CAN1
QPU through qBraid (--solver qpu). The QPU path is asynchronous:
  1. python co2_sites.py --random 90 --min-distance 8 --solver qpu --shots 10
       builds and validates the program, spends nothing (dry run)
  2. add --submit to send it; the preprocessing state is saved under results/qpu_job/
  3. python co2_sites.py --fetch results/qpu_job
       fetches the counts, unwinds preprocessing, post-processes, and reports

Input: CSV with columns site,x,y (any distance unit), or --random N for a synthetic map.
Run with the Pasqal (Pulser) environment's Python:
    python co2_sites.py --random 90 --min-distance 8 --solver tabu
    python co2_sites.py my_sites.csv --min-distance 5 --solver tabu
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time

import numpy as np
import torch

from qubosolver import Instance, Solution, solving, torch_rng, transforms

PENALTY = 2.0


# ---------------------------------------------------------------- input and model


def load_sites(path: pathlib.Path) -> tuple[list[str], np.ndarray]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    try:
        names = [r["site"] for r in rows]
        xy = np.array([[float(r["x"]), float(r["y"])] for r in rows])
    except KeyError:
        sys.exit("The CSV needs columns: site,x,y")
    return names, xy


def random_sites(n: int, size: float, seed: int) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    return [f"S{i + 1:02d}" for i in range(n)], rng.uniform(0, size, (n, 2))


def conflicts(xy: np.ndarray, d: float) -> list[tuple[int, int]]:
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    n = len(xy)
    return [(i, j) for i in range(n) for j in range(i + 1, n) if dist[i, j] < d]


def build_qubo(n: int, edges: list[tuple[int, int]]) -> torch.Tensor:
    # qubo-solver cost is x^T Q x: diagonal = linear terms, each pair counted twice.
    Q = -torch.eye(n)
    for i, j in edges:
        Q[i, j] = Q[j, i] = PENALTY / 2
    return Q


def n_conflicts(x: torch.Tensor, edges) -> int:
    return sum(int(x[i]) and int(x[j]) for i, j in edges)


def repair(x: torch.Tensor, edges) -> torch.Tensor:
    """Drop sites until no conflict remains (most-conflicted first). Normally a no-op."""
    x = x.clone()
    while True:
        bad = [(i, j) for i, j in edges if x[i] and x[j]]
        if not bad:
            return x
        deg = torch.zeros(len(x))
        for i, j in bad:
            deg[i] += 1
            deg[j] += 1
        x[int(deg.argmax())] = 0


def exact_mis(n: int, edges) -> tuple[int, np.ndarray]:
    """Exact maximum independent set by integer programming (SciPy's HiGHS), for validation."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    A = np.zeros((max(len(edges), 1), n))
    for k, (i, j) in enumerate(edges):
        A[k, i] = A[k, j] = 1
    res = milp(-np.ones(n), constraints=LinearConstraint(A, -np.inf, 1),
               integrality=np.ones(n), bounds=Bounds(0, 1), options={"time_limit": 120})
    x = np.round(res.x).astype(int)
    return int(x.sum()), x


# ---------------------------------------------------------------- qubo-solver pipeline


QPU_ID = "pasqal:pasqal:qpu:fresnel-can1"
DEVICES = {"fresnel-can1": QPU_ID, "emu-mps": "pasqal:pasqal:sim:emu-mps"}
DEVICE_LABEL = {"fresnel-can1": "FRESNEL_CAN1", "emu-mps": "EMU-MPS"}


def build_qpu_sequence(instance: Instance, max_atoms: int | None = None):
    """Embedding -> drive shaping -> compile against FRESNEL_CAN1's public Pulser spec.

    The same FRESNEL_CAN1-compiled sequence is used for the cloud emulator, so emulator and
    QPU runs execute the same program.
    """
    import qoolqit
    from qbraid.runtime.pasqal.specs import get_pasqal_qpu_device
    from qubosolver import drive_shaping, embedding

    spec = get_pasqal_qpu_device("FRESNEL_CAN1")
    if spec is None:
        sys.exit("Could not read FRESNEL_CAN1's specs from Pasqal; try again later.")
    limit = min(spec.max_atom_num, max_atoms or spec.max_atom_num)
    if instance.size > limit:
        sys.exit(f"{instance.size} variables exceed the target's {limit}-atom limit.")
    device = qoolqit.Device(pulser_device=spec)
    register = embedding.blade.embed_for_device(instance, device)
    drive = drive_shaping.proportional_diagonal.build_drive(instance, register, device=device)
    return solving.analog_quantum_sampling.compile(register, drive, device).compiled_sequence


def classical(instance: Instance) -> Solution:
    return solving.classical.tabu_search.solve(instance, starts=500, max_iter=5000, max_no_improve=1000, time_limit=60.0)


def pipeline(instance: Instance, core, *, preprocess: bool, postprocess: bool, log: dict) -> Solution:
    """Solver's wrapping steps around `core` (which solves the reduced instance)."""
    original = instance
    trivial = solving.classical.trivial_solution_search.solve(instance)
    if trivial:
        log["trivial"] = log.get("trivial", 0) + 1
        return trivial

    work, fixed, flipped, zeroed = instance, None, None, None
    if preprocess:
        fixed = transforms.variable_fixing.apply_recursively(work)
        flipped = transforms.negative_bitflip.apply(fixed, rng=torch_rng("global")).negative_bitflip
        work = flipped
        log.setdefault("variables_fixed", []).append(original.size - fixed.size)
        log.setdefault("bits_flipped", []).append(int(flipped.flips.sum()))
    off = work.matrix - torch.diag(torch.diag(work.matrix))
    if work.size and bool((off < 0).any()):
        zeroed = transforms.zeroing.apply(work)
        log["zeroing_applied"] = True
        work = zeroed

    solution = Solution.zeros(0) if work.size == 0 else core(work)

    if zeroed is not None:
        solution = transforms.zeroing.lift(solution, zeroed)
    if preprocess:
        solution = transforms.negative_bitflip.lift(solution, flipped)
        solution = transforms.variable_fixing.lift(solution, fixed)
    if postprocess:
        solution = solving.classical.iterative_bitflip_local_search.solve(
            original, starts=solution, strategy="greedy_sweep", max_iterations=1, time_limit=600.0
        )
    return solution


def preprocess_for_qpu(instance: Instance, log: dict) -> Instance:
    """Solver's preprocessing steps; returns the reduced instance sent to the QPU."""
    fixed = transforms.variable_fixing.apply_recursively(instance)
    flipped = transforms.negative_bitflip.apply(fixed, rng=torch_rng("global")).negative_bitflip
    log["variables_fixed"] = instance.size - fixed.size
    log["bits_flipped"] = int(flipped.flips.sum())
    off = flipped.matrix - torch.diag(torch.diag(flipped.matrix))
    if bool((off < 0).any()):
        sys.exit("Negative couplings remain after bit-flip; zeroing is not wired into the QPU path.")
    return flipped


def finish_from_counts(counts: dict[str, int], original: Instance, flipped, postprocess: bool):
    """Unwind preprocessing and post-process QPU samples (Solver's steps after execution)."""
    from qubosolver import bitstrings as _bs, vectori

    keys = list(counts)
    raw = Solution(bitstrings=_bs.tensor([[int(c) for c in k] for k in keys]),
                   counts=vectori.tensor([int(counts[k]) for k in keys]))._update(flipped)
    lifted = transforms.negative_bitflip.lift(raw, flipped)
    lifted = transforms.variable_fixing.lift(lifted, flipped._parent_instance)
    if not postprocess:
        return lifted, lifted
    post = solving.classical.iterative_bitflip_local_search.solve(
        original, starts=lifted, strategy="greedy_sweep", max_iterations=1, time_limit=600.0
    )
    return lifted, post


# ---------------------------------------------------------------- report


def plot(path, names, xy, x, edges, d, title):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8))
    for i, j in edges:
        ax.plot(*xy[[i, j]].T, color="#c9ced6", lw=0.6, zorder=1)
    chosen = x.numpy().astype(bool)
    ax.scatter(*xy[~chosen].T, s=22, color="#8a94a6", label="candidate site", zorder=2)
    ax.scatter(*xy[chosen].T, s=46, color="#1f6feb", label="selected site", zorder=3)
    for c in xy[chosen]:
        ax.add_patch(plt.Circle(c, d / 2, color="#1f6feb", alpha=0.08, zorder=0))
    for k in np.flatnonzero(chosen):
        ax.annotate(names[k], xy[k], fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="upper right", fontsize=8)
    ax.text(0.01, 0.01, f"grey lines: pairs closer than {d:g} (conflicts); "
            f"shaded discs radius {d / 2:g}: selected sites' discs never overlap",
            transform=ax.transAxes, fontsize=7, color="#555")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def report(out: pathlib.Path, stem: str, names, xy, d: float, edges, raw_best: torch.Tensor,
           extra: dict, label: str) -> None:
    n = len(names)
    raw_conflicts = n_conflicts(raw_best, edges)
    x = repair(raw_best, edges)
    best, _ = exact_mis(n, edges)
    selected = [names[i] for i in np.flatnonzero(x.numpy())]
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{stem}_sites.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["site", "x", "y", "selected"])
        for i in range(n):
            w.writerow([names[i], round(float(xy[i, 0]), 4), round(float(xy[i, 1]), 4), int(x[i])])
    rep = {"n_sites": n, "min_distance": d, "conflict_pairs": len(edges), "solver": label,
           "selected_count": len(selected), "exact_maximum": best,
           "gap_to_optimum": best - len(selected), "conflicts_before_repair": raw_conflicts,
           "selected_sites": selected, **extra}
    (out / f"{stem}_report.json").write_text(json.dumps(rep, indent=2, default=str))
    plot(out / f"{stem}_map.png", names, xy, x, edges, d,
         f"{len(selected)} of {n} sites, min distance {d:g} ({label}; exact maximum {best})")
    print(f"\n{n} candidate sites, {len(edges)} conflicting pairs (closer than {d:g})")
    print(f"Selected {len(selected)} sites with {label}; exact maximum is {best} "
          f"({'optimal' if best == len(selected) else f'{best - len(selected)} short'}). "
          f"Conflicts before repair: {raw_conflicts}")
    print("Sites:", ", ".join(selected))
    print(f"Saved {out}/{stem}_sites.csv, _report.json, _map.png")


def fetch(job_dir: pathlib.Path) -> None:
    from qbraid.runtime import QbraidJob

    meta = json.loads((job_dir / "job.json").read_text())
    job = QbraidJob(meta["job_id"])
    status = job.status()
    print(f"Job {meta['job_id']}: {status.name}")
    if status.name != "COMPLETED":
        return
    counts = job.result().data.get_counts()
    with (job_dir / "original.bin").open("rb") as f:
        original = Instance.load(f)
    with (job_dir / "reduced.bin").open("rb") as f:
        flipped = Instance.load(f)
    lifted, final = finish_from_counts(counts, original, flipped, meta["postprocessing"])
    names = meta["names"]
    xy = np.array(meta["xy"])
    edges = [tuple(e) for e in meta["edges"]]

    def summary(sol):
        sizes, confl = [], []
        for b, c in zip(sol.bitstrings.to(torch.int64), sol.counts.tolist()):
            sizes += [int(b.sum())] * int(c)
            confl += [n_conflicts(b, edges)] * int(c)
        valid = [s for s, k in zip(sizes, confl) if k == 0]
        return {"shots": len(sizes), "conflict_free_shots": len(valid),
                "largest_conflict_free": max(valid) if valid else 0,
                "mean_conflicts": round(float(np.mean(confl)), 2)}

    def best_valid(sol):
        bits = sol.bitstrings.to(torch.int64)
        reps = [repair(b, edges) for b in bits]
        return max(reps, key=lambda r: int(r.sum()))

    key = meta.get("device_key", "fresnel-can1")
    label = DEVICE_LABEL[key]
    extra = {"job_id": meta["job_id"], "device": meta["device"], "shots": meta["shots"],
             "preprocessing": meta["preprocessing_log"], "postprocessing": meta["postprocessing"],
             "raw_qpu_samples": summary(lifted), "after_postprocessing": summary(final),
             "cost_credits": getattr(job, "_cost", None)}
    try:
        extra["cost_credits"] = float(job.client.get_job(job.id).get("cost"))
    except Exception:  # noqa: BLE001
        pass
    print("Raw QPU samples:", extra["raw_qpu_samples"])
    print("After post-processing:", extra["after_postprocessing"])
    # Raw-QPU answer too, so the effect of post-processing is visible on the map.
    stem = f"{key}_n{len(names)}_d{meta['min_distance']:g}"
    report(job_dir.parent, stem + "_raw", names, xy, meta["min_distance"], edges,
           best_valid(lifted), extra, f"{label} raw + repair")
    report(job_dir.parent, stem, names, xy, meta["min_distance"], edges,
           best_valid(final), extra, f"{label} + post-processing")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", type=pathlib.Path, help="CSV with site,x,y")
    ap.add_argument("--random", type=int, help="generate N random sites instead of reading a file")
    ap.add_argument("--area", type=float, default=60.0, help="side of the random square map (default 60)")
    ap.add_argument("--min-distance", type=float, help="minimum distance between sites")
    ap.add_argument("--solver", choices=["tabu", "qpu"], default="tabu")
    ap.add_argument("--device", choices=list(DEVICES), default="fresnel-can1",
                    help="qpu path target: FRESNEL_CAN1 QPU or Pasqal's cloud EMU-MPS (80 atoms max)")
    ap.add_argument("--shots", type=int, default=10, help="shots (both targets bill per minute)")
    ap.add_argument("--submit", action="store_true", help="actually submit to the QPU (spends credits)")
    ap.add_argument("--fetch", type=pathlib.Path, help="finish a submitted QPU job from its folder")
    ap.add_argument("--no-preprocessing", action="store_true", help="tabu only")
    ap.add_argument("--no-postprocessing", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results"))
    a = ap.parse_args()

    if a.fetch:
        return fetch(a.fetch)
    if a.min_distance is None:
        sys.exit("--min-distance is required.")
    if a.random:
        names, xy = random_sites(a.random, a.area, a.seed)
    elif a.input:
        names, xy = load_sites(a.input)
    else:
        sys.exit("Give a CSV file or --random N.")
    torch.manual_seed(a.seed)
    n, edges = len(names), conflicts(xy, a.min_distance)
    instance = Instance(build_qubo(n, edges))
    post = not a.no_postprocessing

    if a.solver == "tabu":
        log: dict = {}
        t0 = time.perf_counter()
        sol = pipeline(instance, classical, preprocess=not a.no_preprocessing, postprocess=post, log=log)
        log["seconds"] = round(time.perf_counter() - t0, 2)
        report(a.out, f"tabu_d{a.min_distance:g}", names, xy, a.min_distance, edges,
               sol.bitstrings[0].to(torch.int64), {"pipeline": log}, "tabu")
        return

    # QPU path: preprocess, build, validate; submit only with --submit.
    log = {}
    if solving.classical.trivial_solution_search.solve(instance):
        sys.exit("Trivial instance (no conflicts or all conflicts); no QPU run needed.")
    reduced = preprocess_for_qpu(instance, log)
    print(f"Preprocessing: {log['variables_fixed']} of {n} variables fixed, "
          f"{log['bits_flipped']} bits flipped -> {reduced.size} atoms")
    from qbraid.runtime import QbraidProvider

    device = QbraidProvider().get_device(DEVICES[a.device])
    seq = build_qpu_sequence(reduced, max_atoms=device.profile.num_qubits)
    device.transform(seq)
    label = DEVICE_LABEL[a.device]
    print(f"Validated for {label}: {len(seq.register.qubits)} atoms, {seq.get_duration()} ns")
    if not a.submit:
        print(f"Dry run only. Add --submit to send {a.shots} shots to {label} (billed per minute).")
        return
    job_dir = a.out / ("qpu_job" if a.device == "fresnel-can1" else f"{a.device}_n{n}_job")
    job_dir.mkdir(parents=True, exist_ok=True)
    with (job_dir / "original.bin").open("wb") as f:
        instance.save(f)
    with (job_dir / "reduced.bin").open("wb") as f:
        reduced.save(f)
    job = device.run(seq, shots=a.shots)
    meta = {"job_id": job.id, "device": DEVICES[a.device], "device_key": a.device, "shots": a.shots, "min_distance": a.min_distance,
            "names": names, "xy": xy.tolist(), "edges": edges, "preprocessing_log": log,
            "postprocessing": post}
    (job_dir / "job.json").write_text(json.dumps(meta, indent=2))
    print(f"Submitted {job.id} to {label} ({a.shots} shots). Finish with: python co2_sites.py --fetch {job_dir}")


if __name__ == "__main__":
    main()
