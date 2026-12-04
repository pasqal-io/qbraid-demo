# Pasqal on qBraid: choosing CO₂ injection sites with neutral atoms

An end-to-end demo of Pasqal's neutral-atom stack on [qBraid](https://qbraid.com). It takes a
real-world siting question (where to drill CO₂ injection wells so that no two are closer than a
minimum spacing), turns it into a **maximum independent set** QUBO, and solves it with Pasqal's
[`qubo-solver`](https://github.com/pasqal-io/qubo-solver) on:

- the **local emulator**, free, on CPU;
- **EMU-MPS**, Pasqal's cloud tensor-network emulator;
- **FRESNEL_CAN1**, Pasqal's neutral-atom QPU.

The cloud targets run through qBraid with only a qBraid account; no Pasqal credentials are needed.

## What's inside

| File | Contents |
|---|---|
| `co2_injection_sites.ipynb` | The walkthrough: use case → conflict graph → QUBO → Rydberg blockade → classical baseline → qubo-solver pipeline → free local run → optional cloud and QPU run → results |
| `co2_sites.py` | The functions the notebook uses, also usable as a command-line tool (`python co2_sites.py --help`) |
| `data/co2_candidate_sites.csv` | Illustrative map: 90 candidate sites in a 60 km × 60 km area (`site,x,y` in km) |
| `results/` | Saved outputs of the runs made for this demo (maps, reports, job metadata) |
| `requirements.txt` | Tested package versions |

## Run it on qBraid

1. Install the project from qBraid Explore. That installs this repository and the **Pasqal QUBO**
   environment, which provides the Jupyter kernel **`Python 3 [Pasqal QUBO]`**.
2. Open `co2_injection_sites.ipynb` and select the **Python 3 [Pasqal QUBO]** kernel.
3. Run the cells from the top. Sections 1–7 are free and take a few minutes on CPU.
4. Section 8 submits to EMU-MPS or FRESNEL_CAN1 **only if you set `SUBMIT = True`**. Results are
   fetched later, so you can close the notebook while a job waits in the queue.

Run the notebook from the repository root; it reads `data/` and writes `results/`.

### Cost of the paid steps

Both cloud targets bill per minute of run time, in qBraid credits (1 credit = US$0.01):

| Target | Device ID | Atoms | Price |
|---|---|---|---|
| EMU-MPS | `pasqal:pasqal:sim:emu-mps` | ≤ 80 | 31.8 credits/min |
| FRESNEL_CAN1 | `pasqal:pasqal:qpu:fresnel-can1` | ≤ 100 | 6,358 credits/min |

For reference, a 10-shot FRESNEL_CAN1 test was billed 1,322 credits. Prices can change: check
with `qbraid devices get <device-id>`. Queue times on the QPU can be long.

## Run it elsewhere

Python 3.12. Install CPU-only PyTorch first, which avoids the multi-GB CUDA build, then the rest:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The cloud targets need a qBraid account and API key (`QBRAID_API_KEY`).

## Command line

```bash
python co2_sites.py data/co2_candidate_sites.csv --min-distance 8 --solver tabu
python co2_sites.py --random 82 --min-distance 8 --solver qpu --device emu-mps --shots 100        # dry run: validates, spends nothing
python co2_sites.py --random 82 --min-distance 8 --solver qpu --device emu-mps --shots 100 --submit
python co2_sites.py --fetch results/emu-mps_n82_job
```

`--random N` regenerates the first N sites of the demo map (seed 42), so `--random 82` is a subset
of the 90-site map.

## Honest scope

On this 90-site map an exact integer program finds the optimum (33 sites) in under a second, and
qubo-solver's classical tabu search matches it. The demo shows the **workflow**: how a siting
problem maps natively to Rydberg-atom hardware, and how to run it from free emulation to a real
QPU through one platform. It is not a claim of quantum advantage.
