# Recovering particle identities across gaps in turbulent trajectories

This repository accompanies the research manuscript *Recovering particle identities across gaps in turbulent trajectories by learning permutation-cycle corrections*. It contains the frozen inference code, fitted model parameters, derived numerical trajectories and source data for the reported figures and tables. The method combines a temporal graph that reads continuously visible neighbors with motion models and a second graph that scores competing identity exchanges. The final decoder selects compatible exchanges to produce a complete one-to-one assignment.

## Download the complete frozen package

Download the source archive from the version linked in this repository's releases and extract it. The numbered `.zip.part*` files together contain the complete runnable package. From the extracted directory, join and check them, then unpack the result.

```sh
cat turbulent-trajectory-reconnection-v1.0.0.zip.part* > turbulent-trajectory-reconnection-v1.0.0.zip
shasum -a 256 -c SHA256SUMS.txt
unzip turbulent-trajectory-reconnection-v1.0.0.zip
```

The inner archive includes the frozen weights, tracer arrays, paired assignments and numerical results. The repository also provides core source files for reading online.

## Reproduce the reported comparisons

Run from the extracted archive root. The reference environment is Python 3.9.6 on arm64 macOS. Use Python 3.9–3.11 with wheels matching your platform. The reported checks are CPU-only.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B manuscript_cycle/reproduction_manifest.py
python -B -c 'from verify_targeted_cycle import RUN, verify; print(verify(RUN)["count_rows_recomputed"])'
python -B manuscript_cycle/confirmation_check.py
python -B manuscript_cycle/confirmation_sensitivity.py --check
```

The integrity check hashes 398 files for eight cases. The numerical audit recomputes 5,856 paired, 1,536 matched-edit and 352 method-total rows. The two follow-up MHD checks each verify 24 paired strata. All use the arrays bundled here. See [Reproduction guide](REPRODUCING.md) for full inference replay and figure generation.

## Contents

| Path | Contents |
| --- | --- |
| `anchor_graph.py`, `cycle_temporal.py`, `expanded_ring_proposals.py`, `expanded_rank_model.py` | Bidirectional neighbor graph, reference-relative trajectory features, exchange proposals and exchange scorer |
| `targeted_cycle_study.py`, `strong_cycle.py`, `targeted_holdouts.json` | Frozen evaluation, compatible-cycle decoder and reserved cases |
| `data/*.npz`, `data/*.verify.json` | Derived tracer arrays and paired provenance records identifying each source, integration procedure and checksum |
| `runs/targeted-ring-risk/` | Canonical eight-case outputs and counts, held-out inputs and locked evaluation specifications |
| `runs/expanded-cycle-risk/`, other `runs/` entries | Frozen fitted weights, calibration evidence and supporting historical outputs |
| `manuscript_cycle/confirmation/` | Frozen predictions and separate scoring truth for two further public MHD members |
| `manuscript_cycle/*.csv` and companion Python scripts | Candidate and scoring controls, increment diagnostics, figure-reproduction code and supporting data |
| [Data provenance and attribution](DATA_SOURCES.md) | Raw archive access routes, attribution and license notices |

The original eight-case experiment froze the expected-gain and risk rules before scoring. The paper selected expected gain for accuracy after comparing those eight results. It then evaluated this unchanged rule on two additional MHD members under a separate recorded protocol at `manuscript_cycle/confirmation_plan.md` in the archive. These files support the frozen calculations and results. Rebuilding all fitted weights also requires the historical development inputs described in the reproduction guide.

## Cite

Reference the title above and the version or commit used. Cite the upstream dataset separately when reusing derived shear or MHD tracer coordinates. [Data provenance and attribution](DATA_SOURCES.md)
