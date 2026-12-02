# Solar load troughs and combined-cycle dispatch

**Di Zhao and Guo-Zeng Liu**

When solar generation depresses midday demand, a combined-cycle plant can keep its gas turbines running at part load or shut some down and restart them later. This repository links restart timing to afternoon nitrogen oxide (NOₓ) emissions and compares the dispatch choices available to plants with shared and separate steam headers.

## Reproduce the study

From the repository root, install the package in a Python 3.10 or later environment.

```sh
pip install -e .
python scripts/reproduce_all.py --tables-only
python scripts/reproduce_all.py --render-figures
```

The default run writes Tables 1, 2, 3a, 3b and S1–S7 to `output/tables/`. The figure option also produces six main figures, six supplementary figures and the graphical abstract in PDF, SVG and 450-dpi PNG under `output/figures/`. Use `--data-dir` and `--out-dir` to select other locations. For the manuscript typography, install Times New Roman. The figures use a serif fallback when it is unavailable.

## Data and methods

Hourly U.S. EPA emissions records and EIA generator and balancing-authority data cover January 2022 through September 2026. Weather observations enter the operating comparisons. EPA ozone designations and Census boundaries locate plants within the contiguous United States. The primary afternoon window covers 13:00 through 17:59 local standard time. In system-level comparisons, net NOₓ combines stack emissions with modeled replacement generation.

The [data dictionary](data/README.md) identifies the empirical tables, model outputs, physical units and geographic archives. The package runs offline with these files.

| Location | Contents |
| --- | --- |
| `src/ccgt_dispatch/equiv_grey_net.py` | Steady heat-input curves, thermal memory, symmetry and weighted projection |
| `src/ccgt_dispatch/dispatch.py` | Candidate schedule selection, price objectives and replacement-energy accounting |
| `src/ccgt_dispatch/tmle_inference.py` | Bounded targeted estimation and owner-level permutation inference |
| `src/ccgt_dispatch/io.py`, `tables.py` | Data readers and calculations for the eleven tables |
| `src/ccgt_dispatch/figures/` | Main and supplementary figures, graphical abstract and map rendering |
| `tests/` | Physical examples, owner-inference calculations and comparisons with published table values |

## Numerical verification

```sh
pip install -e ".[test]"
pytest
```

The replication command prints the largest row-sum norm of the weighted Jacobian–residual product across eight fitted bases. The archived matrices yield a maximum of 9.76 × 10⁻¹², below the 10⁻¹¹ orthogonality bound checked in the test suite. Owner tests enumerate fixed-size label assignments for the smaller rosters and replay the seeded permutations for the fleet.

## Citation and license

Zhao, Di, and Guo-Zeng Liu (2026). *Solar Load Troughs Align Gas-Turbine Restarts with Afternoon Ozone Windows and Create a Steam-Header Dispatch Divide*. Software, version 1.0.0. [Citation metadata](CITATION.cff)

The software is distributed under the [MIT License](LICENSE).
