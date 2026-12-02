# Solar load troughs and combined-cycle dispatch

**Di Zhao and Guo-Zeng Liu**

When solar generation depresses midday demand, a combined-cycle plant can keep its gas turbines running at part load or shut some down and restart them later. This repository links restart timing to afternoon nitrogen oxide (NOₓ) emissions and compares the dispatch choices available to plants with shared and separate steam headers.

Version 1.0.0 includes 36 curated data files (31 analytical tables, three JSON files and two boundary archives), reference physical and statistical operators, and code to reproduce every manuscript table and figure. The authors will add the raw federal telemetry ingestion and cluster-scale model training scripts upon acceptance.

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

For each of eight fitted bases, `data/model_diagnostics_qr.json` stores a Gram-preserving thin-QR upper-triangular $R$ factor of the weighted training matrix. Each factor has 95 or 63 rows with unit weights. The largest row-sum norm of the Jacobian–residual cross-product is 9.76 × 10⁻¹² after QR-factor rounding and 7.21 × 10⁻¹³ on the full matrices before compression. Owner tests enumerate fixed-size label assignments for the nonattainment rosters and replay seeded permutations for the fleet.

## Citation and license

Zhao, Di, and Guo-Zeng Liu (2026). *Solar Load Troughs Align Gas-Turbine Restarts with Afternoon Ozone Windows and Create a Steam-Header Dispatch Divide*. Software, version 1.0.0. [Citation metadata](CITATION.cff)

**Data and software licenses.** The [MIT License](LICENSE) covers the software. The curated derived tables use [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). The primary EPA, EIA, NOAA and U.S. Census source archives are in the U.S. federal public domain.
