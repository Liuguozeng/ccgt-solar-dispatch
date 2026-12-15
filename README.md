# Solar load troughs and combined-cycle dispatch

**Di Zhao and Guo-Zeng Liu**

When solar generation depresses midday demand, a combined-cycle plant can keep its gas turbines running at part load or shut some down and restart them later. This repository links restart timing to afternoon nitrogen oxides (NOₓ) emissions and compares the dispatch choices available to plants with shared and separate steam headers.

Version 1.0.1 includes 36 curated data files (31 analytical tables, three JSON files and two boundary archives), reference physical and statistical operators, and code to reproduce all 12 manuscript and supplementary tables and all 12 data figures. The authors will add the raw federal telemetry ingestion and cluster-scale model training scripts upon acceptance.

## Reproduce the study

From the repository root, install the package in a Python 3.10 or later environment.

```sh
pip install -e .
python scripts/reproduce_all.py --tables-only
python scripts/reproduce_all.py --render-figures
```

The default run writes Tables 1, 2, 3a, 3b, and S1–S7 (including S5b) to `output/tables/` (the warm-season owner-level rows summarized at the bottom of manuscript Table 3b are exported in the `Owner inference` panel of `table_S7.csv`). The figure option also produces all 12 data figures (Figs. 1–6 and Figs. S1–S6) in PDF, SVG and 450-dpi PNG under `output/figures/`. The graphical abstract is a standalone vector schematic. Use `--data-dir` and `--out-dir` to select other locations. For the manuscript typography, install Times New Roman. The figures use a serif fallback when it is unavailable.

## Data and methods

Hourly U.S. EPA emissions records and EIA generator and balancing-authority data span January 2022 through September 2026, paired with NOAA surface weather, EPA ozone designations, and U.S. Census boundaries across the contiguous United States. The primary afternoon window covers 13:00 through 17:59 local standard time, and system-level net NOₓ combines stack emissions with modeled replacement generation.

The [data dictionary](data/README.md) identifies the empirical tables, model outputs, physical units and geographic archives. The package runs offline with these files.

| Location | Contents |
| --- | --- |
| `src/ccgt_dispatch/equiv_grey_net.py` | Steady heat-input curves, thermal memory, symmetry and weighted projection |
| `src/ccgt_dispatch/dispatch.py` | Candidate schedule selection, price objectives and replacement-energy accounting |
| `src/ccgt_dispatch/tmle_inference.py` | Bounded targeted estimation and owner-level permutation inference |
| `src/ccgt_dispatch/io.py`, `tables.py` | Data readers and calculations for the twelve summary tables |
| `src/ccgt_dispatch/figures/` | Main and supplementary data figures and map rendering |
| `tests/` | Physical examples, owner-inference calculations and comparisons with published table values |

## Numerical verification

```sh
pip install -e ".[test]"
pytest
```

The tests use the eight archived thin-QR factors in `data/model_diagnostics_qr.json` to verify weighted orthogonality of the fitted residual bases.

## Citation and license

Zhao, Di, and Guo-Zeng Liu (2026). *Solar Load Troughs Align Gas-Turbine Restarts with Afternoon Ozone Windows and Create a Steam-Header Dispatch Divide*. Software, version 1.0.1. [Citation metadata](CITATION.cff)

**Data and software licenses.** The [MIT License](LICENSE) covers the software. The curated derived tables use [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). The primary EPA, EIA, NOAA and U.S. Census source archives are in the U.S. federal public domain.
