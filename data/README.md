# Study data

The files cover U.S. combined-cycle generation from January 2022 through September 2026. Hourly stack emissions, fuel heat input, and turbine operation come from EPA CEMS/ECMPS; generator configuration and monthly net generation come from EIA Forms 860 and 923; balancing-authority demand, generation, and solar output come from EIA-930; and ambient weather comes from NOAA surface observations. County status follows EPA's 2015 eight-hour ozone standard, paired with 2023 U.S. Census cartographic boundaries at 1:20 million scale.

Time-of-day comparisons use local standard time (LST). The primary afternoon window is 13:00 ≤ hour < 18:00. Columns ending in `_12_19` use the alternative window. Heat is in million British thermal units (MMBtu), CO₂ mass in metric tonnes, and NOₓ mass in pounds. NOₓ prices use U.S. dollars per **short ton** (2,000 lb). Power is in MW and energy in MWh unless the column gives another scale. Plant and county codes are identifiers. A parent is the ownership group used for inference.

## Fleet, geography and restart timing

| File | Contents and units |
| --- | --- |
| `plant_disposition_203.csv` | Study roster of 203 plants with ownership, generator counts, topology and inclusion status |
| `fig1_all_us_ozone_counties.csv` | County FIPS identifiers, ozone designations, classification and partial-county flags |
| `geo/cb_2023_us_county_20m.zip` | County boundary polygons in geographic coordinates (degrees) |
| `geo/cb_2023_us_state_20m.zip` | State boundary polygons in geographic coordinates (degrees) |
| `fig1_spatial_blocks_ozone.csv` | Block coordinates in degrees, topology, historical spatial-layer cycling counts (33,166 entries, 53,527 ignitions) and afternoon restart shares |
| `fig1_representative_duck_trace.csv` | Hourly plant trace aligned to a solar trough, with demand and solar power (MW), generation (MWh), fuel and emissions |
| `fig1_unit_barcode_trace.csv` | Individual turbine operating states, ignition flags, generation, heat input and NOₓ along the example trace |
| `fig1_solar_regime_migration.parquet` | Entries, restart timing, censoring, risks and hourly rates per active plant-day by solar regime |
| `fig1_diurnal_synchronization.csv` | Quarter, entry period, ozone status and local hour with measured restart counts and NOₓ mass (lb) |

## Steady operation, cooling and load sharing

| File | Contents and units |
| --- | --- |
| `fig2_dualblock_consolidation.csv` | Matched split and consolidated operation by plant and dwell time, including heat-rate (MMBtu/MWh) and NOₓ-rate (lb/MWh) differences and bootstrap draws |
| `fig2_duct_hinge_envelopes.csv` | Steady-model curves indexed by load fraction, turbine commitment and duct firing, with hourly fuel and emissions rates |
| `fig2_partload_holding_penalty.csv` | Hours and median heat, CO₂ and NOₓ rates per MWh by output bin |
| `fig2_steady_bin_density.csv` | Operating hours and MWh in each load-fraction and heat-rate bin |
| `fig3_cooling_memory_curves.csv` | Five-fold cross-validation profiles for isolated one-step startup cooling over 0.75–19.7 h fast and 2.2–158 h slow grids (Note S4; separate 24-h trajectory CV selects 8 h and 36 h) |
| `fig3_empirical_cooling_fe.csv` | Within-block restart contrasts by cooling duration, including excess heat (MMBtu), CO₂ (t) and NOₓ (lb) |
| `fig3_matched_episode_anatomy.csv` | Hourly shutdown and keep-running trajectories for the illustrated matched episodes |
| `fig3_matched_pairs_all.csv` | Pair-level generation difference (MWh), duration (h), load adjustment and fuel and emissions contrasts |
| `fig4_continuous_load_sharing_surface.csv` | Block A and B output (MW) and the corresponding hourly heat, CO₂ and NOₓ rates |
| `fig4_multipath_crossover.csv` | Candidate and selected commitment paths by trough duration, demand (MW), reserve assumption and NOₓ price |
| `fig4_steady_sweep_plant10682.csv` | The 751 load fractions, heat predictions (MMBtu/h) and unfired flags for Plant 10682, block 1 (Fig. 4b) |
| `model_diagnostics_qr.json` | One Gram-preserving thin-QR upper-triangular `R` factor per training period (`checkpoint`) and model head. The Jacobian and residual columns share 95 or 63 rows with unit weights. `original_rows` counts the training rows before compression. `full_projection_inf_norm` is the maximum absolute row sum of the full weighted Jacobian–residual cross-product |

## Forecasts, policy evaluation and supplementary analyses

| File | Contents and units |
| --- | --- |
| `fig5_prospective_benchmark.csv` | Held-out forecast errors and interval coverage by test cohort, season, adaptation and model |
| `fig5_decision_regret.csv` | Shutdown-choice regret in heat, CO₂ and NOₓ units, with quadrant accuracy and sign-error rates |
| `fig5_donor_support_shrinkage.csv` | Donor-owner counts, effective training support, hardware weights and forecast RMSE |
| `fig5_parent_level_adaptation_32.csv` | Owner-level trajectory and hourly RMSE for zero-shot, January and rolling adaptation |
| `fig5_ablation_and_conformal.csv` | Model ablations, task and owner coverage fractions, and interval widths (t CO₂ and lb NOₓ) |
| `screening_by_stratum.json` | Counts of candidate dispatch windows accepted or excluded, by reason, period and operating regime |
| `fig6_same_service_pareto_milp.csv` | Aggregate equal-service dispatch results evaluated over 25-scenario pre-decision forecast load ensembles, including modeled service GWh, changed schedules, stack emissions, and balancing-authority replacement emissions; the `same_plant_internal` boundary selects windows with at least two distinct zero-import commitment paths |
| `fig6_pretrough_policy_map.parquet` | Window-level actions, schedule identifiers, starts, imports (MWh), and policy outcomes over 25-scenario pre-decision forecast load ensembles |
| `fig6_wear_tipping_2d_gt_st.csv` | Counts and shares of wear-active windows (`active_windows`: forced deep-trough departures from Fuel-Min plus discretionary non-Hold schedules) and non-baseline re-dispatch over gas- and steam-turbine start-cost assumptions (USD/start); each `regime_slice` applies an independent 24-h non-overlap screen |
| `fig6_pareto_frontier_dr.csv` | Targeted policy estimates by period, stratum and topology with stack and replacement emissions per entry |
| `fig6_tmle_bootstrap_and_parents.parquet` | Owner summaries, bootstrap draws and policy contrasts for afternoon NOₓ (lb/entry) |
| `owner_inference_inputs.json` | Owner gains (lb NOₓ/entry), topology, counts, pooled intraclass correlations and randomization settings. `nonattainment_exact_permutations` covers exact label assignments, including the disjoint-owner subset. `full_fleet_equal_owner` stores the seeded fleet permutations with equal owner weights. Separate groups cover weighted and owner-by-topology comparisons. |
| `figS1_duct_hinge_profile.csv` | Held-out heat and CO₂ errors over candidate duct-firing and interior load-fraction knots |
| `figS5_ba_marginal_emissions_atlas.csv` | Hourly balancing-authority marginal emissions slopes (t CO₂/MWh and lb NOₓ/MWh), underlying hours and generation |
| `figS6_milp_cross_oracle_regret.parquet` | Shared-menu schedules replayed under four scoring models (`Epigraph MILP` and `Full-Replay MILP` share the exact menu-replay selector), with priced regret (USD/window) and minimum-NOₓ regret (lb/window) |

**Data license.** The curated derived tables use [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). The primary EPA, EIA, NOAA and U.S. Census source archives are in the U.S. federal public domain.
