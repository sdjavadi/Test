# PKG network metrics (F3) — handoff (2026-11-27)

Design: Claude Doc "PKG Network Metrics (F3) — Design for approval" (https://claude.ai/artifact/5YtrbsYKhoc8RtaKXyEyoU).
Approved direction 2026-11-26: flow layer, corporate families, consensus replacement; roles are phase 2.
Part 1 (Spark local metrics and graph exports, then the GPU job) runs now. Part 2 (publish) is not built yet.

## Decisions taken 2026-11-27
Saeed asked to go with the recommendations so the run could start the same night.
- **F3 does not depend on periodicity.** The signature covers the F3 settings only. The periodicity columns (regular-payment
  share, scheduled payments at risk, cadence check) become a later add-on step with its own marker.
- Open questions decided:
  - GPU job: 16 cores and 170 GB (raised from 120 GB in v1.1).
  - Stress: 30% below the payer's 3-month median, median ≥ 10,000.
  - Community gate:
    - median ARI ≥ 0.8;
    - codelength savings ≥ 0.05 above a rewired copy;
    - node stability ≥ 0.8 for a family's community fields to be used.
  - People are not nodes in the graphs.
  - Consensus replacement: ≥ 5 customers, ≥ 50% of the stopped ones, level within ±20%.
  - Communities are computed on families (master power id).
- Community weights: `months` (months active in the window, shared out over the middle's degree). Weight test on window
  2024-01 (one Infomap run each; gap = savings − savings of the rewired copy):

  | weights | savings | rewired | gap | ARI median | stable share* |
  |---|---|---|---|---|---|
  | months | 0.168 | 0.135 | +0.034 | 0.82 | 0.21 |
  | logusd | 0.174 | 0.147 | +0.027 | 0.82 | 0.21 |
  | both (months × logusd) | 0.526 | 0.747 | −0.22 | 0.75 | 0.23 |

  \*diluted by families with no community edge; measured on linked families from v1.1.
  "both" lets a few heavy edges trap the flow; the rewired copy compresses even better, so its savings come from the
  weights, not from groups.

## Files (`~/repos/pkg/code`)
- `pkg_network_metrics.ipynb` (`NET_VERSION = "net-v1.0"`): Spark, "acc" profile. Saeed adds his three setup cells.
  §1 inputs and plan (prints the shared folder), §2–§3 month loop (local metrics, then the window export), §4 summary.
  - Fresh session each month, markers per month: resumes where it stopped.
  - Since 12:23 the export writes zstd parquet sorted by source, with months-active as tinyint and dollars and weights as
    float. The first full run used the older, uncompressed export. The signature is unchanged, so there is no rebuild.
- `pkg_network_gpu.py` v1.1 + `pkg_network_gpu.sh` (sbatch: `job.gpu`, 1 GPU, `--cpus-per-task=16 --mem=170G
  --time=12:00:00`, log `../log/gpu_net_<job>.log`). Backup of v1.0: `pkg_network_gpu_v1_0.py`.
- `pkg_webhdfs_probe_cell.py` (notebook cell) + `pkg_webhdfs_probe.py` / `.sh`: can the GPU node read HDFS over WebHDFS?
  Not run successfully yet; the first try gave an empty log.
- Shared folder: `/projects/DSI/sa15474/repos/pkg/net_work` (`NET_DIR`; the GPU script also reads `PKG_NET_DIR`).
  Both jobs must print the same path.

## Run order
1. Run the notebook top to bottom. Every month gets `pkg_cust_net_monthly/month=m` and an export `w=m/` (`_EXPORTED`).
   `_EXPORT_FINISHED` is written when all windows are exported.
2. Run `sbatch pkg_network_gpu.sh` at any time. It works through windows in month order, waits for exports, stops at
   `_EXPORT_FINISHED` or the 11.3 h budget. Resubmit to continue: windows with `_GPU_DONE` are skipped, and a half-done
   window is redone.
3. Part 2 publish (to build): read `w=*/out/` and load it into Hive.

Status 2026-11-28: the notebook finished all 34 months (2024-01 → 2026-10). GPU job v1.0 (1595332) was stopped after
the weight test. v1.1 (job 1595638, lpae32na) ran 15:51 → 03:27 and stopped at the time budget after 2026-06; resubmit
for 2026-07 → 2026-10.

## Outputs
- **Hive:** `bdahd01p_dlcdi1_cdi_tm.pkg_cust_net_monthly` (partition `month`). One row per scope customer (TM or
  organisation) per month. Columns:
  - `mdm_id`, `family_id`, `reach2_int`
  - shared counterparties: `shared_cpty_share_{in,out}`, `shared_cpty_amt_share_{in,out}`
  - reciprocity: `recip_share`, `recip_amt_share`
  - counterparty size: `nbr_size_{in,out}`
  - stress: `stressed_in_share`, `stressed_out_share`, `n_stressed_payers`, `exposure2_in`
  - dynamics: `tie_age_mean`, `amt_share_ties_12m`, `turnover_1m`, `turnover_3m`, `amt_share_growing`,
    `amt_share_shrinking`
  - family: `intra_family_amt_share`

  Definitions are in the notebook's §2–§3 markdown. Run `INVALIDATE METADATA` in Impala.
- **QA files** in `../metrics/network/`: `graph_sizes.csv`, `run_log.csv`.
- **GPU results** per window in `net_work/w=<month>/` (not in Hive until part 2):
  - `nodes/`, `fams/`, `hubs/`: map `nid` / `fid` (xxhash64 of the key) back to `C:mdm_id`, `E:ent_l2`, family ids.
  - `out/node_metrics.parquet`: `nid`, `pr_int`, `pr_obs`, `hits_hub`, `hits_auth`, `clustering_int`, `trophic_level`,
    `circulation_hops`.
  - `out/fam_metrics.parquet`: `fid`, `family_id`, `wcc_size`, `core_number`; at quarter ends also `comm`, `uid`,
    `comm_size`, `stability`.
  - `out/communities.parquet`: `uid`, `size`, `event` (continue / split / merge / birth / small / death), `parents`.
  - `out/gate.json`: agreement, savings vs rewired, stable share, workers, timings.
  - `out/_COMM`: present in quarter-end windows only.

## Graph sizes (from the GPU log)
| window | nodes | families | internal | observed | community (family) edges |
|---|---|---|---|---|---|
| 2024-01 (1 month of data) | 5.20M | 2.62M | 316K | 7.75M | 24.8M |
| 2024-02 (2 months) | 6.18M | 2.62M | 444K | 10.2M | 32.5M |

Windows 2024-01 and 2024-02 hold fewer than 3 months: part 2 must flag them (`window_months < 3`).

## GPU job v1.1 (what changed from v1.0 and why)
v1.0 needed about 55 min a window (Infomap ≈ 7 min per trial on 24.8M edges), so ≈ 30 h for 34 windows.
- Communities only at quarter ends (`COMM_EVERY = 3`: 11 windows, 2024-03 … 2026-09), matched to the previous
  community window. Node metrics still run every window (≈ 0.5 min each).
- `MAIN_TRIALS` 3 → 2; the rewired run goes into the parallel pool with the 10 perturbed runs; `MAX_WORKERS = 12`.
  Workers = min(cores, 12, jobs, 0.7 × memory ÷ peak per run). The peak per run is 9.92 GB at 24.8M edges.
- ARI and stable share are measured on linked families only; `communities_2plus` and `in_communities_2plus` are reported.
- `WEIGHT_TEST = False` (done); `DELETE_EDGES_AFTER = True` (edge files removed once a window's results are written).
- Settings: `ENSEMBLE` 10, `DROP` 0.01, `ARI_MIN` 0.8, `SAVINGS_GAP` 0.05, `STAB_MIN` 0.8, `MATCH_J` 0.3,
  `MIN_COMM` 3, `PR_ALPHA` 0.85, `MEM_FRACTION` 0.7. If a run fails for memory, set `MEM_FRACTION = 0.6` and resubmit.

## Results — GPU job v1.1 (job 1595638, 2026-11-27 15:51 → 03:27, 695.9 min)
Stopped at the time budget after 2026-06; resubmitted as job 1598252 (2026-11-28, 76.8 min), which finished 2026-07 → 2026-10.
All 34 windows are done; 11 community windows, every one `weak`.

| quarter | communities (2+) | ARI median | savings | rewired | gap | stable share | F0 |
|---|---|---|---|---|---|---|---|
| 2024-03 | 42,119 | 0.803 | 0.157 | 0.126 | 0.031 | 0.820 | 0.112 |
| 2024-06 | 42,288 | 0.815 | 0.157 | 0.126 | 0.031 | 0.826 | 0.109 |
| 2024-09 | 42,789 | 0.815 | 0.156 | 0.128 | 0.028 | 0.822 | 0.109 |
| 2024-12 | 43,280 | 0.810 | 0.157 | 0.126 | 0.031 | 0.823 | 0.110 |
| 2025-03 | 43,818 | 0.808 | 0.156 | 0.128 | 0.027 | 0.827 | 0.111 |
| 2025-06 | 42,741 | 0.820 | 0.155 | 0.127 | 0.028 | 0.824 | 0.112 |
| 2025-09 | 43,735 | 0.833 | 0.154 | 0.130 | 0.024 | 0.825 | 0.112 |
| 2025-12 | 44,369 | 0.811 | 0.155 | 0.130 | 0.025 | 0.819 | 0.114 |
| 2026-03 | 45,238 | 0.827 | 0.156 | 0.132 | 0.024 | 0.823 | 0.115 |
| 2026-06 | 48,420 | 0.826 | 0.158 | 0.132 | 0.026 | 0.827 | 0.116 |
| 2026-09 | 48,998 | 0.825 | 0.165 | 0.132 | 0.033 | 0.824 | 0.120 |

- **Communities are stable but weak.**
  - Every quarter passes on reproducibility: ARI 0.80–0.83 on linked families, and 82% of families in 2+ communities are
    stable.
  - Every quarter fails the savings gap: 0.024–0.031 against 0.05. A degree-preserving rewired copy with shuffled
    weights already reaches 0.126–0.132.
  - About 1.8M of the 2.6M families end up "small" (under 3 families, including families with no community edge).
  - Infomap finds the same partition every time, but most of the compression comes from degrees and heavy pairs, not
    from groups.
  - The gap narrows slowly over time.
  - Quarter windows took 66–71 min each.
- **Trophic incoherence F0** is about 0.11 throughout: a fairly hierarchical flow. It edges up from 0.109 (2024) to 0.116
  (2026-06), across the same period as the pinned 2026 payment-table break. Windows 2024-01 and 2024-02 hold fewer than
  3 months, so their 0.124 and 0.117 are not comparable.
- **Decision pending (Saeed):** whether community fields are published, and how they may be used, given the gate result.

## Notebook settings (signature)
`WINDOW_MONTHS` 3, `HUB_MULT` 500 (customer hub = on-us degree ≥ 500 × median, or `is_pnc_own`), `ENT_HUB_DEG` 10,000
or `hub_tier` 3, `PROJ_CAP` 100 (middle families), `REACH_MID_MAX` 200, `STRESS_DROP` 0.30, `STRESS_MIN_BASE` 10,000,
`GROW` 0.20, `STATE_GAP` 3, `KEEP_STATES` 2, `KEEP_EC` 4.
Inputs: `pkg_edge_monthly` partitions with `_PKG_BUILD`, `pkg_cust_dim_v5` (`master_pwr_id`), `pkg_cpty_entity_map_v5`
(lowest `ent_l2` per `cpty_id`), `pkg_cpty_entity_dim_v5` (`name_class`), `pkg_cpty_metrics_monthly_v5` (`hub_tier`, latest
month ≤ m). Intra-family edges are left out of exposure, reciprocity, reach and all three graphs.

## Lessons
- **Disk:** the first export filled 50 GB in the shared folder (`com_edges` ≈ 1 GB per window). Fixes:
  - zstd compression and sorted, smaller types in the export;
  - the GPU job deletes edge files once a window is done;
  - for the run already exported: `for w in w=*; do [ -f "$w/_GPU_DONE" ] && rm -rf "$w/int_edges" "$w/obs_edges"
    "$w/com_edges"; done`.

  The longer-term option is to keep exports on HDFS if the WebHDFS probe works.
- **Slurm:** without `--cpus-per-task` a job gets 1 core. The partition allows up to 12 h; node RAM is about 187 GB.

## Part 2 publish (`pkg_network_publish.ipynb`, `PUB_VERSION = "net-pub-v1.0"`, built 2026-11-28)
Saeed chose option B (2026-11-28): publish community fields **labelled by quality** (`ok` / `weak` / `unstable`); weak
communities are not used in features until a lift test shows value. Tested end to end on synthetic data (7 windows,
3 community windows, a planted replacement found; flow totals reconcile to the pair table to the cent).
- Reads only finished windows (`_GPU_DONE`), stages each window's GPU folders to HDFS, publishes, marker
  `_NET_PUB` (signature) per window: rerun picks up new windows. Pair rows from `pkg_cust_pair_month_v5` (self and
  intra-family out).
- `pkg_cust_net_snapshot`: percentiles among customers (`pr_int_pct`, `pr_obs_pct`, `hits_*_pct`), isolation per view,
  hub flag and reason, `trophic_level`, `circulation_hops`, `backbone_amt_share`, `n_backbone_ties`, `*_chg` vs the window
  a month earlier, community fields from the latest quarter window ≤ month (`community_uid` only when stability ≥ 0.8,
  `community_internal_share`, `n_communities_touched`, `community_switch`, `community_quality`, `community_gap`).
- `pkg_cpty_net_snapshot`: entities with ≥ 2 scope customers + entity hubs; PNC-slice PageRank percentile, trophic level,
  community spread (main uid / share, entropy, bridge = ≥ 3 communities with ≥ 10%), `stressed_payer` / `stressed_payee`.
- `pkg_net_community` (quarter windows): members, TM count, top NAICS2 and state, stability, event / parents, window
  flows, net position, internal circulation share, gate.
- `pkg_net_flow` (each month from the first community window): block × block dollars, payments, pairs. Blocks:
  community uid (stable members; entities placed when ≥ 50% of their dollars sit in one community), `infra:` PNC own /
  processors and servicers / other named large accounts / banks / hub customers / hub entities, `customers: no
  community` / `outside scope`, `outside: people` / `other`. On-us counted once (payer side). Government block from the
  design not built: no government flag in the data.
- `pkg_net_backbone`: disparity-filter ties (α 0.05, either end), quarter windows only (`BACKBONE_TIES`); per-customer
  shares every window. On-us ties appear once from each customer's side.
- `pkg_net_replacement_consensus`: one pass over all months, people out; stop = paid in m − 1 and ≥ 4 of 6 months
  before, silent m and m + 1; start = no payment in 12 months (from month 7 of data); accepted at ≥ 5 customers,
  ≥ 50% of X's stopped customers, median level ratio within 0.8–1.2; `same_name_key`, `same_bank` (fi_dom). Cadence
  match from the design dropped (independent of periodicity). Not yet in reference data (separate approval).
- `pkg_net_dictionary`; QA `community_gate.csv`, `job_resources.csv`, `publish_log.csv`; flow atlas
  `../metrics/network/atlas/flow_atlas_<month>.html` (corridor Sankey, net position, trophic level by NAICS2, corridor
  change vs 3 and 12 months, F0 and gate over time). Net position uses blue = receiver, red = payer (diverging pair).
- **Atlas fix (2026-11-30).** The first atlas compared corridors by community id, and each month used its own
  communities, so a community born since the earlier month looked like it grew from nothing (log2 up to ~20, nearly
  all blue). Corridor change now cuts both months with the blocks of the latest window (`fixed_blocks`: communities of
  the latest community window, hubs of the latest month), with a $1M floor and colours clipped at ±3. Also: Sankey keeps
  the largest 40 corridors (title gives their dollar share) with links coloured by payer; communities named by main
  sector, state and size; net position in $B; NAICS names on the trophic chart. Cell 14 only; rerun skips published windows.
- Cluster time per window not measured yet.

## Publish run results (2026-11-28, `pkg_network_publish.ipynb`)
- **Snapshot:** 3,046,266 scope customers in every window. Every scope customer gets a row; customers with no edge
  have NULL metrics.
  - 2024-08 to 2024-10 have one extra row: probably a non-scope hub customer. To check.
  - Entities: 2.15M (2024-01) → 3.7M–4.2M.
  - Community fields: 0% before 2024-03, 28–30% after.
- **Latest window 2026-09:**
  - isolated: 87.3% internal, 64.4% observed, 61.7% community graph; hubs 0.1%;
  - trophic level p10 / p50 / p90: 3.55 / 3.95 / 4.39 (customers sit far down the chain of payments);
  - circulation hops p90 0.08 (money leaves PNC almost at once);
  - backbone share p50 0.54;
  - community internal share p50 0.30;
  - community stability p10 0.65, p50 0.97.
- **Consensus replacement:** 6,317 accepted, built in 3.2 min. Per month: 201–334, 6.8K–43.6K customers moved;
  same_name_key 23–40%, same_bank 35–53%.
  - **The largest are real corporate events or biller id changes:**
    - Comcast Corp7336 → Comcast-Xfinity (31.9K moved);
    - Clover App Mrkt → Clover App;
    - FirstEnergy Opco → FirstEnergy;
    - Discover → Discover Cap One;
    - NSM DBA Mr.Cooper → Rocket Mortgage;
    - Dominion Energy Ohio → Enbridge Gas Ohio;
    - American General → Corebridge;
    - Safeco → Liberty Mutual;
    - Cardmember Serv → U.S. Bank;
    - BK of Amer Visa / MC → Bank of America;
    - DTE, Duke, Planet Fitness, the Ohio tax ids, KY Dept of Revenue → KYGOV.
  - **Points to check:**
    - one large row has no names on either side (2025-10, in, 13.1K stopped);
    - the same pair repeats over consecutive months while customers migrate (Planet Fitness 2025-05 to 2025-08,
      Comcast, FirstEnergy, Discover, BofA);
    - WEX Inc → WEX Inc misses `same_name_key` (the first word has fewer than 4 letters).
  - **Approved 2026-11-29 for the next full rebuild:** move consensus replacement into reference data, so
    `pkg_cpty_replacement_v5` holds both name-match and consensus replacements, and counterparty metrics, customer
    metrics, periodicity and F3 use it in one pass (no one-round lag). It needs only customer × entity activity by month
    (edges + entity map); the same-bank check reads `pkg_fi_routing_v5` / the counterparty dim in place of
    counterparty-metrics `fi_dom`. Fix the points above (blank names, repeats, short first words) in the same change.

## Community probe (2026-12-01, `pkg_community_probe.ipynb`, window 2026-09, read only)
- **Size:** 36,358 communities, 1.14M customers; p50 16, p90 47, p99 208 customers. One giant, `2024-03:21`: 84,663
  customers in 36,361 families (7.4% of members, 14× the second), present in all 11 quarters (73K → 85K), stability
  0.91–0.94. It holds 25.9% of the absolute net position of all communities.
- **The giant is the dense core, not a trading group:** NAICS and states mixed (no sector above 12%, 17% missing; OH
  14%, PA 12%); 49% of its families pay another giant family on-us; the top 300 shared outside entities reach 76% of
  its families, but the most shared are tier-3 hubs (IRS, Amex, Chase card, Amazon, Verizon) with only 2–17% of their
  customers inside it; non-hub ones (Uber, FedEx) touch about 5% each. Top 10 families carry 45% of gross dollars;
  the largest are PNC own (National City Bank, F B Leopold) and processors (Global Payments, Legacy Personnel,
  Dayforce, ADP TotalSource). 475 PNC own customers and 523 with a name group sit in it.
- **Its −56B net is bookkeeping:** members against everyone outside the giant are balanced (out 1,028B, in 1,027B,
  net −0.6B). The flow table moves PNC own, processors, hub customers and unstable families to infra / no-community
  blocks and places non-hub entities in a community by dollar share, which produces the −56B.
- **`2026-09:23982` (7 customers, −11.9B) is Paycom:** Paycom Client Trust (processors and servicers, hub customer;
  27B out to 1.34M payees, 28B in) + Paycom Payroll + 5 small customers linked to it. Its largest payee and payer is
  Paycom Client Trust's own outside account (11.5B / 11.3B); IRS 3.7B. Members' own net +0.95B; the −11.9B comes from
  Paycom's non-hub outside accounts being placed in the community.
- **Proposed, not approved:** (1) leave infra customers (PNC own, name groups, hub customers) out of the community
  graph at the next GPU run; (2) flag oversized communities (e.g. "core") and keep them out of features; (3) net
  position from members' totals, or drop it from the atlas; (4) place an entity in a community only with ≥ 3 member
  customers; (5) optional: hierarchical Infomap to split the core.

## Pinned (unchanged)
Deposit reconciliation items, contagion items, checks and cash, the 2026 payment-table break, month-to-month bank
alternators. Later: Impala `INVALIDATE METADATA` for the geo tables; fair-lending view before geography-routed use; move
the apps to `_v5`; next-state model.
