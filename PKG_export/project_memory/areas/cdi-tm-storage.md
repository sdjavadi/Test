---
name: cdi-tm-storage
description: cdi_tm HDFS quota, replication, clean-up notebooks, YARN ACC limits (4g + 1g) and kill symptoms, RESOURCE_PROFILE "acc", run lessons, GPU server via sbatch
sources: [cowork, chat]
aliases: [storage, HDFS quota, quota, replication, disk space, DSQuotaExceededException, ACC limits, YARN resources]
---

Saved at Saeed's request (2026-11-10): storage limits and findings from the periodicity v1.1 run failures.

## Quota
- [stated] asked to remember: the bdahd01p_dlcdi1_cdi_tm database folder (/bdpp/bda/01/str/pub/dlgcdi01pii/bdahd01p_dlcdi1_cdi_tm) has an HDFS space quota of 9.9 TB, counted as file size × replication; cluster default replication is 3, so it holds only ~3.3 TB of data
- [stated] asked to remember: the quota is shared by every table in cdi_tm; on 2026-11-10 it was full (9.88 of 9.90 TB), 9.58 TB of it Saeed's own folders (user pk36814), others small (pl43379 0.20 TB, xabdhp01 0.07 TB)
- [stated] asked to remember: a full quota shows up as org.apache.hadoop.hdfs.protocol.DSQuotaExceededException ("The DiskSpace quota of … is exceeded") on the next large write; deletes through the Hadoop API (FileSystem.delete) skip the trash and free quota at once
- [stated] asked to remember: largest folders on 2026-11-10 (TB counted, 3 copies): pkg_cust_reg_stream 1.26, _state_pkg_cust_reg 1.24, pkg_cust_churn_state_v4 1.16 (mostly the old v4.0 periodicity state kind=reg, ~0.1 expected), _work_pkg_cust_reg 0.73, pkg_cpty_metrics_monthly 0.48, pkg_edge_daily 0.43, pkg_edge_monthly 0.33, _pkg_cpty_metrics_state 0.31, _tmp_pkg_cpty_explore 0.30, pkg_cust_pair_month_v4 0.28, pkg_cust_pair_month_v3 0.26, pkg_cust_metrics_monthly_v4 0.25, pkg_cust_pair_month (v2) 0.25
- [stated] asked to remember: periodicity per month is ~12 GB of stream table plus ~37 GB of stream state per kept month (2 kept) plus a ~66 GB work checkpoint while a month builds (before copies)

- [stated] asked to remember: confirmed 2026-11-10: /bdpp/bda (above the database folder) has 8 HDFS snapshots (latest named distcp-1549793779-31-old, i.e. DistCp replication / backup); they keep deleted files and old replicas counting against the quota — the database folder counted 3,055 GB of data vs 1,740 GB in current files; deletes and the 3 → 2 copies change (1.95 + 1.64 TB) freed only ~0.8 TB at first (used 9.88 → 9.10 TB); once the snapshots rotate or are released, used should fall to roughly 3.5–4 TB; only the platform team can release them or exclude scratch folders
- [stated] asked to remember: while those snapshots exist, every build that writes and then deletes state or work files (periodicity ~0.2 TB per month at 2 copies, customer-metrics churn state) keeps counting the deleted files; scratch outside /bdpp/bda (e.g. a user or team scratch area with its own quota) avoids it

## Decisions and tools
- [stated] Going with 2 copies per file (not 3) for PKG data in cdi_tm (2026-11-10)
- [stated] asked to remember: pkg_storage_inventory.ipynb (read-only: quota, every folder with size / owner / table / purpose, §2b look-inside + snapshot check, CSV) and pkg_storage_cleanup.ipynb (dry run by default; deletes the agreed folder list, drops listed tables, sets the replication of all files Saeed owns to TARGET_REPLICATION = 2, skipping files changed in the last 30 min); rerun its §4 after builds, since new files get the cluster default of 3 unless the writing notebook sets dfs.replication
- [stated] asked to remember: agreed clean-up list (2026-11-10): _work_pkg_cust_reg, _state_pkg_cust_reg month=2025-07 and 2025-09, _tmp_pkg_cpty_explore, _pkg_cpty_metrics_state and _tmp_pkg_cpty_metrics for old signatures 313742575a and b11811d8b2 (current c6405f6803 kept), _tmp_pkg_cust_metrics_v3, pkg_cust_churn_state (v2), pkg_cust_churn_state_v3, pkg_cust_churn_state_v4/kind=reg, _tmp_pkg_regularity, _tmp_pkg_stop_spike, _tmp_pkg_cpty_map_v2, _tmp_pkg_fi_canonical
- [stated] asked to remember: still Saeed's call (not dropped): pkg_cust_pair_month (v2) and pkg_cust_pair_month_v3 (~0.25 TB each; check whether fraud / the Streamlit app / the attrition counterparty-features notebook read them), pkg_cust_fi_month (v3), pkg_cust_metrics_monthly v2 (Streamlit app reads it), his own tmp_risk_baselined and vector_* tables from Feb 2026

## Cluster run lessons (periodicity v1.1, 2026-11-10)
- [stated] asked to remember: periodicity v1.1 built 2024-01 → 2025-08, then failed three times at 2025-09 on the same step (writing the stream work checkpoint): twice "YARN application … killed by user yarn" (16g + 4g / 4-core and 8g + 3g / 2-core executors, business hours) and once DSQuotaExceededException (4g + 1g / 1-core); the quota explains the third, the two YARN kills are unconfirmed (possibly the same full quota, or a policy on over-ACC jobs in business hours)
- [stated] asked to remember: the periodicity notebook now has RESOURCE_PROFILE ("acc" 4g + 1g 1 core, "standard" 8g + 3g 2 cores, "fast" 16g + 4g 4 cores), HDFS_REPLICATION = 2, a live progress panel (months done, min per month, time left, current step, Spark tasks of the running stage, refreshed every 30 s) and pkg_cust_periodicity_runlog.csv; none of these, nor SHUFFLE_PARTITIONS / PER_PARTITIONS / KEEP_STATES / LAST_MONTH / QA_MONTHS, is in the signature, so changing them keeps finished months
- [stated] asked to remember: memory, cores and executors are fixed when the Spark session is created — if another cell or notebook created the session first in the kernel, its values win (restart the kernel); runtime SQL settings set later in a notebook override earlier ones

## Update 2026-11-15
- [stated] Storage is no longer a limit for PKG builds (inventory showed 4.03 of 9.90 TB used, 5.87 TB free, replication ~2)

## YARN / ACC resource limits (rebuild v5 pass, 2026-11-17/18)
- [stated] asked to remember: the cluster's ACC limits are executor memory 4g, executor memoryOverhead 1g, driver 4g, YARN app master 4g + 1g, maxExecutors 512; jobs over them have been killed by YARN (periodicity 2026-11-10; reference data and cpty metrics 2026-11-17/18)
- [stated] asked to remember: how a kill looks in the notebook: many "Lost executor … Executor Process Lost" in the same second, "Still have N requests outstanding when connection from <app master> is closed" / SocketException Connection reset, then "Job cancelled because SparkContext was shut down" (YarnClientSchedulerBackend MonitorThread); a single task failing 4 times with ExecutorLostFailure can be the same cause, not data skew. YARN gave no reason in the notebook output, so over-ACC is the likely cause, not a confirmed one
- [stated] asked to remember: reference data (4g + 2g overhead) and cpty metrics / customer metrics (8g + 3g, 2 cores) were over the limits; on 2026-11-18 all three got the periodicity-style RESOURCE_PROFILE setting, default "acc" (4g + 1g, 1 core, driver 4g, app master 4g + 1g, 512 executors; same 4g per task), "standard" (8g + 3g, 2 cores) kept for nights / weekends only. Reference data §5b ran in 5.6 min on "acc" with identical results (419,463 replacements)
- [stated] asked to remember: the cluster was slow on 2026-11-18 (reference data §4 step took 54.5 min vs 27.6 min for the whole notebook on 11-17); reference data §5b + §6 can now rerun alone in a new kernel (Settings, Setup, §0, §5b, §6; first names saved at _pkg_reference_first_names_v5, canonical banks read from the published tables), so a full rerun is not needed to rebuild the replacement table

## GPU server (2026-11-26)
- [stated] Has GPU access by submitting Slurm batch jobs (`sbatch sbatch_gpu_runner.sh` from ~/repos/pkg/code on the notebook host; partition job.gpu, conda env gpu-default_clone, output = job log in ../log); his runner requests 1 GPU, 60G memory; can pip-install Python libraries there; RAPIDS/cuGraph available
