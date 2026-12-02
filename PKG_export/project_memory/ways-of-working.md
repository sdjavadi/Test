---
name: ways-of-working
description: How Saeed wants PKG work approached — collaboration rhythm, code standards, and documentation conventions
sources: [backfill, chat]
aliases: []
---

## Collaboration rhythm

- [stated] Discuss design before coding on complex architectural questions; produce code directly for implementation tasks
- [stated] Iterative, screenshot-driven development: Saeed runs notebooks, shares output images, and asks for diagnosis; Claude diagnoses, fixes, and builds the next version
- [stated] Notebooks should save charts/figures to disk rather than display them inline; numbers and tables stay inline so Saeed can share them
- [stated] Saeed wants recommendations and opinions, not passive implementation
- [stated] Prefers direct synthesis — "what are the findings in simple terms" plus explicit next-step prioritization
- [stated] While prototyping (not a deliverable product), don't get too involved in details and edge cases — pin them as open items and he'll revisit them when things get serious
- [stated] Expects table and column names to come from prior chats and project memory, not guesses
- [stated] Doesn't want to get stuck in rounds of rerunning notebooks to fix things; when a deliverable is due, delivering it beats incremental accuracy gains or small fixes
- [stated] Scope discipline (2026-10-29, after repeated loops across chats): build only what was agreed; anything new or extra (a new table, column, check, feature) must be proposed and approved before it goes into a notebook — marginal additions have repeatedly broken code and caused long fix loops
- [stated] Prefer tidying/reusing previous notebooks over creating new versions; read previous notebooks and project files first, or ask him to upload them when unsure which one is current
- [stated] asked (2026-11-14): whenever he updates metrics, rearranges tables or makes slimmer versions of notebooks, remind him of the open questions pinned in [[pkg-open-problems]] (deposit flow reconciliation and earlier items)
- [stated] Doesn't want to fall into payments / data-quality rabbit holes (2026-11-14): the deposit reconciliation was only to see how much cash data helps and where the missing pieces are; pin data-quality questions instead of chasing them
- [stated] Read previous chats and project memory for answers before asking him questions (2026-11-14)
- [stated] He sends screenshots of every notebook run he finishes; no screenshot means he hasn't run that version yet (2026-11-15)

## Code and analysis standards

- [stated] Fail-fast guards and QA diagnostics are baked into all production modules
- [stated] Production-quality PySpark and sklearn, with design decisions encoded in comments
- [stated] Row limits on SQL queries are acceptable during prototyping
- [stated] Observed vs. inferred data is always kept separate and reported with dual coverage (node count and dollar volume)
- [stated] Impala access in Python goes through the in-house `dbi` module: `dbi.db_get_query(sql, dsn="DSN=bdpimp04-impala;", pool="root.CIB-AMG_Impala", conn_options={"SocketTimeout": 0})` returns a pandas DataFrame; connection and authentication are handled by it
- [stated] Cannot write tables through Impala (read-only there); tables are created from Spark
- [stated] Team convention for creating tables is SQL run by Spark, but the SQL conversion is the very last step: one giant SQL file containing everything, not hybrid notebooks; until then notebooks stay PySpark (decided 2026-10-29)
- [stated] The Streamlit app environment has scikit-learn available (Impala access, no Spark)
- [stated] Cannot run Impala in his notebook environment: notebooks must access databases through Spark
- [stated] Table design (2026-11-10): keep deposit / balance data from any source in separate deposit tables, apart from TM data, for simplicity and consistency
- [stated] Doesn't like having many tables; wants to revisit how PKG data is stored once all needed source tables are found (2026-11-10)
- [stated] Ablation ladder: three graph versions — V0 raw, P99, P99_9, P99_99 — using union of degree and strength percentile criteria; ablation node lists are reused verbatim across modules

- [stated] Chart rule of thumb (2026-11-12): time series of inflow / outflow are shown as positive and negative bar charts (green in, red out); deposits use bars for the monthly balance and lines for the other measures
- [stated] Graph nodes (2026-11-12): always keep PNC customer accounts separate from external (outside) accounts — never one node for both; consolidating outside accounts together is fine, and PNC customers may optionally be consolidated through master power id, but not all together, so clicking a node tells whether it is PNC or external and opens the matching page

## Notebook boilerplate (asked 2026-10-29: never make him deal with environment warnings/errors again)

- [stated] asked to remember: every new PySpark notebook's setup cell must include all of the following, so no environment noise reaches the cell outputs
- [stated] NumPy alias shim (object0, bool8, int0, uint0, bool) and pandas shim (`DataFrame.iteritems = DataFrame.items`, same for Series), before any toPandas / createDataFrame
- [stated] `warnings.filterwarnings("ignore")` for ResourceWarning, DeprecationWarning, FutureWarning
- [stated] `spark.sparkContext.setLogLevel("ERROR")` right after the session is created
- [stated] Silence the cluster's Atlas lineage hook (its Kafka topic ATLAS_SPARK_HOOK is missing, so every table write dumps "ERROR hook.AtlasHook … Failed to send notification" plus the full query plan; harmless to data): `_L = spark._jvm.org.apache.logging.log4j; for n in ("org.apache.atlas", "com.hortonworks.spark.atlas", "com.cloudera.spark.lineage", "org.apache.kafka", "org.apache.spark.sql.catalyst.util.package", "org.apache.spark.network", "io.netty"): _L.core.config.Configurator.setLevel(n, _L.Level.OFF)` inside try/except (Spark 3.3 uses log4j2); the last two hide the harmless "TransportResponseHandler: Still have N requests outstanding" / netty ClosedChannel errors when executors are released
- [stated] Spark 3.3 only: no `F.pmod`, no `spark.catalog.getDatabase` (use `DESCRIBE DATABASE`); test notebooks locally on Spark 3.3.2 / pandas 2.3.3 / numpy 2.2.6 before delivery
- [stated] Column and table names must come from previous notebooks, project memory and project files; when one isn't known for certain, ask Saeed (or ask him to upload the previous notebook) BEFORE building — never guess a name and let the run reveal it
- [stated] Verified source column names in neo4j_payments: merchant ZIP is `merchant_zip_cd` (not merchant_zip), merchant category is `merchant_cat_cd`; load timestamp `hdfs_load_ts`
- [stated] Spark resources: ideally stay under the ACC code-review limits (executor and driver memory 4g, AM memory 4g, executor/AM memoryOverhead 1g, maxExecutors 512, kryoserializer buffer max 128m; queue root.ua.CIB-AMG.spark); going over is OK, but say which limits a notebook exceeds
- [stated] Long-running notebooks should show progress while they run, so he doesn't have to stop and rerun to see how far they got
- [stated] HDFS storage: 3 copies per file is unnecessary for PKG data; stick to 2 copies (or even 1)
- [stated] One consolidated HTML output per cell; no `$` in markdown cells
- [stated] In his JupyterLab (pnejup.pncint.net), interactive Plotly outputs come out empty by default and iframe-embedded figures are refused ("refused to connect"); standalone Plotly HTML files open fine in his browser
- [stated] He always adds his own three setup cells at the beginning of every file Claude makes (kinit with his keytab + klist; imports; Spark parcel paths / executor Python / config dict); a script meant to test the Spark connection from another server must include them (2026-11-25)
- [stated] Has access to a GPU server (60 GB RAM, cuGraph available); GPU work is submitted as a job, so the job log is the output: deliver plain Python scripts that print everything to the log (2026-11-25); he can install Python libraries there if needed (2026-11-26)

## Documentation

- [stated] Manifest/spec documents are maintained as living seed documents: `PKG_MONTHLY_METRICS_MANIFEST.md`, `PKG_ROLES_MANIFEST.md`, `PKG_CPTY_EXPANSION_MANIFEST.md`
- [stated] Inline SQL/code is preferred over separate `.md` spec files, except for manifests specifically
