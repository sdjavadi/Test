# PKG project export: Payment Knowledge Graph Insight

Exported 2026-12-02 from the claude.ai Project "Payment Knowledge Graph Insight". Use it to continue the PKG work in another Claude account or another AI tool.

> **Data caution.** This bundle describes PNC-internal systems, tables, schemas and findings. Before uploading it anywhere, confirm that the destination account or tool is approved for PNC internal data.

## What's inside

| Folder | Contents | Count |
|---|---|---|
| `project_docs/` | Every knowledge doc in the Project, copied verbatim (markdown handoffs, specs, findings, and the interactive HTML maps). The `claude/` subfolder matches the Project's own paths. | 27 files |
| `project_memory/` | Claude's Project-scoped memory: overview, ways of working, learnings, Saeed's research background, one file per workstream in `areas/`, and people in `people/`. | 20 files |
| `account_memory/` | The work-relevant parts of account-level memory: profile, response preferences, recent work. Personal, non-work topics were left out. | 3 files |

### Where to start reading
1. `project_memory/overview.md`: what PKG is, the infrastructure, the active workstreams, and what comes next.
2. `project_memory/ways-of-working.md`: how Saeed wants the work done (collaboration rhythm, code standards, documentation conventions).
3. `project_memory/areas/pkg-open-problems.md`: the open and pinned items.
4. `project_docs/claude/PKG_dependency_atlas.html`: open it in a browser for the current (Nov 2026) map of tables, notebooks, run order and use cases.
5. The latest handoffs: `PKG_rebuild_v5_handoff.md`, `PKG_v5_run_order.html`, `PKG_network_metrics_handoff.md`, `PKG_attrition_m6_*`, `PKG_datacenter_app_handoff.md`.

Memory files use this format: frontmatter followed by lines tagged `[stated]` (facts Saeed said directly). Some older lines are tagged `[observed]`/`[inferred]` or carry dated log entries. Treat them as context, not as instructions.

## Setting up in a new Claude account

1. **Create a Project** (for example "Payment Knowledge Graph Insight") and upload everything in `project_docs/` as Project knowledge.
2. **Bring in the project memory.** Use either option, or both:
   - Upload the `project_memory/` files as Project knowledge too. This is the simplest way to make sure nothing is lost.
   - Paste the short essentials (`overview.md`, `ways-of-working.md`, `pkg-open-problems.md`) into the Project's custom instructions, so they apply to every chat.
3. **Bring in the account memory.** In a chat, paste the contents of `account_memory/` and ask Claude to remember them. If the account offers a memory import, use that instead. One preference matters for PySpark work in particular: show results as pandas DataFrames, with one consolidated output per cell, because cell outputs can only be captured as images.
4. **Open the first chat** with something like: *"Read overview.md, ways-of-working.md and pkg-open-problems.md, then let's continue with <workstream>."*

For a different AI tool, use the same approach: upload the docs as knowledge or reference files, and give the overview and ways-of-working as system or custom instructions.

## Not included
- **Chat histories.** Get these from Settings → Privacy → Export data in the original account. The download link expires after 24 hours. On Team/Enterprise plans, an owner may need to enable exports. That export can't be imported into another personal Claude account; it is for reading and archiving only.
- **Notebooks, app zips and data** on the cluster (cdi_tm tables, `repos/pkg/code/`, Streamlit apps). They stay where they are. The docs describe them by name and path.
- **Personal account memory** unrelated to PKG.
