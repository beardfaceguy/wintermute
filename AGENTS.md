# Agent Bootstrap

Start here. This file tells you what to read and where to find project state.

## Required Reading (in order)

1. **`CURSOR_README.md`** — Project overview, directory map, current status, prerequisites, and next steps.
2. **`.cursor/docs/Wintermute_Master_Spec.md`** — Architecture vision, component descriptions, and the full roadmap.
3. **`.cursor/docs/IMPLEMENTATION_MCP_CORE.md`** — What was built in the most recent session: MCP servers, agent runner, SQL agent, file inventory, design decisions, and what comes next.

## Vikunja (Project Tracker)

All task tracking lives in **Vikunja**, a self-hosted instance running at https://vikunja.wint3rmute.com.

### How to connect

Vikunja may be available via an MCP server, but **which one depends on the harness** — see "Which Vikunja client am I using?" below for the differences that matter. The registration in Cursor's MCP config provides the `vikunja-vikunja_*` tools documented in the table below; other harnesses (e.g. Claude Code) may instead expose the newer `mcp__vikunja__*` tools, whose commands differ from that table. In either case the instance is reached with a `tk_…` API token for the `beardface` user, stored in the system keyring (see below) rather than in any repo file.

### Key commands (`vikunja-vikunja_*` client)

| Action | MCP Tool | Example Arguments |
|--------|----------|-------------------|
| List projects | `vikunja_projects` | `{"subcommand": "list"}` |
| Get a project | `vikunja_projects` | `{"subcommand": "get", "id": <project_id>}` |
| List tasks in a project | `vikunja_tasks` | `{"subcommand": "list", "projectId": <project_id>}` |
| Get a task | `vikunja_tasks` | `{"subcommand": "get", "id": <task_id>}` |
| Update a task | `vikunja_tasks` | `{"subcommand": "update", "id": <task_id>, "done": true}` |
| Create a task | `vikunja_tasks` | `{"subcommand": "create", "projectId": <project_id>, "title": "..."}` |
| Add a comment | `vikunja_tasks` | `{"subcommand": "comment", "id": <task_id>, "comment": "..."}` |

### Workflow

Before starting work, check Vikunja for relevant tasks. If none exist, create one. Mark tasks in progress as you work and done when complete. The user should be able to open Vikunja at any time and see an accurate picture of what's done, what's in progress, and what's next.

Check Vikunja for current active tasks — do not rely on stale snapshots in this file.

### Which Vikunja client am I using?

Two different clients have been used against this instance, and **they do not behave the same way on partial updates**. Check which tools you actually have before trusting the quirk list below:

| Tools you see | Client | Partial updates |
|---|---|---|
| `vikunja-vikunja_*` (e.g. `vikunja_tasks`) | [democratize-technology/vikunja-mcp](https://github.com/democratize-technology/vikunja-mcp) | **Unsafe** — see quirks below |
| `mcp__vikunja__*` (e.g. `tasks_update`, `task_comments_add`) | newer server | **Unsafe for some fields** — see below (a `percentDone`-only update wiped `description` and `priority`, 2026-12-24) |

If neither is registered, you can drive the REST API directly — but read the raw-API warning below first, because it has its own field-wiping bug.

**Auth:** the `tk_…` API token for user `beardface` is in the system keyring, not in any repo file:

```bash
secret-tool lookup service vikunja-mcp
```

### Raw REST API: `POST /api/v1/tasks/{id}` silently clears `priority`

**Verified 2026-12-05** on task #916, reproduced on a scratch task:

- `POST /api/v1/tasks/{id}` with `{id, title, description}` → **`priority` is reset to `0`**.
- `title`, `done`, and `description` survive, so this is *not* a uniform full-replace — `priority` specifically is lost.
- Always re-send `priority` (and any other numeric field you care about) on a raw v1 update, then read the response back and confirm it.

### `mcp__vikunja__tasks_update` is not a safe partial update either

**Verified 2026-12-24** on task #1805: `mcp__vikunja__tasks_update` with **only `percentDone`** set `description` to `""` and reset `priority` from 3 to `0`. The response was the full task object, which already showed the wiped fields.

An earlier note (2026-12-05) said this client "preserves `priority`" on a `description`-only update and short-circuits no-op writes with `{"ok":true,"unchanged":true}`. That test only covered a `description`-only update. It does not hold for other fields, and the 2026-12-24 server did not return that response shape. Treat every `tasks_update` as a possible full replace:

1. `tasks_get` the task first.
2. Send the change **together with** the current `description` and `priority` (and any other field that is set, e.g. dates or `percentDone`).
3. `tasks_get` it again and confirm nothing was lost. If something was, re-send it straight away.

`task_comments_add` only adds a comment and leaves the task's fields alone. Prefer it for progress notes, and keep field updates rare.

### democratize-technology/vikunja-mcp quirks

These apply to the `vikunja-vikunja_*` tools only. Treat `vikunja_projects.update` and `vikunja_tasks.bulk-update` as **full replace, not partial patch**.

- **`vikunja_projects.update` requires `title`.** Calling `update` with only `id` + `description` (or any other subset that omits `title`) returns `Invalid Data`. Always include the existing `title` even when you don't intend to change it.
- **`vikunja_projects.update` resets `parent_project_id` to `0` if you don't pass `parentProjectId`.** A child project will silently become a top-level project. Always pass `parentProjectId` when updating any field on a child project — fetch the current parent first if you don't already know it.
- **`vikunja_tasks.bulk-update` wipes other fields.** Calling `bulk-update` with `field: "done"`, `value: true` clears `description` and `priority` on every targeted task. Either:
  - Re-apply lost fields with per-task single `update` calls afterward — but **verify the result by reading the task back**. This note used to claim single `update` "correctly preserves omitted fields"; that claim is unverified and is suspect, because this server wraps `POST /api/v1/tasks/{id}`, which is now known to clear `priority` (see above). Do not rely on it blindly.
  - Avoid `bulk-update` entirely and use parallel single `update` calls.

All three are the same root cause: the server sends a partial PATCH that Vikunja treats as a full object replace, so omitted fields get cleared. The raw-API `priority` bug above is the same family. Upstream tracking:

- [#44](https://github.com/democratize-technology/vikunja-mcp/issues/44) — `vikunja_projects.update` requires `title`
- [#45](https://github.com/democratize-technology/vikunja-mcp/issues/45) — `vikunja_projects.update` resets `parent_project_id`
- [#46](https://github.com/democratize-technology/vikunja-mcp/issues/46) — `vikunja_tasks.bulk-update` wipes other fields
- [#37](https://github.com/democratize-technology/vikunja-mcp/issues/37) — same family on the **task-update** path (silent project moves; `labels` ignored on `create`)

## Optional Reading (load on demand)

These files are only needed if the user explicitly asks to resume the related work:

- **`.cursor/docs/IMPLEMENTATION_AWS_titan_llm_model_training.md`** — AWS training infrastructure history
- **`.cursor/docs/llm_training_project.md`** — LLM training project summary and results
- **`.cursor/docs/TRAINING_RUN_GPT_MEDIUM_20260419.md`** — GPT-Medium 407M run log
- **`.cursor/docs/SFT_PIPELINE_GUIDE.md`** — SFT data formats, config, and pipeline reference
- **`.cursor/docs/AGENT_LINEAR_HANDOFF.md`** — (legacy, Linear-era) agent working order — superseded by Vikunja workflow above
- **`.cursor/docs/archive/`** — Superseded historical docs (GPT-small details, early AWS plan, Tessier-Ashpool vision)
