# .githooks — KOPITIAM git hooks

Tracked, version-controlled git hooks for this repo. Activated per-clone with:

```sh
git config core.hooksPath .githooks
# or, equivalently:
scripts/install-git-hooks.sh
```

`core.hooksPath` is local git config (hooks are never cloned automatically), so
each working copy runs the install step once. Pointing at this directory also
means git ignores `.git/hooks/`. (It used to also skip the stale
`.beads/hooks/` scaffolds; beads was removed on 2026-12-17.)

## Hooks

| Hook | Language | Purpose |
|---|---|---|
| `prepare-commit-msg` | Python 3 (stdlib only) | Stamps a standard `Token-Cost:` trailer on every commit — AI token-cost accounting recorded in durable git history. |

### `Token-Cost` trailer

Idempotent (safe across `--amend`/rebase), skips merge/squash commits. Populate
real figures via the environment for the session that produced the commit:

| Env var | Meaning |
|---|---|
| `KOPITIAM_TOKENS_IN` | input/prompt tokens |
| `KOPITIAM_TOKENS_OUT` | output/completion tokens |
| `KOPITIAM_TOKEN_COST_USD` | dollar cost |
| `KOPITIAM_AI_MODEL` | model id (e.g. `north-mini-code`) |

With nothing set the trailer reads `Token-Cost: unmetered` — an explicit,
non-fabricated record that the commit was not instrumented.

Example:

```
Token-Cost: 12,345 in / 6,789 out tok; $0.42; model=north-mini-code
```

## Issue tracking

~~Issue tracking uses `beads-rs` (`bd`)~~ **CHANGED 2026-12-17:** beads (`bd`,
`bn`) is retired. Work is tracked in GitHub Issues only, so no tracker hook
lives here. See `CLAUDE.md`, "HARD RULE — GitHub Issues only".
