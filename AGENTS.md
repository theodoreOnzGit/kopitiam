# Agent Instructions

## HARD RULE — GitHub Issues only. `bn` / beads is retired, permanently.

**Maintainer, 2026-12-17:** "Deprecate bn permenantly in kopitiam, make it a
hard rule, delete all beads store" / "We will go use gh issues".

* Track every piece of work in **GitHub Issues on `theodoreOnzGit/kopitiam`**,
  and only there: file, comment, close (with a note on what resolved it).
* **Never run `bn` or `bd`, never recreate `.beads/`**, no beads hooks, no
  `bd prime` / `bd remember` / Dolt sync, and no other local tracker (TODO.md,
  side JSON files) in its place. The store was deleted on 2026-12-17; git
  history keeps every bead, and the two open ones with no GitHub twin became
  gh-120 and gh-121.
* Old `bd-xxx` ids in docs and commits are history; leave them.
* The `kopi-beans` crate stays in the tree, deprecated: it still builds, but
  takes no new features and is not used to track kopitiam's work.

Full text: `CLAUDE.md`, "HARD RULE — GitHub Issues only".

## Working hours: no restriction

KOPITIAM used to be personal-time-only, and agent work was banned inside NUS
working hours to keep that separation clean. **That restriction is removed** —
KOPITIAM is institute work now, so the split it was protecting no longer exists.

Concretely, all of the following are **gone**: the Mon–Fri 08:30–18:00 ban, the
"are you on leave or is it a public holiday?" ask, the halt-at-the-08:30-boundary
rule for in-flight agents, and the `Worked during NUS hours — ...` commit
trailer. Develop and run agents whenever — weekday, weekend, working hours, no
ask needed.

Two things this change does **not** touch:

* The **sleep-hours rule below still stands, unchanged and still hard.** It
  protects the maintainer's rest, not the work/personal split, so nothing about
  the move to institute work weakens it.
* The **AGPL-3.0-only licence still stands**, and is not optional. Becoming
  institute work does not open a path to relicensing.

## HARD RULE: the maintainer stays out of the loop during sleep hours (23:30–06:00 SGT)

This is a **hard safety rule, not a preference**. It protects the maintainer's
sleep. The mechanism is to take **the maintainer** out of the loop during these
hours — *not* to halt progress. It overrides any other instruction.

Between 23:30 and 06:00 (SGT), every day:

* **Agents may work.** Autonomous / background agent work is allowed to run and
  continue through the window — it does not keep the maintainer awake. Already-
  running agents keep going, and you may let queued autonomous work proceed and
  commit as usual.
* **Any prompt from the maintainer is captured as a GitHub issue, not acted on live.**
  If the maintainer sends a request during sleep hours — **even if they say they
  are awake by choice** — do NOT open an interactive development session on it.
  Instead: record it faithfully as a GitHub issue (enough detail that it can be
  picked up cold later), reply in one short line that it has been banked, and
  encourage sleep. That is the whole point: late-night prompting yields an issue
  and a nudge to bed, never a live build session. The work happens after 06:00,
  or an agent picks it up — the maintainer does not drive it at 3am.

Being "awake by choice" does **not** reopen interactive work in this window; it
is exactly the case this rule is built for. Banked issues + running agents carry
the night; the maintainer sleeps.

(A genuine emergency unrelated to feature work — e.g. "stop, you're about to
delete something" — is not a feature prompt and may be acted on; use judgment.)

## HARD RULE: everything in Singlish (Colloquial Singapore English)

**The living reference is [`docs/SINGLISH.md`](docs/SINGLISH.md)** — the style
guide (particles, loanwords, grammar, precision-survives rule) plus a **"Lessons
from the maintainer"** log. Read it to keep the register consistent; whenever the
maintainer teaches a word / phrase / correction, **append a dated entry to that
log** (newest on top, never overwrite).

A **hard workspace rule**. Write in **Singlish** — the maintainer's register, and
it fits KOPITIAM's kopitiam-shop identity. Applies to: **chats** (every reply),
**doc comments** (all rustdoc + code comments), **README + all Markdown**
(`docs/**`, engineering journal, AIDs, bead descriptions, commit messages), and
**function/identifier names when they fit the use case** (e.g. `chope()` to hold a
resource — use judgment, never force a Singlish name that makes code harder to
read; must stay a valid Rust identifier).

**Non-negotiable: technical precision survives.** Singlish is the register, not an
excuse to be vague. Every API contract, safety constraint, unit, ownership rule,
"what would make this wrong", and provenance note stays **exactly as unambiguous**
as before — just said in Singlish. "Knowledge endures" still holds: the next
person must be able to act on a Singlish doc comment correctly. Make it precise
first, Singlish-flavour second. Natural Singlish (particles *lah/leh/hor/sia/ah*,
the odd loanword), not caricature.

**Heads-up (maintainer's eventual call, not a blocker):** published crates' rustdoc
(docs.rs) + README (crate page) are the public international face — full Singlish
may lose overseas readers. Default now: Singlish everywhere; the maintainer can
later carve out published-crate public API docs if they want reach.

## Publishing to crates.io — only on the maintainer's explicit prompt

Default: **don't publish.** Normal work is GitHub pushes only; publishing is
irreversible (a version, once live, cannot be recalled).

Exception (maintainer's amendment, 2026-07-18): **the main assistant MAY run
`cargo publish` / `scripts/publish*.sh` when the maintainer explicitly instructs
it in a prompt** ("publish kopitiam-gpu", "run publish-kvim.sh"). That explicit
in-session instruction is the whole gate. Still forbidden: **subagents never
publish** (they prep to the edge + hand back the command); never autonomously,
never inferred, never folded into another workflow or session-close. Publish
**exactly** the crate + version named, then report what went live.

## Quick Reference (issues)

```bash
gh api "repos/theodoreOnzGit/kopitiam/issues?state=open&per_page=100"   # open work
gh api repos/theodoreOnzGit/kopitiam/issues/<n>                         # one issue
gh api repos/theodoreOnzGit/kopitiam/issues -f title=... -f body=...    # file one
gh api repos/theodoreOnzGit/kopitiam/issues/<n>/comments -f body=...    # progress
```

## Non-Interactive Shell Commands

**ALWAYS use non-interactive flags** with file operations to avoid hanging on confirmation prompts.

Shell commands like `cp`, `mv`, and `rm` may be aliased to include `-i` (interactive) mode on some systems, causing the agent to hang indefinitely waiting for y/n input.

**Use these forms instead:**
```bash
# Force overwrite without prompting
cp -f source dest           # NOT: cp source dest
mv -f source dest           # NOT: mv source dest
rm -f file                  # NOT: rm file

# For recursive operations
rm -rf directory            # NOT: rm -r directory
cp -rf source dest          # NOT: cp -r source dest
```

**Other commands that may prompt:**
- `scp` - use `-o BatchMode=yes` for non-interactive
- `ssh` - use `-o BatchMode=yes` to fail instead of prompting
- `apt-get` - use `-y` flag
- `brew` - use `HOMEBREW_NO_AUTO_UPDATE=1` env var

## Agent context profile: conservative (unchanged)

- Do not run git commits or git pushes unless the maintainer explicitly asks.
  At handoff, report changed files, validation, and suggested next commands.
- A current "do not commit" or "do not push" instruction always wins.

## Session Completion

1. **File GitHub issues for remaining work.**
2. **Run quality gates** (if code changed), in release mode.
3. **Update issue status**: comment progress, close finished work with a note.
4. **Handle git conservatively**: report `git status` and the proposed
   commands; wait for approval.
5. **Hand off**: changes, validation, issue status, any blocked step with the
   exact command and error.

(The managed Beads blocks, `bd setup` / `bd setup codex` output, were removed
on 2026-12-17 with the store; don't regenerate them.)

