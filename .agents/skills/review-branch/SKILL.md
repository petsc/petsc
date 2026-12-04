---
name: review-branch
description: Review a local PETSc branch's changes against its target branch (origin/main or origin/release). Use when the user asks to "review this branch", "review my changes", "check what I've done before pushing", or runs `make branch-review`.
argument-hint: <branch | commit-ref | empty for HEAD>
---

1. `SRC` is the ref named in the request (`$ARGUMENTS`), else `HEAD`. Reject anything that isn't a single ref matching `^[A-Za-z0-9._/@][A-Za-z0-9._/@~^-]*$`.

2. Run `python3 lib/petsc/bin/maint/ai_review_fetch.py branch <SRC>` (path relative to the repository root) as a single shell command with no shell metacharacters. This restriction applies to this command only. Before reviewing, also read `.agents/skills/review-mr/review-procedure.md`, in parallel with the command if your agent supports it. Stop and report if the command exits non-zero.

3. It writes `branch-review.txt` and `branch-review-commits.txt`, and prints `SRC`, `SRC_SHA`, `DEST`, `SHORTSTAT`, `DIFF_FILE`, `FILES`, `LINES`, `COMMITS`, and `COMMITS_FILE`. Begin the report with `DEST` and `SHORTSTAT`.

4. Follow Sections 3–5 of `.agents/skills/review-mr/review-procedure.md` to review and verify findings and compose the report. Skip its "MR only" subsection and every sentence that starts with **MR only:**. Give the report as your final reply. Do not write it to a file or print it with a shell command.
