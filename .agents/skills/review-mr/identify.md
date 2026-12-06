Run each command in this file as a separate shell command with no shell metacharacters (no `$(...)`, pipes, `;`, `&&`/`||`, here-docs). This rule covers only the commands in this file. Script paths are relative to the repository root.

### 1. Fetch the merge request
Reject any `<MR_IID>` that isn't `^[0-9]+$`.

Run `python3 lib/petsc/bin/maint/ai_review_fetch.py mr <MR_IID>`, omitting `<MR_IID>` to use the open merge request whose source branch is the current branch.

- Exit status 3: it cannot pick the merge request on its own. Ask which IID, then rerun with it.
- Any other non-zero exit status: stop and report.

It writes `mr-<MR_IID>-meta.json`, `mr-<MR_IID>-diff.txt`, and `mr-<MR_IID>-commits.txt`, and prints:
- `MR_IID`, `SOURCE_BRANCH`, `MR_HEAD_SHA`, `DIFF_FILE`, `FILES`, `LINES`, `COMMITS`, `COMMITS_FILE`, and `DRIFT`
- a `TEMP_CI_COMMIT=<sha> <subject>` line per temporary CI commit
- a `WARNING:` line per non-fatal condition

Use those values; do not re-derive them. The diff and the commits are reviewed in Section 3 of `review-procedure.md`.

### 2. Drift and warnings
If it printed `DRIFT=yes`, warn that the local branch and the MR head diverge and recommend `/review-branch` (`DRIFT=unknown` just means the source branch has no local ref, the usual case in CI; continue). Repeat every `WARNING:` line in the report.
