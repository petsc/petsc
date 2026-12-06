---
name: review-mr-post
description: Review a PETSc GitLab merge request and post the findings back as inline DiffNote comments (with apply-able suggestion blocks where possible). Use when the user asks to "post review comments on MR <N>", "leave inline comments on the MR", or "review and post" — anything that should land on GitLab, not stdout.
argument-hint: <MR_IID | empty for current branch>
---

Read these files, with paths relative to the repository root, in one batch at the start, not one
file per step. Skip a file whose content is already shown. The leading @ is not part of the path.
The sections below refer to these files by name.
- @.agents/skills/review-mr/identify.md
- @.agents/skills/review-mr/review-procedure.md
- @.agents/skills/review-mr/review-report.md

## Identify and fetch
Follow Sections 1–2 of `identify.md` to fetch the merge request, check for drift, and repeat its warnings.

## Review
Follow Sections 3–5 of `review-procedure.md` to read the diff, classify findings,
verify each one, and compose the report.

## 6. Write report
Follow `review-report.md`.

Then continue below to filter and post.

## 7. Filter findings
Only post findings that have a **concrete, actionable fix** (a code change the author can apply). Do NOT post:
- Informational or observational notes ("just noting...", "no issue, but...").
- Findings that acknowledge correctness but flag theoretical fragility.
- Style nits with no specific suggested change.
- Comments on code that was not changed in the MR (surrounding context is for understanding, not reviewing).
- Commit findings: they describe commits, not lines of the diff. They stay in the report.
- LOW findings: they stay in `ai-review-low.html`.
- Entries in the Spelling and grammar section: they stay in the report.

Explain the problem and concrete fix before any suggestion block.

## 8. Line number mapping
Each comment anchors to `line`, the line number in the **new** version of the file.
- For **new files**: the line number in the file itself.
- For **modified files**: parse the `@@` hunk headers in `DIFF_FILE` to map correctly.
- **Only comment on lines that are part of the MR diff.** Do not comment on unchanged code that happens to be near the diff.
- Verify each anchor and suggestion range against the source at `diff_refs.head_sha`. If the
  source and diff disagree, fetch the diff and metadata again together and review the affected
  findings again before posting.

## 9. Use GitLab suggestion blocks for concrete fixes
When the fix can be expressed safely as replacement of a contiguous diff range containing the
anchor line, end the body with a suggestion block so the author can click "Apply suggestion".
Otherwise, use a plain comment that states the concrete fix.

````
```suggestion:-0+0
corrected line here
```
````

- `-0+0` means replace just the target line (the `line` in the finding). Use `-N+M` to expand the range to N lines before and M lines after the target line.
- **CRITICAL:** The suggestion body **replaces the entire selected range**. You MUST reproduce every line in the range, not just the changed ones. For example, `suggestion:-2+0` selects 3 lines (2 before + the target); the body must contain all 3 lines (with your edits applied). Omitting unchanged lines will **delete them**. When in doubt, prefer `suggestion:-0+0` targeting a single line.
- To insert a new line after the target, use `suggestion:-0+0` and include both the original target line and the new line.
- To delete a line, use an empty suggestion block.

## 10. Post inline comments as DiffNotes
Write the findings to `mr-<MR_IID>-findings.json` as a list of objects, each with `file` (the new-side path in the MR diff — the `b/` path of its `diff --git` header, even where the file is renamed), `line` (Section 8) and `body` (Section 9):

```json
[
  {"file": "src/ts/interface/ts.c", "line": 412, "body": "This call ignores the error code returned by `TSSetUp()`. Wrap it in `PetscCall()` so that a setup failure is propagated to the caller.\n\n```suggestion:-0+0\n  PetscCall(TSSetUp(ts));\n```"}
]
```

Then run `python3 lib/petsc/bin/maint/ai_review_post.py <MR_IID> mr-<MR_IID>-findings.json` as a
single shell command (path relative to the repository root; write the findings file there too,
so CI collects it). It anchors every comment to the `diff_refs` in `mr-<MR_IID>-meta.json`, demotes
suggestion blocks GitLab would render incorrectly, skips findings that already exist as MR
comments, and confirms each new response is a DiffNote. Add `--dry-run` to validate the findings
file and see which findings are already present, without posting.

Each finding prints `POSTED`, `PRESENT`, `PRESENT_NONINLINE`, `FAILED`, or `UNCERTAIN`. After a
non-zero exit with no `UNCERTAIN` line, fix the reported problem and rerun the same findings file;
findings already present are skipped. `UNCERTAIN` means GitLab may have accepted a request whose
response was unusable: stop and report it instead of rerunning.

## 11. Verify
- Report `POSTED_OK`, `POSTED_PRESENT`, `POSTED_FAILED`, and `POSTED_UNCERTAIN`, and quote every
  `FAILED` and `UNCERTAIN` line.
- `POSTED_FAILED` includes the `UNCERTAIN` findings, whose outcome on GitLab is unknown; say so
  whenever `POSTED_UNCERTAIN` is non-zero.
