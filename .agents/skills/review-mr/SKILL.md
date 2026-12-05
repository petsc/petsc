---
name: review-mr
description: Review code changes in a PETSc GitLab merge request, write findings to ai-review.html and LOW findings to ai-review-low.html, and print a summary to stdout. Use when the user asks to "review this MR", "review MR <number>", or "look at MR !N", and wants a report (not posted comments).
argument-hint: <MR_IID | empty for current branch>
---

Reviews the **remote MR state**, not local `HEAD`.

Read these files, with paths relative to the repository root, in one batch at the start, not one
file per step. Skip a file whose content is already shown. The leading @ is not part of the path.
The sections below refer to these files by name.
- @.agents/skills/review-mr/identify.md
- @.agents/skills/review-mr/review-procedure.md
- @.agents/skills/review-mr/review-report.md

## Identify and fetch
Follow Sections 1–2 of `identify.md` to fetch the merge request, check for drift, and repeat its warnings.

## Review
Follow Sections 3–5 of `review-procedure.md` to read the diff, classify findings, verify each one,
and compose the report.

## Write report
Follow `review-report.md`.
