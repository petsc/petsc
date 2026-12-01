---
name: review-mr
description: Review code changes in a PETSc GitLab merge request and report findings to stdout and ai-review.html, and LOW findings to ai-review-low.html. Use when the user asks to "review this MR", "review MR <number>", or "look at MR !N", and wants the review printed (not posted as comments).
argument-hint: <MR_IID | empty for current branch>
---

Reviews the **remote MR state**, not local `HEAD`.

Read these files, with paths relative to the repository root, in one batch at the start, not one
file per step: `.agents/skills/review-mr/identify.md`,
`.agents/skills/review-mr/review-procedure.md`, `.agents/skills/review-mr/review-report.md`, and
`.agents/skills/review-mr/patch.html`.

## Identify and fetch
Follow Sections 1–2 of `identify.md` to fetch the merge request, check for drift, and repeat its warnings.

## Review
Follow Sections 3–5 of `review-procedure.md` to read the diff, classify findings, verify each one,
and compose the report.

## Write report
Follow `review-report.md`.
