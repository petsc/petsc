### 3. Read and review the diff

- Read `DIFF_FILE` through line `LINES`; do not regenerate the diff per file. Report binary files as not covered.
- Review correctness, performance, source style, documentation, and error handling (for example calls missing `PetscCall()`) against `AGENTS.md`, its applicable convention references, and `doc/developers/style.md`.
- In comments, documentation, and user-visible strings that the diff adds or changes, check for spelling and grammar errors. In identifiers that the diff adds, check for spelling errors. Do not flag correctly spelled domain terms, existing PETSc API names, or verbatim quotes such as compiler output or log messages. Report awkward but grammatical wording as LOW, not as a grammar error.
- Never review `.out` contents. Flag missing, unjustified, or orphaned expected-output updates.
- Treat `PetscCall()`, `PetscCheck()`, and `SETERRQ` as terminal on error. Report resource errors on normal paths or before an error fires, not missing cleanup on fatal paths.

#### MR only: Revision and temporary CI commits

- Before reviewing, check that metadata `sha` equals `diff_refs.head_sha`. If they differ, refetch diff and metadata together; stop and report if the mismatch persists.
- Identify temporary `runjobs.py` changes from the MR commit list and patches: subjects start with `DRAFT: CI: Temporary commit, remove before merge!`, and `.gitlab-ci.yml` contains the generated-command header. A mention of `runjobs` is insufficient.
- Exclude only changes attributable to those commits from findings, LOW counts, and comments. Record each excluded SHA and title. Review independent CI changes and `runjobs.py` itself; report unclear attribution as a coverage limitation. Preserve `DIFF_FILE`, the reviewed head SHA, and posting anchors.

#### Commit series

- List the commits with `git log --reverse --stat --format=fuller <range>`, and read a commit's patch with `git show <sha>`. For a branch, `<range>` is `DEST..SRC_SHA`. **MR only:** first run `git fetch -q --no-tags origin refs/merge-requests/<MR_IID>/head`, then use `<base_sha>..<MR_HEAD_SHA>`, with `diff_refs.base_sha` from `mr-<MR_IID>-meta.json`. If the fetch fails, read the messages with `glab api projects/:id/merge_requests/<MR_IID>/commits` and report the per-commit structure as not covered. Skip the temporary CI commits identified above.
- Check the structure against Sections 2 and 3 of [clean-commits](../clean-commits/SKILL.md):
  - commit order: fixes and re-formats, then preparation, then features
  - a later commit that fixes or reformats an earlier one
  - orthogonal changes in one commit
  - commits split too finely
  - whether one squashed commit fits better
- Check each message against Sections 4 and 5 of clean-commits and the writing rules in `AGENTS.md`: the subject, a body that lists the commit's significant changes accurately, line limits, and trailers.
- A commit finding names the commit (short SHA and subject), the rule it breaks, and the fix: the restructuring, or the replacement message in full. It is Style when it breaks a stated rule, and LOW when it only improves wording. Report every commit finding in the Commits section, including LOW ones and spelling or grammar errors in commit messages.

#### Classify findings

| Severity | Required evidence |
| --- | --- |
| CRITICAL / HIGH / MEDIUM | A concrete trigger (an input, event, or MPI rank/partition condition) and a concrete impact: wrong result, crash, hang, leak, or slowdown of a named operation. Discard a trigger outside documented use unless the change breaks a guarantee documented for that case. |
| Style (a review blocker, alongside MEDIUM) | For a convention violation, name the `AGENTS.md` clause, convention reference, style-guide section, or linter check; do not invent a trigger or impact. For factually wrong user-facing text, quote it and state what the code does; use a higher severity if following the text causes damage. |
| LOW | Use LOW for confirmed issues whose impact is only awkward but accurate wording, lost convenience, or one cheap test/CI rerun, not a production solve. Count these, and list them only as Section 5 describes. List LOW commit findings in the Commits section instead, and leave them out of the count. |

A design alternative is not a finding. Factually wrong user-facing text is never LOW.
For example, a missing `VecRestoreArray()` on an `n == 0` normal return is MEDIUM if it leaves
an array locked and the next access fails. Braces around a single-statement branch are Style
under `AGENTS.md`'s brace rule. No findings is a valid result.
Do not give spelling and grammar errors a severity. See Section 5. An error that makes text
factually wrong is an exception, for example a misspelled option name in documentation. Classify
such an error with the table above. Do not also list it in the Spelling and grammar section.

### 4. Verify each finding before reporting

Report only verified, actionable findings, including in the LOW count. Use `DIFF_FILE` and any
needed source, callees, macros, or declarations at `SRC_SHA` or `MR_HEAD_SHA`. Working-tree
source is evidence only when it matches that revision and has no relevant uncommitted changes.
If CodeGraph indexes another checkout, use it to locate relationships, then read the reviewed
revision; this is necessary verification, not a duplicate read.

Discard candidates that verification disproves or that lack the evidence Section 3 requires.
If necessary context is unavailable, record the path and missing evidence as a coverage
limitation. Check that the severity meets Section 3 and that the fix preserves documented use
and is proportionate to the impact.

### 5. Compose report

- Write the report in this order:
  1. Code findings, ordered CRITICAL → HIGH → MEDIUM → Style.
  2. Coverage: files and lines reviewed, uncovered paths, and verification limitations. Include it even with no findings.
  3. `(N LOW findings suppressed; ask to show them.)`, where `N` is the LOW count. Omit this line when `N` is 0.
  4. **Spelling and grammar**.
  5. **Commits**.
- For each finding, explain the problem, required evidence, and suggested fix in complete prose. Include severity and every occurrence's `file:line` within the reviewed diff.
- When a finding has a small, unambiguous fix, follow the explanation with a fenced `diff` block showing the minimal patch against the reviewed revision. Include necessary companion changes, or explicitly identify any omitted ones. Distinguish verification of the finding from testing the proposed patch; label untested patches. If the fix requires an unresolved design decision, explain the required change without inventing a patch.
- In **Spelling and grammar**, give each error's `file:line`, the incorrect text, and the correction. Do not include these errors in the LOW count. If there are none, say exactly that.
- In **Commits**, start with one line on squash or series. Then give a table with one row per commit in order and the columns Commit (short SHA and subject), Action, and Reason. Action is one of `ok`, `fix message`, `squash into <sha>`, `split`, or `reorder`. Reason names the rule broken. Put each replacement message in its own code block below the table. If any commit needs a change, end the section by suggesting the clean-commits skill to apply the fixes. If the series needs no change, say exactly that.
- List the LOW findings only in a LOW report that the calling skill asks for, or in a reply when the user asks for them. Include every LOW finding that the LOW count covers. State the count, then give each finding's `file:line`, the problem, and the suggested fix in complete prose. Add a `diff` block when the fix is small and unambiguous. If there are none, say exactly that.
- **MR only:** in Coverage, include excluded temporary CI commits and any attribution limitations from Section 3, plus fetch warnings required by `identify.md`.
- Include only findings, coverage, LOW counts, and information explicitly required by this procedure or the calling skill. Exclude praise, MR summaries, and design commentary. If there are no code findings at or above Style, say exactly that.
