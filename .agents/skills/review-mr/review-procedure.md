### 3. Read and review the diff

- Read `DIFF_FILE` through line `LINES`, `COMMITS_FILE`, and Sections 2–5 of `.agents/skills/clean-commits/SKILL.md`, which the commit checks below cite, in as few file-read calls as possible. Skip the clean-commits file if that skill is disabled. If a read is truncated, read the rest in large consecutive ranges. Do not read the diff one file or hunk at a time, and do not regenerate it. Report binary files (`Binary files ... differ` lines) as not covered.
- If you reviewed an earlier revision of the same branch or merge request in this conversation, and its diff is still in your context, read only `git diff <earlier SHA> <new SHA>` and `COMMITS_FILE` instead of all of `DIFF_FILE`. Report this in Coverage.
- Do the review yourself. Do not start sub-agents, because each one reads the diff again.
- Minimize tool calls: each call resends the whole conversation, so the number of calls dominates review time. Batch independent lookups into one shell command (several `sed -n` ranges separated by newlines, or one grep whose pattern alternates the symbols) instead of one call per symbol, and do not issue searches whose answers are already in `DIFF_FILE` or in results you have.
- Review correctness, performance, source style, documentation, and error handling (for example calls missing `PetscCall()`) against `AGENTS.md` and its applicable convention references.
- Also review against the parts of `doc/developers/style.md` that cover the changed files. Read every applicable part and convention reference in one shell command, for example `sed -n '/^## Names/,/^## Formatted Comments/p' doc/developers/style.md`. Do not read the parts that no changed file needs.
  - C, C++, CUDA, or HIP code: "Names" through "Usage of PETSc Functions and Macros"
  - Docstrings and manual pages: "Formatted Comments" and "Manual Page Format"
  - Makefiles: "Makefile formatting"
  - Added prose: "Spelling and Capitalization"
- In comments, documentation, and user-visible strings that the diff adds or changes, check for spelling and grammar errors. In identifiers that the diff adds, check for spelling errors. Do not flag correctly spelled domain terms, existing PETSc API names, or verbatim quotes such as compiler output or log messages. Report awkward but grammatical wording as LOW, not as a grammar error.
- Never review `.out` contents. `DIFF_FILE` marks each changed `.out` file with `[.out reference; body omitted]` on its header line, so do not fetch their contents. Flag missing, unjustified, or orphaned expected-output updates.
- Treat `PetscCall()`, `PetscCheck()`, and `SETERRQ` as terminal on error. Report resource errors on normal paths or before an error fires, not missing cleanup on fatal paths.

#### MR only: Revision and temporary CI commits

- Before reviewing, check that metadata `sha` equals `diff_refs.head_sha`. If they differ, refetch diff and metadata together; stop and report if the mismatch persists.
- The fetch output names each temporary `runjobs.py` commit in a `TEMP_CI_COMMIT=` line: its subject starts with `DRAFT: CI: Temporary commit, remove before merge!`, and its `.gitlab-ci.yml` has the generated-command header. Treat no other commit as temporary, even one that mentions `runjobs`.
- Exclude only changes attributable to those commits from findings, LOW counts, and comments. Record each excluded SHA and title. Review independent CI changes and `runjobs.py` itself; report unclear attribution as a coverage limitation. Preserve `DIFF_FILE`, the reviewed head SHA, and posting anchors.

#### Commit series

- `COMMITS_FILE` lists all the commits (`COMMITS` gives how many) with `git log --reverse --stat --format=fuller`, then gives the patches of each file that more than one commit changes, excluding `.out` files. When those patches are too large, it names the files and gives a command instead. Run that command only for a file whose `--stat` lines suggest that a later commit fixes or reformats an earlier one. Do not read other commit patches: for a file that only one commit changes, that commit's patch is its part of `DIFF_FILE`. **MR only:** skip the temporary CI commits identified above, and if a `WARNING:` line says the commits are not available locally, report the per-commit structure as not covered, because `COMMITS_FILE` then holds only their messages.
- Check the structure against Sections 2 and 3 of clean-commits:
  - commit order: fixes and re-formats, then preparation, then features
  - a later commit that fixes or reformats an earlier one
  - orthogonal changes in one commit
  - commits split too finely
  - whether one squashed commit fits better
- Check each message against the explicit rules in Sections 4 and 5 of clean-commits and in
  `AGENTS.md`. If the two texts differ, follow `AGENTS.md` and report the difference. Do not infer
  additional requirements from existing commits. Check the subject format and length, the body
  content and wrapping, the console evidence for bug fixes, and the trailer preservation and LLM
  attribution.
- Do not flag a message for omitting a body or detail that these rules allow the author to omit.
- For each finding, name the commit by short SHA and subject. For a Style finding, name the
  explicit rule. For a LOW finding, state the wording problem. Provide the restructuring or the
  complete replacement message.
- Use Style for a violation of an explicit rule. Do not assign a severity to spelling or grammar
  errors unless they make the text factually wrong. Use LOW only when the message follows every
  explicit rule but its wording can improve. Report every commit finding in the Commits section,
  including LOW findings and spelling or grammar errors in commit messages.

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

Verify by reading source. Do not configure, build, or run PETSc tests during a review.
Do not read files outside the repository.
Scripts that need no `PETSC_ARCH`, such as Python unit tests or a shell simulation, may run.

Verify all candidates in a file in a single pass over its changed regions, not one lookup per
candidate, and cover every finding's evidence before moving on, so no second verification
round is needed.

If a CodeGraph index is available but indexes another checkout, use it to locate relationships,
then read the reviewed revision; this is necessary verification, not a duplicate read.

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
- For each finding, explain the problem, required evidence, and suggested fix in complete prose. Include severity and every occurrence's `file:line` within the reviewed diff. Number lines as in the file at `SRC_SHA` or `MR_HEAD_SHA` (the new side of the diff), not as in `DIFF_FILE`.
- When a finding has a small, unambiguous fix, follow the explanation with a fenced `diff` block showing the minimal patch against the reviewed revision. Include necessary companion changes, or explicitly identify any omitted ones. Distinguish verification of the finding from testing the proposed patch; label untested patches. If the fix requires an unresolved design decision, explain the required change without inventing a patch.
- In **Spelling and grammar**, give each error's `file:line`, numbered the same way, the incorrect text, and the correction. Do not include these errors in the LOW count. If there are none, say exactly that.
- In **Commits**:
  - Start with one line that recommends one squashed commit or a series.
  - Give a table with one row per commit in order. Use the columns Commit (short SHA and
    subject), Action, and Reason.
  - Set Action to one of `ok`, `fix message`, `squash into <sha>`, `split`, or `reorder`.
  - Set Reason to `none` for `ok`. For any other Action, name the explicit rule or wording problem.
  - Put each replacement message in its own code block below the table.
  - If any commit needs a change, end the section by suggesting the clean-commits skill to apply
    the fixes.
  - If the series needs no change, write: `The commit series needs no changes.`
- List the LOW findings only in a LOW report that the calling skill asks for, or in a reply when the user asks for them. Include every LOW finding that the LOW count covers. State the count, then give each finding's `file:line`, the problem, and the suggested fix in complete prose. Add a `diff` block when the fix is small and unambiguous. If there are none, say exactly that.
- **MR only:** in Coverage, include excluded temporary CI commits and any attribution limitations from Section 3, plus fetch warnings required by `identify.md`.
- Include only findings, coverage, LOW counts, and information explicitly required by this procedure or the calling skill. Exclude praise, MR summaries, and design commentary. If there are no code findings at or above Style, say exactly that.
