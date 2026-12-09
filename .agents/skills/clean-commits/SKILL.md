---
name: clean-commits
description: >-
  Restructure a PETSc branch into an ordered, incremental commit series and verify each commit
  builds and passes its checks. Use when asked to clean up commits, reorder, split, or squash them,
  rewrite commit messages, or make a branch ready for a merge request.
argument-hint: <upstream ref | empty to detect origin/main or origin/release>
---

# Clean a PETSc branch's commit history

- Produce a series a reviewer reads top to bottom.
- Make each commit small, self-contained, and passing CI on its own.
- This skill implements `sec_clean_commit_history` in `doc/developers/contributing/developingmr.md`.
- Run from the repository root.
- `arch-name` is `arch-check-commits` unless the user supplies another. It is isolated from the
  working `PETSC_ARCH`.
- Do not push. `git push -f` overwrites the remote branch.

## 1. Establish the baseline

- Stop if `git status --porcelain --untracked-files=no` prints anything. Ask the user to commit
  or stash those changes. `git reset BASE` and `git checkout -- .` would commit or discard them.
- `UPSTREAM` is the upstream ref named in the request (`$ARGUMENTS`), or else the output of
  `lib/petsc/bin/maint/check-merge-branch.sh`.
- `BASE` is `git merge-base UPSTREAM HEAD`.
- Keep `BASE` as parent. Do not rebase onto a newer upstream.
- If the series already meets Sections 2 and 5, say so, rewrite nothing, and ask only about
  verification (Section 2).

```console
$ git log --stat BASE..HEAD          # subjects, authors, trailers, touched files
$ git rev-parse HEAD                 # record as OLD
$ git diff BASE HEAD -- . ':(exclude)*.out'   # the final tree's changes, read once
```

- Run the status check, the commands that set `UPSTREAM` and `BASE`, and the commands above in
  one shell command.
- Section 3 rebuilds from the final tree, so read its diff, not each commit's patch. The `--stat`
  listing shows which commit changed which file, `.out` files included. Read the patches of a file
  that several commits change only when the plan needs their original grouping.
- Preserve author, trailers, and any message content not reconstructable from the diff.

## 2. Choose squash or series, then order the commits

- Decide if one squashed commit suffices. Use one for a single logical change of reviewable size.
- Otherwise build a series in this order:
  1. Fixes and re-formats of existing code.
  2. Changes to existing code that the new feature needs.
  3. The new features, split as far as they decompose naturally.
- Prefer incremental commits. Do not over-split.
- Group related changes (e.g., same fix in two functions with its test).
- Keep orthogonal changes separate: no formatting hunks with logic.
- A separate format-only commit, for example re-wrapping text or turning prose into a list, is
  not over-splitting. Put it before the changes that edit the same text. Then the later diffs show
  only those changes. Keep the formatting in the change's commit when it mostly touches the lines
  that the change rewrites anyway.
- A test added by commit N must not exercise behavior that arrives in commit N+1. Splitting a
  feature across commits splits its test block and expected output too.

Before rewriting, ask the user to approve a plan and wait for the answer:

- Derive the plan from this branch's changes and the rules above. List its commits in order with
  subject and files. Offer an alternative only where the rules allow more than one choice.
- In the same prompt, propose checks for each commit from what it touches (Sections 6 and 7).
  Let the user change them.

## 3. Rebuild history from the final tree

Rebuild from the final tree. Do not replay the old commits with `git rebase -i`:

```console
$ git branch <branch>-backup         # cheap undo
$ git reset BASE                     # final tree in working tree, nothing staged, parent kept
$ git add <paths>                    # one commit's files
$ git commit
```

- `<branch>` is the output of `git branch --show-current`. If `<branch>-backup` exists, pick an
  unused name (for example `<branch>-backup2`). Never overwrite an earlier backup.
- To split one file across commits, commit its intermediate state, then restore the final state
  with `git restore --source=OLD -- <file>`. Do not use `git checkout OLD -- <file>`, which also
  stages the file.
- Write each message to a temporary file first. Then run the backup, the reset, every commit, and
  the check below in one shell command that stops at the first failure (`set -e`).

Then prove nothing was lost or gained:

```console
$ git diff OLD HEAD                  # empty unless step 3 below changed the final tree
```

- No later commit fixes an earlier one. When a commit fails verification, try these in order:
  1. Move existing hunks between commits, or reorder commits.
  2. Give the failing commit an intermediate state that a later commit replaces.
  3. Change the final tree, only if the same failure occurs at `OLD`. Report that diff.
- Steps 1 and 2 must leave `git diff OLD HEAD` empty. Fold each change into the commit of the new
  series that introduced the problem, then re-verify from that commit onward. The rebase keeps
  the earlier commits and their results:

  ```console
  $ git commit --fixup=<sha>
  $ GIT_SEQUENCE_EDITOR=: git rebase -i --autosquash BASE
  ```

## 4. Preserve authorship and trailers

- Keep the original author (`--author='Name <email>'`) when you split or squash commits.
- Preserve every trailer and its value. Make one exception: if a `Co-authored-by:` trailer credits
  an LLM, replace its key with `Assisted-by:`. Keep the value unchanged. Preserve human
  `Co-authored-by:` trailers.
- Check the rewritten range with:

  ```console
  $ python3 lib/petsc/bin/maint/check_commit_trailers.py BASE..HEAD
  ```

  The script checks only LLM `Co-authored-by:` trailers. It does not check authors or other
  trailers.

## 5. Write the messages

`AGENTS.md` is the authority for contribution writing. The rules below make its commit-message
requirements explicit for this skill. If the two texts differ, follow `AGENTS.md` and report the
difference.

Use this structure when the commit needs a body:

```none
Component: imperative one-line summary

- significant change
- significant change
```

### Subject

- Write one line of about 50 characters. Do not exceed 72 characters.
- Start with the affected component or package, followed by a colon and a space.
- Use the imperative after the prefix: `Fix bug`, not `Fixed bug`.
- Omit the body when the subject completely explains one self-contained change. A bug fix always
  needs a body for its console excerpt.

### Body

- Use a body when the change needs rationale, user impact, verification, or limitations that the
  subject cannot contain.
- List significant changes as bullets. Do not write paragraphs.
- Wrap body text at 72 characters. A bullet may use up to 90 characters to stay on one line.
- Explain the result and why it matters. Do not assume that the reader saw the original discussion.
- State the effect of a public API or behavior change on users.
- For a bug fix, include a short console excerpt that shows the failure. Include the relevant
  configure or build options, compiler commands, compiler diagnostics, run commands, or runtime
  errors. Put the excerpt in an indented block below the bullet that describes the fix. Keep it
  verbatim and omit unrelated output.
- Omit mechanical edits, such as formatting, renames, or comment rewording, unless they are the
  purpose of the commit.
- Do not add a bullet for an edit to a changelog file (`doc/changes/dev.md` or
  `src/binding/petsc4py/CHANGES.rst`).
- Preserve accurate original wording when it explains the change. Rewrite text that violates these
  rules.
- Do not break trailers, URLs, commands, code blocks, or tables to meet the wrapping limit.
- Keep compiler output and other logs verbatim. The bullet and wrapping rules do not apply to them.

### Other style rules

- Write `Git` with an uppercase G. Preserve case in literal commands and code.
- Write in plain structure: active voice, one idea per sentence, no semicolons, no phrasal verbs.
- Credit LLM assistance with an `Assisted-by:` trailer that names the tool and model. Never use
  `Co-authored-by:` for an LLM.

## 6. Verify commits

- Verify each commit with the checks the user approved in Section 2.
- Run the checks of all commits that need no build, such as documentation-only or CI-only
  commits, in one shell command. Read their files with `git show <sha>:<path>` instead of checking
  each commit out.
- For the commits that need a build, run the chain below. Configure once. Re-run configure only
  for `configure` or `config/` changes. Read [petsc-configure](../petsc-configure/SKILL.md) and
  [petsc-build](../petsc-build/SKILL.md) only when a step fails.

```console
$ ./configure PETSC_ARCH=arch-name
$ make PETSC_ARCH=arch-name checkbadSource      # every commit, before any build
$ make PETSC_ARCH=arch-name checkclangformat    # every commit, before any build
$ make PETSC_ARCH=arch-name fortranbindings     # after every checkout, arch-name/ftn/** is stale
$ make PETSC_ARCH=arch-name all
$ make PETSC_ARCH=arch-name check               # smoke test only, see Section 7
```

- After configure, run `checkbadSource` and `checkclangformat` on every commit in one shell loop,
  before any build. They take seconds, so their failures are fixed before the builds start.
- Then build and check all the commits in order, in one tree (incremental builds), in one shell
  loop that stops at the first failure. Do not use one shell command per commit.
- In the loop, for each commit:
  - Check it out and run `make PETSC_ARCH=arch-name cleantest` to remove stale test artifacts.
  - Send each step's output to a log file, and print one line for the commit.
  - On a failure, print the log path and the first errors (`grep -n -m 20 -i error <log>`). Read
    more of the log only when those lines do not explain the failure.
- If the loop can run longer than the command timeout of your agent, run it in the background and
  wait for its completion notice. Do not poll its output.
- For many compiled-code commits, divide them among up to 3 worktrees
  (`git worktree add --detach ../petsc-check-N <commit>`), each with its own `arch-name`. Run
  one loop per worktree as a parallel background job. Use sub-agents only when your agent cannot
  run background jobs. Remove the worktrees when done.
- `checkclangformat` reformats files in place and fails if any file changed. Handle the failure as
  Section 3 describes, then run `git checkout -- .` before the next checkout. See
  [petsc-lint](../petsc-lint/SKILL.md).

## 7. Extra verification the commit's content demands

For a commit where the user approved tests, add the checks for each trigger:

- External package interface changed, or a changed test needs one: add `--download-<package>` and
  its dependencies to the `arch-name` configure, and report them. Run the chain, then only the
  package's tests that exercise the commit's changes. Intersect the package requirement with a
  test-name glob from the changed directories, or an argument glob for the options that select the
  changed code. `query='requires|name'` with `queryval='hypre,glob'` selects tests that match
  both.

  ```console
  $ make PETSC_ARCH=arch-name print-test query='requires|name' queryval='hypre,mat_tests*'
  $ make PETSC_ARCH=arch-name print-test query='requires|args' queryval='hypre,*pc_type*hypre*'
  $ make PETSC_ARCH=arch-name TIMEOUT=600 test query='requires|args' queryval='hypre,*pc_type*hypre*'
  ```

  Run all the package's tests (`query='requires' queryval='<package>'`) only when the commit
  changes how PETSc configures or downloads the package
  (`config/BuildSystem/config/packages/<package>.py`).
- petsc4py changed: add `--with-petsc4py=1` to the `arch-name` configure. Run the chain
  (`make all` builds petsc4py), then
  `PETSC_ARCH=arch-name mpiexec -n 4 python src/binding/petsc4py/test/runtests.py -k <pattern>`,
  for example `-k test_mat_dense`. Check the result as
  [petsc-test](../petsc-test/SKILL.md#petsc4py-tests) describes.
- Tests or tutorials changed: run the selection in `arch-name`. Several failure modes look like a
  pass, so read the result as [petsc-test](../petsc-test/SKILL.md#read-the-result) describes.
  Always pass `TIMEOUT=600` to `make test`. Each test reports a run and a `diff-` result. Send the
  output of `make test` to a log file, and print only the failure lines and the count of passed
  results:

  ```console
  $ make PETSC_ARCH=arch-name TIMEOUT=600 test search='*pattern*'   # a glob over the test path
  $ make PETSC_ARCH=arch-name TIMEOUT=600 test search='*mat*tests*ex254*' > test.log 2>&1
  $ grep '^ *ok ' test.log | grep -vc '# SKIP'  # pass lines start with a space
  $ grep -E '^not ok|^# (FAILED|No test results)' test.log
  ```

## 8. Report

- Per commit: subject, what moved, and verification result with test selection.
- Squash or series, and why.
- What was reordered, split, squashed, or dropped.
- Tree vs backup: identical, or the `git diff OLD HEAD` output and the commit that carries each fix.
- The backup name, the undo command `git reset --hard <branch>-backup`, and the cleanup command
  `git branch -D <branch>-backup` for after the MR merges.
