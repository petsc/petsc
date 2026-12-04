- Always write the report to `ai-review.html`, with a title, including when there are no findings.
- Always write the LOW report that Section 5 of `review-procedure.md` describes to `ai-review-low.html`, with a title, including when there are no LOW findings.
- In `ai-review.html`, give the Commits section and the Spelling and grammar section from Section 5 of `review-procedure.md` their own headings.
- In `ai-review.html`, replace item 3 of the report order with only the LOW count, as a link to `ai-review-low.html`, for example `3 LOW findings`. Show the count even when it is 0.
- Show each commit's Action as a colored label: green for `ok`, amber for `fix message`, and red for the rest.
- Put each finding's patch in its own `<pre class="patch">` right after that finding, as an HTML-escaped diff that `git apply --check` accepts, with no other markup inside.
  - Generate all patches with one script from the reviewed revision, for example a Python snippet that reads each file with `git show <MR_HEAD_SHA>:<path>` and emits the hunk.
  - Check each patch in that same shell command, rather than hand-writing hunks and re-checking them after every edit.
  - Check against the reviewed revision, not the working tree, which can differ from it in CI. Run the first command once, then the second for each patch:
    ```
    GIT_INDEX_FILE=<tmp> git read-tree <MR_HEAD_SHA>
    GIT_INDEX_FILE=<tmp> git apply --cached --check <patch>
    ```
- Compose each report fully before writing it, and write it once; do not re-read a written report and edit it repeatedly.
- Write each report as a complete HTML document with `<head>` and `<body>`. Do not add styling or scripts for the patches, or a footnote: the finalize step below adds them.
- After writing both reports, run this as a single shell command, with the values actually used for this review:
  ```
  python3 lib/petsc/bin/maint/ai_review_finalize.py --agent '<agent and version>' --model '<model>' --effort '<effort>' --mr <MR_IID>
  ```
  - Omit an option whose value is unknown.
  - Pass `--effort "$CLAUDE_EFFORT"` only when Claude performed the review.
  - Do not infer the agent or model from installed executables or unrelated environment settings.
  - The script adds the styling and script of `patch.html`, which color the patch lines and add a Copy button to each patch. It also adds a footnote with these values, the date and time, and the `CI_PIPELINE_ID` and `CI_JOB_ID` environment variables.
- Print only a summary to stdout, not the full report:
  - one line per code finding, with its severity, `file:line`, and problem
  - one line per commit whose Action is not `ok`
  - the LOW count
  - the paths of both reports
