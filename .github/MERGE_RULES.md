# Merge rules

A pull request into `main` is merged automatically only when every job in the
`smoke` workflow passes on the PR's latest commit. That workflow covers:

- **lint**: ruff (syntax errors, undefined names, invalid comparisons)
- **smoke**: `scripts/smoke.sh`, which runs the unit tests and then the full pipeline end to end

How it works: `.github/workflows/automerge.yml` runs after `smoke` completes.
If it succeeded on a pull request, it squash-merges that PR, pinned to the exact
commit that was tested. It skips draft PRs (mark the PR ready for review to opt
in), PRs into other branches, PRs from forks, and PRs labelled `no-automerge`.
The merge step runs from the default branch, so a PR cannot change its own rule.

A PR that changes files under `.github/workflows/` cannot be merged by the
workflow's own token (GitHub blocks it); merge those by hand once the checks pass.
