# Development Conventions

## Branch names
Allowed prefixes only: `feature/` or `refactor/`, followed by a short description with hyphens, e.g. `feature/add-limit-cycle` or `refactor/get-isochrones`.

## Commit messages
Prefix depending on the branch: `feature:` or `refactor:`. Subject line in imperative mood, max 50 characters, e.g. `feature: Add limit cycle support`.

## Language
English throughout for code, comments, commits, and documentation. Mathematical proper names and technical terms are preserved (e.g. `eigenvalue`, `isochrone`).

## PR descriptions
Write the description in English. Reference to an issue is not mandatory. Fixed structure:

1. **Why** — sentence form, max 3 sentences.
2. **What** — bullet points.
3. **Breaking changes** — bullet points. Omit this section if there are no breaking changes.

No reference to checks in the description.

## Pull requests
Each PR consists of exactly one commit, based on the current remote `main`. After code changes during the PR, update the PR description to match the final state of the code.

## Verifications
All verifications that run in CI should be run locally before committing.

## Tests
No obligation, but a strong incentive. New features should come with tests. For refactors, check whether existing tests cover the risk; if not, write new tests for possible side effects. Do not force new tests if they would duplicate existing test cases.

## Typing
`mypy` applies strictly to new code. Type hints are also desired for private methods.

## Dependencies
Add new Python packages only after consultation. Updating `uv.lock` is a separate task.
