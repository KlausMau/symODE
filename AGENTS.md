# Agents.md — symODE

This repository contains no separate agent instructions. All relevant information is centralized:

- **Development conventions**: see [`.agents/development-conventions.md`](./.agents/development-conventions.md).
- **Project, dependencies, scripts**: see [`pyproject.toml`](./pyproject.toml).
- **Public API**: package under [`symode/`](./symode), entry point [`symode/__init__.py`](./symode/__init__.py).
- **GitHub remote**: https://github.com/KlausMau/symODE

How to verify changes locally is described in the [`README.md`](./README.md) under "Development".

## Working with agents

To keep parallel agents from stepping on each other, each agent works in its own git worktree:

    git worktree add ../symODE-<agent> main
    # work and commit
    git worktree remove ../symODE-<agent>

Do not commit or push directly on the shared main checkout. Use a dedicated worktree per agent/task and merge via pull request.
