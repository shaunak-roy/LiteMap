---
name: repo-hygiene
description: Keep the MultiSG git repo clean before any commit, push, branch or PR. Covers data and model weights, generated files, uv lock churn, the DovSG submodule, secrets, branch workflow and keeping the README in sync. Use before committing or opening a PR, and when adding, moving or renaming files.
---

# Repo hygiene

Run these checks before every commit. Report anything you skipped.

## 1. What is being committed

- `git status --porcelain` and `git diff --cached --stat`. Read the list; don't `git add -A` blindly.
- **Never commit:** photos/images (`*.jpg *.png *.jpeg`), model weights (`*.pt *.pth *.safetensors *.ckpt`), pickles (`*.pkl`), bags (`*.bag *.db3 *.mcap`), or anything under `outputs/`, `work/`, `fingerprints/`, `.venv/`, `.venv-dovsg/`. These are in `.gitignore`; if one shows up anyway, someone used `git add -f`. Unstage it.
- **No bytecode:** `__pycache__/` and `*.pyc` must not be tracked (`git ls-files | grep -E '__pycache__|\.pyc$'` should be empty).
- **Large files:** flag anything over ~1 MB (`git diff --cached --numstat`). Data goes on the GitHub release named `data`, not in git.

## 2. Lock-file churn

`scripts/setup-rgbd.sh` / `.ps1` run `uv add` each time, rewriting `pyproject.toml` and `uv.lock` for the local GPU. If those files changed and the task was not a deliberate dependency change, do not commit them; `git restore` them after confirming with the user.

## 3. Submodule

`third_party/DovSG` is pinned and must stay unmodified. If `git status` shows it as modified (new commits or dirty contents), do not commit the pointer change unless the user asked to bump it.

## 4. Secrets

No GitHub PATs, passwords, API keys, or `.env` files. On the shared CAEN machines use a PAT with an expiry and `git config credential.helper "cache --timeout=7200"`; never store credentials in the repo or in git config files that get committed.

## 5. Branches and PRs

- Work on a personal branch (`sid_files`, `roy_files`, ...) or a feature branch; PR into `main`. Do not commit directly to `main`.
- Only commit or push when the user asks.

## 6. Keep docs in sync

- Moving/renaming files or adding a module: update the README's **Repository layout** and **Status at a glance** tables in the same commit.
- Repo paths come from `src/multi_sg/paths.py`; don't hard-code `~/rob535/...` in new code.
- New CLI flags or scripts: update the README usage section.

End with a one-line verdict: CLEAN, or the list of problems found.
