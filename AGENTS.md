# mbrl-lib (M2BRL-Lib)

## Description

Modernized-MBRL-Lib is a fork of the original Facebook Research MBRL-Lib, a toolbox for
developing model-based reinforcement learning algorithms. The fork adds support for Tensordict
and the TorchRL replay buffer, PyTorch-Lightning and the latest hydra versions.

## Layout

- `mbrl/` contains repository source code.
- `tests/` contains tests files.
- `exp/` contains runtime produced data such as experimental log, plot and trained model.
- `.junie/plans/` contains the plans and `.junie/ai_artifact/reports/` the reports. Older
  references to `.junie/active_plans/`, `.junie/ai_artifact/plans/` or
  `.junie/ai_ignored/archive_plans/` now mean `.junie/plans/`; the file names did not change.

## Terminology

- **DNA**: Dockerized-NorLab project application.
- **RLRC**: _RedLeader-research-codebase_. It uses this repository as the git submodule
  `utilities/mbrl-lib`.

## Branches and commits

- Bleeding edge: `dev`
- Release: `main`
- Pre-release: `beta`
- Create a branch only when the user asks for one. Branch from the bleeding-edge branch.
- Name a branch `<type>-<short-description>-<ISSUE-ID>`, where `<type>` is a Conventional Commits
  type, e.g. `feat-modernize-mbrl-lib-RLRP-510`.
- Never commit to a release, pre-release or bleeding-edge branch; send changes there through a
  pull request.
- Commit only when the user asks. Use a Conventional Commits message with `[ISSUE-ID]` in the
  subject.

## YouTrack

- Project key: `RLRP`
- Execution-start state: `In Progress`
- Review state: `To Review`

Use these state names exactly and verify that they are permitted by the YouTrack field schema.

## How to run tests

```shell
# Core and algorithm tests
python -m pytest tests/core
python -m pytest tests/algorithms
# One test file
python -m pytest -v tests/core/test_<module>.py
```
