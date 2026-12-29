# mbrl-lib (M2BRL-Lib)

## Description

Modernized-MBRL-Lib is a fork of the original Facebook Research MBRL-Lib, a toolbox for
developing model-based reinforcement learning algorithms. The fork adds support for Tensordict
and the TorchRL replay buffer, PyTorch-Lightning and the latest hydra versions.

## Layout

- `mbrl/` contains repository source code.
- `tests/` contains tests files.
- `exp/` contains runtime produced data such as experimental log, plot and trained model.

## Terminology

- **DNA**: Dockerized-NorLab project application.
- **RLRC**: _RedLeader-research-codebase_. It uses this repository as the git submodule
  `utilities/mbrl-lib`.

## Branches and commits

- Bleeding edge: `dev`
- Release: `main`
- Pre-release: `beta`

## YouTrack

- Project key: `RLRP`
- Execution-start state: `In Progress`
- Review state: `To Review`

## How to run tests

Run the tests from the RLRC repository root in its DNA `develop` service. The `mbrl-lib`
submodule is mounted at `$DN_PROJECT_PATH/utilities/mbrl-lib` inside the container.

```shell
# Core and algorithm tests
dna exec -- bash -c 'cd $DN_PROJECT_PATH/utilities/mbrl-lib && python -m pytest --rootdir $DN_PROJECT_PATH/utilities/mbrl-lib/tests $DN_PROJECT_PATH/utilities/mbrl-lib/tests/core'
dna exec -- bash -c 'cd $DN_PROJECT_PATH/utilities/mbrl-lib && python -m pytest --rootdir $DN_PROJECT_PATH/utilities/mbrl-lib/tests $DN_PROJECT_PATH/utilities/mbrl-lib/tests/algorithms'
# One test file
dna exec -- bash -c 'cd $DN_PROJECT_PATH/utilities/mbrl-lib && python -m pytest -v --rootdir $DN_PROJECT_PATH/utilities/mbrl-lib/tests $DN_PROJECT_PATH/utilities/mbrl-lib/tests/core/test_<module>.py'
```
