# Plan: Eliminate Unnecessary numpy→torch Roundtrips

**Date**: 2026-03-04  
**Scope**: `mbrl.util.replay_buffer`, `mbrl.models.one_dim_tr_model`, `mbrl.models.model`,
`mbrl.models.model_env`, `mbrl.util.torchrl_util`, `mbrl.util.common`, `mbrl.types`,
`mbrl.algorithms.mbpo`

---

## 1. Overview

The `mbrl-lib` codebase stores data internally as **torch tensors** (in `TensorStorage`),
but the public API converts everything back to **numpy** via `tensordict_to_transition_batch`
before yielding it to consumers. Those consumers then immediately convert back to torch via
`model_util.to_tensor()` or `Normalizer._to_tensor()`. This plan eliminates these
unnecessary roundtrips while maintaining full backward compatibility for downstream code
that still uses numpy.

### The Current Roundtrip Chain

```
gym (numpy) → ReplayBuffer.add() → torch (TensorStorage)
                                          ↓
                          _batch_from_indices / get_all / sample
                                          ↓
                      tensordict_to_transition_batch → numpy (TransitionBatch)
                                          ↓
                              TransitionIterator yields numpy batches
                                          ↓
                      _process_batch / _get_model_input / update_normalizer
                                          ↓
                              to_tensor() → torch (again)
```

### Target State

```
gym (numpy) → ReplayBuffer.add() → torch (TensorStorage)
                                          ↓
                          _batch_from_indices / get_all / sample
                                          ↓
                      tensordict_to_transition_batch → torch (TransitionBatch)
                                          ↓
                              TransitionIterator yields torch batches
                                          ↓
                      _process_batch / _get_model_input / update_normalizer
                                          ↓
                              already torch — no conversion needed
```

---

## 2. Numpy Fallback & Warning Strategy

### 2.1 — Design Principle

`TransitionBatch` fields are typed as `TensorType = Union[torch.Tensor, np.ndarray]`.
After this refactoring, the **primary path** will produce torch tensors. However, legacy
downstream code (user code, super-project code) may still call numpy operations on
`TransitionBatch` fields. We must:

1. **Not break** existing code that accesses `.obs`, `.act`, etc. as numpy arrays.
2. **Warn** users when a numpy fallback is triggered, guiding them to update their code.

### 2.2 — `TransitionBatch` Numpy Fallback Properties

Add optional numpy-returning properties with deprecation warnings to `TransitionBatch`:

```python
@dataclass
class TransitionBatch:
    obs: Optional[TensorType]
    act: Optional[TensorType]
    next_obs: Optional[TensorType]
    rewards: Optional[TensorType]
    terminateds: Optional[TensorType]
    truncateds: Optional[TensorType]

    def __len__(self):
        return self.obs.shape[0]

    @staticmethod
    def _to_numpy_with_warning(val: TensorType, field_name: str) -> np.ndarray:
        """Convert a tensor to numpy, emitting a performance warning."""
        if isinstance(val, torch.Tensor):
            warnings.warn(
                f"TransitionBatch.{field_name} was accessed as numpy but the data "
                f"is stored as a torch.Tensor. This triggers a CPU copy. "
                f"Consider using torch operations directly for better performance. "
                f"To suppress this warning, access the field directly "
                f"(e.g., batch.obs) which now returns a torch.Tensor.",
                stacklevel=3,
                category=UserWarning,
            )
            return val.detach().cpu().numpy()
        return np.asarray(val)

    def obs_numpy(self) -> np.ndarray:
        return self._to_numpy_with_warning(self.obs, "obs")

    def act_numpy(self) -> np.ndarray:
        return self._to_numpy_with_warning(self.act, "act")

    # ... etc. for all fields
```

### 2.3 — `model_util.to_tensor` Warning

Update `model_util.to_tensor` to emit a performance warning when it receives a
`torch.Tensor` that is already on the correct device (indicating a no-op conversion that
could be skipped by the caller):

```python
def to_tensor(x: mbrl.types.TensorType) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x  # Already a tensor — no warning needed, this is the fast path
    elif isinstance(x, np.ndarray):
        warnings.warn(
            "model_util.to_tensor received a numpy array. If this data originated "
            "from a ReplayBuffer or TransitionIterator, consider updating your code "
            "to work with torch tensors directly for better performance.",
            UserWarning,
            stacklevel=2,
        )
        return torch.from_numpy(x)
    else:
        raise ValueError("Input must be torch.Tensor or np.ndarray.")
```

### 2.4 — `ReplayBuffer` Output Mode

Add a class-level flag to `ReplayBuffer` to control output format, defaulting to torch:

```python
class ReplayBuffer:
    # Class-level default: new code gets torch tensors
    _default_output_torch: bool = True

    def __init__(self, ..., output_torch: Optional[bool] = None):
        ...
        self._output_torch = output_torch if output_torch is not None else self._default_output_torch
```

When `_output_torch=False`, the buffer falls back to the legacy numpy behavior and emits
a one-time `FutureWarning`:

```python
if not self._output_torch:
    warnings.warn(
        "ReplayBuffer is returning numpy arrays. This mode is deprecated and "
        "will be removed in a future version. Set output_torch=True or omit "
        "the parameter to use torch tensors.",
        FutureWarning,
        stacklevel=2,
    )
```

---

## 3. Site-by-Site Changes

### Site 1: `torchrl_util.tensordict_to_transition_batch`

**File**: `mbrl/util/torchrl_util.py` (lines 45–72)

**Problem**: Calls `.detach().cpu().numpy()` on every field unconditionally.

**Changes**:
1. Add a `as_torch: bool = True` parameter.
2. When `as_torch=True`, return `TransitionBatch` with torch tensors (just extract from
   `TensorDict` without numpy conversion).
3. When `as_torch=False`, use the existing numpy conversion path.

```python
def tensordict_to_transition_batch(
    td: TensorDict, as_torch: bool = True
) -> TransitionBatch:
    if as_torch:
        def _extract(x):
            return x.detach() if x.requires_grad else x
    else:
        def _extract(x):
            return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x

    return TransitionBatch(
        obs=_extract(td["observation"]),
        act=_extract(td["action"]),
        next_obs=_extract(td["next", "observation"]),
        rewards=_extract(td["next", "reward"].squeeze(-1))
        if td["next", "reward"].shape[-1] == 1
        else _extract(td["next", "reward"]),
        terminateds=_extract(td["next", "terminated"].squeeze(-1))
        if td["next", "terminated"].shape[-1] == 1
        else _extract(td["next", "terminated"]),
        truncateds=_extract(td["next", "truncated"].squeeze(-1))
        if td["next", "truncated"].shape[-1] == 1
        else _extract(td["next", "truncated"]),
    )
```

**Files changed**: `mbrl/util/torchrl_util.py`

---

### Site 2: `ReplayBuffer._batch_from_indices` / `get_all` / `sample`

**File**: `mbrl/util/replay_buffer.py`

**Problem**: These methods call `tensordict_to_transition_batch(td)` which converts to
numpy.

**Changes**:
1. Pass `as_torch=self._output_torch` to `tensordict_to_transition_batch`.
2. Update `_batch_from_indices`, `get_all`, `sample`, and `sample_trajectory`.

```python
def _batch_from_indices(self, indices: Sized) -> TransitionBatch:
    td = self._torchrl_rb.storage[indices]
    return tensordict_to_transition_batch(td, as_torch=self._output_torch)

def get_all(self, shuffle: bool = False) -> TransitionBatch:
    ...
    td = self._torchrl_rb.storage[:int(self.num_stored)]
    if shuffle:
        indices = self._rng.permutation(len(td))
        td = td[indices]
    return tensordict_to_transition_batch(td, as_torch=self._output_torch)

def sample(self, batch_size: int) -> TransitionBatch:
    td = self._torchrl_rb.sample(batch_size)
    return tensordict_to_transition_batch(td, as_torch=self._output_torch)
```

**Files changed**: `mbrl/util/replay_buffer.py`

---

### Site 3: `ReplayBuffer.save` / `ReplayBuffer.load` — Migrate to Torch Format

**File**: `mbrl/util/replay_buffer.py` (lines 649–684)

**Problem**: `save()` converts torch storage to numpy via `tensordict_to_transition_batch`
to call `np.savez`. `load()` reads numpy from `.npz`, wraps in `TransitionBatch`, converts
to `TensorDict` via `transition_batch_to_tensordict`, then extends the buffer. This creates
an unnecessary numpy round-trip at checkpoint I/O time and is inconsistent with the
Normalizer's already-completed migration from pickle to torch format.

**Changes** (two-phase, backward-compatible — same pattern as Normalizer pickle→torch
migration):

#### 3a. New primary format: `replay_buffer.pt`

Change `save()` to write a `.pt` file using `torch.save` directly on the `TensorDict`
slice, plus metadata (`num_stored`, `cur_idx`, `trajectory_indices`). This eliminates the
numpy round-trip entirely.

```python
_BUFFER_FNAME = "replay_buffer.pt"
_LEGACY_BUFFER_FNAME = "replay_buffer.npz"

def save(self, save_dir):
    save_dir = pathlib.Path(save_dir)
    all_td = self._torchrl_rb.storage[:int(self.num_stored)]
    torch.save(
        {
            "tensordict": all_td.cpu(),
            "num_stored": int(self.num_stored),
            "cur_idx": int(self.cur_idx),
            "trajectory_indices": self.trajectory_indices,
        },
        save_dir / self._BUFFER_FNAME,
    )
```

#### 3b. Backward-compatible fallback in `load()`

If the `.pt` file does not exist but the legacy `.npz` file does, `load()` falls back to
reading the `.npz` file and emits a `FutureWarning` telling the user to re-save.

```python
def load(self, load_dir):
    load_dir = pathlib.Path(load_dir)
    pt_path = load_dir / self._BUFFER_FNAME
    npz_path = load_dir / self._LEGACY_BUFFER_FNAME

    if pt_path.exists():
        data = torch.load(pt_path, weights_only=False)
        td = data["tensordict"]
        self.num_stored = data["num_stored"]
        self.cur_idx = data["cur_idx"]
        if data.get("trajectory_indices") is not None:
            self.trajectory_indices = data["trajectory_indices"]
        # Write directly into storage
        self._storage[:len(td)] = td
    elif npz_path.exists():
        warnings.warn(
            f"Loading replay buffer from legacy numpy format "
            f"'{self._LEGACY_BUFFER_FNAME}'. Please re-save to migrate "
            f"to the new '{self._BUFFER_FNAME}' format.",
            FutureWarning,
        )
        data = np.load(npz_path, allow_pickle=True)
        self.num_stored = int(data["num_stored"])
        self.cur_idx = int(data["cur_idx"])
        batch = TransitionBatch(
            obs=data["obs"], act=data["action"], next_obs=data["next_obs"],
            rewards=data["reward"], terminateds=data["terminated"],
            truncateds=data["truncated"],
        )
        td = transition_batch_to_tensordict(batch)
        self._torchrl_rb.extend(td)
        if "trajectory_indices" in data and len(data["trajectory_indices"]):
            self.trajectory_indices = data["trajectory_indices"].tolist()
    else:
        raise FileNotFoundError(
            f"No replay buffer found at '{pt_path}' or '{npz_path}'."
        )
```

#### 3c. Remove legacy `.npz` write

`save()` will no longer write the `.npz` file. Only the `.pt` file is written.

#### 3d. Constants

```python
_BUFFER_FNAME = "replay_buffer.pt"            # new primary format
_LEGACY_BUFFER_FNAME = "replay_buffer.npz"    # fallback (read-only)
```

**Files changed**: `mbrl/util/replay_buffer.py`

---

### Site 4: `ReplayBuffer.add` / `add_batch`

**File**: `mbrl/util/replay_buffer.py` (lines 558–616)

**Problem**: `add()` wraps scalars in `np.array`, creates a numpy `TransitionBatch`, then
`add_batch` converts to `TensorDict` via `transition_batch_to_tensordict`. This is the
gym→buffer boundary where numpy input is expected and correct.

**Changes**:
1. Accept both numpy and torch inputs in `add()` and `add_batch()` type hints.
2. In `add()`, use `torch.as_tensor` instead of `np.array` to avoid the numpy
   intermediate when the input is already a tensor.
3. In `add_batch()`, use `torch.as_tensor` on each field before writing to storage,
   bypassing the `transition_batch_to_tensordict` call entirely.

```python
def add(self, obs, action, next_obs, reward, terminated, truncated):
    obs = torch.as_tensor(np.asarray(obs))
    action = torch.as_tensor(np.asarray(action))
    next_obs = torch.as_tensor(np.asarray(next_obs))
    # ... write directly to storage ...

def add_batch(self, obs, action, next_obs, reward, terminated, truncated):
    # Accept both numpy and torch
    obs = torch.as_tensor(np.asarray(obs)) if not isinstance(obs, torch.Tensor) else obs
    ...
```

**Files changed**: `mbrl/util/replay_buffer.py`

---

### Site 5: `OneDTransitionRewardModel.update_normalizer`

**File**: `mbrl/models/one_dim_tr_model.py` (lines 158–178)

**Problem**: Concatenates in numpy before calling normalizer which converts to torch.

**Changes**:
```python
def update_normalizer(self, batch: mbrl.types.TransitionBatch):
    if self.input_normalizer is None:
        return
    obs = model_util.to_tensor(batch.obs)
    action = model_util.to_tensor(batch.act)
    if obs.ndim == 1:
        obs = obs.unsqueeze(0)
        action = action.unsqueeze(0)
    if self.obs_process_fn:
        obs = self.obs_process_fn(obs)
    model_in = torch.cat([obs, action], dim=obs.ndim - 1)
    self.input_normalizer.update_stats(model_in)
```

**Files changed**: `mbrl/models/one_dim_tr_model.py`

---

### Site 6: `OneDTransitionRewardModel._get_model_input` and `_process_batch`

**File**: `mbrl/models/one_dim_tr_model.py` (lines 102–150)

**Problem**: Both methods have identical boilerplate: `to_tensor()` + MPS float64 guard +
`.to(device)`, scattered across 15+ lines.

**Changes**:
1. Extract a private `_ensure_tensor(self, val)` helper on `OneDTransitionRewardModel`
   that handles `to_tensor` + MPS guard + device placement in one call.
2. Simplify `_get_model_input` and `_process_batch` to use this helper.
3. Also simplify `forward`, `sample`, and `reset` which have the same pattern.

```python
def _ensure_tensor(self, val: mbrl.types.TensorType) -> torch.Tensor:
    """Convert to tensor on model device, handling MPS float64."""
    if not isinstance(val, torch.Tensor):
        val = model_util.to_tensor(val)
    if self.device.type == "mps" and val.dtype == torch.float64:
        val = val.float()
    return val.to(self.device)

def _get_model_input(self, obs, action):
    if self.obs_process_fn:
        obs = self.obs_process_fn(obs)
    obs = self._ensure_tensor(obs)
    action = self._ensure_tensor(action)
    model_in = torch.cat([obs, action], dim=obs.ndim - 1)
    if self.input_normalizer:
        model_in = self.input_normalizer.normalize(model_in).float().to(self.device)
    return model_in

def _process_batch(self, batch, _as_float=False):
    obs, action, next_obs, reward, _, _ = batch.astuple()
    if self.target_is_delta:
        target_obs = self._ensure_tensor(next_obs) - self._ensure_tensor(obs)
        for dim in self.no_delta_list:
            target_obs[..., dim] = self._ensure_tensor(next_obs)[..., dim]
    else:
        target_obs = self._ensure_tensor(next_obs)

    model_in = self._get_model_input(obs, action)
    if self.learned_rewards:
        reward = self._ensure_tensor(reward).unsqueeze(reward.ndim if isinstance(reward, torch.Tensor) else np.ndim(reward))
        target = torch.cat([target_obs, reward], dim=-1)
    else:
        target = target_obs

    return model_in.float(), target.float()
```

**Files changed**: `mbrl/models/one_dim_tr_model.py`

---

### Site 7: `ModelEnv.evaluate_action_sequences` and `ModelEnv.reset`

**File**: `mbrl/models/model_env.py` (lines 61–84, 144–190)

**Problem**:
- `evaluate_action_sequences` uses `np.tile` then passes numpy to `reset`.
- `reset` forces `.astype(np.float32)` on input before model's `reset` converts to torch.

**Changes**:

```python
def reset(self, initial_obs_batch, return_as_np=True):
    if isinstance(self.dynamics_model, mbrl.models.OneDTransitionRewardModel):
        assert len(initial_obs_batch.shape) == 2
    with torch.no_grad():
        if isinstance(initial_obs_batch, np.ndarray):
            initial_obs_batch = torch.from_numpy(
                initial_obs_batch.astype(np.float32)
            ).to(self.dynamics_model.device)
        model_state = self.dynamics_model.reset(initial_obs_batch, rng=self._rng)
    self._return_as_np = return_as_np
    return model_state if model_state is not None else {}

def evaluate_action_sequences(self, action_sequences, initial_state, num_particles):
    with torch.no_grad():
        ...
        # Use torch.tile instead of np.tile
        if isinstance(initial_state, np.ndarray):
            initial_state = torch.from_numpy(
                initial_state.astype(np.float32)
            ).to(self.dynamics_model.device)
        initial_obs_batch = initial_state.unsqueeze(0).expand(
            num_particles * population_size, *initial_state.shape
        ).clone()
        model_state = self.reset(initial_obs_batch, return_as_np=False)
        ...
```

**Files changed**: `mbrl/models/model_env.py`

---

### Site 8: `Model._process_batch`

**File**: `mbrl/models/model.py` (lines 53–74)

**Problem**: The base `Model._process_batch` has the same `to_tensor` + MPS guard +
device pattern as `OneDTransitionRewardModel`.

**Changes**: The `_convert` helper already handles this correctly. After Site 2 (replay
buffer returns torch), the `to_tensor` call inside `_convert` becomes a no-op for the
common case. No structural change needed, but update `to_tensor` to be a fast pass-through
for tensors (see Section 2.3).

**Files changed**: `mbrl/models/util.py` (update `to_tensor`)

---

### Site 9: `mbpo.maybe_replace_sac_buffer`

**File**: `mbrl/algorithms/mbpo.py` (lines 88–120)

**Problem**: Calls `sac_buffer.get_all().astuple()` then passes fields to
`new_buffer.add_batch()`. After Site 2, `get_all()` returns torch tensors. `add_batch()`
must accept torch tensors (see Site 4).

**Changes**: After Sites 2 and 4 are implemented, this code works without modification
because:
- `get_all()` returns torch `TransitionBatch`
- `astuple()` returns torch tensors
- `add_batch()` accepts torch tensors (updated in Site 4)

No code change needed here, but verify in integration tests.

**Files changed**: None (covered by integration test)

---

### Site 10: `ObsProcessFnType` Type Hint

**File**: `mbrl/types.py` (line 13)

**Problem**: `ObsProcessFnType = Callable[[np.ndarray], np.ndarray]` forces numpy at the
observation processing boundary.

**Changes**:
```python
ObsProcessFnType = Callable[[TensorType], TensorType]
```

This allows `obs_process_fn` implementations to accept and return either numpy or torch.
Existing implementations that only handle numpy will still work because `TensorType`
includes `np.ndarray`.

**Files changed**: `mbrl/types.py`

---

## 4. Unit Tests

Create `tests/core/test_numpy_torch_roundtrip.py` with the following test cases:

### 4.1 — `TransitionBatch` Tensor Support

| Test | Description |
|:-----|:------------|
| `test_transition_batch_torch_fields` | Create `TransitionBatch` with torch tensors, verify `len()`, `astuple()`, `__getitem__` work |
| `test_transition_batch_numpy_fields` | Create `TransitionBatch` with numpy arrays, verify same operations work (backward compat) |
| `test_transition_batch_mixed_fields` | Create with mix of torch and numpy, verify operations work |
| `test_transition_batch_add_new_batch_dim_torch` | Verify `add_new_batch_dim` works with torch tensors |

### 4.2 — `tensordict_to_transition_batch`

| Test | Description |
|:-----|:------------|
| `test_tensordict_to_batch_as_torch_true` | Verify output fields are `torch.Tensor` when `as_torch=True` |
| `test_tensordict_to_batch_as_torch_false` | Verify output fields are `np.ndarray` when `as_torch=False` |
| `test_tensordict_to_batch_default_is_torch` | Verify default behavior returns torch tensors |
| `test_tensordict_roundtrip_values` | Verify values are preserved through `transition_batch_to_tensordict` → `tensordict_to_transition_batch` |

### 4.3 — `ReplayBuffer` Output Mode

| Test | Description |
|:-----|:------------|
| `test_replay_buffer_get_all_returns_torch` | Default `get_all()` returns `TransitionBatch` with torch tensor fields |
| `test_replay_buffer_sample_returns_torch` | Default `sample()` returns torch tensor fields |
| `test_replay_buffer_batch_from_indices_returns_torch` | Verify internal `_batch_from_indices` returns torch |
| `test_replay_buffer_output_torch_false` | With `output_torch=False`, verify numpy arrays are returned |
| `test_replay_buffer_output_torch_false_warning` | With `output_torch=False`, verify `FutureWarning` is emitted |
| `test_replay_buffer_add_accepts_torch` | Verify `add()` works when given torch tensors |
| `test_replay_buffer_add_batch_accepts_torch` | Verify `add_batch()` works when given torch tensors |
| `test_replay_buffer_add_accepts_numpy` | Verify `add()` still works with numpy (backward compat) |
| `test_replay_buffer_save_load_roundtrip` | Save and load, verify data integrity |
| `test_replay_buffer_save_creates_pt_file` | Verify `replay_buffer.pt` exists after save, and `replay_buffer.npz` does NOT |
| `test_replay_buffer_load_legacy_npz_fallback` | Manually create a legacy `replay_buffer.npz`, verify `load()` reads it and emits `FutureWarning` |
| `test_replay_buffer_load_missing_file_raises` | Verify `FileNotFoundError` when neither `.pt` nor `.npz` exists |
| `test_replay_buffer_save_load_with_trajectories` | Save and load buffer with trajectory indices, verify they are preserved |

### 4.4 — `model_util.to_tensor` Fast Path

| Test | Description |
|:-----|:------------|
| `test_to_tensor_torch_passthrough` | Verify torch input is returned as-is (no copy) |
| `test_to_tensor_numpy_converts` | Verify numpy input is converted to torch |
| `test_to_tensor_numpy_warning` | Verify `UserWarning` is emitted for numpy input |

### 4.5 — `OneDTransitionRewardModel` Torch Path

| Test | Description |
|:-----|:------------|
| `test_update_normalizer_torch_input` | Call `update_normalizer` with torch `TransitionBatch`, verify no numpy intermediate |
| `test_update_normalizer_numpy_input` | Call with numpy `TransitionBatch`, verify it still works (backward compat) |
| `test_get_model_input_torch` | Verify `_get_model_input` works with torch tensors |
| `test_process_batch_torch` | Verify `_process_batch` works with torch `TransitionBatch` |
| `test_ensure_tensor_helper` | Verify `_ensure_tensor` handles numpy, torch, MPS dtype, device |

### 4.6 — `ModelEnv` Torch Path

| Test | Description |
|:-----|:------------|
| `test_evaluate_action_sequences_no_numpy_tile` | Verify `evaluate_action_sequences` works without numpy tiling |
| `test_reset_accepts_torch` | Verify `reset` accepts torch tensor input |
| `test_reset_accepts_numpy` | Verify `reset` still works with numpy (backward compat) |
| `test_step_returns_torch_when_configured` | Verify `step` returns torch when `return_as_np=False` |

**Files created**: `tests/core/test_numpy_torch_roundtrip.py`

---

## 5. Integration Tests

These verify the full pipeline works end-to-end after the changes.

### 5.1 — Existing Test Suites (Regression)

| Test Suite | Purpose |
|:-----------|:--------|
| `tests/core/test_models.py` (12 tests) | Verify model training/eval with torch batches |
| `tests/core/test_replay_buffer.py` (16 tests) | Verify buffer operations |
| `tests/core/test_normalizer.py` (27 tests) | Verify normalizer with torch input |
| `tests/core/test_common_utils.py` | Verify `get_basic_buffer_iterators`, `train_model_and_save_model_and_data` |
| `tests/mujoco/test_diagnostics.py` | Verify finetuner (uses normalizer + full training loop) |
| `tests/algorithms/test_algorithms.py` | Verify PETS (CEM, MPPI, iCEM) and MBPO end-to-end |

### 5.2 — New Integration Tests

| Test | Description |
|:-----|:------------|
| `test_full_training_loop_torch_path` | Create `ReplayBuffer` → `get_all` → `get_basic_buffer_iterators` → `ModelTrainer.train` with `GaussianMLP` wrapped in `OneDTransitionRewardModel`. Verify no numpy conversion warnings are emitted during the entire loop. |
| `test_full_training_loop_numpy_fallback` | Same as above but with `output_torch=False` on the buffer. Verify `FutureWarning` is emitted and training still completes correctly. |
| `test_mbpo_sac_buffer_transfer` | Verify `maybe_replace_sac_buffer` works when `get_all()` returns torch tensors. |
| `test_model_env_planning_torch` | Verify `evaluate_action_sequences` works end-to-end with torch path. |

**Files updated**: `tests/core/test_numpy_torch_roundtrip.py` (add integration section)

---

## 6. Execution Order

| Step | Action | Files | Verification |
|:-----|:-------|:------|:-------------|
| 1 | Create `tests/core/test_numpy_torch_roundtrip.py` with all tests from Sections 4–5 | `tests/core/test_numpy_torch_roundtrip.py` | Tests fail (baseline) |
| 2 | Update `ObsProcessFnType` in `mbrl/types.py` | `mbrl/types.py` | Type check only |
| 3 | Update `tensordict_to_transition_batch` with `as_torch` parameter (Site 1) | `mbrl/util/torchrl_util.py` | Section 4.2 tests pass |
| 4 | Add `_output_torch` flag and `FutureWarning` to `ReplayBuffer.__init__` | `mbrl/util/replay_buffer.py` | — |
| 5 | Update `_batch_from_indices`, `get_all`, `sample`, `sample_trajectory` to use `as_torch` (Site 2) | `mbrl/util/replay_buffer.py` | Section 4.3 tests pass |
| 6 | Migrate `save()` to `torch.save` on `TensorDict`, add `_BUFFER_FNAME`/`_LEGACY_BUFFER_FNAME` constants, update `load()` with legacy `.npz` fallback + `FutureWarning` (Site 3) | `mbrl/util/replay_buffer.py` | Save/load tests pass (torch format, legacy fallback, missing file, trajectory indices) |
| 7 | Update `add()` and `add_batch()` to accept torch tensors (Site 4) | `mbrl/util/replay_buffer.py` | Section 4.3 add tests pass |
| 8 | Update `model_util.to_tensor` with numpy warning and torch fast path (Site 8) | `mbrl/models/util.py` | Section 4.4 tests pass |
| 9 | Add `_ensure_tensor` helper to `OneDTransitionRewardModel` (Site 6) | `mbrl/models/one_dim_tr_model.py` | Section 4.5 helper test passes |
| 10 | Refactor `update_normalizer` to use `torch.cat` (Site 5) | `mbrl/models/one_dim_tr_model.py` | Section 4.5 normalizer tests pass |
| 11 | Refactor `_get_model_input` and `_process_batch` to use `_ensure_tensor` (Site 6) | `mbrl/models/one_dim_tr_model.py` | Section 4.5 remaining tests pass |
| 12 | Simplify `forward`, `sample`, `reset` in `OneDTransitionRewardModel` to use `_ensure_tensor` | `mbrl/models/one_dim_tr_model.py` | — |
| 13 | Update `ModelEnv.reset` and `evaluate_action_sequences` (Site 7) | `mbrl/models/model_env.py` | Section 4.6 tests pass |
| 14 | Run `tests/core/test_numpy_torch_roundtrip.py` — all green | — | All new tests pass |
| 15 | Run `tests/core/test_models.py` — regression check | — | 12/12 pass |
| 16 | Run `tests/core/test_replay_buffer.py` — regression check | — | 16/16 pass |
| 17 | Run `tests/core/test_normalizer.py` — regression check | — | 27/27 pass |
| 18 | Run `tests/core/test_common_utils.py` — regression check | — | All pass |
| 19 | Run `tests/mujoco/test_diagnostics.py` — regression check | — | 2 pass, 1 skip |
| 20 | Run `tests/algorithms/test_algorithms.py` — full integration | — | All 6 pass |

---

## 7. Risk Assessment

| Risk | Impact | Mitigation |
|:-----|:-------|:-----------|
| Downstream code calls `np.concatenate` on `TransitionBatch` fields | **High** — `TypeError` | `_output_torch=False` fallback + `FutureWarning` guides migration |
| `obs_process_fn` implementations expect numpy | **Medium** — `TypeError` in user code | `_ensure_tensor` calls `to_tensor` which handles both types; type hint update is non-breaking |
| `TransitionBatch.__getitem__` with torch tensors behaves differently than numpy indexing | **Low** — torch indexing is compatible | Covered by unit test `test_transition_batch_torch_fields` |
| `BootstrapIterator` / `SequenceTransitionIterator` internal indexing assumes numpy | **Medium** — potential `TypeError` | These use `TransitionBatch.__getitem__` which delegates to field indexing; torch tensors support the same indexing. Covered by existing `test_replay_buffer.py` tests |
| Legacy `.npz` replay buffer files in existing experiment directories | **Medium** — `load()` must still read them | Backward-compatible fallback with `FutureWarning` (same pattern as Normalizer pickle→torch migration) |
| `torch.save` uses `weights_only=False` for `TensorDict` + metadata | **Low** — security concern with untrusted files | Acceptable for research code; document in docstring. Can revisit with `safetensors` in the future |
| `mbpo.maybe_replace_sac_buffer` passes `get_all().astuple()` to `add_batch` | **None** after Site 4 | `add_batch` accepts torch tensors; covered by integration test |
| `model_util.to_tensor` numpy warning is noisy during transition period | **Low** — cosmetic | Warning uses `stacklevel=2` to point to caller; users can filter with `warnings.filterwarnings` |
| `add_new_batch_dim` uses `.reshape` which works for both numpy and torch | **None** | Covered by unit test |

---

## 8. Summary of Files Changed

| File | Changes |
|:-----|:--------|
| `mbrl/types.py` | Update `ObsProcessFnType` to accept `TensorType` |
| `mbrl/util/torchrl_util.py` | Add `as_torch` parameter to `tensordict_to_transition_batch` |
| `mbrl/util/replay_buffer.py` | Add `_output_torch` flag; update output methods; update `add`/`add_batch` to accept torch; migrate `save`/`load` to torch format with legacy `.npz` fallback |
| `mbrl/models/util.py` | Update `to_tensor` with torch fast path and numpy warning |
| `mbrl/models/one_dim_tr_model.py` | Add `_ensure_tensor` helper; refactor `update_normalizer`, `_get_model_input`, `_process_batch`, `forward`, `sample`, `reset` |
| `mbrl/models/model_env.py` | Update `reset` and `evaluate_action_sequences` to use torch operations |
| `tests/core/test_numpy_torch_roundtrip.py` | New file: 30+ unit tests + 4 integration tests |

---

## 9. Future Considerations (Out of Scope)

1. **Remove `_output_torch=False` fallback**: After a deprecation period, remove the numpy
   output path entirely and simplify the code.
2. **`TransitionBatch` as `TensorDict`**: Eventually replace `TransitionBatch` dataclass
   with a native `TensorDict`, eliminating the conversion layer entirely.
3. **`model_util.to_tensor` removal**: Once all internal paths use torch, `to_tensor` can
   be replaced with a simple `torch.as_tensor` call or removed entirely.
