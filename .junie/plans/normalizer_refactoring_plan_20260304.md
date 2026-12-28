# Normalizer Refactoring Plan

**Date**: 2026-03-04  
**Module**: `mbrl.util.math.Normalizer`  
**File**: `mbrl/util/math.py` (lines 95–197)

---

## 1. Overview

The `Normalizer` class keeps running mean/std statistics and normalizes model inputs.
It is used exclusively by `OneDTransitionRewardModel` (via `self.input_normalizer`) and
indirectly by `finetune_model_with_controller.py`. This plan addresses five identified
issues, eliminates the `pickle` dependency, adds numerical robustness for robotic data,
and introduces comprehensive unit tests.

---

## 2. Issues to Fix

### Issue 1 — Duplicated Input Coercion Logic

**Problem**: `normalize()`, `denormalize()`, and `update_stats()` each contain identical
boilerplate: numpy→tensor conversion, MPS float64→float32 cast, `.to(device)`.

**Fix**: Extract a private `_to_tensor(self, val)` helper method and call it from all three
methods.

**Files changed**: `mbrl/util/math.py`

---

### Issue 2 — Pickle-Based Save/Load Is Inconsistent with the Codebase

**Problem**: `Normalizer` saves to `env_stats.pickle` using `pickle.dump` with numpy arrays,
while every other component uses `torch.save`/`torch.load`. This creates:
- A security concern (`pickle.load` on untrusted files).
- An unnecessary numpy round-trip.
- Redundancy, since `mean` and `std` are already registered buffers in `state_dict()`.

**Fix** (two-phase, backward-compatible):

1. **New primary format**: Change `save()` to write a `.pt` file using `torch.save` with
   the raw tensors. Change `load()` to read the `.pt` file.
2. **Backward-compatible fallback**: If the `.pt` file does not exist but the legacy
   `.pickle` file does, `load()` falls back to reading the pickle file and emits a
   `FutureWarning` telling the user to re-save.
3. **Remove legacy pickle write**: `save()` will no longer write the `.pickle` file.
4. **Update callers**: `OneDTransitionRewardModel.save/load` already delegates to
   `self.input_normalizer.save/load` — no signature change needed.

**Constants**:
```python
_STATS_FNAME = "env_stats.pt"            # new
_LEGACY_STATS_FNAME = "env_stats.pickle"  # fallback (read-only)
```

**Files changed**: `mbrl/util/math.py`

---

### Issue 3 — `update_stats` Overwrites Registered Buffers

**Problem**: Lines 133–137 do `self.mean = data.mean(...)`, which replaces the registered
buffer with a plain tensor. After this, `self.mean` is no longer tracked by
`state_dict()`, breaking serialization via `torch.save(model.state_dict(), ...)`.

**Fix**: Use in-place operations that preserve the buffer registration:
```python
self.mean.copy_(data.mean(0, keepdim=True))
# For std:
if data.shape[0] > 1:
    self.std.copy_(data.std(0, keepdim=True))
else:
    self.std.fill_(1.0)
```

**Files changed**: `mbrl/util/math.py`

---

### Issue 4 — MPS Guard Is Scattered and Fragile

**Problem**: The pattern `if self.device.type == "mps" and val.dtype == torch.float64`
appears in three separate locations (lines 130, 157, 179).

**Fix**: Centralize inside the new `_to_tensor()` helper (see Issue 1). All three call
sites are replaced by a single `_to_tensor()` call.

**Files changed**: `mbrl/util/math.py`

---

### Issue 5 — `eps` Is Not Persisted

**Problem**: `self.eps` is a plain Python float set in `__init__` based on `dtype`. It is
not a registered buffer, so it is not included in `state_dict()`. If someone loads a
model whose normalizer was constructed with `dtype=torch.double` into a normalizer
constructed with `dtype=torch.float32`, `eps` will be wrong.

**Fix**: Store `eps` as a scalar registered buffer so it is automatically serialized and
restored:
```python
self.register_buffer("eps", torch.tensor(1e-12 if dtype == torch.double else 1e-5))
```

**Files changed**: `mbrl/util/math.py`

---

## 3. Numerical Robustness for Robotic Data

Robotic data (joint positions, velocities, forces, IMU readings) can exhibit:
- **Extreme outliers** (sensor spikes, communication dropouts producing zeros or max-range
  values).
- **Near-constant dimensions** (e.g., a joint that barely moves), producing near-zero std.
- **Very large dynamic range** across dimensions (e.g., position in meters vs. angular
  velocity in rad/s).
- **NaN / Inf values** from sensor faults or division errors upstream.

### 3.1 — Input Validation

Add explicit checks at the entry point of `update_stats()`:
```python
def update_stats(self, data):
    ...
    data = self._to_tensor(data)
    if torch.isnan(data).any() or torch.isinf(data).any():
        warnings.warn(
            "Normalizer.update_stats received data containing NaN or Inf values. "
            "These entries will be ignored.",
            RuntimeWarning,
        )
        # Replace NaN/Inf with 0 so they don't corrupt mean/std
        data = torch.where(torch.isfinite(data), data, torch.zeros_like(data))
    ...
```

### 3.2 — Robust Standard Deviation Clamping

The current code replaces std < eps with 1.0. This is correct but can be improved:
- Use `torch.clamp` for clarity and to also handle negative std (impossible in theory but
  defensive):
```python
self.std.clamp_(min=self.eps.item())
# Then handle NaN separately
self.std[torch.isnan(self.std)] = 1.0
```

### 3.3 — Safe Normalize / Denormalize

Add NaN/Inf guards to `normalize()` and `denormalize()` outputs:
```python
def normalize(self, val):
    val = self._to_tensor(val)
    result = (val.to(self.mean.dtype) - self.mean) / self.std
    # Guard against NaN/Inf from degenerate statistics
    return torch.where(torch.isfinite(result), result, torch.zeros_like(result))
```

Similarly for `denormalize()`.

### 3.4 — Minimum Sample Count Warning

If `update_stats` is called with very few samples (e.g., < 10), the statistics may be
unreliable. Add a warning:
```python
if data.shape[0] < 10:
    warnings.warn(
        f"Normalizer.update_stats called with only {data.shape[0]} samples. "
        "Statistics may be unreliable.",
        RuntimeWarning,
    )
```

**Files changed**: `mbrl/util/math.py`

---

## 4. Full Refactored `Normalizer` (Target State)

```python
class Normalizer(torch.nn.Module):
    """Class that keeps a running mean and variance and normalizes data accordingly.

    The statistics are stored as registered buffers, ensuring they are
    included in ``state_dict()`` and correctly moved between devices.

    Args:
        in_size (int): the size of the data that will be normalized.
        device (torch.device): the device in which the data will reside.
        dtype (torch.dtype): the data type to use for the normalizer.
    """

    _STATS_FNAME = "env_stats.pt"
    _LEGACY_STATS_FNAME = "env_stats.pickle"

    def __init__(self, in_size: int, device: torch.device, dtype=torch.float32):
        super().__init__()
        self.register_buffer("mean", torch.zeros((1, in_size), dtype=dtype))
        self.register_buffer("std", torch.ones((1, in_size), dtype=dtype))
        self.register_buffer(
            "eps", torch.tensor(1e-12 if dtype == torch.double else 1e-5)
        )
        self.to(device)

    @property
    def device(self):
        return self.mean.device

    def _to_tensor(self, val):
        """Convert input to a tensor on the correct device, handling MPS dtype."""
        if isinstance(val, np.ndarray):
            val = torch.from_numpy(val)
        if not isinstance(val, torch.Tensor):
            val = torch.tensor(val)
        if self.device.type == "mps" and val.dtype == torch.float64:
            val = val.float()
        return val.to(self.device)

    def update_stats(self, data):
        """Updates the stored statistics using the given data."""
        assert data.ndim == 2 and data.shape[1] == self.mean.shape[1]
        data = self._to_tensor(data)

        # Warn on small sample count
        if data.shape[0] < 10:
            warnings.warn(
                f"Normalizer.update_stats called with only {data.shape[0]} samples. "
                "Statistics may be unreliable.",
                RuntimeWarning,
            )

        # Sanitize NaN/Inf
        if torch.isnan(data).any() or torch.isinf(data).any():
            warnings.warn(
                "Normalizer.update_stats received data containing NaN or Inf. "
                "These entries will be replaced with zeros.",
                RuntimeWarning,
            )
            data = torch.where(torch.isfinite(data), data, torch.zeros_like(data))

        # In-place update to preserve registered buffer status
        self.mean.copy_(data.mean(0, keepdim=True))
        if data.shape[0] > 1:
            self.std.copy_(data.std(0, keepdim=True))
        else:
            self.std.fill_(1.0)

        self.std.clamp_(min=self.eps.item())
        self.std[torch.isnan(self.std)] = 1.0

    def normalize(self, val):
        """Normalizes the value: (val - mean) / std."""
        val = self._to_tensor(val)
        result = (val.to(self.mean.dtype) - self.mean) / self.std
        return torch.where(torch.isfinite(result), result, torch.zeros_like(result))

    def denormalize(self, val):
        """De-normalizes the value: std * val + mean."""
        val = self._to_tensor(val)
        result = self.std * val.to(self.mean.dtype) + self.mean
        return torch.where(torch.isfinite(result), result, torch.zeros_like(result))

    def save(self, save_dir):
        """Saves statistics to a torch file."""
        save_dir = pathlib.Path(save_dir)
        torch.save(
            {"mean": self.mean.cpu(), "std": self.std.cpu(), "eps": self.eps.cpu()},
            save_dir / self._STATS_FNAME,
        )

    def load(self, load_dir):
        """Loads statistics from a torch file, with legacy pickle fallback."""
        load_dir = pathlib.Path(load_dir)
        pt_path = load_dir / self._STATS_FNAME
        pickle_path = load_dir / self._LEGACY_STATS_FNAME

        if pt_path.exists():
            stats = torch.load(pt_path, weights_only=True)
            self.mean.copy_(stats["mean"].to(self.device))
            self.std.copy_(stats["std"].to(self.device))
            if "eps" in stats:
                self.eps.copy_(stats["eps"].to(self.device))
        elif pickle_path.exists():
            warnings.warn(
                f"Loading normalizer from legacy pickle format '{self._LEGACY_STATS_FNAME}'. "
                f"Please re-save to migrate to the new '{self._STATS_FNAME}' format.",
                FutureWarning,
            )
            import pickle
            with open(pickle_path, "rb") as f:
                stats = pickle.load(f)
                self.mean.copy_(torch.from_numpy(stats["mean"]).to(self.device))
                self.std.copy_(torch.from_numpy(stats["std"]).to(self.device))
        else:
            raise FileNotFoundError(
                f"No normalizer stats found at '{pt_path}' or '{pickle_path}'."
            )
```

---

## 5. Caller Updates

### 5.1 — `OneDTransitionRewardModel` (`mbrl/models/one_dim_tr_model.py`)

No API change needed. `save()` and `load()` delegate to `self.input_normalizer.save/load`
which will now use the new torch format automatically.

### 5.2 — `mbrl/util/common.py`

No change needed. `train_model_and_save_model_and_data` calls `model.save(work_dir)` which
chains to `OneDTransitionRewardModel.save` → `Normalizer.save`.

### 5.3 — `mbrl/diagnostics/eval_model_on_dataset.py`

No change needed. Uses `create_one_dim_tr_model(cfg, ..., model_dir=...)` which calls
`model.load(model_dir)`.

### 5.4 — `mbrl/diagnostics/finetune_model_with_controller.py`

No change needed. Calls `self.dynamics_model.update_normalizer(...)` which delegates to
`Normalizer.update_stats`.

### 5.5 — Remove top-level `import pickle`

After the refactoring, `pickle` is only imported inside the legacy fallback branch of
`load()`. The top-level `import pickle` in `mbrl/util/math.py` (line 6) can be removed.

**Files changed**: `mbrl/util/math.py`

---

## 6. Unit Tests

Create `tests/core/test_normalizer.py` with the following test cases:

### 6.1 — Basic Functionality

| Test | Description |
|:-----|:------------|
| `test_init_default` | Verify mean=0, std=1, eps=1e-5 after construction with default dtype |
| `test_init_double_precision` | Verify eps=1e-12 when `dtype=torch.double` |
| `test_update_stats_basic` | Feed known data, verify mean and std match expected values |
| `test_normalize_basic` | After `update_stats`, verify `normalize(data)` produces zero-mean unit-variance output |
| `test_denormalize_basic` | Verify `denormalize(normalize(x)) ≈ x` (round-trip) |
| `test_normalize_numpy_input` | Pass numpy array to `normalize()`, verify tensor output |
| `test_normalize_float_input` | Pass a Python float to `normalize()`, verify tensor output |

### 6.2 — Registered Buffer Integrity (Issue 3)

| Test | Description |
|:-----|:------------|
| `test_buffers_in_state_dict` | After `update_stats`, verify `mean`, `std`, `eps` are in `state_dict()` |
| `test_buffers_survive_update_stats` | Call `update_stats` twice, verify buffers are still registered (not replaced by plain tensors) |
| `test_state_dict_round_trip` | Save `state_dict()`, create new Normalizer, `load_state_dict()`, verify mean/std/eps match |

### 6.3 — Save/Load (Issue 2)

| Test | Description |
|:-----|:------------|
| `test_save_load_torch_format` | Save, load, verify mean/std/eps match |
| `test_save_creates_pt_file` | Verify `env_stats.pt` exists after save, and `env_stats.pickle` does NOT |
| `test_load_legacy_pickle_fallback` | Manually create a legacy `env_stats.pickle`, verify `load()` reads it and emits `FutureWarning` |
| `test_load_missing_file_raises` | Verify `FileNotFoundError` when neither `.pt` nor `.pickle` exists |

### 6.4 — Numerical Robustness (Section 3)

| Test | Description |
|:-----|:------------|
| `test_update_stats_with_nan` | Feed data containing NaN, verify warning is emitted and mean/std are finite |
| `test_update_stats_with_inf` | Feed data containing Inf, verify warning is emitted and mean/std are finite |
| `test_update_stats_constant_dimension` | Feed data where one column is constant, verify std is clamped to eps (not zero) |
| `test_update_stats_single_sample` | Feed a single row, verify std=1.0 (not NaN) |
| `test_update_stats_small_sample_warning` | Feed < 10 samples, verify `RuntimeWarning` is emitted |
| `test_normalize_degenerate_stats` | Set mean=Inf manually, call normalize, verify output is finite (zeros) |
| `test_normalize_large_dynamic_range` | Feed data with columns spanning 1e-6 to 1e6, verify normalized output is finite and reasonable |
| `test_robotic_data_scenario` | Simulate realistic robotic data (joint pos/vel/torque with different scales and occasional NaN spikes), verify full pipeline: `update_stats` → `normalize` → `denormalize` round-trip |

### 6.5 — Device and Dtype Handling (Issues 1, 4)

| Test | Description |
|:-----|:------------|
| `test_to_tensor_numpy` | Verify `_to_tensor` converts numpy to tensor on correct device |
| `test_to_tensor_float` | Verify `_to_tensor` converts Python float to tensor |
| `test_device_transfer` | Create on CPU, call `.to("cpu")`, verify mean/std/eps follow |
| `test_mps_float64_downcast` | (Skip if MPS unavailable) Verify float64 input is cast to float32 on MPS |

### 6.6 — Integration with `OneDTransitionRewardModel`

| Test | Description |
|:-----|:------------|
| `test_one_dim_tr_model_save_load_normalizer` | Create `OneDTransitionRewardModel` with `normalize=True`, update normalizer, save, load into a new instance, verify statistics match |

**Files created**: `tests/core/test_normalizer.py`

---

## 7. Execution Order

| Step | Action | Files |
|:-----|:-------|:------|
| 1 | Create `tests/core/test_normalizer.py` with all tests from Section 6 | `tests/core/test_normalizer.py` |
| 2 | Run tests — verify they fail on Issues 2, 3, 5 (baseline) | — |
| 3 | Apply Issue 1 fix: extract `_to_tensor()` helper | `mbrl/util/math.py` |
| 4 | Apply Issue 3 fix: use `copy_()` in `update_stats` | `mbrl/util/math.py` |
| 5 | Apply Issue 4 fix: centralize MPS guard in `_to_tensor()` | `mbrl/util/math.py` |
| 6 | Apply Issue 5 fix: register `eps` as buffer | `mbrl/util/math.py` |
| 7 | Apply Section 3 fixes: input validation, robust clamping, safe normalize/denormalize | `mbrl/util/math.py` |
| 8 | Apply Issue 2 fix: torch-based save/load with pickle fallback | `mbrl/util/math.py` |
| 9 | Remove top-level `import pickle` | `mbrl/util/math.py` |
| 10 | Run `tests/core/test_normalizer.py` — all green | — |
| 11 | Run `tests/core/test_models.py` — regression check | — |
| 12 | Run `tests/core/test_common_utils.py` — regression check (normalizer dtype assertions) | — |
| 13 | Run `tests/mujoco/test_diagnostics.py` — regression check (finetuner uses normalizer) | — |
| 14 | Run `tests/algorithms/test_algorithms.py` — full integration check | — |

---

## 8. Risk Assessment

| Risk | Mitigation |
|:-----|:-----------|
| Legacy `.pickle` files in existing experiment directories | Backward-compatible fallback with `FutureWarning` |
| `eps` buffer changes `state_dict` keys | New key `eps` is additive; old checkpoints without it will use the `__init__` default via `strict=False` or the existing `load()` method which doesn't use `load_state_dict` |
| NaN guard in `normalize` changes output for edge cases | Only affects inputs that would have produced NaN/Inf anyway; zeros are a safer default |
| Small sample warning may be noisy in tests | Tests can use `warnings.catch_warnings` to assert and suppress |
