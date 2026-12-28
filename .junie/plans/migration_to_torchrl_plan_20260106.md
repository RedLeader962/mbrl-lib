**Created**: 2026-01-06 15:25:00 UTC
**Last Updated**: 2026-01-06 15:55:00 UTC
**Task ID**: Modernize mbrl-lib

### Executive Summary
This plan details the modernization of `mbrl-lib` via `torchrl` and `pytorch-lightning`. It emphasizes API backward compatibility for core models and data handling utilities, ensuring a seamless transition for existing users while unlocking modern performance benefits.

---

### 1. Core Component Modernization

#### 1.1 Model Base Classes (`Model`, `Ensemble`)
- **Modernization**: Inherit from `pytorch_lightning.LightningModule`.
- **API Preservation**: Maintain existing methods (`loss`, `update`, `save`, `load`) as wrappers around Lightning's lifecycle methods.

#### 1.2 `GaussianMLP` & `BasicEnsemble`
- **Modernization**: Use `torch.vmap` for vectorized ensemble execution.
- **API Integrity**: 
    - Keep constructor parameters identical.
    - Preserve `forward(x, rng, propagation_indices, use_propagation)` API.
    - Retain `elite_models` functionality via vectorized masking.

#### 1.3 `OneDTransitionRewardModel`
- **Modernization**: Use `torchrl.modules.TensordictModule` and TorchRL's `Normalizer` transform.
- **API Integrity**: Maintain `update_normalizer`, `sample`, `reset` methods.

---

### 2. Iterators and Samplers Modernization

We will replace the custom iterator logic in `mbrl/util/replay_buffer.py` with `torchrl` equivalents, wrapped in legacy-compatible classes.

#### 2.1 `TransitionIterator` & `BootstrapIterator`
- **Modernization**: Use `torchrl.data.ReplayBuffer` with a `RandomSampler`.
- **Bootstrap Support**: For `BootstrapIterator`, use TorchRL's `SamplerWithSubset` or multiple samplers pointing to the same `TensorDict` storage to replicate the ensemble member-specific indices.
- **Legacy Wrapper**:
```python
class BootstrapIterator(TransitionIterator):
    def __init__(self, transitions, batch_size, ensemble_size, ...):
        # Internally uses torchrl.data.ReplayBuffer + Samplers
        self._rb = ReplayBuffer(storage=TensorDictStorage(transitions), 
                                 sampler=EnsembleBootstrapSampler(ensemble_size))
```

#### 2.2 `SequenceTransitionIterator` & `SequenceTransitionSampler`
- **Modernization**: Use TorchRL's `SliceSampler`. This is highly optimized for sampling contiguous sub-sequences from a trajectory-based storage.
- **API Integrity**: The wrapper will ensure that `__next__` returns the expected `TransitionBatch` (internally converted from `TensorDict`).

---

### 3. Data Handling

#### 3.1 `TransitionBatch` & `TensorDict`
- **Conversion Utility**: A central `mbrl.util.torchrl_util` will provide `to_tensordict(batch)` and `from_tensordict(td)` functions.
- **Replay Buffer**: `mbrl.util.replay_buffer.ReplayBuffer` will be a thin wrapper around `torchrl.data.ReplayBuffer` using `LazyTensorDictStorage`.

---

### 4. Training Loop (Lightning)

- **`ModelTrainer`**: Refactor `train()` to use `pl.Trainer`. Existing callbacks (improvement threshold, etc.) will be converted to Lightning's `EarlyStopping` and custom `Callback` classes.

---

### 5. Testing Strategy (Crucial)

To ensure no regressions, we will implement a three-tier testing approach:

#### Tier 1: Unit Test Parity (The "Gold Standard")
- **Action**: Run all existing tests in `tests/core/`.
- **Success Criteria**: 100% pass rate without modifying any test code. This guarantees API backward compatibility.

#### Tier 2: Numerical Regression Testing
- **Action**: Create a temporary script that compares the output of the "Old" vs "New" implementation using fixed seeds for:
    - Model predictions (`GaussianMLP.forward`).
    - Loss calculations (`GaussianMLP.loss`).
    - Sampled batches from `BootstrapIterator` and `SequenceTransitionIterator`.
- **Success Criteria**: Absolute difference < `1e-6` for deterministic paths.

#### Tier 3: Integration Benchmarks
- **Action**: Run `exp/pets_halfcheetah.py` using the modernized library.
- **Success Criteria**:
    - Reach same reward threshold as the baseline.
    - Measure and document the training throughput (expecting >20% increase).

---

### 6. Risk Analysis & Mitigation

| Risk | Mitigation |
| :--- | :--- |
| **Iterative Logic Mismatch** | Custom TorchRL `Sampler` will be written to exactly match `mbrl`'s unique bootstrap/sequence logic. |
| **Hydra Configuration** | Use `hydra.utils.instantiate` internally to maintain compatibility with existing `.yaml` configs. |
| **Numerical Instability** | Use double precision during development verification to isolate modernization bugs from float rounding errors. |

---

### 7. Execution Plan
1. **Phase 1**: Implement `mbrl.util.torchrl_util` for data conversion.
2. **Phase 2**: Refactor `GaussianMLP` and `Ensemble` with `vmap`. Verify with Tier 1 & 2 tests.
3. **Phase 3**: Implement `torchrl`-backed Iterators and `ReplayBuffer`. Verify with Tier 1 tests.
4. **Phase 4**: Replace `ModelTrainer` with `pytorch-lightning`.
5. **Phase 5**: Full Tier 3 benchmark execution and final cleanup.
