# OpenPI JAX action-attention integration

`jax-action-attention.patch` targets the sibling OpenPI checkout used by the
launch scripts. It adds an opt-in JAX path that returns three normalized 16×16
action-to-image attention maps without changing checkpoint parameters.

Apply it once from the robot-bridge repository root:

```bash
git -C ../openpi apply ../robot-bridge/patches/openpi/jax-action-attention.patch
```

The two cook-noodles backend configs enable the feature with layer 12, head 3.
Disable it or choose another valid layer/head under `params.attention_maps`.

Implementation details:

- captures only the final denoising iteration;
- selects one transformer layer and head;
- averages only the final `action_horizon` suffix queries, so Pi0.5 state
  sequence tokens are excluded;
- slices the first 3×256 image keys into base, left-wrist, right-wrist maps;
- does per-camera min/max normalization and returns float32 arrays.

The patch is intentionally kept here because OpenPI and robot-bridge are
separate repositories and are deployed on different hosts.
