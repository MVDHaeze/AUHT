# AUHT Python package

This directory contains a Python implementation of the Adaptive Unbalanced Haar Transform workflow.

## Run the illustration

```powershell
python -m auht.cli --samplesize 64
```

Use `--no-plot` for a command-line-only run. After installing the project, the equivalent console command is `auht-illustrate --samplesize 64`.

To run the bottom-up simulation and select its model size with the criteria in
`auht.selection`, choose the bottom-up method:

```powershell
python -m auht.cli --method bottom_up --samplesize 128 --no-plot
```

Use `--q` to set the merge contrast exponent and `--contrast-merged highest`
or `lowest` to choose which adjacent pair is merged first. The reported model
size is the number of constant pieces in the selected fit. Top-down remains
the default simulation method.

## Select a bottom-up reconstruction size

`bottom_up_selection` evaluates the root-first bottom-up reconstructions at
model sizes from 1 to `len(y) - 1`. It reports training and optional oracle prediction error,
half-sample cross-validation, and mirror-adjusted Cp/GCV curves. The builder
callable is the `build_bottom_up_tree` function from `build_tree.py`:

```python
import numpy as np

from auht import bottom_up_selection
from auht.simulation import generate_signal
from build_tree import build_bottom_up_tree

x, mu, y = generate_signal(samplesize=128)
selection = bottom_up_selection(
    y,
    build_bottom_up_tree,
    target=mu,
    contrast_merged="highest",
    rng=np.random.default_rng(0),
)
selected_signal = selection.selected_fit
selected_size = selection.selected_size
```

`i_cp`, `i_gcv`, and `i_cv` are zero-based indices into the returned curves.
The mirror correction is estimated from standard-normal simulations; increase
`mirror_repetitions` for a less noisy estimate. Set `cross_validate=False` to
skip cross-validation; otherwise `nleaveout` defaults to half-sample folds.
