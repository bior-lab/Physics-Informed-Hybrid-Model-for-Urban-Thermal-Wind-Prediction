# Model Architecture

UrbanWRF-CNN uses an improved 1D-CNN-MLP structure for grid-level thermal-wind sequence prediction.

## Default Configuration

| Component | Value |
|---|---|
| Dynamic input | `(batch, 24, 2)` |
| Static input | `(batch, 11)` |
| Temporal encoder | 12 Conv1D-ReLU layers |
| Conv1D channels | 64 |
| Kernel size | 3 |
| Receptive field | 25 h |
| Static encoder | Linear layer plus ReLU |
| Fusion head | Two MLP layers |
| Hidden units | 128 |
| Output | `(batch, 24, 2)` |

The receptive field follows:

```text
RF = 1 + L * (k - 1)
```

With `L = 12` and `k = 3`, the model has a 25 h receptive field, matching the 24 h input window while allowing each output step to learn full-day temporal context.

## Data Flow

```text
previous 24 h W10/T2 sequence -> Conv1D temporal encoder
11D static grid vector        -> static encoder
encoded sequence + static     -> MLP fusion head
future 24 h W10/T2 sequence   -> output
```

The model is a WRF-driven surrogate, not a physics-informed neural network in the strict PINN sense. Physical consistency comes from WRF-LCZ training fields, urban morphology inputs, and scenario-consistent preprocessing rather than from governing-equation residuals in the loss function.

## Training Templates

The manuscript-aligned template uses AdamW and cosine annealing. The legacy `revision1-clean` scripts used Adam with ReduceLROnPlateau. Both optimizer families are supported by the CLI so users can reproduce a new run or remain compatible with old checkpoints.

```yaml
training:
  optimizer: AdamW
  scheduler: cosine_annealing
  learning_rate: 0.001
  weight_decay: 0.01
  batch_size: 32
  epochs: 50
```

Legacy compatibility:

```yaml
training:
  optimizer: Adam
  scheduler: ReduceLROnPlateau
  plateau_factor: 0.5
  plateau_patience: 3
```
