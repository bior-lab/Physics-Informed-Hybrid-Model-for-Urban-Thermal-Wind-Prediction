from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover
    torch = None
    nn = None
    F = None


class _TorchMissingModel:
    def __init__(self, *args, **kwargs) -> None:
        raise ModuleNotFoundError("PyTorch is required for UrbanWRFCNN. Install torch>=2.0.")


if torch is None:
    UrbanWRFCNN = _TorchMissingModel
else:

    class UrbanWRFCNN(nn.Module):
        """Improved 1D-CNN-MLP surrogate used for urban thermal-wind prediction."""

        def __init__(
            self,
            input_seq_len: int = 24,
            input_seq_features: int = 2,
            static_features_dim: int = 11,
            output_horizon: int = 24,
            output_features: int = 2,
            num_cnn_channels: int = 64,
            kernel_size: int = 3,
            num_cnn_layers: int = 12,
            fc_hidden_dim: int = 128,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.input_seq_len = input_seq_len
            self.input_seq_features = input_seq_features
            self.static_features_dim = static_features_dim
            self.output_horizon = output_horizon
            self.output_features = output_features
            self.dropout = dropout

            layers: list[nn.Module] = []
            in_channels = input_seq_features
            for _ in range(num_cnn_layers):
                layers.append(
                    nn.Conv1d(
                        in_channels=in_channels,
                        out_channels=num_cnn_channels,
                        kernel_size=kernel_size,
                        padding="same",
                    )
                )
                layers.append(nn.ReLU())
                in_channels = num_cnn_channels
            self.temporal_encoder = nn.Sequential(*layers)
            temporal_dim = num_cnn_channels * input_seq_len

            self.static_encoder = nn.Sequential(
                nn.Linear(static_features_dim, fc_hidden_dim),
                nn.ReLU(),
            )
            self.fc1 = nn.Linear(temporal_dim + fc_hidden_dim, fc_hidden_dim)
            self.fc2 = nn.Linear(fc_hidden_dim, fc_hidden_dim)
            self.output_layer = nn.Linear(fc_hidden_dim, output_horizon * output_features)

        @property
        def receptive_field_hours(self) -> int:
            conv_layers = sum(1 for layer in self.temporal_encoder if isinstance(layer, nn.Conv1d))
            first_conv = next(layer for layer in self.temporal_encoder if isinstance(layer, nn.Conv1d))
            kernel_size = first_conv.kernel_size[0]
            return (kernel_size - 1) * conv_layers + 1

        def forward(self, x_static: torch.Tensor, x_seq: torch.Tensor) -> torch.Tensor:
            if x_seq.ndim != 3:
                raise ValueError("x_seq must have shape (batch, input_seq_len, input_seq_features).")
            if x_static.ndim != 2:
                raise ValueError("x_static must have shape (batch, static_features_dim).")
            seq = x_seq.permute(0, 2, 1)
            encoded_seq = self.temporal_encoder(seq).reshape(x_seq.shape[0], -1)
            encoded_static = self.static_encoder(x_static)
            hidden = torch.cat([encoded_seq, encoded_static], dim=1)
            hidden = F.relu(self.fc1(hidden))
            hidden = F.dropout(hidden, p=self.dropout, training=self.training) if self.dropout else hidden
            hidden = F.relu(self.fc2(hidden))
            hidden = F.dropout(hidden, p=self.dropout, training=self.training) if self.dropout else hidden
            out = self.output_layer(hidden)
            return out.view(-1, self.output_horizon, self.output_features)
