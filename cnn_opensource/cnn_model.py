import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNModel(nn.Module):

    """
        1. num_cnn_layers CNN Layer
        2. Add static features to the output of CNN
            [static ...., cnn_output]
            a. FC layer 1
            b. fc layer 2
        3. Fully Connected Layers to predict the output sequence
    """

    def __init__(
        self,
        input_seq_len: int,
        input_seq_features: int,
        static_features_dim: int,
        output_horizon: int,
        output_features: int,
        num_cnn_channels: int = 64,
        kernel_size: int = 3,
        num_cnn_layers: int = 2,
        fc_hidden_dim: int = 128,
    ):
        """
        Initialize the CNN model for time series forecasting.

        Receptive Field = How many past time steps the model can see at once.
        RF_{L}=(kernel_size-1)*num_cnn_layers+1
        To understand the 24 receptive field, consider: 12 fully connected layers, 12 CNN layers, and a kernel size of 3.
        
        Args:
            input_seq_len (int): window_size (e.g., 24)
            input_seq_features (int): Number of time series features (e.g., 2 for wind, temp)
            static_features_dim (int): Number of static features (e.g., 10)
            output_horizon (int): horizon (e.g., 24) How much steps to predict
            output_features (int): Number of output time series features (e.g., 2 for wind, temp)
            num_cnn_channels (int, optional): Number of output channels for CNN layers. Defaults to 64.
            kernel_size (int, optional): Kernel size for CNN layers. Defaults to 3.
            num_cnn_layers (int, optional): Number of CNN layers. Defaults to 2.
            fc_hidden_dim (int, optional): Hidden dimension for fully connected layers. Defaults to 128.
        """
        super(CNNModel, self).__init__()

        self.input_seq_len = input_seq_len
        self.input_seq_features = input_seq_features
        self.static_features_dim = static_features_dim
        self.output_horizon = output_horizon
        self.output_features = output_features

        cnn_layers = []
        in_channels = input_seq_features

        for _ in range(num_cnn_layers):
            cnn_layers.append(
                nn.Conv1d(
                    in_channels= in_channels,
                    out_channels=num_cnn_channels,
                    kernel_size=kernel_size,
                    padding='same'
                )
            )
            cnn_layers.append(nn.ReLU())
            in_channels = num_cnn_channels
        
        self.cnn_extractor = nn.Sequential(*cnn_layers)

        # Calculate the size of the flattened CNN output
        # If no MaxPool, sequence length remains input_seq_len
        # If MaxPool is used, calculate carefully based on kernel_size and stride
        self.flattened_cnn_output_dim = num_cnn_channels * input_seq_len # Assuming 'same' padding and no pooling

        # 2. Fully Connected Layers for Feature Fusion and Prediction
        # The input to the first FC layer will be the concatenated features:
        # flattened_cnn_output_dim + static_features_dim

        self.fc1 = nn.Linear(self.flattened_cnn_output_dim + self.static_features_dim, fc_hidden_dim)
        self.fc2 = nn.Linear(fc_hidden_dim, fc_hidden_dim) # Another hidden layer for deeper non-linearity
        
        # Output layer: Predict (output_horizon * output_features) values
        self.output_layer = nn.Linear(fc_hidden_dim, output_horizon * output_features)


    def forward(self, x_static: torch.Tensor, x_seq: torch.Tensor,) -> torch.Tensor:
        """Forward Propagation of the CNN model.

        Args:
            x_seq (torch.Tensor): Time series input of shape (batch_size, input_seq_len, input_seq_features)
            x_static (torch.Tensor): Static features input of shape (batch_size, static_features_dim)

        Returns:
            torch.Tensor: results of shape (batch_size, output_horizon, output_features)
        """

        # 1. Process Time Series Input with CNN1D
        # Permute to (batch_size, input_seq_features, input_seq_len) for Conv1d
        ts_input_permuted = x_seq.permute(0, 2, 1) # (B, F, L)

        cnn_output = self.cnn_extractor(ts_input_permuted) # (batch_size, num_cnn_channels, input_seq_len)

        # Flatten the CNN output
        cnn_output_flat = cnn_output.view(cnn_output.size(0), -1) # (batch_size, flattened_cnn_output_dim)

        # 2. Concatenate CNN output with Static Features
        combined_features = torch.cat((cnn_output_flat, x_static), dim=1) # (batch_size, total_features)

        # 3. Pass through Fully Connected Layers
        x = F.relu(self.fc1(combined_features))
        x = F.relu(self.fc2(x)) # Optional: Add dropout here for regularization, e.g., F.dropout(x, p=0.5, training=self.training)

        # 4. Predict the output sequence
        predictions = self.output_layer(x) # (batch_size, output_horizon * output_features)

        # Reshape to (batch_size, output_horizon, output_features)
        predictions = predictions.view(-1, self.output_horizon, self.output_features)

        return predictions
