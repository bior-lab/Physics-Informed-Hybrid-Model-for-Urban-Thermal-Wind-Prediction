import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple
from joblib import dump
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
SCALER_DIR = BASE_DIR / 'scaler'

class WindTempDataset(Dataset):
    def __init__(self, 
                 static_features: np.ndarray, 
                 time_series: np.ndarray,
                 window_size: int = 24,
                 horizon: int = 1,
                 mode: str = 'train',
                 test_size: float = 0.2,
                 random_state: int = 42):
        """
        Args:
            static_features: (N_locations, num_static_features)
            time_series: (N_locations, total_timesteps, 2) [wind, temp]
            window_size: Window Size 
            horizon: How many steps to predict
            mode: 'train' or 'test'
            test_size: Portion of data to be used for testing
            random_state: Random seed for reproducibility
        """
        assert mode in ['train', 'test'], "mode must be 'train' or 'test'"
        
        self.window_size = window_size
        self.horizon = horizon
        self.mode = mode
        SCALER_DIR.mkdir(parents=True, exist_ok=True)
        
        # Normalize Data
        self.static_scaler = StandardScaler()
        self.ts_scaler = StandardScaler()
        
        # Turn Into (N_samples, num_static_features) and (N_samples, total_timesteps, 2)
        static_features = static_features.reshape(-1, static_features.shape[-1])
        time_series = time_series.reshape(-1, *time_series.shape[-2:])
        
        # Random Shuffle and Split Data
        (self.static_train, self.static_test, 
         self.ts_train, self.ts_test) = train_test_split(
            static_features, time_series, 
            test_size=test_size, 
            random_state=random_state
        )
        
        # Fit Scalers
        self.static_scaler.fit(self.static_train)
        self.ts_scaler.fit(self.ts_train.reshape(-1, 2))
        
        # Normalize Data
        static_train_norm = self.static_scaler.transform(self.static_train)
        ts_train_norm = self.ts_scaler.transform(
            self.ts_train.reshape(-1, 2)).reshape(self.ts_train.shape)
        
        static_test_norm = self.static_scaler.transform(self.static_test)
        ts_test_norm = self.ts_scaler.transform(
            self.ts_test.reshape(-1, 2)).reshape(self.ts_test.shape)
        
        # Generate window sample
        self.X_static, self.X_seq, self.y = self._create_samples(
            static_train_norm if mode == 'train' else static_test_norm,
            ts_train_norm if mode == 'train' else ts_test_norm
        )

        dump(self.static_scaler, SCALER_DIR / 'static_scaler.joblib')
        dump(self.ts_scaler, SCALER_DIR / 'ts_scaler.joblib')

    
    def _create_samples(self, static: np.ndarray, ts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Create sliding-window samples using both wind and temperature as inputs."""
        X_static, X_seq, y = [], [], []
        
        for loc_idx in range(ts.shape[0]):
            # Handle the initial period where no history exists
            for t in range(self.window_size):
                # Use zero padding for the missing steps
                pad_size = self.window_size - t
                padded_seq = np.vstack([
                    np.zeros((pad_size, 2)),  
                    ts[loc_idx, :t, :]
                ])

                X_static.append(static[loc_idx])
                X_seq.append(padded_seq)
                
                if self.horizon == 1:
                    y.append(ts[loc_idx, t:t+1, :]) 
                else:
                    y.append(ts[loc_idx, t:t+self.horizon, :])

            for t in range(self.window_size, ts.shape[1] - self.horizon + 1):
                X_static.append(static[loc_idx])
                X_seq.append(ts[loc_idx, t-self.window_size:t, :])  # Shape (window_size, 2)
                y.append(ts[loc_idx, t:t+self.horizon, :])         # Shape (horizon, 2)

        return np.array(X_static), np.array(X_seq), np.array(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.X_static[idx]),  # Static features
            torch.FloatTensor(self.X_seq[idx]),     # Sequential input window
            torch.FloatTensor(self.y[idx])          # Forecast target
        )
    
    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        """Inverse transform the target variable."""
        return self.ts_scaler.inverse_transform(y.reshape(-1, 2)).reshape(y.shape)


# Example usage
if __name__ == "__main__":
    
    data_root = BASE_DIR / "data" / "processed"
    static_features = np.load(data_root / "all_features.npy")
    time_series = np.load(data_root / "all_series.npy")
    
    train_dataset = WindTempDataset(
        static_features, time_series, 
        window_size=24, horizon=24, mode='train'
    )
    test_dataset = WindTempDataset(
        static_features, time_series, 
        window_size=24, horizon=24, mode='test'
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True, num_workers=4
    )
    test_loader = DataLoader(
        test_dataset, batch_size=32, shuffle=False, num_workers=4
    )
    
    static, seq, target = next(iter(train_loader))
    print(f"Static features shape: {static.shape}")  # (32, 10)
    print(f"Sequence shape: {seq.shape}")           # (32, 24, 2)
    print(f"Target shape: {target.shape}")          # (32, 1, 2)
