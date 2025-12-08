import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from model.cnn_opensource.shared.hyper_param import NUM_FEATURE, WIND_DATA_FILES, TEMPERATURE_DATA_FILES, YAER_AVG_TEMP
from cnn_model import CNNModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / 'models'
SCALER_DIR = BASE_DIR / 'scaler'
PREDATA_DIR = BASE_DIR / 'data' / 'predata'


def predict_and_plot(
    static_array: np.ndarray,
    window_size: int,
    true_wind: np.ndarray,
    true_temp: np.ndarray,
    step_size: int = 1,
):
    """Run iterative prediction and plot results.

    Args:
        static_array (np.ndarray): Static feature vector.
        window_size (int): Sliding window length for the temporal input.
        true_wind (np.ndarray): Ground-truth wind series in original scale.
        true_temp (np.ndarray): Ground-truth temperature series in original scale.
        step_size (int): Number of forecast steps produced per iteration.
    """

    input_seq_len = 24
    input_seq_features = 2
    static_features_dim = 10
    output_horizon = 24
    output_features = 2
    num_cnn_channels = 64
    kernel_size = 3
    # To Understand the 24 receptive field, consider: 12 fully connected layers, 12 CNN layers, and a kernel size of 3.
    num_cnn_layers = 12
    fc_hidden_dim = 128

    model = CNNModel(
        input_seq_len=input_seq_len,
        input_seq_features=input_seq_features,
        static_features_dim=static_features_dim,
        output_horizon=output_horizon,
        output_features=output_features,
        num_cnn_channels=num_cnn_channels,
        kernel_size=kernel_size,
        num_cnn_layers=num_cnn_layers,
        fc_hidden_dim=fc_hidden_dim
    )
    checkpoint  = torch.load(MODEL_DIR / "best_model.pth", map_location=torch.device("cpu"))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load scalers for both static features and time series
    static_scaler = joblib.load(SCALER_DIR / "static_scaler.joblib")
    ts_scaler = joblib.load(SCALER_DIR / "ts_scaler.joblib")
    
    # Prepare target horizon
    predict_len = true_wind.shape[0]

    if step_size <= 0:
        raise ValueError("step_size must be positive.")

    effective_step_size = min(step_size, output_horizon)
    
    # Initialize buffers that will hold iterative predictions
    wind_preds = [0]*window_size
    temp_preds = [0]*window_size
    
    # Initialize the temporal input with zeros (or prepend historical data if preferred)
    series_array = np.zeros((1, window_size, 2))  # [1, window_size, 2]
    static_array = np.array(static_array).reshape(1, -1) 
    static_normal = static_scaler.transform(static_array) 
    static_normal = torch.FloatTensor(static_normal)
    # Keep the temporal signal in the original scale so we can invert it later
    series_normal = torch.FloatTensor(series_array[0]).unsqueeze(0)  # [1, window_size, 2]

    
    generated_steps = 0
    while generated_steps < predict_len:
        remaining_steps = predict_len - generated_steps
        current_step = min(effective_step_size, remaining_steps)

        # Produce the next block of forecasts
        with torch.no_grad():
            y_pred_normalized = model(static_normal, series_normal)  # [1, output_horizon, 2]
            pred_normalized = y_pred_normalized[0, :current_step].cpu().numpy()  # [current_step, 2]

        wind_preds.extend(pred_normalized[:, 0].tolist())
        temp_preds.extend(pred_normalized[:, 1].tolist())

        generated_steps += current_step

        # Update the rolling window with the newest predictions
        if generated_steps < predict_len:
            last_wind = wind_preds[-window_size:]
            last_temp = temp_preds[-window_size:]
            tmp_series = np.transpose(np.array([last_wind, last_temp]))
            series_normal = torch.FloatTensor(tmp_series).unsqueeze(0)  # [1, window_size, 2]
    
    all_preds_normalized = np.array([wind_preds[window_size:], temp_preds[window_size:]]).T
    all_preds_original_scale = ts_scaler.inverse_transform(all_preds_normalized)

    wind_preds_final = all_preds_original_scale[:, 0].tolist()
    temp_preds_final = all_preds_original_scale[:, 1].tolist()

    # Plot the predictions against the ground truth
    plt.figure(figsize=(12, 6))
    
    plt.subplot(2, 1, 1)
    plt.plot(true_wind, label='True Wind', color='blue')
    plt.plot(wind_preds_final, label='Predicted Wind', color='red', linestyle='--')
    plt.title('Wind Speed Prediction')
    plt.legend()
    
    plt.subplot(2, 1, 2)
    plt.plot(true_temp, label='True Temp', color='green')
    plt.plot(temp_preds_final, label='Predicted Temp', color='orange', linestyle='--')
    plt.title('Temperature Prediction')
    plt.legend()
    
    plt.tight_layout()
    plt.show()


def load_year_and_oid(year: str, id: int, step_size: int = 1):
    match year:
        case "2019":
            file_index = 0
        case "2020":
            file_index = 1
        case "2021":
            file_index = 2
        case "2022":
            file_index = 3
        case "2023":
            file_index = 4
        
    wind_file = WIND_DATA_FILES[file_index]
    temp_file = TEMPERATURE_DATA_FILES[file_index]

    df_wind = pd.read_csv(PREDATA_DIR / wind_file)
    df_temp = pd.read_csv(PREDATA_DIR / temp_file)
    feature = df_wind.iloc[id, 1: NUM_FEATURE].to_list()
    feature.append(YAER_AVG_TEMP[year])
    feature = np.array(feature)
    true_wind = df_wind.iloc[id, NUM_FEATURE+1 :].to_numpy()
    true_temp = df_temp.iloc[id, NUM_FEATURE+1 :].to_numpy()

    predict_and_plot(feature, 24, true_wind, true_temp, step_size=step_size)

if __name__ == "__main__":
    load_year_and_oid("2023", 469, step_size=24)
    load_year_and_oid("2023", 1572, step_size=24)
