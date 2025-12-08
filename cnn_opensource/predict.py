import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from model.cnn_opensource.shared.hyper_param import NUM_FEATURE, WIND_DATA_FILES, TEMPERATURE_DATA_FILES, YAER_AVG_TEMP
from cnn_model import CNNModel
import torch

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / 'models'
SCALER_DIR = BASE_DIR / 'scaler'
PREDATA_DIR = BASE_DIR / 'data' / 'predata'

def cnn_maker():
    """Create a CNN model with the specified parameters."""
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

    cnn_model = CNNModel(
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
    cnn_model.load_state_dict(checkpoint['model_state_dict'])
    cnn_model.eval()

    # Load the persisted scalers for both static features and time series
    cnn_static_scaler = joblib.load(SCALER_DIR / "static_scaler.joblib")
    cnn_ts_scaler = joblib.load(SCALER_DIR / "ts_scaler.joblib")

    return cnn_model, cnn_static_scaler, cnn_ts_scaler


def load_oid_and_feature(temp: float, id: int):
    assert isinstance(temp, float)
    file_index = 0
        
    wind_file = WIND_DATA_FILES[file_index]

    df_wind = pd.read_csv(PREDATA_DIR / wind_file)
    feature = df_wind.iloc[id, 1: NUM_FEATURE].to_list()
    oid = df_wind.iloc[id, 0]
    feature.append(temp)
    feature = np.array(feature)

    return oid, feature


def predict(
    feature,
    predict_len,
    window_size,
    static_scaler,
    ts_scaler,
    eval_model,
    step_size: int = 1,
):
        
    if step_size <= 0:
        raise ValueError("step_size must be positive.")

    # Keep rolling prediction buffers so we can feed forecasts back as inputs
    wind_preds = [0]*window_size
    temp_preds = [0]*window_size
    
    # Initialize the temporal input, optionally replacing zeros with history
    series_array = np.zeros((1, window_size, 2))  # [1, window_size, 2]
    static_array = np.array(feature).reshape(1, -1) 
    static_normal = static_scaler.transform(static_array) 
    static_normal = torch.FloatTensor(static_normal)
    # Keep the temporal component unnormalized to simplify inversion later
    series_normal = torch.FloatTensor(series_array[0]).unsqueeze(0)  # [1, window_size, 2]

    generated_steps = 0
    effective_step_size = None

    while generated_steps < predict_len:
        with torch.no_grad():
            y_pred_normalized = eval_model(static_normal, series_normal)

        if effective_step_size is None:
            output_horizon = y_pred_normalized.shape[1]
            if output_horizon <= 0:
                raise ValueError("Model produced empty forecast horizon.")
            effective_step_size = min(step_size, output_horizon)

        remaining_steps = predict_len - generated_steps
        current_step = min(effective_step_size, remaining_steps)

        pred_normalized = y_pred_normalized[0, :current_step].detach().cpu().numpy()

        wind_preds.extend(pred_normalized[:, 0].tolist())
        temp_preds.extend(pred_normalized[:, 1].tolist())

        generated_steps += current_step

        if generated_steps < predict_len:
            last_wind = wind_preds[-window_size:]
            last_temp = temp_preds[-window_size:]
            tmp_series = np.transpose(np.array([last_wind, last_temp]))
            series_normal = torch.FloatTensor(tmp_series).unsqueeze(0)
    
    all_preds_normalized = np.array([wind_preds[window_size:], temp_preds[window_size:]]).T
    all_preds_original_scale = ts_scaler.inverse_transform(all_preds_normalized)

    wind_preds_final = all_preds_original_scale[:, 0].tolist()
    temp_preds_final = all_preds_original_scale[:, 1].tolist()

    return wind_preds_final, temp_preds_final

def predict_all(model, static_scaler, ts_scaler, temp_dict, output_file, step_size: int = 1):
    wind_frame = pd.read_csv(PREDATA_DIR / "2019train_data_wind.csv", index_col=0, header=None)

    anaylsis_result = {}
    for id in range(len(wind_frame)-1):
        result_dict = {}
        for name, temp in temp_dict.items():
            oid, feature = load_oid_and_feature(temp, id)
            wind_preds_final, temp_preds_final = predict(
                feature=feature,
                predict_len=169,
                window_size=24,
                static_scaler=static_scaler,
                ts_scaler=ts_scaler,
                eval_model=model,
                step_size=step_size,
            )
            result_dict[name] = {
                "oid": int(oid),
                "year": name,
                "feature": feature.tolist(),
                "pred_wind": wind_preds_final,
                "pred_temp": temp_preds_final,
            }
        anaylsis_result[int(oid)] = result_dict
        print(f"Completed OID: {oid}")

    # Convert the list of dictionaries to a json
    with open(output_file, "w") as f:
        import json
        json.dump(anaylsis_result, f, indent=4)


if __name__ == "__main__":
    step_size = 24 # 1, 3, 6, 12, 24
    # TODO This is @JPY You need to fill in the predict_dict with appropriate values
    predict_dict = {
        "2050": 39.8,
        "2070": 41.5,
        # "2050_some_case": 42.0,
    }
    # cnn
    cnn_model, cnn_static_scaler, cnn_ts_scaler = cnn_maker()
    predict_all(cnn_model, cnn_static_scaler, cnn_ts_scaler, predict_dict, f"cnn1d_analysis_result_{step_size}.json", step_size=step_size)
