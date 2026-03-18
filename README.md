
> # WRF-based hybrid model for high-resolution prediction of urban thermal–wind environments under present and future climate scenarios

> **⚠️ Version Note (v1.0-beta)**
> This is the initial open-source release (Version 1) of our codebase, corresponding to the proof stage of our manuscript. We are currently making final refinements to the code structure and documentation. **The final, polished version is coming soon!** Stay tuned for updates.

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange.svg)](https://pytorch.org/)

This repository contains the official implementation of the convolutional neural network (CNN) module proposed in the paper: **"WRF-based hybrid model for high-resolution prediction of urban thermal–wind environments under present and future climate scenarios"** (*Sustainable Cities and Society*).

## Overview

Accurately and efficiently simulating large-scale urban wind and thermal environments is a persistent computational challenge. This repository provides the data-driven deep learning component of a fast hybrid modeling framework. 

By coupling the Weather Research and Forecasting (WRF) model with an improved 1D-CNN architecture, this tool enables the rapid prediction of high-resolution spatio-temporal patterns of urban wind speed and air temperature. The model captures complex mesoscale physical mechanisms and local urban morphological effects (such as WSR, SVF, GCR, and BFR), achieving approximately **two orders of magnitude speed-up** over conventional physics-based simulations while maintaining rigorous accuracy (RMSE < 0.43°C for temperature, < 0.24 m/s for wind speed). 

**⚠️ Important Note on Data Preparation:** The 1D-CNN is designed to take **hourly meteorological data** simulated by the WRF model as its dynamic input, combined with static urban morphological indicators. The default spatial resolution for these inputs is **500m × 500m** per grid cell. Therefore, to successfully train or fine-tune this model for your own case studies, you must prepare your training dataset (both time-series WRF outputs and static urban features) to strictly match the input dimensions and formats expected by the model. Please refer to the data loader scripts for exact structural requirements before initiating training.

This lightweight model can be trained and deployed with limited computational resources, offering a transferable tool for future urban climate assessment and building energy simulation under extreme heat scenarios.

## Repository Structure

The codebase is organized as follows:

```text
├── cnn_opensource/
│   ├── cnn_model.py          # Core CNN architecture definition
│   ├── train.py              # Script for model training
│   ├── test.py               # Script for evaluating model performance
│   ├── predict.py            # Script for generating predictions on new scenarios
│   ├── shared/
│   │   ├── data_loader.py    # Utility for loading and batching dataset
│   │   └── hyper_param.py    # Centralized hyperparameter and path configurations
│   ├── models/
│   │   └── best_model.pth    # Pre-trained model weights (best validation performance)
│   └── scaler/
│       ├── static_scaler.joblib  # Fitted scaler for static morphological features
│       └── ts_scaler.joblib      # Fitted scaler for time-series meteorological features
├── requirements.txt          # Environment dependencies
└── README.md                 # Project documentation
```

## Dependencies & Installation

This project is built using Python and PyTorch. To run the code, we recommend setting up a virtual environment (e.g., via `conda` or `venv`). 

1. **Clone the repository:**
```bash
git clone [https://github.com/bior-lab/Physics-Informed-Hybrid-Model-for-Urban-Thermal-Wind-Prediction.git](https://github.com/bior-lab/Physics-Informed-Hybrid-Model-for-Urban-Thermal-Wind-Prediction.git)
cd Physics-Informed-Hybrid-Model-for-Urban-Thermal-Wind-Prediction
```

2. **Install the required dependencies:**
The required packages include `torch`, `numpy`, `scikit-learn`, `joblib`, and `pandas`. Install them directly via the provided requirements file:
```bash
pip install -r requirements.txt
```

## Usage

Before running the scripts, ensure your training/testing datasets are placed in the correct directories as specified in `cnn_opensource/shared/hyper_param.py`. 

### 1. Training the Model
To train the CNN model from scratch using your dataset, execute:
```bash
python cnn_opensource/train.py
```
*Note: Training hyperparameters (e.g., learning rate, epochs, batch size) can be modified in `hyper_param.py`.*

### 2. Evaluating the Model
To evaluate the model's accuracy (RMSE, MAE, R²) on the test dataset using the saved weights:
```bash
python cnn_opensource/test.py
```

### 3. Inference / Prediction
To generate wind and temperature predictions for current or future climate scenarios (e.g., 2080 high-emission scenarios):
```bash
python cnn_opensource/predict.py
```
This script will load `best_model.pth` and the corresponding feature scalers from the `scaler/` directory to output high-resolution spatio-temporal climate predictions.

## Citation

If you find this code or our methodology useful in your research, please consider citing our paper:

```bibtex
@article{jie2026wrf,
  title={WRF-based hybrid model for high-resolution prediction of urban thermal-wind environments under present and future climate scenarios},
  author={Jie, Pengyu and Li, Guanda and Wang, Jiashuo and Santamouris, Matthaios and Du, Sihong and Zhu, Sijie and Yue, Hongzhe and Feng, Guanli and Hu, Maomao and Shi, Xing},
  journal={Sustainable Cities and Society},
  volume={107315},
  year={2026},
  publisher={Elsevier},
  doi={10.1016/j.scs.2026.107315},
  url={[https://doi.org/10.1016/j.scs.2026.107315](https://doi.org/10.1016/j.scs.2026.107315)}
}
```

## License
This project is licensed under the [MIT License](LICENSE).
