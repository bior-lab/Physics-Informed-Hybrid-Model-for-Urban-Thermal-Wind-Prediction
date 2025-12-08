import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from datetime import datetime
import os
from pathlib import Path
from model.cnn_opensource.shared.data_loader import WindTempDataset
from cnn_model import CNNModel
from model.cnn_opensource.shared.hyper_param import NUM_FEATURE
from torch.optim.lr_scheduler import ReduceLROnPlateau

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = BASE_DIR / 'models'
DEFAULT_LOG_DIR = BASE_DIR / 'runs'
PROCESSED_DATA_DIR = BASE_DIR / 'data' / 'processed'


def train_model(model, train_loader, test_loader, criterion, optimizer,
                scheduler, num_epochs=100, model_save_path=DEFAULT_MODEL_DIR,
                log_dir=DEFAULT_LOG_DIR):
    """
    Train a CNN-based forecaster and persist checkpoints.

    Args:
        model (nn.Module): Model to optimize.
        train_loader (DataLoader): Batched training data.
        test_loader (DataLoader): Batched validation data.
        criterion: Loss function used for supervision.
        optimizer: Optimizer instance.
        scheduler: Learning-rate scheduler updated with validation loss.
        num_epochs (int, optional): Number of epochs to train. Defaults to 100.
        model_save_path (str | Path, optional): Path to store checkpoints. Defaults to DEFAULT_MODEL_DIR.
        log_dir (str | Path, optional): TensorBoard log directory. Defaults to DEFAULT_LOG_DIR.
    """
    model_save_path = Path(model_save_path)
    log_dir = Path(log_dir)

    # Ensure the checkpoint directory exists
    model_save_path.mkdir(parents=True, exist_ok=True)
    
    # Set up TensorBoard logging
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = log_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    
    device = next(model.parameters()).device
    print(f"Training on device: {device}")

    best_test_loss = float('inf')
    
    for epoch in range(num_epochs):
        
        model.train()
        train_loss = 0.0
        
        # Training phase
        for static, seq, target in train_loader:
            
            # Send data to the current device (GPU or CPU)
            static = static.to(device)
            seq = seq.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            
            # Combine static and sequential features inside the forward pass
            outputs = model(static, seq)
            
            # Optimize toward accurate wind-speed and temperature forecasts
            loss = criterion(outputs, target)
            
            loss.backward()
            # Prevent gradient explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item() * seq.size(0)
        
        # Log average training loss
        train_loss /= len(train_loader.dataset)
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.flush()

        # Validation phase
        test_loss = 0.0
        model.eval()
        with torch.no_grad():
            for static, seq, target in test_loader:
                static = static.to(device)
                seq = seq.to(device)
                target = target.to(device)
                outputs = model(static, seq)
                loss = criterion(outputs, target)
                test_loss += loss.item() * seq.size(0)
        
        test_loss /= len(test_loader.dataset)
        writer.add_scalar('Loss/test', test_loss, epoch)
        writer.flush()
        # Step the scheduler with validation feedback
        scheduler.step(test_loss)

        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}')
        
        
        # Save checkpoints periodically
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': test_loss,
            }, model_save_path / f'model_epoch_{epoch+1}.pth')

        # Track the best-performing checkpoint
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': test_loss,
            }, model_save_path / 'best_model.pth')
    
    writer.close()
    print(f'Training complete. Best test loss: {best_test_loss:.4f}')


def evaluate_model(model, test_loader, dataset):
    """Evaluate the model and report errors in the original scale."""
    model.eval()
    predictions = []
    targets = []
    device = next(model.parameters()).device  

    with torch.no_grad():
        for static, seq, target in test_loader:
            static = static.to(device)
            seq = seq.to(device)
            target = target.to(device)
            output = model(static, seq)
            
            predictions.append(output.cpu().numpy())
            targets.append(target.cpu().numpy())
    
    predictions = np.concatenate(predictions, axis=0)
    targets = np.concatenate(targets, axis=0)
    
    predictions = dataset.inverse_transform(predictions)
    targets = dataset.inverse_transform(targets)
    
    wind_mae = np.mean(np.abs(predictions[:, 0, 0] - targets[:, 0, 0]))
    wind_rmse = np.sqrt(np.mean((predictions[:, 0, 0] - targets[:, 0, 0])**2))
    
    temp_mae = np.mean(np.abs(predictions[:, 0, 1] - targets[:, 0, 1]))
    temp_rmse = np.sqrt(np.mean((predictions[:, 0, 1] - targets[:, 0, 1])**2))
    
    print(f'Wind - MAE: {wind_mae:.2f}, RMSE: {wind_rmse:.2f}')
    print(f'Temperature - MAE: {temp_mae:.2f}, RMSE: {temp_rmse:.2f}')
    
    return {
        'wind_mae': wind_mae,
        'wind_rmse': wind_rmse,
        'temp_mae': temp_mae,
        'temp_rmse': temp_rmse
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    static_features = np.load(PROCESSED_DATA_DIR / "all_features_v3.npy")
    time_series = np.load(PROCESSED_DATA_DIR / "all_series_v3.npy")   

    train_dataset = WindTempDataset(static_features, time_series, mode='train')
    test_dataset = WindTempDataset(static_features, time_series, mode='test')
    
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    input_seq_len = 24
    input_seq_features = 2 
    static_features_dim = NUM_FEATURE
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
    model.to(device)  # Move the model to GPU or CPU

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # Halve the learning rate if the validation loss plateaus for three epochs
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    
    num_epochs = 50
    train_model(model, train_loader, test_loader, criterion, optimizer, 
                scheduler, num_epochs=num_epochs)
    
    checkpoint = torch.load(DEFAULT_MODEL_DIR / 'best_model.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    metrics = evaluate_model(model, test_loader, test_dataset)
    print(metrics)
    # Add extra evaluation logic here if needed (e.g., visualization)

if __name__ == '__main__':
    
    main()
