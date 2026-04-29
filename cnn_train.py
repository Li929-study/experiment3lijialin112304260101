import os
import sys
import subprocess

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    try:
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'matplotlib', '-q'], timeout=300)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        HAS_MPL = True
    except:
        HAS_MPL = False

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms
import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split

BASE = 'E:/machinelearing/kaggleclass'
LOG_PATH = os.path.join(BASE, 'train_log.txt')
LOSS_PLOT_PATH = os.path.join(BASE, 'loss_curve.png')
BEST_MODEL_PATH = os.path.join(BASE, 'best_model.pth')

class RandomGaussianNoise:
    def __init__(self, mean=0.0, std=0.05, p=0.5):
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        if isinstance(img, torch.Tensor):
            noise = torch.randn_like(img) * self.std + self.mean
            return torch.clamp(img + noise, 0.0, 1.0)
        return img

class RandomContrast:
    def __init__(self, factor_range=(0.8, 1.2), p=0.5):
        self.factor_range = factor_range
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        factor = random.uniform(*self.factor_range)
        if isinstance(img, torch.Tensor):
            mean = img.mean()
            return torch.clamp((img - mean) * factor + mean, 0.0, 1.0)
        return img

class MNISTDataset(Dataset):
    def __init__(self, csv_file, is_test=False, transform=None):
        self.data = pd.read_csv(csv_file)
        self.is_test = is_test
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.is_test:
            image = self.data.iloc[idx, :].values.astype(np.float32)
            image = image.reshape(28, 28) / 255.0
            image = np.expand_dims(image, axis=0)
            image = torch.tensor(image)
            if self.transform:
                image = self.transform(image)
            return image
        else:
            label = self.data.iloc[idx, 0]
            image = self.data.iloc[idx, 1:].values.astype(np.float32)
            image = image.reshape(28, 28) / 255.0
            image = np.expand_dims(image, axis=0)
            image = torch.tensor(image)
            if self.transform:
                image = self.transform(image)
            return image, torch.tensor(label, dtype=torch.long)

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class EarlyStopping:
    def __init__(self, patience=7, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def plot_loss(train_losses, val_losses, save_path):
    if not HAS_MPL:
        return False
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    plt.title('Training & Validation Loss', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return True

def main():
    log_f = open(LOG_PATH, 'w', buffering=1)

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + '\n')
        log_f.flush()

    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        log(f'Device: {device}')
        log(f'matplotlib available: {HAS_MPL}')

        train_csv = os.path.join(BASE, 'digit-recognizer', 'train.csv')
        test_csv = os.path.join(BASE, 'digit-recognizer', 'test.csv')

        train_transform = transforms.Compose([
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15), shear=10),
            transforms.RandomApply([transforms.RandomPerspective(distortion_scale=0.2)], p=0.2),
            RandomGaussianNoise(mean=0.0, std=0.03, p=0.3),
            RandomContrast(factor_range=(0.8, 1.2), p=0.3),
            transforms.Normalize((0.1307,), (0.3081,)),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3)),
        ])
        val_test_transform = transforms.Compose([
            transforms.Normalize((0.1307,), (0.3081,)),
        ])

        log('Loading datasets...')
        log('Augmentations: RandomAffine, RandomPerspective, GaussianNoise, Contrast, RandomErasing')
        train_dataset = MNISTDataset(train_csv, is_test=False, transform=train_transform)
        val_dataset = MNISTDataset(train_csv, is_test=False, transform=val_test_transform)
        test_dataset = MNISTDataset(test_csv, is_test=True, transform=val_test_transform)
        log(f'Train={len(train_dataset)}, Test={len(test_dataset)}')

        indices = list(range(len(train_dataset)))
        train_idx, val_idx = train_test_split(indices, test_size=0.1, random_state=42)
        train_subset = Subset(train_dataset, train_idx)
        val_subset = Subset(val_dataset, val_idx)
        log(f'Split: train={len(train_idx)}, val={len(val_idx)}')

        batch_size = 128
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        model = CNN().to(device)
        log(f'Params: {sum(p.numel() for p in model.parameters())}')

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

        num_epochs = 50
        patience = 7
        early_stopping = EarlyStopping(patience=patience, min_delta=0.0001)

        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        best_model_state = None

        log(f'Training {num_epochs} epochs with early stopping (patience={patience})...')
        for epoch in range(num_epochs):
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            train_loss = running_loss / len(train_loader)
            train_acc = correct / total
            train_losses.append(train_loss)

            model.eval()
            val_running_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_running_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            val_loss = val_running_loss / len(val_loader)
            val_acc = val_correct / val_total
            val_losses.append(val_loss)

            scheduler.step(val_loss)

            log(f'Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {optimizer.param_groups[0]["lr"]:.6f}')

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
                torch.save(best_model_state, BEST_MODEL_PATH)
                log(f'  -> Best model saved (val_loss: {val_loss:.4f})')

            early_stopping(val_loss)
            if early_stopping.early_stop:
                log(f'Early stopping triggered at epoch {epoch+1}! (no improvement for {patience} epochs)')
                break

        actual_epochs = len(train_losses)
        log(f'\nTraining stopped at epoch {actual_epochs}')
        log(f'Best Val Loss: {best_val_loss:.4f}')

        if plot_loss(train_losses, val_losses, LOSS_PLOT_PATH):
            log(f'Loss curve saved to {LOSS_PLOT_PATH}')
        else:
            log('matplotlib not available, saving loss data to CSV instead')
            loss_data = pd.DataFrame({
                'epoch': range(1, len(train_losses) + 1),
                'train_loss': train_losses,
                'val_loss': val_losses
            })
            loss_data.to_csv(os.path.join(BASE, 'loss_data.csv'), index=False)
            log('Loss data saved to loss_data.csv')

        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        elif os.path.exists(BEST_MODEL_PATH):
            model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True))
            log('Loaded best model from disk')

        log('Generating predictions...')
        model.eval()
        predictions = []
        with torch.no_grad():
            for images in test_loader:
                images = images.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                predictions.extend(predicted.cpu().numpy())

        submission = pd.DataFrame({'ImageId': range(1, len(predictions) + 1), 'Label': predictions})
        submission.to_csv(os.path.join(BASE, 'sample_submission.csv'), index=False)
        log(f'Done! {len(predictions)} predictions saved to sample_submission.csv')

    except Exception as e:
        import traceback
        log(f'ERROR: {e}')
        log(traceback.format_exc())
    finally:
        log_f.close()

if __name__ == '__main__':
    main()
