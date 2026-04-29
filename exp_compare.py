import os
import sys
import subprocess
import time
import json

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
RESULTS_DIR = os.path.join(BASE, 'exp_results')
os.makedirs(RESULTS_DIR, exist_ok=True)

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
            if self.transform: image = self.transform(image)
            return image
        else:
            label = self.data.iloc[idx, 0]
            image = self.data.iloc[idx, 1:].values.astype(np.float32)
            image = image.reshape(28, 28) / 255.0
            image = np.expand_dims(image, axis=0)
            image = torch.tensor(image)
            if self.transform: image = self.transform(image)
            return image, torch.tensor(label, dtype=torch.long)

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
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

def run_experiment(exp_name, optimizer_name, lr, batch_size, use_augmentation, use_early_stopping, num_epochs=20):
    log_path = os.path.join(RESULTS_DIR, f'{exp_name}_log.txt')
    log_f = open(log_path, 'w', buffering=1)
    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + '\n')
        log_f.flush()

    log(f'=== {exp_name} ===')
    log(f'Optimizer={optimizer_name}, LR={lr}, BS={batch_size}, Aug={use_augmentation}, ES={use_early_stopping}')

    device = torch.device('cpu')
    train_csv = os.path.join(BASE, 'digit-recognizer', 'train.csv')
    test_csv = os.path.join(BASE, 'digit-recognizer', 'test.csv')

    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
    val_test_transform = transforms.Compose([
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_dataset = MNISTDataset(train_csv, is_test=False, transform=train_transform)
    val_dataset = MNISTDataset(train_csv, is_test=False, transform=val_test_transform)
    test_dataset = MNISTDataset(test_csv, is_test=True, transform=val_test_transform)

    indices = list(range(len(train_dataset)))
    train_idx, val_idx = train_test_split(indices, test_size=0.1, random_state=42)
    train_subset = Subset(train_dataset, train_idx)
    val_subset = Subset(val_dataset, val_idx)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()

    if optimizer_name == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr)

    early_stopping = EarlyStopping(patience=7, min_delta=0.0001) if use_early_stopping else None

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_train_acc = 0.0
    best_epoch = 0

    t0 = time.time()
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

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_train_acc = train_acc
            best_epoch = epoch + 1

        log(f'Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}')

        if early_stopping:
            early_stopping(val_loss)
            if early_stopping.early_stop:
                log(f'Early stopping at epoch {epoch+1}')
                break

    elapsed = time.time() - t0
    log(f'\nBest: Epoch {best_epoch}, Train Acc: {best_train_acc:.4f}, Val Acc: {best_val_acc:.4f}, Val Loss: {best_val_loss:.4f}')
    log(f'Time: {elapsed:.1f}s')

    result = {
        'exp_name': exp_name,
        'optimizer': optimizer_name,
        'lr': lr,
        'batch_size': batch_size,
        'augmentation': use_augmentation,
        'early_stopping': use_early_stopping,
        'train_acc': round(best_train_acc, 4),
        'val_acc': round(best_val_acc, 4),
        'best_val_loss': round(best_val_loss, 4),
        'best_epoch': best_epoch,
        'train_losses': train_losses,
        'val_losses': val_losses,
    }

    with open(os.path.join(RESULTS_DIR, f'{exp_name}_result.json'), 'w') as f:
        json.dump(result, f, indent=2)

    log_f.close()
    return result

def plot_comparison(results):
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for i, r in enumerate(results):
        epochs = range(1, len(r['train_losses']) + 1)
        ax.plot(epochs, r['train_losses'], color=colors[i], linestyle='-', linewidth=2,
                label=f"{r['exp_name']} Train Loss")
        ax.plot(epochs, r['val_losses'], color=colors[i], linestyle='--', linewidth=2,
                label=f"{r['exp_name']} Val Loss")
    ax.set_xlabel('Epoch', fontsize=14)
    ax.set_ylabel('Loss', fontsize=14)
    ax.set_title('Comparison of 4 Experiments: Train & Val Loss', fontsize=16)
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(BASE, 'exp_comparison_loss.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f'Comparison plot saved to {save_path}')

if __name__ == '__main__':
    experiments = [
        ('Exp1', 'SGD',  0.01, 64,  False, False),
        ('Exp2', 'Adam', 0.001, 64,  False, False),
        ('Exp3', 'Adam', 0.001, 128, False, True),
        ('Exp4', 'Adam', 0.001, 64,  True,  True),
    ]

    all_results = []
    for exp_name, opt, lr, bs, aug, es in experiments:
        print(f'\n{"="*60}', flush=True)
        print(f'Starting {exp_name}: opt={opt}, lr={lr}, bs={bs}, aug={aug}, es={es}', flush=True)
        print(f'{"="*60}', flush=True)
        result = run_experiment(exp_name, opt, lr, bs, aug, es, num_epochs=20)
        all_results.append(result)
        print(f'{exp_name} done! Best Val Acc: {result["val_acc"]}, Best Epoch: {result["best_epoch"]}', flush=True)

    print('\n' + '='*60, flush=True)
    print('ALL EXPERIMENTS COMPLETE', flush=True)
    print('='*60, flush=True)

    summary = []
    for r in all_results:
        summary.append({
            'exp_name': r['exp_name'],
            'optimizer': r['optimizer'],
            'lr': r['lr'],
            'batch_size': r['batch_size'],
            'augmentation': r['augmentation'],
            'early_stopping': r['early_stopping'],
            'train_acc': r['train_acc'],
            'val_acc': r['val_acc'],
            'best_val_loss': r['best_val_loss'],
            'best_epoch': r['best_epoch'],
        })
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(RESULTS_DIR, 'summary.csv'), index=False)
    print(summary_df.to_string(index=False), flush=True)

    plot_comparison(all_results)
