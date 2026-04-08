from models.cnntcn import CNNTCNModel
from utils.data_loader import CustomDataset
from experiment.exp_basic import Exp_Basic
from sklearn.model_selection import train_test_split
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import time
import copy
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['simhei']
plt.rcParams["axes.unicode_minus"] = False


class Experiment_CNNTCN(Exp_Basic):
    def __init__(self, config):
        self.data_partitions = None
        super(Experiment_CNNTCN, self).__init__(config)

    def _build_model(self):
        model = CNNTCNModel(
            time_input=self.config['model'].get('time_input', 64),
            tcn_channels=self.config['model'].get('tcn_channels', [32, 64]),
            input_channels=self.config['model']['input_channels'],
            num_classes=self.config['model']['num_classes'],
            tcn_kernel_size=self.config['model'].get('tcn_kernel_size', 3),
            tcn_dropout=self.config['model'].get('tcn_dropout', 0.1),
            conv1_out_channels=32,
            msb1_out_channels=32,
            msb2_out_channels=64,
            msb3_out_channels=64,
            msb_mini1_out_channels=128,
            msb_mini2_out_channels=128,
            conv_1x1_relu_out_channels=192,
            pool_kernel_size=2,
            pool_stride=2,
        )
        return model

    def _prepare_data(self):
        if self.data_partitions is not None:
            return self.data_partitions

        data = np.load(self.config['data']['npzfile_open_path_name'])
        X = data['data']
        y = data['labels']

        indices = np.random.permutation(len(X))
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        rs = self.config['data']['random_seed']

        X_train, X_temp, y_train, y_temp = train_test_split(
            X_shuffled,
            y_shuffled,
            test_size=0.3,
            stratify=y_shuffled,
            random_state=rs
        )

        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=1 / 3,
            stratify=y_temp,
            random_state=rs
        )

        self.data_partitions = {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }
        return self.data_partitions

    def _get_data(self, flag):
        data_partitions = self._prepare_data()
        data, label = data_partitions[flag]

        datasets = CustomDataset(data, label)
        shuffle = True if flag == 'train' else False

        data_loader = DataLoader(
            datasets,
            batch_size=self.config['training']['batch_size'],
            shuffle=shuffle,
            drop_last=self.config['training']['drop_last'],
            num_workers=self.config['training']['num_workers']
        )
        return data_loader

    def _select_optimizer(self):
        return torch.optim.Adam(
            self.model.parameters(),
            lr=self.config['training']['learning_rate']
        )

    def _select_criterion(self):
        return nn.CrossEntropyLoss()

    def train(self, device):
        train_loader = self._get_data(flag='train')
        val_loader = self._get_data(flag='val')

        path = self.config['training']['best_model_path']
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        train_loss_history = []
        train_acc_history = []
        val_loss_history = []
        val_acc_history = []

        self.model = self.model.to(device)
        best_accuracy = 0.0
        best_model = self.model

        epochs = self.config['training']['epochs']
        for epoch in range(epochs):
            print(f'Epoch {epoch + 1}/{epochs}')

            self.model.train()
            train_loss_epoch = 0.0
            train_correct_epoch = 0

            for seq, labels in train_loader:
                seq, labels = seq.to(device), labels.to(device)
                model_optim.zero_grad()
                y_pred = self.model(seq)
                loss = criterion(y_pred, labels)

                train_loss_epoch += loss.item() * seq.size(0)
                predicted_labels = torch.argmax(y_pred, dim=1)
                train_correct_epoch += (predicted_labels == labels).sum().item()

                loss.backward()
                model_optim.step()

            train_accuracy = train_correct_epoch / len(train_loader.dataset)
            train_loss = train_loss_epoch / len(train_loader.dataset)
            train_acc_history.append(train_accuracy)
            train_loss_history.append(train_loss)

            self.model.eval()
            val_loss_epoch = 0.0
            val_correct_epoch = 0
            with torch.no_grad():
                for data, label in val_loader:
                    data, label = data.to(device), label.to(device)
                    pre = self.model(data)
                    loss = criterion(pre, label)
                    val_loss_epoch += loss.item() * data.size(0)
                    predicted_labels = torch.argmax(pre, dim=1)
                    val_correct_epoch += (predicted_labels == label).sum().item()

            val_accuracy = val_correct_epoch / len(val_loader.dataset)
            val_loss = val_loss_epoch / len(val_loader.dataset)
            val_acc_history.append(val_accuracy)
            val_loss_history.append(val_loss)

            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                best_model = copy.deepcopy(self.model)

            print(
                f"Train Loss: {train_loss:.4f} Acc: {train_accuracy:.4f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_accuracy:.4f}"
            )
            print('-' * 10)

        best_model_path = path + '/' + 'checkpoint.pth'
        torch.save(best_model.state_dict(), best_model_path)

        print("best_accuracy :", best_accuracy)
        print(f'\nDuration: {time.time() - time_now:.0f} seconds')

        plt.figure(figsize=(14, 7), dpi=100)
        plt.plot(train_loss_history, color='b', label='train_loss')
        plt.plot(train_acc_history, color='g', label='train_acc')
        plt.plot(val_loss_history, color='y', label='val_loss')
        plt.plot(val_acc_history, color='r', label='val_acc')
        plt.legend(fontsize=12)
        plt.title('Visualization of CNN+TCN training process', fontsize=16)
        plt.savefig(os.path.join(path, 'train_val_curve.png'), dpi=200, bbox_inches='tight')
        plt.close()

        return best_model

    def test(self, device):
        test_loader = self._get_data(flag='test')

        path = self.config['training']['best_model_path']
        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path, map_location=device))
        self.model = self.model.to(device)

        true_labels = []
        predicted_labels = []

        self.model.eval()
        with torch.no_grad():
            for test_data, test_label in test_loader:
                true_labels.extend(test_label.tolist())
                test_data = test_data.to(device)
                test_output = self.model(test_data)
                predicted = torch.argmax(test_output, dim=1)
                predicted_labels.extend(predicted.tolist())

        report = classification_report(
            true_labels,
            predicted_labels,
            target_names=['inner', 'ball', 'outer', 'comb', 'health'],
            digits=4
        )
        print(report)

        folder_path = self.config['training']['predicted_folder_path']
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        true_labels = np.array(true_labels)
        predicted_labels = np.array(predicted_labels)
        np.save(folder_path + 'true.npy', true_labels)
        np.save(folder_path + 'pred.npy', predicted_labels)

        return
