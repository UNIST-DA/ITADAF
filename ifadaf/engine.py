"""Metrics, evaluation and the supervised (source) training loop."""
import copy

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from tqdm import trange

from .adapt.losses import F1Loss
from .data.dataset import encode_labels
from .utils import get_device


def compute_metrics(real_values, pred_values, num_classes):
    """[Accuracy, F1, Sensitivity, Specificity, PPV, NPV, Negative F1, Macro F1, Micro F1, Weighted F1]."""
    tol = 1e-6
    macro_f1 = f1_score(real_values, pred_values, average='macro', zero_division=0)
    micro_f1 = f1_score(real_values, pred_values, average='micro', zero_division=0)
    weighted_f1 = f1_score(real_values, pred_values, average='weighted', zero_division=0)

    if num_classes == 2:
        cm = confusion_matrix(real_values, pred_values, labels=[0, 1])
        TN, FN, TP, FP = cm[0][0], cm[1][0], cm[1][1], cm[0][1]
        accuracy = round((TP + TN) / (TN + FN + TP + FP), 4)
        precision = round(TP / (TP + FP + tol), 4)
        recall = round(TP / (TP + FN + tol), 4)
        f1 = f1_score(real_values, pred_values, zero_division=0)
        fpr = round(FP / (TN + FP + tol), 4)
        sensitivity, specificity, ppv = recall, 1 - fpr, precision
        npv = round(TN / (TN + FN + tol), 4)
        negative_f1 = round(2 * ((npv * specificity) / (npv + specificity + tol)), 4)
        return [accuracy, f1, sensitivity, specificity, ppv, npv, negative_f1, macro_f1, micro_f1, weighted_f1]

    # Multi-class: macro averages; specificity and NPV are not defined.
    accuracy = round(np.mean(real_values == pred_values), 4)
    sensitivity = recall_score(real_values, pred_values, average='macro', zero_division=0)
    ppv = precision_score(real_values, pred_values, average='macro', zero_division=0)
    return [accuracy, macro_f1, sensitivity, 0.0, ppv, 0.0, macro_f1, macro_f1, micro_f1, weighted_f1]


def evaluate(model, device, loader, task):
    """Returns (metrics, loss, predictions, true labels, embeddings, scores) on `loader`."""
    model.eval()
    criterion = F1Loss()
    test_loss = 0
    with torch.no_grad():
        trues, preds = np.array([]), np.array([])
        scores, embeddings = [], []
        for data, target in loader:
            index, one_hot = encode_labels(target, task)
            index = index.to(device)
            data, one_hot = data.to(device), one_hot.to(device)
            output, embedding = model(data, with_emb=True)
            loss = criterion(output, one_hot)
            test_loss += loss.item()
            pred = torch.argmax(output, dim=1)
            trues = np.append(trues, index.int().cpu().detach().numpy())
            preds = np.append(preds, pred.cpu().detach().numpy())
            scores.extend(output.cpu().detach().numpy().tolist())
            embeddings.extend(embedding.cpu().detach().numpy().tolist())

    metrics = compute_metrics(trues, preds, task.num_classes)
    test_loss /= len(loader.sampler)
    return metrics, test_loss, preds, trues, embeddings, scores


def train_supervised(model, loader_train, loader_val, optimizer, scheduler, n_epochs, criterion, task):
    """Train for `n_epochs` and return a copy of the model at the epoch with the best validation metric."""
    device = get_device()
    use_gpu = torch.cuda.is_available()
    metric = task.metric_idx
    best_score, best_epoch, best_weights = -1, 0, None
    model.train()
    with trange(n_epochs) as t:
        for e in t:
            model.train()
            train_loss, val_loss = 0, 0
            trues, preds = np.array([]), np.array([])
            for im, lb in loader_train:
                lb_index, lb = encode_labels(lb, task)
                if use_gpu:
                    im, lb = im.to(device), lb.to(device)
                out, _ = model(im, with_emb=True)
                loss = criterion(out, lb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                with torch.no_grad():
                    pred = torch.argmax(out, dim=1)
                    trues = np.append(trues, lb_index.int().cpu().detach().numpy())
                    preds = np.append(preds, pred.cpu().detach().numpy())
            scheduler.step()
            train_score = compute_metrics(trues, preds, task.num_classes)[metric]

            model.eval()
            trues, preds = np.array([]), np.array([])
            with torch.no_grad():
                for im, lb in loader_val:
                    lb_index, lb = encode_labels(lb, task)
                    if use_gpu:
                        im, lb = im.to(device), lb.to(device)
                    out, _ = model(im, with_emb=True)
                    val_loss += criterion(out, lb).item()
                    pred = torch.argmax(out, dim=1)
                    trues = np.append(trues, lb_index.int().cpu().detach().numpy())
                    preds = np.append(preds, pred.cpu().detach().numpy())
            val_score = compute_metrics(trues, preds, task.num_classes)[metric]

            if val_score > best_score:
                best_score = val_score
                best_weights = copy.deepcopy(model.state_dict())
                best_epoch = e + 1
            t.set_postfix(train_loss=train_loss, val_loss=val_loss, train_metric=train_score, val_metric=val_score)

    best_model = copy.deepcopy(model)
    best_model.load_state_dict(best_weights)
    print(f'epoch {best_epoch} is chosen...')
    return best_model
