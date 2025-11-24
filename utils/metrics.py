import torch

def accuracy(pred, target):
    """
    pred: (N, C) logits or probabilities
    target: (N,) class indices
    """
    if pred.ndim == 1:
        # Binary classification
        preds = (pred > 0.5).float()
    else:
        # Multi-class
        preds = pred.argmax(dim=1)
    return (preds == target).float().mean().item()

def precision_recall_f1(pred, target, average='macro'):
    """
    Simple implementation for binary/multi-class
    """
    if pred.ndim > 1:
        preds = pred.argmax(dim=1)
    else:
        preds = (pred > 0.5).float()
        
    num_classes = pred.shape[1] if pred.ndim > 1 else 2
    
    precisions = []
    recalls = []
    
    for c in range(num_classes):
        tp = ((preds == c) & (target == c)).sum().float()
        fp = ((preds == c) & (target != c)).sum().float()
        fn = ((preds != c) & (target == c)).sum().float()
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        
        precisions.append(precision)
        recalls.append(recall)
        
    if average == 'macro':
        precision = sum(precisions) / len(precisions)
        recall = sum(recalls) / len(recalls)
    
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    return precision.item(), recall.item(), f1.item()
