import torch
import numpy as np
from sklearn.metrics import confusion_matrix

def compute_confusion(model, loader, device, num_classes=5):
    """Computes and returns confusion matrix for a model on given dataloader[cite: 2]."""
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device).float()
            out = model(xb)
            p = torch.argmax(out, dim=1).cpu().numpy()
            preds.append(p)
            trues.append(yb.numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    return confusion_matrix(trues, preds, labels=np.arange(num_classes))