import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from .data import PROTOCOL


class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.pad = 2*dilation
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation)
    def forward(self, x):
        return x + torch.relu(self.conv(torch.nn.functional.pad(x,(self.pad,0))))


class TCN(nn.Module):
    def __init__(self, features):
        super().__init__()
        w = PROTOCOL['hidden']
        self.project = nn.Conv1d(features,w,1)
        self.blocks = nn.Sequential(*[CausalBlock(w,d) for d in PROTOCOL['dilations']])
        self.head = nn.Linear(w,12)
    def forward(self, x):
        z = self.head(self.blocks(torch.relu(self.project(x)))[:,:,-1])
        raw = z[:,:9].reshape(-1,3,3)
        regression = torch.cat([raw[:,:,:1],torch.nn.functional.softplus(raw[:,:,1:])],dim=2)
        return regression, z[:,9:]


class Sequences(Dataset):
    def __init__(self, x, indices, y=None):
        self.x, self.indices, self.y = x, indices, y
    def __len__(self): return len(self.indices)
    def __getitem__(self, j):
        i = int(self.indices[j])
        seq = torch.from_numpy(self.x[i-PROTOCOL['sequence']+1:i+1].T.copy())
        return seq if self.y is None else (seq,torch.from_numpy(self.y[i]))


def initialize(features):
    torch.manual_seed(PROTOCOL['seed'])
    torch.set_num_threads(PROTOCOL['threads'])
    torch.use_deterministic_algorithms(True)
    return TCN(features)


def objective(pred, logits, y):
    return torch.nn.functional.smooth_l1_loss(pred,y)+torch.nn.functional.binary_cross_entropy_with_logits(logits,(y[:,:,0]>0).float())


def predict(model, x, indices):
    model.eval(); forecasts=[]; probs=[]
    loader = torch.utils.data.DataLoader(Sequences(x,indices), batch_size=PROTOCOL['batch'], shuffle=False)
    with torch.no_grad():
        for batch in loader:
            r, p = model(batch); forecasts.append(r.numpy()); probs.append(p.sigmoid().numpy())
    return np.concatenate(forecasts), np.concatenate(probs)
