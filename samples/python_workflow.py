"""Ordinary PyTorch example. Synthetic data: verifies execution, not LM quality."""
import torch
from torch import nn
from nodetorch import metric

torch.manual_seed(42)
device="cuda" if torch.cuda.is_available() else "cpu"
model=nn.Sequential(nn.Linear(4,16,bias=True),nn.GELU(),nn.Linear(16,2)).to(device)
optimizer=torch.optim.AdamW(model.parameters(),lr=0.01)
for step in range(20):
    x=torch.randn(32,4,device=device)
    y=(x[:,0]>0).long()
    optimizer.zero_grad()
    loss=nn.functional.cross_entropy(model(x),y)
    loss.backward()
    optimizer.step()
    metric(step=step+1,loss=loss.item())
print("Synthetic demonstration completed.")
