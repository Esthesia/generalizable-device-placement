import numpy as np
import torch
import torch.nn as nn
from time import time
from park.envs.tf_placement.model import get_model

class PyTorchRuntime(object):

  def __init__(self, model, devs):
    self.model, self.train_op = get_model(model, devs, return_train_op=True)
    self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    self.model.to(self.device)

  def measure(self, pl):
    # PyTorch에서는 device placement가 다르게 처리됩니다
    # GPU device mapping을 설정합니다
    for name, param in self.model.named_parameters():
      if name in pl:
        dev = pl[name]
        if dev >= 0 and torch.cuda.is_available():
          param.data = param.data.cuda(device=dev)

    rts = []
    for _ in range(10):
      s_t = time()
      # PyTorch에서는 forward pass와 backward pass를 명시적으로 수행합니다
      self.model.train()
      optimizer = torch.optim.Adam(self.model.parameters())
      optimizer.zero_grad()
      
      # Dummy input for measurement
      dummy_input = torch.randn(1, 10).to(self.device)
      output = self.model(dummy_input)
      loss = output.sum()
      loss.backward()
      optimizer.step()
      
      e_t = time()
      rts.append(e_t - s_t)

    rt = np.average(rts[-5:])

    return float(rt) * 1e6  # microseconds
