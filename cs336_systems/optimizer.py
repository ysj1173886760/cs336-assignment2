import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from copy import deepcopy

class Optimizer(torch.optim.Optimizer):
  def __init__(self, params, optimizer_cls, **kwargs):
    default = kwargs
    self.kwargs = kwargs
    self.world_size = dist.get_world_size()
    self.rank = dist.get_rank()
    self.round_robin_counter = 0
    self.optimizer_cls = optimizer_cls
    self.optimizer = None

    self.param_assignment_map = {}
    super().__init__(params, default)
  
  def _do_add_param_group(self, param_group):
    params = param_group["params"]
    for param in params:
      self.param_assignment_map[param] = self.round_robin_counter
      if self.round_robin_counter == self.rank:
        if self.optimizer is None:
          defaults = {k: v for k, v in param_group.items() if k != 'params'}
          defaults.update(self.kwargs)  # Merge with global kwargs
          self.optimizer = self.optimizer_cls([param], **defaults)
        else:
          new_param_group = deepcopy(param_group)
          new_param_group["params"] = [param]
          self.optimizer.add_param_group(new_param_group)

      self.round_robin_counter = (self.round_robin_counter + 1) % self.world_size

  def step(self, closure=None, **kwargs):
    if self.optimizer is not None:
      self.optimizer.step(closure, **kwargs)
    for param, owner in self.param_assignment_map.items():
      dist.broadcast(param.data, src=owner)

  def zero_grad(self, set_to_none: bool = None):
    if self.optimizer is not None:
      self.optimizer.zero_grad(set_to_none)

  def add_param_group(self, param_group: dict):
    self._do_add_param_group(param_group)
