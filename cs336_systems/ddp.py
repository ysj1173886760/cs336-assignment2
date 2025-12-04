import os
from typing import Literal
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tqdm import tqdm
import time

from cs336_systems.assignment1.model import BasicsTransformerLM
from cs336_systems.assignment1.nn_utils import cross_entropy
from cs336_systems.assignment1.optimizer import AdamW
from cs336_systems.benchmark import build_lm, small_model_config, medium_model_config, large_model_config, generate_batch_data

def register_hooks(model):
    wait_handles = []
    def hook(param):
      handle = dist.all_reduce(param.grad, dist.ReduceOp.SUM, async_op=True)
      wait_handles.append(handle)

    for param in model.parameters():
      if param.requires_grad:
        param.register_post_accumulate_grad_hook(hook)
    
    return wait_handles

class DDP(torch.nn.Module):
  def __init__(self, module: torch.nn.Module):
    super().__init__()
    self.module = module
    self.wait_handles = register_hooks(self.module)
    self.world_size = dist.get_world_size()

    for param in module.state_dict().values():
      dist.broadcast(param, src=0)

  def forward(self, *inputs, **kwargs):
    return self.module(*inputs, **kwargs)

  def finish_gradient_synchronization(self):
    for handle in self.wait_handles:
      handle.wait()
    self.wait_handles.clear()

    for param in self.module.parameters():
      if param.requires_grad and param.grad is not None:
        param.grad /= self.world_size

def pack_grads_v2(parameters):
    grads = []
    for param in parameters:
      if not param.requires_grad:
        continue
      # assert, all rank has same gradient.
      # otherwise, we need additional meta info to recover None grad
      if param.grad is None:
        continue

      # should detach, otherwise view will pollute compute graph
      grads.append(param.grad.detach().contiguous().view(-1))

    if len(grads) != 0:
      flat_grad = torch.cat(grads)
    else:
      # return dummy tensor
      flat_grad = torch.Tensor((1, ))
    return flat_grad

def unpack_grads_v2(parameters, flat_grad, device):
    offset = 0
    for param in parameters:
      if not param.requires_grad:
        continue
      if param.grad is None:
        continue

      numel = param.numel()
      grad_shape = param.shape
      grad = flat_grad[offset: offset+numel].view(grad_shape).to(device)
      param.grad.copy_(grad)

      offset += numel

class ParameterGroup:
  def __init__(self):
    self.parameters = []
    self.ready_count = 0
    self.handle = None
    self.flat_grad = None

  def mark_one_ready(self):
    self.ready_count += 1

    if self.ready_count == len(self.parameters):
      self.flat_grad = pack_grads_v2(self.parameters)
      self.handle = dist.all_reduce(self.flat_grad, dist.ReduceOp.SUM, async_op=True)

  def finalize(self):
    # print(f"ready count: {self.ready_count}")
    # print(f"total count: {len(self.parameters)}")
    self.handle.wait()

    unpack_grads_v2(self.parameters, self.flat_grad, self.parameters[0].device)

    self.flat_grad = None
    self.handle = None
    self.ready_count = 0



def register_hooks_bucket(model, bucket_size_mb: float):
    parameter_dict = {}
    param_groups = []

    current_param_group = ParameterGroup()
    current_total_data_size = 0
    param_groups.append(current_param_group)

    parameters = [param for param in model.parameters()]

    for param in reversed(parameters):
      if param.requires_grad is False:
        continue
      param_size = param.numel() * param.element_size()
      if current_total_data_size != 0 and param_size + current_total_data_size > bucket_size_mb * 1024 * 1024:
        current_param_group = ParameterGroup()
        current_total_data_size = 0
        param_groups.append(current_param_group)
      
      current_total_data_size += param_size
      current_param_group.parameters.append(param)
      parameter_dict[param] = current_param_group
    
    # print(len(parameter_dict.keys()))

    def hook(param):
      param_group = parameter_dict[param]
      param_group.mark_one_ready()

    for param in model.parameters():
      if param.requires_grad:
        param.register_post_accumulate_grad_hook(hook)
    return param_groups
    

class DDPBucket(torch.nn.Module):
  def __init__(self, module: torch.nn.Module, bucket_size_mb: float):
    super().__init__()
    self.module = module
    self.world_size = dist.get_world_size()
    self.param_groups = register_hooks_bucket(self.module, bucket_size_mb)

    for param in module.state_dict().values():
      dist.broadcast(param, src=0)

  def forward(self, *inputs, **kwargs):
    return self.module(*inputs, **kwargs)

  def finish_gradient_synchronization(self):
    for param_group in self.param_groups:
      param_group.finalize()

    for param in self.module.parameters():
      if param.requires_grad and param.grad is not None:
        param.grad /= self.world_size


def pack_grads(model: BasicsTransformerLM):
    grads = []
    for param in model.parameters():
      if not param.requires_grad:
        continue
      # assert, all rank has same gradient.
      # otherwise, we need additional meta info to recover None grad
      if param.grad is None:
        continue

      # should detach, otherwise view will pollute compute graph
      grads.append(param.grad.detach().contiguous().view(-1))

    flat_grad = torch.cat(grads)
    return flat_grad

def unpack_grads(model: BasicsTransformerLM, flat_grad, device):
    offset = 0
    for param in model.parameters():
      if not param.requires_grad:
        continue
      if param.grad is None:
        continue

      numel = param.numel()
      grad_shape = param.shape
      grad = flat_grad[offset: offset+numel].view(grad_shape).to(device)
      param.grad.copy_(grad)

      offset += numel

def setup(rank, world_size, backend="gloo"):
  os.environ["MASTER_ADDR"] = "localhost"
  os.environ["MASTER_PORT"] = "29500"
  dist.init_process_group(backend, rank=rank, world_size=world_size)
  if backend == "nccl":
    torch.cuda.set_device(rank)

def naive_ddp_train(rank, world_size, backend, device, model_config, all_reduce_mode: Literal["naive", "flat", "overlap"]):
  setup(rank, world_size, backend=backend)

  model = build_lm(**model_config)
  model = model.to(device)

  # initial setup
  start = time.perf_counter()
  for param in model.state_dict().values():
    dist.broadcast(param, src=0)
  elapsed = time.perf_counter() - start
  if rank == 0:
    print(f"[initial setup] took {elapsed*1000:.3f} ms")

  optimizer = AdamW(
      model.parameters(),
  )

  train_epoch = 30

  if all_reduce_mode == "overlap":
    wait_handles = register_hooks(model)

  for i in range(train_epoch):
    # each process generate subset of data
    data = generate_batch_data(model_config["context_length"], batch_size=1, device=device)
    label = generate_batch_data(model_config["context_length"], batch_size=1, device=device)

    epoch_start = time.perf_counter()

    predict = model(data)
    loss = cross_entropy(predict, label)
    optimizer.zero_grad()
    loss.backward()

    # before step, all reduce the gradients
    start = time.perf_counter()

    if all_reduce_mode == "flat":
      flat_grad = pack_grads(model)
      dist.all_reduce(flat_grad, op=dist.ReduceOp.AVG)
      unpack_grads(model, flat_grad, device)
    elif all_reduce_mode == "naive":
      for param in model.parameters():
        if param.grad is not None:
          dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
    elif all_reduce_mode == "overlap":
      for handle in wait_handles:
        handle.wait()
      wait_handles.clear()

    elapsed = time.perf_counter() - start
    if rank == 0:
      print(f"[all reduce param] took {elapsed*1000:.3f} ms")
      
    optimizer.step()

    epoch_elapsed = time.perf_counter() - start
    if rank == 0:
      print(f"[step] took {epoch_elapsed*1000:.3f} ms")

if __name__ == "__main__":
  world_size = 2
  
  large_model_config["context_length"] = 128
  mp.spawn(fn=naive_ddp_train, args=(world_size, "nccl", "cuda", large_model_config, "overlap"), nprocs=world_size, join=True)