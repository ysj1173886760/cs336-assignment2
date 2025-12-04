import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cs336_systems.benchmark import benchmark_fn, timeit_perf

def setup(rank, world_size, backend="gloo"):
  os.environ["MASTER_ADDR"] = "localhost"
  os.environ["MASTER_PORT"] = "29500"
  dist.init_process_group(backend, rank=rank, world_size=world_size)
  if backend == "nccl":
    torch.cuda.set_device(rank)

@timeit_perf(sync_cuda=True, verbose=False)
def all_reduce_fn(data):
  dist.all_reduce(data, async_op=False)

def distributed_fn(rank, world_size, data_size, backend, device):
  setup(rank, world_size, backend=backend)
  data = torch.rand((data_size, ), device=device)

  fn = lambda: all_reduce_fn(data)

  should_print = rank == 0

  benchmark_fn(fn, "all_reduce", should_print=should_print)

if __name__ == "__main__":
  world_size = 6
  # for size in [1000_000, 10_000_000, 100_000_000, 1000_000_000]:
  for size in [1000_000, 10_000_000, 100_000_000]:
    print(f"Benchmark size: {size}")
    mp.spawn(fn=distributed_fn, args=(world_size, size, "gloo", "cpu"), nprocs=world_size, join=True)
