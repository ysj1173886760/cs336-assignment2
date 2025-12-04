import torch.nn as nn
import torch

class ToyModel(nn.Module):
  def __init__(self, in_features: int, out_features: int):

      super().__init__() 
      self.fc1 = nn.Linear(in_features, 10, bias=False)
      self.ln = nn.LayerNorm(10) 
      self.fc2 = nn.Linear(10, out_features, bias=False) 
      self.relu = nn.ReLU()

  def forward(self, x):
    print(f"fc1 params: {self.fc1.weight.dtype} ")
    print(f"ln params: {self.ln.weight.dtype} ")
    print(f"fc2 params: {self.fc2.weight.dtype} ")
    print(f"input: {x.dtype}")
    x = self.relu(self.fc1(x)) 
    print(f"first ffn: {x.dtype}")
    x = self.ln(x) 
    print(f"ln: {x.dtype}")
    x = self.fc2(x) 
    print(f"logits: {x.dtype}")
    return x

if __name__ == "__main__":
    model = ToyModel(10, 10)
    model.to("cuda")
    # dtype = torch.float16
    dtype = torch.bfloat16

    with torch.autocast(device_type="cuda", dtype=dtype):
      x = torch.rand(1, 10, device="cuda", dtype=torch.bfloat16)
      y = model(x)

      loss = (y ** 2).sum()
      
      print(f"loss {loss.dtype}")

      loss.backward()

      print(f"fc1 gradient: {model.fc1.weight.grad.dtype}")

