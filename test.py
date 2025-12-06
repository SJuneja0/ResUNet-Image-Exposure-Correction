# import torch

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print("Using device:", device)

# print(torch.cuda.is_available())  # True if GPU detected
# print(torch.version.cuda)         # CUDA version PyTorch was compiled with
# print(torch.cuda.device_count())  # Number of GPUs detected
# print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")

import torch
print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_properties(0))
