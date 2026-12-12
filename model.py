import torch
import torch.nn as nn 
import torch.nn.functional as F
import matplotlib.pyplot as plt
import time
import os 
import math 

device = "cuda" if torch.cuda.is_available() else "cpu"
#for mackbook instead of cuda use : "mps"  
print(f"Using device {device}")

if device == "cuda":
    print(f"Device name is {torch.cuda.get_device_name(0)}")