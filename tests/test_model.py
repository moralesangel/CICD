import torch
import pytest
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from model import SimpleCNN

def test_model_structure():
    model = SimpleCNN()
    assert isinstance(model, torch.nn.Module)

def test_forward_pass():
    model = SimpleCNN()
    # Create a dummy input tensor of shape (batch_size, channels, height, width)
    # MNIST images are 1x28x28
    dummy_input = torch.randn(1, 1, 28, 28)
    output = model(dummy_input)
    
    # Output should be (batch_size, num_classes) -> (1, 10)
    assert output.shape == (1, 10)

def test_output_range():
    model = SimpleCNN()
    dummy_input = torch.randn(1, 1, 28, 28)
    output = model(dummy_input)
    
    # Since we use log_softmax, values should be <= 0
    assert torch.all(output <= 0)
