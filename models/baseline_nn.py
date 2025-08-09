#!/usr/bin/env python3
"""
Baseline Neural Network for IRMAS multi-label music instrument classification.
Simple fully-connected network for quick pipeline testing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class BaselineNN(nn.Module):
    """
    Simple baseline neural network for multi-label instrument classification.
    
    Architecture:
    - Flatten 128x128 input to 16384 features
    - Three fully-connected layers: 16384 -> 128 -> 32 -> 11
    - ReLU activations + Dropout for regularization
    - Sigmoid output for multi-label classification
    """
    
    def __init__(self, input_size=128*128, hidden1=128, hidden2=32, num_classes=11, dropout_rate=0.5):
        """
        Initialize baseline neural network.
        
        Args:
            input_size: Input feature size (default: 128*128=16384)
            hidden1: First hidden layer size
            hidden2: Second hidden layer size 
            num_classes: Number of output classes (11 for IRMAS)
            dropout_rate: Dropout rate for regularization
        """
        super(BaselineNN, self).__init__()
        
        self.input_size = input_size
        self.num_classes = num_classes
        
        # Fully connected layers
        self.linear1 = nn.Linear(input_size, hidden1)
        self.linear2 = nn.Linear(hidden1, hidden2)
        self.linear3 = nn.Linear(hidden2, num_classes)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout_rate)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass through baseline network.
        
        Args:
            x: Input tensor of shape (batch_size, 1, 128, 128) or (batch_size, 128, 128)
            
        Returns:
            Output tensor of shape (batch_size, num_classes) with sigmoid activations
        """
        # Handle both (B, 1, 128, 128) and (B, 128, 128) input shapes
        if x.dim() == 4:  # (batch_size, 1, 128, 128)
            x = x.view(x.size(0), -1)  # Flatten to (batch_size, 16384)
        elif x.dim() == 3:  # (batch_size, 128, 128)
            x = x.view(x.size(0), -1)  # Flatten to (batch_size, 16384)
        
        # Forward pass through layers
        x = F.relu(self.linear1(x))
        x = self.dropout(x)
        
        x = F.relu(self.linear2(x))
        x = self.dropout(x)
        
        x = self.linear3(x)
        
        # Sigmoid activation for multi-label classification
        x = torch.sigmoid(x)
        
        return x

def create_baseline_model(hidden1=128, hidden2=32, dropout_rate=0.5):
    """
    Factory function to create baseline neural network.
    
    Args:
        hidden1: First hidden layer size
        hidden2: Second hidden layer size
        dropout_rate: Dropout rate
        
    Returns:
        BaselineNN model instance
    """
    return BaselineNN(
        input_size=128*128,
        hidden1=hidden1,
        hidden2=hidden2,
        num_classes=11,
        dropout_rate=dropout_rate
    )

# Example usage and testing
if __name__ == "__main__":
    print("BASELINE NEURAL NETWORK")
    print("=" * 30)
    
    # Create model
    model = create_baseline_model()
    
    # Create dummy input
    batch_size = 4
    x = torch.randn(batch_size, 1, 128, 128)
    
    # Forward pass
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}] (should be [0,1] for sigmoid)")
    
    # Test with different input shapes
    x_3d = torch.randn(batch_size, 128, 128)
    output_3d = model(x_3d)
    print(f"3D input shape: {x_3d.shape} -> Output shape: {output_3d.shape}")
    
    print("SUCCESS: Baseline model works correctly!")