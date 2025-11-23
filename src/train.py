import torch
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import random_split
from model import SimpleCNN
import os
import matplotlib.pyplot as plt

def train():
    # Settings
    batch_size = 64
    epochs = 1
    lr = 0.01
    seed = 1
    save_model = True

    use_cuda = torch.cuda.is_available()
    torch.manual_seed(seed)
    device = torch.device("cuda" if use_cuda else "cpu")

    kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {}
    
    # Data Loader
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    try:
        # Load full training data
        full_dataset = datasets.MNIST('../data', train=True, download=True, transform=transform)
        
        # Calculate split sizes: 64% Train, 18% Val, 18% Test
        total_count = len(full_dataset)
        train_count = int(0.64 * total_count)
        val_count = int(0.18 * total_count)
        test_count = total_count - train_count - val_count
        
        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset, [train_count, val_count, test_count], 
            generator=torch.Generator().manual_seed(seed)
        )
        
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **kwargs)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, **kwargs)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, **kwargs)
        
        print(f"Data split: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
        
    except Exception as e:
        print(f"Error preparing data: {e}")
        return

    model = SimpleCNN().to(device)
    optimizer = optim.Adadelta(model.parameters(), lr=lr)

    # Training Loop
    model.train()
    for epoch in range(1, epochs + 1):
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = torch.nn.functional.nll_loss(output, target)
            loss.backward()
            optimizer.step()
            
            if batch_idx % 100 == 0:
                print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} ({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')
        
        # Validation Step (Brief)
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                val_loss += torch.nn.functional.nll_loss(output, target, reduction='sum').item()
        print(f"Validation Loss (Batch): {val_loss/batch_size:.4f}")

    # Test & Visualization
    model.eval()
    examples = []
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            
            # Collect examples
            for i in range(len(data)):
                if len(examples) < 6:
                    examples.append((data[i].cpu(), target[i].cpu(), pred[i].cpu()))
            
    # Plotting
    if examples:
        fig, axes = plt.subplots(2, 3, figsize=(10, 7))
        for i, (image, label, prediction) in enumerate(examples):
            ax = axes[i // 3, i % 3]
            ax.imshow(image.squeeze(), cmap='gray')
            ax.set_title(f"True: {label.item()}, Pred: {prediction.item()}")
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('test_predictions.png')
        print("Predictions saved to test_predictions.png")

    if save_model:
        if not os.path.exists("models"):
            os.makedirs("models")
        torch.save(model.state_dict(), "models/mnist_cnn.pt")
        print("Model saved to models/mnist_cnn.pt")

if __name__ == '__main__':
    train()
