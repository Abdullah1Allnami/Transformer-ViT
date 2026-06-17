import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from model import VisionTransformer

def get_args():
    parser = argparse.ArgumentParser(description="Train Vision Transformer on MNIST")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size for training (default: 128)")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs (default: 5)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument("--patch-size", type=int, default=4, help="Patch size for ViT (default: 4)")
    parser.add_argument("--embed-dim", type=int, default=64, help="Embedding dimension (default: 64)")
    parser.add_argument("--depth", type=int, default=4, help="Number of transformer layers (default: 4)")
    parser.add_argument("--num-heads", type=int, default=4, help="Number of attention heads (default: 4)")
    parser.add_argument("--mlp-dim", type=int, default=128, help="MLP hidden dimension (default: 128)")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate (default: 0.1)")
    parser.add_argument("--dry-run", action="store_true", help="Run only 1 batch for checking pipeline validity")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda, mps, or cpu)")
    return parser.parse_args()

def main():
    args = get_args()
    
    # Setup device
    if args.device is not None:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Create save directory for data
    os.makedirs("./data", exist_ok=True)
    
    # Data transformations (MNIST)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    print("Loading MNIST dataset...")
    train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Initialize Model
    print("Initializing Vision Transformer model...")
    model = VisionTransformer(
        img_size=28,
        patch_size=args.patch_size,
        in_channels=1,
        num_classes=10,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_dim=args.mlp_dim,
        dropout=args.dropout
    ).to(device)
    
    # Optimizer and Loss
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    
    for epoch in range(1, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        
        # Training Phase
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        train_bar = tqdm(train_loader, desc="Training")
        for batch_idx, (data, target) in enumerate(train_bar):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * data.size(0)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += data.size(0)
            
            train_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100. * correct / total:.2f}%")
            
            if args.dry_run:
                break
                
        train_loss /= total
        train_acc = 100. * correct / total
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_bar = tqdm(test_loader, desc="Validation")
            for data, target in val_bar:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                
                val_loss += loss.item() * data.size(0)
                pred = output.argmax(dim=1, keepdim=True)
                val_correct += pred.eq(target.view_as(pred)).sum().item()
                val_total += data.size(0)
                
                val_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100. * val_correct / val_total:.2f}%")
                
                if args.dry_run:
                    break
                    
        val_loss /= val_total
        val_acc = 100. * val_correct / val_total
        
        print(f"Summary - Epoch {epoch}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_acc and not args.dry_run:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'hyperparameters': {
                    'patch_size': args.patch_size,
                    'embed_dim': args.embed_dim,
                    'depth': args.depth,
                    'num_heads': args.num_heads,
                    'mlp_dim': args.mlp_dim,
                }
            }, "vit_model.pth")
            print(f"=> Saved new best model checkpoint (Val Acc: {val_acc:.2f}%) to vit_model.pth")
            
        if args.dry_run:
            print("Dry run completed successfully.")
            break

if __name__ == "__main__":
    main()
