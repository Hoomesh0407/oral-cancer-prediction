import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from collections import Counter
import matplotlib
matplotlib.use("Agg")  # Prevents popup windows
import matplotlib.pyplot as plt
import seaborn as sns

SAVE_DIR = r"E:\OralSenseAI_MedSigLIP\models"
CLASS_NAMES = ['Dysplasia', 'Well', 'Moderate', 'Poor']
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MedSigLIPClassifier(nn.Module):
    def __init__(self, input_dim, num_classes=4):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(x)

def main():
    print("=" * 60)
    print("Training MedSigLIP Classifier (Generating Graphs)")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    embeddings = torch.load(os.path.join(SAVE_DIR, "medsiglip_embeddings.pth"), weights_only=True)
    labels = torch.load(os.path.join(SAVE_DIR, "medsiglip_labels.pth"), weights_only=True)

    print(f"Loaded {len(embeddings)} embeddings | dimension = {embeddings.shape[1]}")

    X_train, X_temp, y_train, y_temp = train_test_split(
        embeddings, labels, test_size=0.3, random_state=42, stratify=labels)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    X_train, X_val, X_test = X_train.to(DEVICE), X_val.to(DEVICE), X_test.to(DEVICE)
    y_train, y_val, y_test = y_train.to(DEVICE), y_val.to(DEVICE), y_test.to(DEVICE)

    counts = Counter(y_train.cpu().numpy())
    total = sum(counts.values())
    weights = torch.tensor([total / (4 * counts[i]) for i in range(4)], dtype=torch.float32).to(DEVICE)
    print("Class weights:", weights.cpu().numpy())

    model = MedSigLIPClassifier(embeddings.shape[1]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    epochs = 50
    batch_size = 128
    best_val_acc = 0.0
    
    # History tracking for graphs
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    train_ds = torch.utils.data.TensorDataset(X_train, y_train)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = total_n = 0
        
        for bx, by in train_loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * bx.size(0)
            correct += (out.argmax(1) == by).sum().item()
            total_n += by.size(0)
            
        train_loss = running_loss / total_n
        train_acc = 100 * correct / total_n

        model.eval()
        val_running_loss = 0.0
        with torch.no_grad():
            val_out = model(X_val)
            val_loss_tensor = criterion(val_out, y_val)
            val_running_loss = val_loss_tensor.item() * y_val.size(0)
            val_loss = val_running_loss / y_val.size(0)
            val_acc = 100 * (val_out.argmax(1) == y_val).sum().item() / y_val.size(0)
            
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if (epoch + 1) % 5 == 0 or val_acc > best_val_acc:
            print(f"Epoch {epoch+1:02d}/{epochs} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "medsiglip_classifier.pth"))

    print(f"\nBest Validation Accuracy: {best_val_acc:.2f}%")

    # ================= GENERATE GRAPHS =================
    print("\nGenerating graphs...")
    epochs_range = range(1, epochs + 1)
    
    # 1. Accuracy Graph
    plt.figure(figsize=(10, 5))
    plt.plot(epochs_range, history['train_acc'], label='Train Accuracy', marker='o', markersize=3)
    plt.plot(epochs_range, history['val_acc'], label='Validation Accuracy', marker='s', markersize=3)
    plt.title('MedSigLIP Classifier: Training vs Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "medsiglip_accuracy_graph.png"), dpi=150)
    plt.close()

    # 2. Loss Graph
    plt.figure(figsize=(10, 5))
    plt.plot(epochs_range, history['train_loss'], label='Train Loss', marker='o', markersize=3)
    plt.plot(epochs_range, history['val_loss'], label='Validation Loss', marker='s', markersize=3)
    plt.title('MedSigLIP Classifier: Training vs Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "medsiglip_loss_graph.png"), dpi=150)
    plt.close()

    # ================= TEST EVALUATION =================
    model.load_state_dict(torch.load(os.path.join(SAVE_DIR, "medsiglip_classifier.pth"), weights_only=True))
    model.eval()
    with torch.no_grad():
        test_out = model(X_test)
        test_pred = test_out.argmax(1).cpu().numpy()

    y_true = y_test.cpu().numpy()
    test_acc = accuracy_score(y_true, test_pred) * 100
    print(f"\nTest Accuracy: {test_acc:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_true, test_pred, target_names=CLASS_NAMES, digits=4))

    # 3. Confusion Matrix
    cm = confusion_matrix(y_true, test_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f'MedSigLIP Classifier - Test Set Confusion Matrix\n(Accuracy: {test_acc:.2f}%)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "medsiglip_confusion_matrix.png"), dpi=150)
    plt.close()
    
    print("\n" + "="*60)
    print("✅ ALL GRAPHS SAVED SUCCESSFULLY!")
    print(f"1. Accuracy Graph:     {SAVE_DIR}\\medsiglip_accuracy_graph.png")
    print(f"2. Loss Graph:         {SAVE_DIR}\\medsiglip_loss_graph.png")
    print(f"3. Confusion Matrix:   {SAVE_DIR}\\medsiglip_confusion_matrix.png")
    print("="*60)

if __name__ == "__main__":
    main()