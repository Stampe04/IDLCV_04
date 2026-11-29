import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from dataset import potholes
from regional_dataloader import prepare_proposals, ProposalDataset, create_dataloader
from model import build_model

device = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 10

potholes_dataset = potholes(None)

train_imgs, test_imgs, train_xmls, test_xmls = train_test_split(
    potholes_dataset.images_path,
    potholes_dataset.annotations_path,
    test_size=0.1, random_state=42,
)


prepare_proposals(train_imgs + test_imgs)   

train_loader = create_dataloader(ProposalDataset(train_imgs, train_xmls), training=True)
test_loader = create_dataloader(ProposalDataset(test_imgs, test_xmls), training=False)

model = build_model().to(device)
loss_fn = nn.CrossEntropyLoss()

opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.001)

def evaluate(loader):
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            tp += ((pred == 1) & (y == 1)).sum().item()
            fp += ((pred == 1) & (y == 0)).sum().item()
            fn += ((pred == 0) & (y == 1)).sum().item()
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1)

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        train_loss += loss.item()

torch.save(model.state_dict(), "model.pt")

precision, recall = evaluate(test_loader) 
print(f"TEST precision={precision:.3f} recall={recall:.3f}")