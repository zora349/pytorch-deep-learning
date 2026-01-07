# train.py
import torch

def train_epoch(train_load,model,loss_fn,optimizer,scheduler,device):
    model.train()
    total_loss,correct,total = 0.0,0,0
    for x,y in train_load:
        x,y = x.to(device),y.to(device)
        pred = model(x)
        loss = loss_fn(pred,y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()* x.size(0)
        correct += (pred.argmax(1) == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total

def val_epoch(val_load,model,loss_fn,device):
    model.eval()
    total_loss,correct,total = 0.0,0,0
    with torch.no_grad():
        for x,y in val_load:
            x,y = x.to(device),y.to(device)
            pred = model(x)
            loss = loss_fn(pred,y)

            total_loss += loss.item()* x.size(0)
            correct += (pred.argmax(1) == y).sum().item()
            total += x.size(0)

    return total_loss / total, correct / total

def evaluate(model, dataloader,device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    criterion = torch.nn.CrossEntropyLoss()

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc
