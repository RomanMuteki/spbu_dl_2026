import os
import copy
import random
import time
import math
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import (ResNet34_Weights,
                                mobilenet_v2, MobileNet_V2_Weights,
                                mobilenet_v3_small, MobileNet_V3_Small_Weights,
                                convnext_tiny, ConvNeXt_Tiny_Weights,
                                convnext_small, ConvNeXt_Small_Weights,
                                convnext_base, ConvNeXt_Base_Weights,)
import timm
from sklearn.metrics import f1_score, accuracy_score


SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

classes = [
    'Ace', 'Akainu', 'Brook', 'Chopper', 'Crocodile',
    'Franky', 'Jinbei', 'Kurohige', 'Law', 'Luffy',
    'Mihawk', 'Nami', 'Rayleigh', 'Robin', 'Sanji',
    'Shanks', 'Usopp', 'Zoro'
]


class OPDataset(Dataset):
    def __init__(self, df, classes, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['path']
        label_str = row['label']

        if label_str not in self.class_to_idx:
            raise KeyError(f"Метка '{label_str}' не найдена в списке classes.")

        label = self.class_to_idx[label_str]
        image = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def stratified_train_val_split(df, label_col='label', train_frac=0.9, seed=42):
    train_parts, val_parts = [], []
    for _, group in df.groupby(label_col):
        group = group.sample(frac=1.0, random_state=seed)
        n_train = max(1, int(round(len(group) * train_frac)))
        train_parts.append(group.iloc[:n_train])
        val_parts.append(group.iloc[n_train:])

    train_df = pd.concat(train_parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_df = pd.concat(val_parts).reset_index(drop=True)
    return train_df, val_df


def get_train_transform(image_size=224):
    return transforms.Compose([
        transforms.RandomResizedCrop(size=image_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1),
    ])


def get_val_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def mixup_data(x, y, alpha=0.2):
    if alpha > 0:
        lam = random.betavariate(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index]
    return mixed_x, y, y[index], lam


def rand_bbox(size, lam):
    W, H = size[3], size[2]
    cut_ratio = math.sqrt(1.0 - lam)
    cut_w = int(W * cut_ratio)
    cut_h = int(H * cut_ratio)
    cx = random.randint(0, W - 1)
    cy = random.randint(0, H - 1)
    bbx1 = max(0, cx - cut_w // 2)
    bby1 = max(0, cy - cut_h // 2)
    bbx2 = min(W, cx + cut_w // 2)
    bby2 = min(H, cy + cut_h // 2)
    return bbx1, bby1, bbx2, bby2


def cutmix_data(x, y, alpha=1.0):
    if alpha > 0:
        lam = random.betavariate(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = x.clone()
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    if bbx2 > bbx1 and bby2 > bby1:
        mixed_x[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]
        cut_area = (bbx2 - bbx1) * (bby2 - bby1)
        total_area = x.size(2) * x.size(3)
        lam = 1.0 - cut_area / float(total_area)
    else:
        lam = 1.0
    return mixed_x, y, y[index], lam


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    num_epochs=15,
    mix_mode='mixup',
    mix_prob=0.5,
    mix_alpha=0.2,
    use_amp=True,
    f1_average='macro',
):
    use_amp = use_amp and torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best_f1 = 0.0
    os.makedirs('./clafirs', exist_ok=True)

    for epoch in range(num_epochs):
        print(f'Epoch {epoch + 1}/{num_epochs}')

        model.train()

        running_loss = 0.0
        train_preds = []
        train_labels = []

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            labels_np = labels.detach().cpu().numpy()

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', enabled=use_amp):
                apply_mix = mix_mode != 'none' and random.random() < mix_prob

                if apply_mix:
                    if mix_mode == 'mixup':
                        images, _, _, _ = mixup_data(images, labels, alpha=mix_alpha)
                    elif mix_mode == 'cutmix':
                        images, _, _, _ = cutmix_data(images, labels, alpha=mix_alpha)
                    else:
                        raise ValueError("mix_mode должен быть 'mixup', 'cutmix' или 'none'")

                    _, targets_a, targets_b, lam = (
                        mixup_data(images, labels, alpha=mix_alpha)
                        if mix_mode == 'none' else
                        (images, labels, labels, 1.0)
                    )

                    if mix_mode == 'mixup':
                        _, targets_a, targets_b, lam = mixup_data(images, labels, alpha=mix_alpha)
                    else:
                        _, targets_a, targets_b, lam = cutmix_data(images, labels, alpha=mix_alpha)

                    outputs = model(images)
                    loss = (
                        lam * criterion(outputs, targets_a)
                        + (1.0 - lam) * criterion(outputs, targets_b)
                    )
                else:
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                _, preds = torch.max(outputs, dim=1)
                train_preds.append(preds.detach().cpu().numpy())
                train_labels.append(labels_np)

                running_loss += loss.item() * images.size(0)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        train_preds = np.concatenate(train_preds)
        train_labels = np.concatenate(train_labels)

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = accuracy_score(train_labels, train_preds)
        epoch_f1 = f1_score(train_labels, train_preds, average=f1_average, zero_division=0)

        print(f'Train  Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f} | F1-{f1_average}: {epoch_f1:.4f}')

        model.eval()

        val_preds = []
        val_labels = []
        val_running_loss = 0.0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                _, preds = torch.max(outputs, dim=1)

                val_preds.append(preds.detach().cpu().numpy())
                val_labels.append(labels.detach().cpu().numpy())
                val_running_loss += loss.item() * images.size(0)

        val_preds = np.concatenate(val_preds)
        val_labels = np.concatenate(val_labels)

        val_loss = val_running_loss / len(val_loader.dataset)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average=f1_average, zero_division=0)

        print(f'Val    Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1-{f1_average}: {val_f1:.4f}\n')

        if val_f1 > best_f1:
            best_f1 = val_f1
            save_path = f'./clafirs/{int(time.time())}_best_op_classifier_f1{val_f1:.4f}.pth'
            model_q = copy.deepcopy(model)
            model_q.half()
            torch.save(model_q.state_dict(), save_path)
            print(f'Saved best model (val F1-{f1_average}={val_f1:.4f}) to {save_path}')

    print(f'Best validation F1-{f1_average}: {best_f1:.4f}')


if __name__ == '__main__':
    import numpy as np

    modelts = ['resnet34',
              'mobilenetv2', 'mobilenetv3',
              'convnext tiny', 'convnext small', 'convnext base',
              'convnext 2',]

    batch_size = 64
    image_size = 224
    num_epochs = 20

    MIX_MODE = 'cutmix'
    if MIX_MODE == 'mixup':
        MIX_ALPHA = 0.2
    elif MIX_MODE == 'cutmix':
        MIX_ALPHA = 1.0
    else:
        MIX_ALPHA = 0.0
    MIX_PROB = 0.5

    F1_AVERAGE = 'macro'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    df = pd.read_csv('onepiece_ds.csv')

    labels_in_df = set(df['label'].unique())
    labels_expected = set(classes)
    if labels_in_df != labels_expected:
        print('Внимание: метки в CSV не полностью совпадают со списком classes.')
        print('Отсутствуют в CSV:', labels_expected - labels_in_df)
        print('Лишние в CSV:', labels_in_df - labels_expected)

    train_df, val_df = stratified_train_val_split(df, label_col='label', train_frac=0.9, seed=SEED)

    train_dataset = OPDataset(train_df, classes=classes, transform=get_train_transform(image_size))
    val_dataset = OPDataset(val_df, classes=classes, transform=get_val_transform(image_size))

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=torch.cuda.is_available()
    )

    # 0 - реснет, 1 - мобил2, 2 - мобил3 смолл, 3 - конвнекст мелкая
    # 4 - конвнекст малая, 5 - конвнекст база, 6 - конвнекст 2
    mtype = modelts[0]
    if mtype == modelts[0]:
        model = models.resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        num_features = model.fc.in_features
        model.fc = torch.nn.Linear(num_features, len(classes))

    elif mtype == modelts[1]:
        model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        num_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(num_features, len(classes))

    elif mtype == modelts[2]:
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        num_features = model.classifier[3].in_features
        model.classifier[3] = torch.nn.Linear(num_features, len(classes))

    elif mtype == modelts[3]:
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        num_features = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(num_features, len(classes))

    elif mtype == modelts[4]:
        model = convnext_small(weights=ConvNeXt_Small_Weights.IMAGENET1K_V1)
        num_features = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(num_features, len(classes))

    elif mtype == modelts[5]:
        model = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        num_features = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(num_features, len(classes))

    else:
        model = timm.create_model('convnextv2_tiny.fcmae_ft_in1k',
                                  pretrained=True, num_classes=len(classes))
    model.to(device)

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.07)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.000216, weight_decay=1e-6)

    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        num_epochs=num_epochs,
        mix_mode=MIX_MODE,
        mix_prob=MIX_PROB,
        mix_alpha=MIX_ALPHA,
        use_amp=True,
        f1_average=F1_AVERAGE,
    )