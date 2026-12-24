import os
import time
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import timm

classes = ['Ace', 'Akainu', 'Brook', 'Chopper', 'Crocodile',
           'Franky', 'Jinbei', 'Kurohige', 'Law', 'Luffy',
           'Mihawk', 'Nami', 'Rayleigh', 'Robin', 'Sanji',
           'Shanks', 'Usopp', 'Zoro']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = len(classes)

def build_convnext_tiny():
    m = models.convnext_tiny(weights=None)
    m.classifier[-1] = torch.nn.Linear(m.classifier[-1].in_features, NUM_CLASSES)
    return m

def build_convnextv2_tiny():
    return timm.create_model("convnextv2_tiny", pretrained=False, num_classes=NUM_CLASSES)

def build_mobilenet_v2():
    m = models.mobilenet_v2(weights=None)
    m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
    return m

def build_resnet34():
    m = models.resnet34(weights=None)
    m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m

ENSEMBLE_CFG = [
    (build_convnext_tiny,   "./clafirs/convnext_tiny_f10.9539.pth",    1.0),
    (build_convnextv2_tiny, "./clafirs/convnext2_f10.9431.pth",   1.0),
    (build_resnet34,        "./clafirs/resnet34_f10.9421.pth",          1.0),
    (build_mobilenet_v2,    "./clafirs/mnetv2_f10.9254.pth",      1.0),
]

def load_checkpoint(path):
    state = torch.load(path)
    if isinstance(state, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if any(k.startswith("module.") for k in state):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    return state

ensemble = []
for builder, ckpt, w in ENSEMBLE_CFG:
    m = builder()
    m.load_state_dict(load_checkpoint(ckpt))
    m.eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    ensemble.append((m, w))

weights = torch.tensor([w for _, w in ensemble], dtype=torch.float32, device=device)
weights = weights / weights.sum()

transform = transforms.Compose([
        transforms.Resize(int(224 * 256 / 224)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

USE_TTA_FLIP = False

@torch.inference_mode()
def ensemble_proba(pil_image):
    x = transform(pil_image).unsqueeze(0).to(device)

    probs = []
    for m, _ in ensemble:
        p = F.softmax(m(x), dim=1)
        if USE_TTA_FLIP:
            p = 0.5 * (p + F.softmax(m(torch.flip(x, dims=[3])), dim=1))
        probs.append(p)

    probs = torch.stack(probs, dim=0)
    avg = (probs * weights.view(-1, 1, 1)).sum(dim=0)
    return avg

ds_dir = 'splitted/test'
ids = []
labels = []
IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

for img_f in sorted(os.listdir(ds_dir)):
    if os.path.splitext(img_f)[1].lower() not in IMG_EXT:
        continue

    path = os.path.join(ds_dir, img_f)
    image = Image.open(path).convert('RGB')
    ids.append(img_f.split('.')[0])

    avg_probs = ensemble_proba(image)
    prediction = int(torch.argmax(avg_probs, dim=1).item())
    labels.append(prediction)
    print(classes[prediction])

df = pd.DataFrame({'id': ids, 'label': labels})
df.to_csv(f'subs/submission_ensamble.csv', index=False)