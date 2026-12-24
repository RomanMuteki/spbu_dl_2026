import torch
from torchvision import transforms
import os
import pandas as pd
from PIL import Image
import time
import torchvision
from torchvision.models import (ResNet34_Weights,
                                mobilenet_v2, MobileNet_V2_Weights,
                                mobilenet_v3_small, MobileNet_V3_Small_Weights,
                                convnext_tiny, ConvNeXt_Tiny_Weights,
                                convnext_small, ConvNeXt_Small_Weights,
                                convnext_base, ConvNeXt_Base_Weights,)


classes = ['Ace', 'Akainu', 'Brook', 'Chopper', 'Crocodile',
           'Franky', 'Jinbei', 'Kurohige', 'Law', 'Luffy',
           'Mihawk', 'Nami', 'Rayleigh', 'Robin', 'Sanji',
           'Shanks', 'Usopp', 'Zoro']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = torchvision.models.mobilenet_v2(weights=None)
num_features = model.classifier[1].in_features
model.classifier[1] = torch.nn.Linear(num_features, len(classes))

model.load_state_dict(torch.load('./clafirs/mnetv2_f10.9254.pth',))

model_fp16 = model.half()
model_fp16.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])



ds_dir = 'splitted/test'
ids = []
labels = []

'''transformed_img = transform(self.img).unsqueeze(0).to(device)
output = model(transformed_img)
prediction = torch.argmax(output, dim=1)[0].item()
predicted_class = classes[prediction]'''

class_dir = os.path.join(ds_dir)
for img_f in os.listdir(class_dir):
    path = os.path.join(class_dir, img_f)
    image = Image.open(path).convert('RGB')
    ids.append(img_f.split('.')[0])

    transformed_img = transform(image).unsqueeze(0).to(device, dtype=torch.float16)

    output = model_fp16(transformed_img)
    prediction = torch.argmax(output, dim=1)[0].item()
    predicted_class = classes[prediction]
    labels.append(prediction)
    print(predicted_class)

df = pd.DataFrame({'id': ids, 'label': labels})
df.to_csv(f'subs/submission{int(time.time())}.csv', index=False)