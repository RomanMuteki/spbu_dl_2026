import os
import pandas as pd

ds_dir = 'splitted/train'
classes = ['Ace', 'Akainu', 'Brook', 'Chopper', 'Crocodile',
           'Franky', 'Jinbei', 'Kurohige', 'Law', 'Luffy',
           'Mihawk', 'Nami', 'Rayleigh', 'Robin', 'Sanji',
           'Shanks', 'Usopp', 'Zoro']
image_paths = []
labels = []

for clss in classes:
    class_dir = os.path.join(ds_dir, clss)
    for img_f in os.listdir(class_dir):
        image_paths.append(os.path.join(class_dir, img_f))
        labels.append(clss)

df = pd.DataFrame({'path': image_paths, 'label': labels})
df.to_csv('onepiece_ds.csv', index=False)