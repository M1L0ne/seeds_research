import os
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

os.chdir(Path(__file__).parent)
torch.manual_seed(42)
torch.set_num_threads(4)
data = pd.read_csv("sample_metadata.csv")
print(pd.crosstab(data["class"], data.split))


# Для каждой карты берём только пиксели семени
def statistics(values):
    v = (values - values.min()) / (values.max() - values.min() + 1e-8)
    q25, q75, q90 = np.percentile(v, [25, 75, 90])
    top = np.sort(v)[-int(np.ceil(len(v) * 0.1)):]
    return [v.mean(), v.std(), np.median(v), q90, top.mean(), q75 - q25]


def features(rgb, mask):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    light = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)

    # В центре спектра оставляем круг радиусом 28, как в статье
    spectrum = np.fft.fftshift(np.fft.fft2(gray * mask))
    y, x = np.ogrid[-112:112, -112:112]
    spectrum[x**2 + y**2 > 28**2] = 0
    smooth = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum)))
    return statistics(gray[mask]) + statistics(light[mask]) + statistics(smooth[mask])


# Разбиение на обучение и тест уже есть в таблице авторов
X, images = [], []
with ZipFile("processed_images.zip") as photos, ZipFile("foreground_masks.zip") as masks:
    for row in data.itertuples():
        photo = Image.open(BytesIO(photos.read(row.image_path)))
        mask = Image.open(BytesIO(masks.read(row.mask_path)))
        rgb = np.array(photo.resize((224, 224), Image.Resampling.BILINEAR))
        mask = np.array(mask.resize((224, 224), Image.Resampling.NEAREST)) > 0
        X.append(features(rgb, mask))
        images.append(cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA))

X = np.array(X)
y = data.label.to_numpy()
train = (data.split == "train").to_numpy(copy=True)
test = ~train

# 1. Классификация по 18 числам
scaler = StandardScaler()
model = LogisticRegression(max_iter=5000)
model.fit(scaler.fit_transform(X[train]), y[train])
pred_cv = model.predict(scaler.transform(X[test]))

# 2. Небольшая свёрточная сеть, обучаем с нуля
inputs = torch.tensor(np.array(images)).permute(0, 3, 1, 2).float() / 255
labels = torch.tensor(y, dtype=torch.long)
cnn = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 5)
)
optimizer = torch.optim.Adam(cnn.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()
dataset = torch.utils.data.TensorDataset(inputs[train], labels[train])
loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

loss_history = []
for epoch in range(20):
    total_loss = 0
    for batch, target in loader:
        optimizer.zero_grad()
        loss = criterion(cnn(batch), target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(target)
    loss_history.append(total_loss / len(dataset))
    print("Epoch", epoch + 1, "loss (last batch)", round(loss.item(), 3))

cnn.eval()
with torch.no_grad():
    pred_cnn = cnn(inputs[test]).argmax(1).numpy()

result = data.loc[test, ["stem", "class"]].copy()
names = data.sort_values("label")["class"].unique()
for name, pred in [("OpenCV", pred_cv), ("CNN", pred_cnn)]:
    result[name] = names[pred]
    print(name, "correct", sum(pred == y[test]), "accuracy", accuracy_score(y[test], pred))
    print("Macro-F1", f1_score(y[test], pred, average="macro"))
    print(confusion_matrix(y[test], pred))
result.to_csv("predictions.csv", index=False)

# Карта активации класса (CAM) для первого тестового семени каждого вида
examples = []
with torch.no_grad():
    for name in names:
        i = result[result["class"] == name].index[0]
        maps = cnn[:12](inputs[i:i+1])[0]  # 64 карты размером 8 на 8
        prediction = cnn(inputs[i:i+1]).argmax().item()
        weights = cnn[-1].weight[prediction]
        cam = (maps * weights[:, None, None]).sum(0).relu().numpy()
        cam = cv2.resize(cam, (128, 128))
        heat = cv2.applyColorMap(np.uint8(255 * cam / (cam.max() + 1e-8)), cv2.COLORMAP_JET)
        original = cv2.cvtColor(cv2.resize(images[i], (128, 128)), cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(original, 0.55, heat, 0.45, 0)
        examples.append(np.vstack([original, overlay]))
cv2.imwrite("cam.png", np.hstack(examples))

