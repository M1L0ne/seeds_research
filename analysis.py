"""Без флагов строим PDF, --width обучает дополнительные сети, --layers проверяет операции в блоке, --train обучает все варианты."""
import os
import sys
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

os.chdir(Path(__file__).parent)
data = pd.read_csv("sample_metadata.csv")
names = np.array(sorted(data["class"].unique()))
photos = ZipFile("processed_images.zip")
paths = data.set_index("stem").image_path


def photo(stem):
    return Image.open(BytesIO(photos.read(paths[stem])))


# В первом опыте меняем глубину, во втором — число фильтров в трёх блоках.
widths = [4, 8, 16, 32, 64]

def train_cnn(blocks, x, y, train, pool=True, relu=True):
    torch.manual_seed(42)
    layers = []
    channels = 3
    for filters in blocks:
        layers.extend([nn.Conv2d(channels, filters, 3, padding=1),
                       nn.BatchNorm2d(filters)])
        if relu:
            layers.append(nn.ReLU())
        if pool:
            layers.append(nn.MaxPool2d(2))
        channels = filters
    model = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, 5))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss = nn.CrossEntropyLoss()
    dataset = torch.utils.data.TensorDataset(x[train], y[train])
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    for epoch in range(20):
        if epoch % 5 == 0:
            print(blocks, 'MaxPool:', pool, 'ReLU:', relu, 'epoch', epoch + 1, flush=True)
        for batch, target in loader:
            optimizer.zero_grad()
            loss(model(batch), target).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return names[model(x[~train]).argmax(1).numpy()]


full = "--train" in sys.argv
if full or "--width" in sys.argv or "--layers" in sys.argv:
    torch.set_num_threads(4)
    images = []
    for stem in data.stem:
        rgb = photo(stem).resize((224, 224), Image.Resampling.BILINEAR)
        images.append(cv2.resize(np.array(rgb), (64, 64), interpolation=cv2.INTER_AREA))
    x = torch.tensor(np.array(images)).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(data.label.to_numpy(), dtype=torch.long)
    train = (data.split == "train").to_numpy(copy=True)
    result = data.loc[~train, ["stem", "class"]].copy()
    result["OpenCV"] = result.stem.map(pd.read_csv("predictions.csv").set_index("stem").OpenCV)
    if full:
        for depth in range(1, 5):
            result[f"CNN{depth}"] = train_cnn([16, 32, 64, 128][:depth], x, y, train)
    else:
        result = pd.read_csv("analysis/results.csv")
        assert result.stem.tolist() == data.loc[~train, "stem"].tolist()
    if full or "--width" in sys.argv:
        for w in widths:
            if w != 16:
                result[f"filters{w}"] = train_cnn([w, 2*w, 4*w], x, y, train)
    if full or "--layers" in sys.argv:
        for column, relu in [("no_pool", True), ("no_pool_relu", False)]:
            result[column] = train_cnn([16, 32, 64], x, y, train, pool=False, relu=relu)
            print(column, (result[column] == result["class"]).sum(), flush=True)
    result.to_csv("analysis/results.csv", index=False)


# 1. Сравниваем ответы с настоящими классами.
result = pd.read_csv("analysis/results.csv")
truth = result["class"]
# В обоих опытах есть одна и та же исходная сеть CNN3.
depth_columns = ["CNN1", "CNN2", "CNN3", "CNN4"]
width_columns = ["filters4", "filters8", "CNN3", "filters32", "filters64"]
assert result.stem.tolist() == data.loc[data.split == "test", "stem"].tolist()
assert result[depth_columns + width_columns].isin(names).all().all()
pdf = PdfPages("analysis/report.pdf")


def graph(title, columns, labels):
    scores = [(result[col] == truth).mean() * 100 for col in columns]
    colors = ["#14846f" if col == "CNN3" else "#769db9" for col in columns]
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.subplots_adjust(bottom=.17, top=.84)
    ax.set_title(title, fontsize=18, pad=18)
    bars = ax.bar(labels, scores, color=colors, width=.6)
    ax.bar_label(bars, labels=[f"{v:.2f}%".replace(".", ",") for v in scores],
                 fontsize=14, padding=5)
    for i, col in enumerate(columns):
        correct = (result[col] == truth).sum()
        ax.text(i, 6, f"{correct} из {len(truth)}", ha="center", color="white", fontsize=12)
    ax.set(ylim=(0, 105), ylabel="Точность, %")
    ax.tick_params(axis="x", labelsize=12)
    fig.text(.5, .05, "Зелёный столбец — исходная CNN. Один запуск на вариант, 20 эпох, 899 снимков для обучения и 225 для теста.",
             ha="center", fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)


graph("Как число блоков влияет на точность CNN", depth_columns,
      ["1 блок", "2 блока", "3 блока", "4 блока"])
graph("Как число фильтров влияет на точность CNN", width_columns,
      [f"{w}–{2*w}–{4*w}" for w in widths])


# Три блока, одни и те же фильтры и начальные веса. Меняются только операции.
if "no_pool_relu" in result:
    graph("Что изменится без MaxPool и ReLU?", ["CNN3", "no_pool", "no_pool_relu"],
          ["Исходная CNN", "Без MaxPool", "Без MaxPool и ReLU"])


# 2. Общие ошибки и по одному примеру на вид, где ошиблась одна из двух моделей.
cv_error = result.OpenCV != truth
cnn_error = result.CNN3 != truth
both = result[cv_error & cnn_error]
single = result[cv_error ^ cnn_error].groupby("class").head(1)
fig = plt.figure(figsize=(11, 6))
fig.suptitle("На каких семенах ошиблись модели?", fontsize=18, y=.98)
labels = ["OpenCV", "CNN, 3 блока", "CNN, 4 блока", "CNN 64–128–256"]
for top, group, title in [(.886, both, "Ошиблись и OpenCV, и исходная CNN"),
                          (.468, single, "Ошиблась только одна из двух исходных моделей")]:
    fig.text(.035, top, title, fontsize=12, weight="bold")
    for j, label in enumerate(labels):
        fig.text(.035, top-.233-.035*j, label, fontsize=10, va="center")
    for i, row in enumerate(group.head(5).itertuples()):
        x = .27 + .157*i
        fig.text(x, top-.045, row.stem, ha="center", fontsize=10, weight="bold")
        ax = fig.add_axes([x-.07,top-.208,.14,.15])
        ax.imshow(photo(row.stem), aspect="equal")
        ax.set_ylim(433,79)
        ax.axis("off")
        for j, answer in enumerate([row.OpenCV, row.CNN3, row.CNN4, row.filters64]):
            color = "#00745c" if answer == row.stem.split("_")[0] else "#b6381b"
            fig.text(x,top-.233-.035*j,answer,ha="center",va="center",fontsize=10,color=color)
fig.text(.5,.041,"Код до номера — настоящий класс. Зелёный ответ верный, красный — ошибочный.",ha="center",fontsize=11)
pdf.savefig(fig)
plt.close(fig)

# 3. Совмещаем центры масс и поворачиваем главную ось горизонтально.
def outline(mask):
    m = cv2.moments(mask, binaryImage=True)
    center = [m["m10"] / m["m00"], m["m01"] / m["m00"]]
    angle = 0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"])
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = max(contours, key=cv2.contourArea)[:, 0, :] - center
    rotation = cv2.getRotationMatrix2D((0, 0), np.degrees(angle), 1)
    points = points @ rotation[:, :2].T
    # Более удалённый конец направляем вправо. Пропорции сохраняем.
    if -points[:, 0].min() > points[:, 0].max():
        points *= -1
        rotation *= -1
    length = np.ptp(points[:, 0])
    # Для сравнения силуэтов задаём общую длину 160 пикселей и центр (128, 128).
    rotation[:, :2] *= 160 / length
    rotation[:, 2] = [128, 128] - rotation[:, :2] @ center
    aligned = cv2.warpAffine(mask, rotation, (256, 256), flags=cv2.INTER_NEAREST)
    return points / length, aligned > 0


fig, axes = plt.subplots(2, 3, figsize=(11, 6))
fig.suptitle("Наложение контуров всех 1 124 семян", fontsize=19)
fig.subplots_adjust(top=.85, bottom=.12, hspace=.3)
silhouettes = np.zeros((len(data), 256, 256), dtype=bool)
with ZipFile("foreground_masks.zip") as masks:
    for label, name in enumerate(names):
        ax = axes.flat[label]
        group = data[data["class"] == name]
        ax.set_title(f"{name} ({len(group)})")
        for i, path in group.mask_path.items():
            mask = cv2.imdecode(np.frombuffer(masks.read(path), np.uint8), 0)
            points, silhouettes[i] = outline(mask)
            x, y = points.T
            ax.plot(x, y, color="#15689b", alpha=.12, lw=.5)
            axes.flat[5].plot(x, y, color="#15689b", alpha=.035, lw=.5)
axes.flat[5].set_title("Все виды вместе")
for ax in axes.flat:
    ax.set_rasterization_zorder(2.1)
    ax.plot(0, 0, "r+", markersize=7, zorder=3)
    ax.axhline(0, ls="--", color="gray", lw=.6)
    ax.set(xlim=(-.72,.72), ylim=(.6,-.6), aspect="equal")
    ax.axis("off")
fig.text(.5, .04, "Крестик — центр масс, пунктир — главная ось. Чем темнее линия, тем чаще там проходят контуры.", ha="center", fontsize=11)
pdf.savefig(fig, dpi=150)
plt.close(fig)
photos.close()

# 4. Для каждого вида строим один эталон только из обучающих масок.
train = data.split == "train"
test = silhouettes[data.split == "test"]
assert train.sum() == 899 and len(test) == len(result) == 225
assert np.array_equal(data.loc[data.split == "test", "class"], truth)
templates = []
for name in names:
    group = silhouettes[train & (data["class"] == name)]
    templates.append(group.mean(axis=0) >= 0.5)

# Чем больше общая площадь относительно объединения, тем ближе формы.
def iou(mask, template):
    return (mask & template).sum() / (mask | template).sum()


scores = np.array([[iou(mask, ref) for ref in templates] for mask in test])
result["shape"] = names[scores.argmax(axis=1)]
result["shape_iou"] = scores.max(axis=1).round(4)
result.to_csv("analysis/results.csv", index=False)
correct = (result["shape"] == truth).sum()
matrix = pd.crosstab(truth, result["shape"]).reindex(index=names, columns=names, fill_value=0)
print("Shape:", correct, "/", len(test))
print(matrix)

# Сравниваем первый тестовый силуэт со всеми пятью эталонами.
fig, axes = plt.subplots(1, 5, figsize=(11, 6))
fig.suptitle("Можно ли определить вид семени по форме?", fontsize=19, y=.93)
fig.text(.5, .81, "В каждом эталоне оставили точки, которые попали внутрь хотя бы половины обучающих масок вида.",
         ha="center", fontsize=12)
fig.text(.5, .72, f"Синий контур — тестовое семя {result.stem.iloc[0]}. Серый силуэт — эталон вида.",
         ha="center", fontsize=12)
fig.subplots_adjust(left=.03, right=.97, top=.63, bottom=.32, wspace=.12)
for ax, name, template, score in zip(axes, names, templates, scores[0]):
    ax.imshow(template, cmap="Greys", vmin=0, vmax=2)
    ax.contour(test[0], levels=[.5], colors=["#006ab0"], linewidths=2)
    ax.set_title(name)
    ax.axis("off")
    ax.text(.5, -.05, f"IoU = {score:.3f}".replace(".", ","), transform=ax.transAxes, ha="center", fontsize=13)
fig.text(.5,.19,"IoU — площадь пересечения, делённая на площадь объединения. Выбираем самое большое значение.",ha="center",fontsize=12)
fig.text(.5,.09,f"Ответ по форме — {result['shape'].iloc[0]}. Настоящий класс — {truth.iloc[0]}.",ha="center",fontsize=14)
pdf.savefig(fig)
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 6))
fig.subplots_adjust(left=.04, right=.57, top=.82, bottom=.20)
fig.suptitle(f"Только форма — {correct} из {len(test)} верных ответов ({correct/len(test):.2%})".replace(".",","), fontsize=19)
ax.imshow(matrix, cmap="BuGn", vmin=0, vmax=48)
ax.set_xticks(range(5), names)
ax.set_yticks(range(5), names)
ax.set_xlabel("Ответ по форме")
ax.set_ylabel("Настоящий класс")
for (i, j), value in np.ndenumerate(matrix.to_numpy()):
    ax.text(j, i, str(value), ha="center", va="center", fontsize=14,
            color="white" if value >= 23 else "#ad431e" if value else "#879397")
fig.text(.57,.74,"Верно распознано по видам",fontsize=15,weight="bold")
for i, name in enumerate(names):
    n = matrix.iloc[i].sum()
    hits = matrix.iloc[i,i]
    fig.text(.57,.64-i*.09,f"{name}     {hits} из {n}     ({hits/n:.1%})".replace(".",","),fontsize=14)
pdf.savefig(fig)
plt.close(fig)
pdf.close()

