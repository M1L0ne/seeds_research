"""Рисунки по сохранённым результатам. Для переобучения сначала запустите collect_steps.py."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import os
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import confusion_matrix

os.chdir(Path(__file__).parent)
out = Path("stages")
z = np.load(out / "steps.npz")
df = pd.read_csv("sample_metadata.csv")
pred = pd.read_csv("predictions.csv")
classes = sorted(pred["class"].unique())
photos = ZipFile("processed_images.zip")
masks = ZipFile("foreground_masks.zip")
example = "ARSE_0002"
row = df[df.stem == example].iloc[0]
original = Image.open(BytesIO(photos.read(row.image_path)))
rgb = np.array(original.resize((224,224), Image.Resampling.BILINEAR))
mask = np.array(Image.open(BytesIO(masks.read(row.mask_path))).resize((224,224), Image.Resampling.NEAREST)) > 0
gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)/255
light = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:,:,0]
spec = np.fft.fftshift(np.fft.fft2(gray*mask))
yy,xx = np.ogrid[-112:112,-112:112]
low = spec.copy()
low[xx**2 + yy**2 > 28**2] = 0
smooth = abs(np.fft.ifft2(np.fft.ifftshift(low)))

# Три ряда на одной странице
fig, axes = plt.subplots(3, 3, figsize=(10, 11))
fig.subplots_adjust(left=.05, right=.95, top=.88, bottom=.16, hspace=.70, wspace=.06)
fig.suptitle("Как определяли вид семени", fontsize=21, weight="bold", y=.98)
fig.text(.5,.932,"Пример ARSE_0002   •   Правильный ответ — ARSE",ha="center",fontsize=13)

def strip(n, title, pictures, labels, note):
    y = axes[n,0].get_position().y1
    fig.text(.5,y+.012,title,ha="center",fontsize=15,weight="bold")
    for ax, pic, label in zip(axes[n],pictures,labels):
        ax.imshow(pic, cmap="gray")
        ax.axis("off")
        ax.text(.5,-.10,label,ha="center",va="center",transform=ax.transAxes,fontsize=12)
    fig.text(.5,y-.217,note,ha='center',fontsize=12)

border = rgb.copy()
edges = cv2.findContours(mask.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
cv2.drawContours(border,edges,-1,(40,255,170),2)
strip(0,"1. Подготовка снимка",[original,mask,border],
      ["Снимок из набора","Готовая маска","Контур семени"],
      f"Белая область маски показывает, какие пиксели относятся к семени.")

r = pred[pred.stem == example].iloc[0]
strip(1,"2. Обычное компьютерное зрение (OpenCV)",[gray,light,smooth],
      ["Яркость","Светлота (LAB)","Сглаживание (FFT)"],
      f"По 18 признакам модель выбрала {r.OpenCV} и ошиблась.")

# Выход одного фильтра и карта вклада для предсказанного класса
cam = cv2.resize(z["cam"],(224,224))
heat = cv2.applyColorMap(np.uint8(cam/cam.max()*255),cv2.COLORMAP_JET)
overlay = cv2.addWeighted(cv2.resize(z["rgb"],(224,224)),.55,heat[:,:,::-1],.45,0)
strip(2,"3. Свёрточная нейросеть (CNN)",[z["rgb"],z["block1"][1],overlay],
      ["Вход 64 × 64","Первый блок","Карта вклада"],
      f"Сеть верно выбрала {r.CNN}. Красным отмечены области с наибольшим вкладом в ответ.")

cv, cnn = [(pred[k] == pred["class"]).sum() for k in ("OpenCV","CNN")]
fig.text(.5,.049,f"Верных ответов из {len(pred)}     •     OpenCV — {cv}     •     CNN — {cnn}",fontsize=14,weight="bold",ha="center")
fig.savefig(out/"stages.png",dpi=180)
plt.close(fig)


# Увеличенные иллюстрации для показа на экране
pdf = PdfPages(out / "stages.pdf")
plt.rcParams.update({"pdf.fonttype":42,"font.size":14,"text.color":"#182c35"})
green, orange = "#006c60", "#b44220"

def page(n, title, note):
    global fig, file
    fig = plt.figure(figsize=(14, 7.875))
    file = f"{n:02}.png" if n < 8 else "08_confusion_matrix.png"
    fig.text(.05,.87,f"{n}. {title}",fontsize=25,weight="bold")
    fig.text(.05,.79,note,fontsize=15)

def finish(summary):
    fig.text(.5,.112,summary,fontsize=15,ha="center",weight="bold",color=green)
    fig.savefig(out/file,dpi=144)
    pdf.savefig(fig)
    plt.close(fig)

def pictures(items):
    width=.94/len(items)
    for i,(pic,title,caption) in enumerate(items):
        cx=.03+width*(i+.5)
        ax=fig.add_axes([cx-width*.47,.325,width*.94,.405])
        ax.imshow(pic,cmap="gray",interpolation="nearest")
        ax.axis("off")
        fig.text(cx,.213,caption,ha="center",fontsize=13)
        fig.text(cx,.272,title,ha="center",fontsize=15,weight="bold")


assert set(pred.stem)==set(df.loc[df.split=="test","stem"]) and pred.stem.is_unique
assert classes[z["cv"].argmax()]==r.OpenCV and classes[z["cnn"].argmax()]==r.CNN
page(1,"Как разделили фотографии","В наборе пять видов семян. Под каждым видом указано количество снимков для обучения / теста.")
samples=[]
for name in classes:
    group=df[df["class"]==name]
    item=group[group.split=="test"].iloc[0]
    pic=Image.open(BytesIO(photos.read(item.image_path)))
    samples.append((pic,name,f"{sum(group.split=='train')} / {sum(group.split=='test')}"))
pictures(samples)
finish(f"Из 1 124 фотографий на 899 обучали модели, а на 225 проверяли их ответы.")

page(2,"Подготовка снимка и маски","Разберём один тестовый снимок ARSE_0002. Правильный класс — ARSE.")
pictures([(original,"Снимок из архива","512 × 512"),(rgb,"После уменьшения","224 × 224"),(mask,"Готовая маска","Белым выделено семя"),(border,"Проверка контура","Граница маски на фото")])
finish(f"Признаки OpenCV считаем внутри маски. Контур нужен только для показа границы.")

page(3,"Три карты для OpenCV","Каждая карта показывает одно свойство того же семени.")
pictures([(gray,"Яркость","Переводим RGB в оттенки серого"),(light,"Светлота","Берём канал L из LAB"),(smooth,"Низкие частоты","Сглаживаем мелкие детали")])
finish(f"По каждой карте вычислим шесть чисел. Сначала разберём, как получили третью карту.")

page(4,"Как работает фильтр Фурье","Ближе к центру спектра находятся низкие частоты. Они отвечают за плавные изменения яркости.")
smax=np.log1p(abs(spec)).max()
def spectrum_image(s):
    v=np.log1p(abs(s))/smax
    return np.dstack([v,v,v])
pictures([(gray*mask,"1. Яркость","Обнуляем фон"),(spectrum_image(spec),"2. Спектр","Применяем FFT"),(spectrum_image(low),"3. Фильтр","Оставляем круг радиусом 28"),(smooth,"4. Обратное FFT","Получаем сглаженную карту")])
finish(f"После удаления высоких частот мелкие бороздки видны слабее.")

page(5,"Как OpenCV и регрессия определяют вид","Внутри маски приводим значения каждой карты к диапазону от 0 до 1. В таблице — данные для ARSE_0002.")
features=z["features"].reshape(3,6).T
labels=["Среднее","Стандартное отклонение","Медиана","90-й процентиль","Среднее верхних 10%","Межквартильный размах"]
rows=[[label]+[f"{v:.3f}".replace(".",",") for v in values] for label,values in zip(labels,features)]
ax=fig.add_axes([.045,.215,.565,.49])
ax.axis("off")
table=ax.table(cellText=rows,colLabels=["Показатель","Яркость","LAB L","FFT"],colWidths=[.49,.18,.16,.17],bbox=[0,0,1,1],cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(13)
for (i,j),cell in table.get_celld().items():
    cell.set_edgecolor("white")
    cell.set_facecolor("#d8ece6" if i==0 else "#f0f5f5" if i%2 else "#f9fafb")
    if j==0: cell.get_text().set_ha("left")
    if i==0: cell.get_text().set_weight("bold")
a=fig.add_axes([.69,.235,.215,.41])
a.barh(classes,z["cv"],color=[green if c==r["class"] else orange if c==r.OpenCV else "#99acb4" for c in classes])
a.invert_yaxis()
a.set_title("Вероятности классов",fontsize=15,pad=14)
a.set_xticks([])
a.tick_params(length=0)
for sp in a.spines.values(): sp.set_visible(False)
for i,v in enumerate(z["cv"]): a.text(v+.01,i,f"{100*v:.1f}%".replace(".",","),va="center",fontsize=13)
finish(f"По 18 признакам регрессия выбрала {r.OpenCV}. На этом примере она ошиблась.")

page(6,"Как CNN обрабатывает тот же снимок","Сеть получает цветную фотографию. После каждого блока размер карт уменьшается вдвое.")
items=[(z["rgb"],"Вход","RGB, 64 × 64")]
for i in range(1,4):
    block=z[f"block{i}"]
    ch=block.mean(axis=(1,2)).argmax()
    items.append((block[ch],f"Блок {i}",f"{len(block)} карт по {block.shape[1]} × {block.shape[2]}"))
pictures(items)
finish(f"Для каждого блока показана одна карта с самым высоким средним откликом.")

page(7,"Как сеть выбрала класс","В конце сеть усредняет каждую из 64 карт и по этим 64 числам оценивает пять классов.")
pictures([(z["rgb"],"Вход сети","Правильный класс — ARSE"),(z["cam"],"Карта вклада CAM","8 × 8, светлее — вклад больше"),(overlay,"Наложение на снимок","Красный — большой вклад в ответ")])

probability = f"{z['cnn'].max():.1%}".replace(".",",")
finish(f"Для ARSE_0002 сеть выбрала {r.CNN}. Оценка этого класса — {probability}.")

page(8,"Матрицы ошибок на 225 снимках","Строка — настоящий класс, столбец — ответ модели. На диагонали стоят правильные ответы.")
for j,key in enumerate(["OpenCV","CNN"]):
    cm=confusion_matrix(pred["class"],pred[key],labels=classes)
    assert cm.sum()==len(pred) and cm.trace()==[cv,cnn][j]
    ax=fig.add_axes([.066+j*.48,.223,.412,.45])
    ax.imshow(cm,cmap="BuGn",vmin=0,vmax=50)
    ax.set_xticks(range(5),classes)
    ax.set_yticks(range(5),classes)
    ax.tick_params(length=0,pad=6,labelsize=12)
    for sp in ax.spines.values(): sp.set_visible(False)
    title=["OpenCV + регрессия","CNN"][j]
    ax.set_title(f"{title}     {cm.trace()}/225  ({cm.trace()/len(pred):.2%})".replace(".",","),fontsize=16,pad=14,weight="bold")
    for (i,k),v in np.ndenumerate(cm):
        ax.text(k,i,str(v),ha="center",va="center",fontsize=16,weight="bold",
                color="white" if v>26 else orange if v else "#91a5a9")
finish(f"CNN дала на {cnn-cv} верных ответа больше. В семи случаях она приняла PRPE за PRDA.")
pdf.close()
