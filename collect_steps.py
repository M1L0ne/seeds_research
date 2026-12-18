# Запуск main.py обучает обе модели. Далее сохраняем промежуточные результаты для рисунков.
import main as m
import numpy as np
import torch

folder = m.Path("stages")
folder.mkdir(exist_ok=True)
i = m.data.index[m.data.stem == "ARSE_0002"][0]
layers = {}
with torch.no_grad():
    x = m.inputs[i:i+1]
    for k in range(3):
        x = m.cnn[k*4:k*4+4](x)
        layers["block" + str(k+1)] = x[0].numpy()
    logits = m.cnn[12:](x)[0]
    cam = (x[0] * m.cnn[-1].weight[logits.argmax(), :, None, None]).sum(0).relu()

np.savez_compressed(folder / "steps.npz", **layers, cam=cam.numpy(), rgb=m.images[i],
                    features=m.X[i], loss=m.loss_history, cnn=logits.softmax(0).numpy(),
                    cv=m.model.predict_proba(m.scaler.transform(m.X[[i]]))[0])
