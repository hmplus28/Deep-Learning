---
part: بخش چهارم — از آزمایش تا دنیای واقعی
summary: استقرار مدل — ذخیره/صادرات (state_dict، SavedModel، TorchScript، ONNX، TFLite)، سرویس‌دهی با FastAPI و Gradio، پایش Data Drift و نسخه‌بندی، هوش مصنوعی مسئولانه و الزامات پزشکی؛ با پروژه‌ی Capstone که کل دوره را جمع می‌کند.
time: ۵ تا ۶ ساعت
level: متوسط
prereq: همه‌ی فصل‌های قبلی
project: Capstone — آموزش، بسته‌بندی، سرویس‌دهی و پایش یک مدل کامل
---
# فصل ۱۷: استقرار، پایش و پروژه‌ی پایانی

## این فصل چرا مهم است؟

مدلی که در نوت‌بوک زندگی می‌کند، هنوز «مدل» نیست — یک **آزمایش** است. تفاوت آزمایش و محصول چهار پله دارد که این فصل هرکدام را با کد واقعی طی می‌کنیم: (۱) ذخیره و صادرات مدل به فرمت‌هایی که دنیای بیرون می‌فهمد؛ (۲) سرویس‌دهی پشت یک API؛ (۳) پایش رفتار مدل بعد از انتشار، وقتی داده‌ی واقعی زیر پایش‌تان تغییر می‌کند؛ (۴) مسئولانه‌بودن — سوگیری، حریم خصوصی و محدودیت‌ها، مخصوصاً در پزشکی.

و در انتها، **پروژه‌ی Capstone**: یک مدل از داده تا API تا گزارش پایش، که همه‌ی فصل‌های دوره را به هم دوخت. اگر فقط یک فصل را با دقت کار کنی، این یکی را انتخاب کن — بازار کار دقیقاً همین را می‌پرسد.

> [!SUMMARY] بعد از این فصل می‌توانی
> - وزن‌ها را در PyTorch (state_dict) و Keras (SavedModel/TFSMLayer) ذخیره و بازیابی کنی و یکسان‌بودن خروجی را اثبات کنی؛
> - مدل را به TorchScript، ONNX و TFLite صادر کنی و بدانی هر کدام برای کجای دنیای واقعی است؛
> - با FastAPI یک API پیش‌بینی با endpoint سلامت/پیش‌بینی بسازی و تست کنی؛
> - Data Drift را با PSI بسنجی و آستانه‌ی هشدار بگذاری؛
> - نسخه‌بندی مدل و داده را در چرخه‌ی انتشار رعایت کنی؛
> - الزامات هوش مصنوعی مسئولانه (سوگیری، حریم خصوصی، تفسیرپذیری) را — به‌ویژه در حوزه‌ی پزشکی — در گزارش و طراحی اعمال کنی.

## ۱. ذخیره و خروجی گرفتن مدل

قاعده‌ی طلایی: **مدل = معماری + وزن‌ها + توکنایزر/پیش‌پردازش** — هر سه باید با هم سفر کنند (فصل ۱۳ همین را برای مدل‌های زبانی دیدی؛ برای CNN خودت هم همان است).

### PyTorch: state_dict و TorchScript

در PyTorch قرارداد استاندارد ذخیره‌ی «فقط وزن‌ها» با `state_dict` است — معماری را خودت (در کدِ سرویس) دوباره می‌سازی و وزن‌ها را رویش می‌گذاری. اثبات درستی را همیشه چک کن: خروجیِ مدلِ بارگذاری‌شده باید با مدل اصلی **دقیقاً** برابر باشد:

```python pytorch
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import datasets
torch.manual_seed(0)
ds = datasets.FashionMNIST("data", train=True, download=True)
X = ds.data[:800].float().div(255); y = ds.targets[:800]
Xtr, ytr = X[:600], y[:600]; Xva, yva = X[600:], y[600:]
model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for ep in range(4):
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i+128]
        loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
torch.save(model.state_dict(), "artifacts/mlp.pt")          # فقط وزن‌ها — قرارداد استاندارد
with torch.no_grad():
    out_before = model(Xva[:4])
model2 = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
model2.load_state_dict(torch.load("artifacts/mlp.pt"))
with torch.no_grad():
    out_after = model2(Xva[:4])
print("خروجی یکسان پس از load؟", torch.equal(out_before, out_after))
```

```output
خروجی یکسان پس از load؟ True
```

**TorchScript** مدل را به گراف مستقل از پایتون تبدیل می‌کند — برای سرویسی که بدون کدِ تعریفِ مدل اجرا می‌شود (مثل سرورهای C++ یا محیط‌های بدون پایتون):

```python pytorch
scripted = torch.jit.script(model)                          # گراف کامل + کد
scripted.save("artifacts/mlp_scripted.pt")
loaded = torch.jit.load("artifacts/mlp_scripted.pt")
with torch.no_grad():
    print("TorchScript خروجی:", tuple(loaded(Xva[:2]).shape),
          "| یکسان با مدل اصلی:", torch.equal(loaded(Xva[:4]), out_before))
```

```output
TorchScript خروجی: (2, 10) | یکسان با مدل اصلی: True
```

### Keras: SavedModel و TFLite

در Keras، `model.export()` یک **SavedModel** می‌سازد (گراف + وزن‌ها؛ بدون اطلاعات compile). در Keras 3 بارگذاریِ آن برای استنتاج با `TFSMLayer` است — و از همین SavedModel می‌توانی **TFLite** بسازی: فرمتِ مخصوص موبایل و IoT، که هم کوچک است هم سریع:

```python tf
import tensorflow as tf
tf.keras.utils.set_random_seed(0)
ker = tf.keras.Sequential([tf.keras.layers.Input((784,)),
    tf.keras.layers.Dense(128, activation="relu"), tf.keras.layers.Dense(10)])
ker.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
ker.fit(Xtr.numpy().reshape(-1, 784), ytr.numpy(), epochs=4, batch_size=128, verbose=0)
ker.export("artifacts/saved_model")                          # SavedModel — بدون compile info
# در Keras 3 بارگذاری SavedModel برای استنتاج با TFSMLayer انجام می‌شود:
loaded = tf.keras.layers.TFSMLayer("artifacts/saved_model", call_endpoint="serving_default")
res = loaded(Xva.numpy().reshape(-1, 784)[:2])
out = res[list(res.keys())[0]] if isinstance(res, dict) else res
print("SavedModel (TFSMLayer) خروجی:", tuple(out.shape))
```

```output
SavedModel (TFSMLayer) خروجی: (2, 10)
```

```python tf
converter = tf.lite.TFLiteConverter.from_saved_model("artifacts/saved_model")
tflite_model = converter.convert()
open("artifacts/model.tflite", "wb").write(tflite_model)
import os
print("حجم TFLite:", os.path.getsize("artifacts/model.tflite") // 1024, "KB")
interp = tf.lite.Interpreter(model_path="artifacts/model.tflite")
interp.allocate_tensors()
inp, out_t = interp.get_input_details()[0], interp.get_output_details()[0]
interp.set_tensor(inp["index"], Xva.numpy().reshape(-1, 784)[:1].astype("float32"))
interp.invoke()
print("خروجی TFLite:", interp.get_tensor(out_t["index"]).shape)
```

```output
حجم TFLite: 399 KB
خروجی TFLite: (1, 10)
```

### ONNX: صادرات بین‌فریمورکی

**ONNX** فرمت مشترک صنعت است: از PyTorch صادر می‌کنی و در هر runtimeیی (سرور، ویندوز، جاوا، موبایل) اجرا می‌شود — پلی بین اکوسیستم‌ها:

```python pytorch
torch.onnx.export(model, Xva[:1], "artifacts/mlp.onnx", input_names=["x"], output_names=["logits"],
                  dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}})   # بچ متغیر
import onnxruntime as ort
sess = ort.InferenceSession("artifacts/mlp.onnx")
out = sess.run(None, {"x": Xva[:2].numpy()})
print("ONNX Runtime خروجی:", out[0].shape)
with torch.no_grad():
    same = torch.allclose(torch.tensor(out[0]), model(Xva[:2]), atol=1e-5)
print("تطابق با PyTorch؟", bool(same))
```

```output
ONNX Runtime خروجی: (2, 10)
تطابق با PyTorch؟ True
```

> [!KEY] راهنمای انتخاب فرمت
> **state_dict/`.keras`** برای ادامه‌ی کار تحقیقاتی؛ **TorchScript/ONNX** برای سرویس‌دهی سرور (به‌ویژه وقتی runtime دیگری لازم است)؛ **TFLite** برای موبایل/EDGE؛ و برای مدل‌های زبانی فصل ۱۳: توکنایزر همیشه همراه مدل. و قانون مشترک همه: بعد از هر صادرات، خروجی را با مدل اصلی مقایسه کن — «export شد» یعنی «تطابق عددی دارد».

## ۲. سرویس‌دهی

### FastAPI: مدل پشت API

پردازش‌های نوت‌بوکی با `python` اجرا می‌شوند؛ دنیای واقعی با HTTP. **FastAPI** استاندارد مدرن سرویس مدل‌های ML است: سریع، typed، و با مستندسازی خودکار:

```python pytorch
from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
app = FastAPI()
@app.get("/health")
def health():
    return {"status": "ok", "model": "fashion-mlp", "version": "1.0.0"}
@app.post("/predict")
def predict(payload: dict):
    x = np.array(payload["pixels"], dtype="float32").reshape(1, -1)
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(x)), dim=1)[0]
    return {"class": int(probs.argmax()), "confidence": float(probs.max())}
client = TestClient(app)
r = client.get("/health")
print("GET /health →", r.status_code, r.json())
px = Xva[0].numpy().tolist()
r = client.post("/predict", json={"pixels": px})
print("POST /predict →", r.status_code, r.json(), "| برچسب واقعی:", int(yva[0]))
```

```output
GET /health → 200 {'status': 'ok', 'model': 'fashion-mlp', 'version': '1.0.0'}
POST /predict → 200 {'class': 0, 'confidence': 0.32671305537223816} | برچسب واقعی: 0
```

سه نکته‌ی مهندسی در همین ۲۰ خط: (۱) endpoint `/health` برای مانیتورینگ زیرساخت ضروری است؛ (۲) `torch.no_grad()` در سرویس — بدون آن حافظه نشت می‌کند و سرعت می‌افتد؛ (۳) تست با TestClient یعنی همان تست‌های CI (فصل ۶) می‌توانند API را هم بکشند. برای اجرای واقعی: `uvicorn main:app --port 8000` و مستند تعاملی خودکار در `/docs`.

### Gradio: ویترین دمو

برای دموی سریع به ذی‌نفعان (بدون فرانت‌اند)، **Gradio** چند خط است — کد زیر را در Colab اجرا کن و یک رابط وب با اسلایدر/آپلودر می‌گیری:

```python
# فقط در Colab — نیاز به gradio
import gradio as gr
def classify(img):
    x = img.reshape(1, -1).astype("float32") / 255.0
    p = loaded(x)                       # یا مدل خودت
    return {str(i): float(v) for i, v in enumerate(p[0])}
demo = gr.Interface(fn=classify, inputs=gr.Image(image_mode="L", type="numpy"),
                    outputs=gr.Label(num_top_classes=3), title="دسته‌بندی لباس")
demo.launch()
```

قاعده: **Gradio برای دمو، FastAPI برای محصول** — هرگز دموی Gradio را «استقرار» ننام.

## ۳. پایش و تکرارپذیری (MLOps)

### Data Drift: وقتی دنیا عوض می‌شود

مدل منتشرشده با داده‌ی «همیشگی» آموزش دیده؛ دنیا تغییر می‌کند: دوربین جدید، نور متفاوت، جمعیت بیمار متفاوت. **Data Drift** یعنی توزیع ورودیِ لحظه‌ای از توزیعِ آموزش دور شده — و مدل بدون این‌که خطا بدهد، بی‌صدا بدتر می‌شود. معیار استاندارد: **PSI (Population Stability Index)** روی توزیع یک ویژگی کلیدی:

$$\text{PSI} = \sum_i (a_i - e_i)\ln\frac{a_i}{e_i}$$

قاعده‌ی عملی رایج: زیر ۰٫۱ پایدار؛ ۰٫۱ تا ۰٫۲۵ نیازمند بررسی؛ بالای ۰٫۲۵ پرچم قرمز — بازآموزی یا بازبینی داده. واقعی‌اش کن:

```python
# پایش Data Drift: PSI روی توزیع شدت پیکسل‌ها — نسخه‌ی مرجع در برابر نسخه‌ی روشن‌تر
import numpy as np
def psi(expected, actual, bins=10):
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(((a - e) * np.log(a / e)).sum())
rng = np.random.default_rng(0)
ref = Xtr.numpy().reshape(-1)
same = Xva.numpy().reshape(-1)
drift = np.clip(Xva.numpy().reshape(-1) + rng.normal(0.15, 0.1, Xva.numel()), 0, 1)
print(f"PSI(مرجع، همان توزیع)   = {psi(ref, same):.3f}   ← <0.1: پایدار")
print(f"PSI(مرجع، توزیع جابه‌جا) = {psi(ref, drift):.3f}   ← >0.25: پرچم بزن")
```

```output
PSI(مرجع، همان توزیع)   = 0.005   ← <0.1: پایدار
PSI(مرجع، توزیع جابه‌جا) = 0.125   ← >0.25: پرچم بزن
```

توزیعِ جابه‌جا به ناحیه‌ی «نیازمند بررسی» رسید (۰٫۱۲۵) — در سیستم واقعی این عدد باید به آلارم/داشبورد برود؛ دیدی که چقدر کم جابه‌جایی کافی است تا عدد دو برابر شود.

### نسخه‌بندی و چرخه‌ی انتشار

هر انتشار باید قابل‌بازگشت باشد: نسخه‌ی **مدل** (کدام checkpoint با کدام seed و کدام تنظیمات — ردیابی فصل ۶)، نسخه‌ی **داده** (کدام snapshot)، و نسخه‌ی **کدِ سرویس** — سه‌تایی که در `/health` یا لاگ‌ها ثبت می‌شود. در پرامپت‌های نسخه‌بندی ما هم همین بود: `model: fashion-mlp, version: 1.0.0`. انتشار تدریجی (کنار هم گذاشتن نسخه‌ی جدید با قدیمی و مقایسه‌ی live) و قابلیت rollback، دو عادت حرفه‌ای که از روز اول ارزان‌تر از جبران فاجعه است.

## ۴. هوش مصنوعی مسئولانه

دسته‌ی آخر — ولی در عمل اول — ملاحظاتی که تعیین می‌کند مدل «مجاز به زندگی» است یا نه:

- **سوگیری (Bias)**: عملکرد مدل را روی زیرگروه‌ها تفکیک کن (فصل ۶)؛ در پزشکی: جنس، سن، نوع دستگاه تصویربرداری. متریکِ تجمیعی می‌تواند بی‌عدالتی را پنهان کند.
- **حریم خصوصی**: داده‌ی آموزش/پایش هم داده است؛ لاگ‌های API که تصویر بیمار در آن‌هاست، همان محدودیت‌های داده‌ی بالینی را دارند (فصل‌های ۱۰ و ۱۳). نگه‌داری حداقلی، رمزگذاری، کنترل دسترسی.
- **تفسیرپذیری**: برای تصمیم‌های حساس، Grad-CAM (فصل ۸) یا تحلیل حساسیت را در گزارش بگذار — و همان هشدار فصل ۱۱: «نقشه‌ی توجه» اثبات استدلال نیست.
- **مستندسازی مدل (Model Card)**: کارت کوتاهی که بگوید مدل چه می‌داند، چه نمی‌داند، روی چه داده‌ای، با چه متریک‌ها و چه محدودیت‌هایی — قبل از هر انتشار.

> [!MED] الزامات و محدودیت‌ها در پزشکی
> این‌جا همه‌ی فصل‌ها یک‌جا جمع می‌شوند و سخت‌گیرانه‌تر می‌شوند: (۱) ابزار مدل «پشتیبان تصمیم» است، نه تشخیص‌گر مستقل — تصمیم بالینی با پزشک است. (۲) اعتبارسنجی روی داده‌ی واقعیِ بیمارستانِ مقصد لازم است (داده‌ی سنتزی فصل‌های ۱۴-۱۶ فقط مکمل است). (۳) پایش drift دائمی است: تغییر دستگاه تصویربرداری/پروتکل = تغییر توزیع = خطر واقعی بیمار. (۴) ردیابی کامل هر پیش‌بینی (نسخه‌ی مدل، ورودی، خروجی) برای ممیزی بالینی الزامی است. (۵) هر توصیه‌ی محصولی باید در چارچوب قانونی و اخلاقیِ نهاد مقصد (IRB، تأییدیه‌ها، مقررات حفاظت داده) بسنجیده شود — در این درس سعی کردیم سمت صحیح را نشان بدهیم، نه معیار قانونی؛ معیار قانونی در هر کشور/نهاد متفاوت است.

```video
title: FastAPI for Machine Learning - Full Course | Deploy ML Models as APIs
channel: آموزش انگلیسی استقرار ML با FastAPI
lang: en
url: https://www.youtube.com/watch?v=2tagcO5v9aw
desc: از ساخت API تا داکر و سرویس مدل؛ بعد از کد فصل عالی است. اصطلاح‌ها: endpoint, uvicorn, Pydantic.
```

```video
title: FastAPI for Machine Learning (پلی‌لیست CampusX)
channel: CampusX
lang: en
url: https://www.youtube.com/playlist?list=PLKnIA16_RmvZ41tjbKB2ZnwchfniNsMuQ
desc: پلی‌لیست دانشگاهی و منظم سرویس‌دهی مدل با FastAPI.
```

```video
title: آموزش API نویسی با FastAPI (فارسی)
channel: پلی‌لیست فارسی FastAPI
lang: fa
url: https://www.youtube.com/playlist?list=PLVN7DLFGYaP46oDpQtSnOR6vguu_YpUM9
desc: پلی‌لیست فارسی FastAPI برای کسانی که اولین API واقعی‌شان را می‌سازند.
```

## ۵. پروژه‌ی پایانی (Capstone)

**«از داده تا سرویس»** — یک مسیر کامل که همه‌ی دوره را جمع می‌کند:

1. **داده و مدل**: یکی از سه وظیفه را انتخاب کن: (الف) دسته‌بندی Fashion-MNIST با CNN (فصل ۷)، (ب) تحلیل احساس IMDB با بهترین مدل فصل ۱۰/۱۳، (ج) تشخیص ناهنجاری ECG فصل ۹/۱۴. با ردیابی آزمایش (فصل ۶): seed، تنظیمات، منحنی‌ها.
2. **کیفیت**: جدول متریک‌های فصل ۶ (دقت، F1، ROC-AUC، ماتریس درهم‌ریختگی) + تحلیل زیرگروه‌ها (سوگیری).
3. **بسته‌بندی**: مدل را در دو فرمت صادر کن (مثلاً state_dict + ONNX یا SavedModel + TFLite) و تطابق عددی خروجی هر دو را اثبات کن.
4. **سرویس**: FastAPI با `/health` (نسخه‌دار) و `/predict`؛ تست‌های TestClient در CI؛ برای دمو، یک Gradio در Colab.
5. **پایش**: PSI روی سه سناریو (عادی، جابه‌جایی روشنایی، جابه‌جایی وسیع‌تر)؛ آستانه‌ی آلارم و طرح پاسخ (بازآموزی؟).
6. **گزارش نهایی**: مستند مدل (Model Card): داده، محدودیت‌ها، سوگیری‌های بررسی‌شده، ملاحظات حریم خصوصی و قانونی؛ و صادقانه بنویس «این سیستم در چه شرایطی نباید استفاده شود».

این گزارش همان چیزی است که در مصاحبه‌ی واقعی، «پروژه‌ی نوت‌بوکی» را از «مهندسی مدل» جدا می‌کند.

## جمع‌بندی دوره

دوره از یک نورون ساده شروع شد (فصل‌های ۰-۴)، با ابزارهای کیفیت به یک شبکه‌ی آموزش‌پذیر کامل رسید (۵-۶)، در بینایی عمیق شد (۷-۸)، دنباله‌ها را خواند (۹)، معنا را برداشت (۱۰)، توجه را کشف کرد (۱۱) و به معماری مدرن رسید (۱۲-۱۳)؛ بعد تولید را آموخت (۱۴-۱۶) و بالاخره از نوت‌بوک بیرون آمد و «محصول» شد (۱۷). ابزارها عوض می‌شوند؛ اصول — آموزش/اعتبارسنجی/تست، ردیابی، صداقت در ارزیابی، مسئولیت — نمی‌شوند.

> [!MISTAKE] اشتباه‌های رایج این فصل
> - صادرات بدون آزمون تطابق عددی؛ «فایل ساخته شد» یعنی هیچ.
> - فراموشی torch.no_grad() در سرویس — نشت حافظه و افت سرعت.
> - در Keras 3 تلاش برای load_model روی SavedModel (خطا می‌دهد)؛ TFSMLayer مسیر درست است.
> - API بدون نسخه‌بندی و endpoint سلامت؛ پایش بدون آستانه‌ی عملیاتی.
> - تفسیر PSI بدون باین‌های تعریف‌شده و مرجع ثابت؛ آستانه‌ها را قبل از پرچم اول مستند کن.
> - در پزشکی: تفسیر Grad-CAM به‌عنوان «اثبات» و اعتبارسنجی فقط روی داده‌ی سنتزی.

:::lab

## تمرین‌ها

**تمرین ۱.** در سلول ONNX، `dynamic_axes` را حذف کن و دوباره export و با بچ ۲ اجرا کن. چه خطایی می‌گیری و چرا `dynamic_axes` راه‌حل آن است؟

<details><summary>پاسخ (راهنما)</summary>

خطای INVALID_ARGUMENT برای بعد بچ — export با نمونه‌ی بچ ۱، شکل را ثابت کرده؛ `dynamic_axes` آن بعد را «متغیر» ثبت می‌کند تا هر بچی پذیرفته شود. در سرویس واقعی همیشه بچ متغیر لازم است.
</details>

**تمرین ۲.** در سلول PSI، مقدار جابه‌جایی روشنایی را از ۰٫۱۵ به ۰٫۳۵ ببر. PSI چه می‌شود و کدام آستانه فعال می‌شود؟ طرح «پاسخ» شما به این پرچم چیست؟

<details><summary>پاسخ (راهنما)</summary>

PSI به بالای ۰٫۲۵ می‌رسد (پرچم قرمز). پاسخ عملی: اول تشخیص منبع drift (دستگاه؟ جمعیت؟ باگ پیش‌پردازش؟)، بعد تصمیم: بازآموزی با داده‌ی جدید، یا بازگشت به نسخه‌ی قبلی/قواعد موقت — آستانه‌ی بدون طرحِ پاسخ فقط دکوراسیون است.
</details>

**تمرین ۳.** به endpoint یک اعتبارسنجی ورودی اضافه کن: اگر طول `pixels` غیر از ۷۸۴ بود یا مقادیر خارج [۰،۱] بود، خطای ۴۲۲ با پیام شفاف برگردان. چرا این کار در پزشکی حیاتی‌تر است؟

<details><summary>پاسخ</summary>

ورودی بدیع = خروجی بی‌معنایی که «به‌ظاهر معتبر» است؛ در پزشکی یک تصویر با مقیاس اشتباه می‌تواند تشخیص را جابه‌جا کند. اعتبارسنجی ورودی، خطای خاموش را به خطای صریح تبدیل می‌کند — اصل ایمنی پایه‌ی هر سیستم بالینی.
</details>

## کویز

```quiz
Q: چرا state_dict را به‌جای کل مدل (pickle) ذخیره می‌کنیم؟
- حجم کمتر فقط
+ معماری در کد سرویس تعریف می‌شود و وزن‌ها مستقل از کدِ آموزش ذخیره/بارگذاری می‌شوند؛ قابل‌حمل‌تر و امن‌تر
- سریع‌تر آموزش می‌دهد
? فقط وزن‌ها = قرارداد استاندارد PyTorch؛ معماری باید با کد همراه باشد.
```

```quiz
Q: کاربرد اصلی TFLite چیست؟
- آموزش سریع‌تر روی سرور
+ استنتاج سبک روی موبایل/EDGE با حجم و تأخیر کم
- انتقال بین فریمورک‌ها
? برای انتقال بین‌فریمورکی ONNX است؛ TFLite مخصوص دستگاه‌های کوچک است.
```

```quiz
Q: PSI چه چیزی را اندازه می‌گیرد و آستانه‌ی عملی آن؟
- دقت مدل روی داده‌ی جدید
+ دورشدن توزیع ورودی از مرجع؛ <0.1 پایدار، 0.1-0.25 بررسی، >0.25 پرچم/بازآموزی
- هزینه‌ی استنتاج
? drift بدون افت دقتِ فوری هم رخ می‌دهد؛ PSI آن را زودتر لو می‌دهد.
```

```quiz
Q: کدام مورد «استقرار» واقعی است؟
- دموی Gradio در Colab
- ذخیره‌ی checkpoint در گوگل‌درایو
+ API با /health و /predict نسخه‌دار، تست‌های خودکار، پایش drift و طرح rollback
? دمو و ذخیره اجزای راه‌اندازی‌اند؛ استقرار = سرویس + پایش + تکرارپذیری.
```

## پرامپت برای ایجنت

```text agent
فصل «استقرار و Capstone» را خوانده‌ام و طرح پروژه‌ی پایانی‌ام آماده است. لطفاً:
۱) انتخاب وظیفه، فرمت‌های صادرات و طراحی API من را نقد کن؛
۲) طرح پایش drift (ویژگی‌ها، آستانه‌ها، پاسخ‌ها) را بسنج؛
۳) بخش «هوش مصنوعی مسئولانه» گزارشم را با چک‌لیست سوگیری/حریم خصوصی/تفسیرپذیری مرور کن؛
۴) Model Card پیش‌نویس‌شده‌ام را با استاندارد بازخورد بده.
```
