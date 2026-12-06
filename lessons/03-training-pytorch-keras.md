# فصل ۳: آموزش مدل با PyTorch و Keras (حلقه‌ی آموزش حرفه‌ای)

> [!INFO] مشخصات فصل
> ⏱ ۵ تا ۶ ساعت · پیش‌نیاز: فصل ۱ و ۲ · پروژه: «طبقه‌بندی لباس‌ها با Fashion-MNIST»

## اهداف

- ساختار استاندارد یک پروژه‌ی یادگیری عمیق را بشناسیم: داده ← مدل ← loss ← optimizer ← حلقه‌ی آموزش ← ارزیابی.
- `nn.Module`, `Dataset`, `DataLoader` در PyTorch و `Sequential`, Functional API, `tf.data` در Keras.
- حلقه‌ی آموزش دستی و `model.fit`؛ ذخیره/بارگذاری مدل.
- مفاهیم epoch، batch، iteration، mini-batch.

## ۱. Mini-batch و چرخه‌ی آموزش

محاسبه‌ی گرادیان روی کل داده (Batch GD) کند و حافظه‌بر است؛ فقط روی یک نمونه (SGD) پرنوسان است. **Mini-batch** تعادل است (معمولاً ۳۲ تا ۵۱۲).

- **Epoch**: یک گذر کامل روی داده‌ی آموزش.
- **Batch size**: تعداد نمونه در هر به‌روزرسانی.
- **Iteration**: یک به‌روزرسانی (یک batch). اگر ۶۰٬۰۰۰ نمونه و batch=۶۴ باشد، هر epoch ≈ ۹۳۸ iteration دارد.

حلقه‌ی هر iteration (۵ مرحله‌ی مقدس):

```text
1. forward:   pred = model(x)
2. loss:      L = criterion(pred, y)
3. zero grad: optimizer.zero_grad()
4. backward:  L.backward()
5. update:    optimizer.step()
```

> [!EXAMPLE] تشبیه
> آموزش مدل مثل تمرین پرتاب بسکتبال است: توپ می‌اندازی (forward)، می‌بینی چقدر خطا داشتی (loss)، می‌فهمی دستت را چطور تغییر دهی (backward)، اصلاح می‌کنی (step). هر batch چند پرتاب پشت‌سرهم است.

## ۲. داده: Dataset و DataLoader / tf.data

```python pytorch
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
tfm = transforms.ToTensor()          # uint8 [0,255] → float32 [0,1]، شکل (1,28,28)
full = datasets.FashionMNIST("data", train=True, download=True, transform=tfm)
test = datasets.FashionMNIST("data", train=False, download=True, transform=tfm)
train, val = random_split(full, [54000, 6000], generator=torch.Generator().manual_seed(0))

train_dl = DataLoader(train, batch_size=128, shuffle=True)
val_dl   = DataLoader(val,   batch_size=256)
test_dl  = DataLoader(test,  batch_size=256)

xb, yb = next(iter(train_dl))
print(xb.shape, yb.shape, xb.dtype, yb.dtype)   # (128,1,28,28) (128,) float32 int64
classes = full.classes; print(classes)
```

```python tf
import tensorflow as tf
(x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.fashion_mnist.load_data()
x_tr = (x_tr / 255.0).astype("float32")[..., None]     # (N,28,28,1)
x_te = (x_te / 255.0).astype("float32")[..., None]
x_tr, x_val, y_tr, y_val = x_tr[:54000], x_tr[54000:], y_tr[:54000], y_tr[54000:]

train_ds = tf.data.Dataset.from_tensor_slices((x_tr, y_tr)).shuffle(10_000).batch(128).prefetch(tf.data.AUTOTUNE)
val_ds   = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(256)
test_ds  = tf.data.Dataset.from_tensor_slices((x_te, y_te)).batch(256)
print(next(iter(train_ds))[0].shape)
classes = ["T-shirt","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]
```

> [!WARN] مراقب باش
> - `shuffle=True` فقط برای train. برای val/test **هرگز** shuffle نکن (مهم نیست ولی بی‌فایده است).
> - نرمال‌سازی داده (تقسیم بر ۲۵۵ یا کم‌کردن میانگین) تقریباً همیشه آموزش را سریع‌تر و پایدارتر می‌کند.
> - برچسب برای CrossEntropy در PyTorch باید `int64` باشد، نه float.

## ۳. تعریف مدل

### PyTorch: `nn.Module`

هر مدل یک کلاس است: لایه‌ها در `__init__` و جریان داده در `forward`.

```python pytorch
class MLP(nn.Module):
    def __init__(self, hidden=256, n_classes=10, p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                      # (B,1,28,28) → (B,784)
            nn.Linear(28*28, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, n_classes),      # logits
        )
    def forward(self, x):
        return self.net(x)

model = MLP().to(device)
print(model)
print("params:", sum(p.numel() for p in model.parameters()))
```

### Keras: سه روش

```python tf
# ۱) Sequential: ساده‌ترین
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation="relu"), tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(256, activation="relu"), tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10),                       # logits
])

# ۲) Functional: برای شاخه‌ها و چندورودی (مثل ResNet)
inp = tf.keras.Input((28, 28, 1))
h = tf.keras.layers.Flatten()(inp)
h = tf.keras.layers.Dense(256, activation="relu")(h)
out = tf.keras.layers.Dense(10)(h)
model_f = tf.keras.Model(inp, out)

# ۳) Subclassing: کنترل کامل مثل nn.Module
class MLP(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.f = tf.keras.layers.Flatten()
        self.d1 = tf.keras.layers.Dense(256, activation="relu")
        self.drop = tf.keras.layers.Dropout(0.2)
        self.out = tf.keras.layers.Dense(10)
    def call(self, x, training=False):
        return self.out(self.drop(self.d1(self.f(x)), training=training))

model.summary()
```

## ۴. آموزش

### PyTorch: حلقه‌ی دستی کامل

```python pytorch
criterion = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

def run_epoch(dl, train=True):
    model.train(train)                       # فعال/غیرفعال کردن Dropout و BN
    total_loss = correct = n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item() * len(xb)
            correct += (logits.argmax(1) == yb).sum().item(); n += len(xb)
    return total_loss / n, correct / n

history = {"tr_loss": [], "va_loss": [], "tr_acc": [], "va_acc": []}
for epoch in range(1, 6):
    tl, ta = run_epoch(train_dl, True)
    vl, va = run_epoch(val_dl, False)
    for k, v in zip(history, (tl, vl, ta, va)): history[k].append(v)
    print(f"epoch {epoch}: train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f}")
```

> [!KEY] model.train() و model.eval()
> `Dropout` و `BatchNorm` در آموزش و ارزیابی رفتار متفاوت دارند. فراموشی `model.eval()` هنگام ارزیابی یکی از رایج‌ترین باگ‌های بی‌صدا است (نتایج پرنوسان و غلط).

### Keras: `compile` + `fit`

```python tf
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
hist = model.fit(train_ds, validation_data=val_ds, epochs=5)
history = hist.history
```

### Keras: حلقه‌ی سفارشی با GradientTape (معادل PyTorch)

```python tf
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
opt = tf.keras.optimizers.Adam(1e-3)
m2 = tf.keras.models.clone_model(model)

@tf.function                                     # کامپایل به گراف برای سرعت
def train_step(x, y):
    with tf.GradientTape() as tape:
        logits = m2(x, training=True)
        loss = loss_fn(y, logits)
    grads = tape.gradient(loss, m2.trainable_variables)
    opt.apply_gradients(zip(grads, m2.trainable_variables))
    return loss

for x, y in train_ds.take(200):
    l = train_step(x, y)
print("custom loop loss:", float(l))
```

## ۵. ارزیابی و پیش‌بینی

```python pytorch
test_loss, test_acc = run_epoch(test_dl, False)
print(f"test acc: {test_acc:.4f}")

import matplotlib.pyplot as plt
model.eval()
x, y = next(iter(test_dl)); x = x[:8]
with torch.no_grad():
    pred = model(x.to(device)).softmax(1)
fig, ax = plt.subplots(1, 8, figsize=(16, 2.4))
for i in range(8):
    ax[i].imshow(x[i, 0], cmap="gray"); ax[i].axis("off")
    ax[i].set_title(f"{classes[pred[i].argmax()]}\n{pred[i].max():.2f}", fontsize=8)
plt.show()
```

```python tf
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"test acc: {test_acc:.4f}")

import matplotlib.pyplot as plt, numpy as np
pred = tf.nn.softmax(model.predict(x_te[:8], verbose=0)).numpy()
fig, ax = plt.subplots(1, 8, figsize=(16, 2.4))
for i in range(8):
    ax[i].imshow(x_te[i, ..., 0], cmap="gray"); ax[i].axis("off")
    ax[i].set_title(f"{classes[pred[i].argmax()]}\n{pred[i].max():.2f}", fontsize=8)
plt.show()
```

### رسم منحنی یادگیری

```python
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
keys = list(history.keys())
tr_l = history.get("tr_loss", history.get("loss")); va_l = history.get("va_loss", history.get("val_loss"))
tr_a = history.get("tr_acc", history.get("accuracy")); va_a = history.get("va_acc", history.get("val_accuracy"))
ax[0].plot(tr_l, label="train"); ax[0].plot(va_l, label="val"); ax[0].set_title("loss"); ax[0].legend()
ax[1].plot(tr_a, label="train"); ax[1].plot(va_a, label="val"); ax[1].set_title("accuracy"); ax[1].legend()
plt.show()
```

> [!TIP] چطور منحنی را بخوانیم
> - هر دو loss پایین می‌آیند و نزدیک‌اند ← سالم.
> - train پایین، val بالا می‌رود ← overfitting (فصل ۶).
> - هر دو بالا و ثابت ← underfitting یا lr نامناسب.
> - loss ناگهان `nan` ← lr بزرگ یا مشکل عددی.

## ۶. ذخیره و بارگذاری

```python pytorch
torch.save(model.state_dict(), "fmnist_mlp.pt")          # فقط وزن‌ها (توصیه‌شده)
m = MLP().to(device); m.load_state_dict(torch.load("fmnist_mlp.pt", map_location=device)); m.eval()
```

```python tf
model.save("fmnist_mlp.keras")                            # معماری + وزن + optimizer
m = tf.keras.models.load_model("fmnist_mlp.keras")
```

## ۷. تمرین‌ها

**تمرین ۱.** تعداد پارامترهای MLP بالا را دستی حساب کن و با خروجی چاپ‌شده مقایسه کن.

<details><summary>پاسخ</summary>

لایه‌ی ۱: $784\times256+256=200{,}960$؛ لایه‌ی ۲: $256\times256+256=65{,}792$؛ خروجی: $256\times10+10=2{,}570$. جمع $=269{,}322$.
</details>

**تمرین ۲.** `model.eval()` را عمداً در `run_epoch` حذف کن (همیشه train mode). اثر روی val چیست؟

<details><summary>پاسخ</summary>

Dropout هنگام ارزیابی هم فعال می‌ماند؛ خروجی تصادفی و دقت معمولاً کمی پایین‌تر و ناپایدار می‌شود. با BatchNorm اثر بدتر است چون آمار batch به‌جای آمار ذخیره‌شده استفاده می‌شود.
</details>

**تمرین ۳.** معماری را عوض کن: ۳ لایه‌ی مخفی با ۵۱۲ نورون. چقدر دقت می‌گیرد؟ آیا overfit می‌کند؟ منحنی را بکش.

<details><summary>پاسخ (راهنما)</summary>

معمولاً val acc حدود ۸۸–۹۰٪ می‌شود. اگر train acc به ۹۵٪+ برسد و val ثابت بماند، overfit است؛ راه‌حل: Dropout بیشتر، weight decay یا early stopping.
</details>

**تمرین ۴.** یک **early stopping** دستی در حلقه‌ی PyTorch بنویس: اگر val loss در ۳ epoch متوالی بهتر نشد، متوقف شو و بهترین وزن را برگردان.

```python exercise
best, wait, patience = float("inf"), 0, 3
best_state = None
# TODO: داخل حلقه‌ی epoch پیاده‌سازی کن
```

<details><summary>پاسخ</summary>

```python pytorch
import copy
best, wait, patience, best_state = float("inf"), 0, 3, None
for epoch in range(50):
    tl, ta = run_epoch(train_dl, True)
    vl, va = run_epoch(val_dl, False)
    if vl < best - 1e-4:
        best, wait, best_state = vl, 0, copy.deepcopy(model.state_dict())
    else:
        wait += 1
        if wait >= patience: break
model.load_state_dict(best_state)
```
(در Keras: `tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)`)
</details>

## ۸. کویز

```quiz
Q: اگر ۶۰٬۰۰۰ نمونه و batch_size=۱۰۰ داریم، یک epoch چند iteration دارد؟
- 60
+ 600
- 6000
? ۶۰٬۰۰۰ ÷ ۱۰۰ = ۶۰۰ به‌روزرسانی در هر epoch.
```

```quiz
Q: کدام مرحله در حلقه‌ی PyTorch گرادیان‌ها را محاسبه می‌کند؟
- optimizer.step()
- optimizer.zero_grad()
+ loss.backward()
? step فقط وزن‌ها را با گرادیان‌های موجود به‌روز می‌کند.
```

```quiz
Q: در Keras برای مدلی که خروجی لایه‌ی آخرش بدون softmax است چه باید گذاشت؟
+ SparseCategoricalCrossentropy(from_logits=True)
- SparseCategoricalCrossentropy(from_logits=False)
- MeanSquaredError
? وگرنه loss اشتباه محاسبه می‌شود.
```

## ۹. پروژه‌ی فصل

**«فروشگاه لباس هوشمند»**: روی Fashion-MNIST به دقت **≥ ۹۰٪** روی test برس (با MLP). الزامات:
1. هر دو پیاده‌سازی (PyTorch دستی و Keras `fit`)؛
2. نمودار منحنی‌های یادگیری؛
3. ماتریس درهم‌ریختگی (confusion matrix) و تحلیل اینکه کدام دو کلاس بیشتر اشتباه گرفته می‌شوند (حدس: Shirt و T-shirt)؛
4. ذخیره‌ی بهترین مدل و تابعی که یک تصویر آپلودشده را پیش‌بینی کند.

## ۱۰. پرامپت برای ایجنت

```text agent
فصل «آموزش با PyTorch و Keras» را خوانده‌ام. لطفاً:
۱) از من بخواه حلقه‌ی آموزش PyTorch را از حافظه بنویسی و اشتباهاتم را بگیر؛
۲) ۵ باگ رایج (فراموشی eval، لیبل float، shuffle روی val، device mismatch، softmax دوباره) را در کدهایی نشانم بده تا پیدا کنم؛
۳) در پروژه‌ی «فروشگاه لباس هوشمند» نقش code reviewer باش و برای رسیدن به ۹۲٪ پیشنهاد بده؛
۴) ۱۰ سؤال از Dataset/DataLoader/tf.data بپرس.
```
