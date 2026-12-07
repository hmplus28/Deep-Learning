---
part: بخش اول — هسته‌ی یادگیری عمیق
summary: چطور آموزش را سریع‌تر، پایدارتر و بهتر کنیم؟ از SGD تا Adam، زمان‌بندی نرخ یادگیری، مقداردهی اولیه‌ی وزن‌ها و انتخاب تابع هزینه — همه با آزمایش.
time: ۴ تا ۵ ساعت
level: متوسط
prereq: فصل ۱ تا ۳
project: مسابقه‌ی بهینه‌سازها روی Fashion-MNIST
---
# فصل ۴: بهینه‌سازی — SGD، Momentum، Adam و نرخ یادگیری

## این فصل چرا مهم است؟

در فصل ۱ دیدی که گرادیان کاهشی «جهت درست» را نشان می‌دهد. اما در عمل سه سؤال هست: **چقدر** در آن جهت برویم؟ آیا همیشه **مستقیم** برویم؟ و **از کجا** شروع کنیم؟ پاسخ این سؤال‌ها تفاوت یک مدلی که در ۵ دقیقه یاد می‌گیرد با مدلی است که هیچ‌وقت یاد نمی‌گیرد.

> [!SUMMARY] بعد از این فصل می‌توانی
> - تفاوت Batch، Mini-batch و Stochastic Gradient Descent را توضیح بدهی؛
> - Momentum و Adam را شهودی بفهمی و بدانی کِی کدام را انتخاب کنی؛
> - نرخ یادگیری و زمان‌بندی آن (scheduler) را درست تنظیم کنی؛
> - بدانی چرا مقداردهی اولیه‌ی وزن‌ها مهم است (Xavier و He)؛
> - تابع هزینه‌ی مناسب هر مسئله را انتخاب کنی.

## ۱. گرادیان کاهشی؛ سه نسخه

> [!DEF] تعریف
> **Batch GD**: گرادیان را روی کل داده حساب کن (دقیق ولی کند). **SGD** (Stochastic): فقط روی یک نمونه (سریع ولی پرنوسان). **Mini-batch SGD**: روی دسته‌ای کوچک (مثلاً ۱۲۸ نمونه) — تعادل دقت و سرعت؛ همان چیزی که در عمل استفاده می‌شود و معمولاً اسمش را هم «SGD» می‌گذارند.

> [!EXAMPLE] نظرسنجی
> برای فهمیدن نظر یک شهر، می‌توانی از همه‌ی شهروندان بپرسی (Batch؛ گران)، از یک نفر (SGD؛ نامطمئن) یا از ۱۲۸ نفر تصادفی (Mini-batch؛ ارزان و تقریباً دقیق). نوسانِ کم نظرسنجی حتی کمک می‌کند مدل در «دره‌های بد» گیر نکند.

قاعده‌ی به‌روزرسانی ساده:

$$\theta_{t+1}=\theta_t-\eta\,g_t,\qquad g_t=\nabla_\theta L(\theta_t)\ \text{(روی یک mini-batch)}$$

## ۲. نرخ یادگیری: مهم‌ترین هایپرپارامتر

اگر فقط یک عدد را بخواهی تنظیم کنی، همین است. در فصل ۱ با ویجت آن را دیدی؛ دوباره یادآوری:

| وضعیت | علامت در منحنی loss | کار |
|---|---|---|
| نرخ خیلی کوچک | loss خیلی آرام کم می‌شود | افزایش (×۳ تا ×۱۰) |
| نرخ مناسب | کاهش روان | — |
| نرخ بزرگ | loss نوسان می‌کند یا `nan` | کاهش |

> [!TIP] قاعده‌ی تجربی
> برای Adam معمولاً `1e-3` شروع خوبی است؛ برای SGD+Momentum حدود `0.01` تا `0.1`؛ برای fine-tuning مدل پیش‌آموزش‌دیده معمولاً `1e-5` تا `5e-5`.

## ۳. Momentum: توپی که غلت می‌خورد

### مشکل SGD ساده

در یک دره‌ی باریک (در یک جهت خیلی تند و در جهت دیگر ملایم) SGD **زیگزاگ** می‌زند: قدم‌ها بین دیواره‌ها می‌پرند و به‌سختی در راستای دره جلو می‌روند.

> [!DEF] تعریف: Momentum
> به‌جای استفاده‌ی مستقیم از گرادیان فعلی، یک «سرعت» نگه می‌داریم که میانگین نمایی گرادیان‌های گذشته است. جهت‌هایی که پیوسته یکی‌اند تقویت می‌شوند و نوسان‌ها همدیگر را خنثی می‌کنند.

$$v_{t}=\beta v_{t-1}+g_t,\qquad \theta_{t+1}=\theta_t-\eta\,v_t$$

$\beta$ (معمولاً ۰٫۹) مشخص می‌کند چقدر از گذشته به یاد بماند.

> [!EXAMPLE] توپ در دره
> یک توپ سنگین از سراشیبی غلت می‌خورد؛ جهت کلی را حفظ می‌کند و با ناهمواری‌های کوچک منحرف نمی‌شود. Momentum همین رفتار را به SGD می‌دهد.

## ۴. Adam: هر وزن، نرخ یادگیری مخصوص خودش

### چرا؟

بعضی وزن‌ها گرادیان بزرگ و بعضی گرادیان ریز دارند. اگر همه با یک نرخ حرکت کنند، یا بعضی منفجر می‌شوند یا بعضی تکان نمی‌خورند. **Adam** دو چیز را نگه می‌دارد: میانگین گرادیان‌ها (مثل Momentum) و میانگین **مربع** گرادیان‌ها (اندازه‌ی «معمول» گرادیان هر وزن)، و قدم را بر آن تقسیم می‌کند:

$$m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,\quad s_t=\beta_2 s_{t-1}+(1-\beta_2)g_t^2,\quad \theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat s_t}+\epsilon}$$

$\hat m,\hat s$ نسخه‌های تصحیح‌شده‌ی اولیه‌اند. مقدارهای پیش‌فرض: $\beta_1=0.9,\ \beta_2=0.999,\ \epsilon=10^{-8}$.

نتیجه: وزن‌های با گرادیان کوچک قدم نسبتاً بزرگ‌تر و وزن‌های با گرادیان بزرگ قدم محتاط‌تری می‌گیرند.

خودت مسابقه بده: نرخ‌ها را عوض کن و رفتار سه بهینه‌ساز را در دره‌ی باریک ببین.

```widget optimizers
```

| بهینه‌ساز | نقطه‌ی قوت | کجا استفاده می‌شود |
|---|---|---|
| SGD + Momentum | تعمیم‌پذیری عالی، ساده | CNNهای بزرگ (ResNet)، تنظیم دقیق نرخ |
| **Adam** | سریع، کم‌دردسر، پیش‌فرض عالی | Transformer، پروژه‌های اولیه، بیشتر کارها |
| **AdamW** | Adam با weight decay درست | مدل‌های زبانی و fine-tuning |

> [!INFO] Adam یا AdamW؟
> در Adam کلاسیک، weight decay به loss اضافه می‌شود و با تطبیق نرخ هر وزن قاطی می‌شود. AdamW آن را جدا و درست اعمال می‌کند؛ امروز انتخاب پیش‌فرض بیشتر پروژه‌هاست.

## ۵. مسابقه‌ی واقعی روی Fashion-MNIST

حالا همان مدل کوچک را با بهینه‌سازهای مختلف آموزش می‌دهیم (۸٬۰۰۰ نمونه‌ی آموزش و ۲٬۰۰۰ اعتبارسنجی تا سریع باشد).

```python pytorch
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import datasets
device = "cuda" if torch.cuda.is_available() else "cpu"

ds = datasets.FashionMNIST("data", train=True, download=True)
X = ds.data[:10000].float().div(255).unsqueeze(1); y = ds.targets[:10000]
Xtr, ytr, Xva, yva = X[:8000], y[:8000], X[8000:], y[8000:]

def make_model():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)

def run(make_opt, epochs=5, bs=128, seed=0, make_sched=None):
    torch.manual_seed(seed)
    model = make_model(); opt = make_opt(model.parameters())
    sched = make_sched(opt, epochs * ((len(Xtr) + bs - 1) // bs)) if make_sched else None
    hist = []
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(Xtr[idx].to(device)), ytr[idx].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            if sched: sched.step()
        model.eval()
        with torch.no_grad():
            hist.append((model(Xva.to(device)).argmax(1).cpu() == yva).float().mean().item())
    return hist

results = {
    "SGD lr=0.01":        run(lambda p: torch.optim.SGD(p, lr=0.01)),
    "SGD+Momentum 0.9":   run(lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9)),
    "Adam lr=1e-3":       run(lambda p: torch.optim.Adam(p, lr=1e-3)),
    "AdamW lr=1e-3":      run(lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=1e-2)),
}
for k, v in results.items():
    print(f"{k:20s}", " ".join(f"{a:.3f}" for a in v))
```

```python tf
import numpy as np, tensorflow as tf
(x, y), _ = tf.keras.datasets.fashion_mnist.load_data()
X = (x[:10000] / 255.0).astype("float32"); Y = y[:10000]
Xtr, ytr, Xva, yva = X[:8000], Y[:8000], X[8000:], Y[8000:]

def make_model():
    return tf.keras.Sequential([tf.keras.layers.Input((28, 28)), tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"), tf.keras.layers.Dense(10)])

def run(optimizer, epochs=5, bs=128, seed=0):
    tf.keras.utils.set_random_seed(seed)
    m = make_model()
    m.compile(optimizer, tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    h = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=bs, verbose=0)
    return h.history["val_accuracy"]

results = {
    "SGD lr=0.01":        run(tf.keras.optimizers.SGD(0.01)),
    "SGD+Momentum 0.9":   run(tf.keras.optimizers.SGD(0.01, momentum=0.9)),
    "Adam lr=1e-3":       run(tf.keras.optimizers.Adam(1e-3)),
    "AdamW lr=1e-3":      run(tf.keras.optimizers.AdamW(1e-3, weight_decay=1e-2)),
}
for k, v in results.items():
    print(f"{k:20s}", " ".join(f"{a:.3f}" for a in v))
```

```output
SGD lr=0.01          0.500 0.595 0.637 0.662 0.662     ← کند
SGD+Momentum 0.9     0.654 0.742 0.779 0.793 0.789
Adam lr=1e-3         0.736 0.790 0.813 0.817 0.816     ← سریع‌ترین شروع
AdamW lr=1e-3        0.735 0.789 0.816 0.818 0.815
```

(اعداد دقیق با اجرای تو کمی فرق می‌کنند؛ الگو مهم است.)

> [!KEY] نتیجه‌ی آزمایش
> با همان معماری و همان داده، فقط با عوض‌کردن بهینه‌ساز، سرعت یادگیری چند برابر شد. به همین دلیل Adam برای شروع پروژه انتخاب پیش‌فرض است.

## ۶. زمان‌بندی نرخ یادگیری (Learning Rate Schedule)

### چرا نرخ ثابت کافی نیست؟

اول آموزش قدم‌های بزرگ لازم است تا سریع پیشروی کنیم؛ آخر آموزش باید ریز و محتاط شویم تا در ته دره «بنشینیم». مثل پارک‌کردن ماشین: اول با سرعت می‌رانی، آخرش آهسته.

{{fig:lr-schedules|چند الگوی رایج کاهش نرخ یادگیری. Warmup در Transformerها مهم است.}}

- **Step decay**: هر چند epoch نرخ را نصف کن.
- **Cosine**: کاهش نرم مثل نیم‌موج کسینوس — انتخاب محبوب.
- **Warmup**: چند صد iteration اول نرخ را از صفر بالا ببر (جلوگیری از ناپایداری اول کار، مخصوصاً با Adam و Transformer).
- **OneCycle**: بالا رفتن و سپس پایین آمدن نرخ؛ آموزش بسیار سریع.

```python pytorch
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
p = torch.nn.Parameter(torch.zeros(1))
opt = torch.optim.SGD([p], lr=0.1); sch = CosineAnnealingLR(opt, T_max=100); lrs = []
for _ in range(100):
    lrs.append(opt.param_groups[0]["lr"]); opt.step(); sch.step()
print([round(v, 3) for v in lrs[::20]])

# استفاده در آموزش (scheduler را بعد از هر iteration بزن):
r = run(lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9),
        make_sched=lambda o, steps: OneCycleLR(o, max_lr=0.1, total_steps=steps))
print("OneCycle:", " ".join(f"{a:.3f}" for a in r))
```

```python tf
sched = tf.keras.optimizers.schedules.CosineDecay(initial_learning_rate=0.1, decay_steps=100)
print([round(float(sched(i)), 3) for i in range(0, 100, 20)])

opt = tf.keras.optimizers.SGD(tf.keras.optimizers.schedules.CosineDecay(0.1, 5 * 63), momentum=0.9)
print("Cosine:", " ".join(f"{a:.3f}" for a in run(opt)))
# یا با callback: tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2)
```

```output
[0.1, 0.09, 0.065, 0.035, 0.01]
```

## ۷. مقداردهی اولیه‌ی وزن‌ها

### مشکل

اگر وزن‌ها را همه صفر بگذاری، همه‌ی نورون‌های یک لایه دقیقاً یک کار می‌کنند و هیچ‌وقت متفاوت نمی‌شوند (symmetry). اگر خیلی کوچک بگذاری، سیگنال لایه‌به‌لایه محو می‌شود؛ اگر خیلی بزرگ، منفجر می‌شود.

> [!KEY] قاعده
> واریانس خروجی هر لایه باید تقریباً برابر واریانس ورودی‌اش بماند. **Xavier/Glorot** برای tanh و sigmoid: $\mathrm{std}=\sqrt{1/n_{in}}$. **He/Kaiming** برای ReLU: $\mathrm{std}=\sqrt{2/n_{in}}$. (PyTorch و Keras به‌صورت پیش‌فرض مقدار مناسبی می‌گذارند، ولی باید بدانی چرا.)

ببین در یک شبکه‌ی ۲۰لایه‌ی عمیق، انحراف معیار خروجی با روش‌های مختلف چه می‌شود:

```python
import numpy as np

def deep_forward(std_fn, act, depth=20, width=256, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(512, width))
    for _ in range(depth):
        W = rng.normal(0, std_fn(width), (width, width))
        x = act(x @ W)
    return float(x.std())

tanh, relu = np.tanh, lambda z: np.maximum(0, z)
for name, fn in [("خیلی کوچک 0.01", lambda n: 0.01), ("خیلی بزرگ 1.0", lambda n: 1.0),
                 ("Xavier", lambda n: np.sqrt(1 / n)), ("He", lambda n: np.sqrt(2 / n))]:
    print(f"{name:16s} tanh: {deep_forward(fn, tanh):.4f}   relu: {deep_forward(fn, relu):.4g}")
```

```output
خیلی کوچک 0.01   tanh: 0.0000   relu: 1.24e-19
خیلی بزرگ 1.0    tanh: 0.9742   relu: 1.24e+21
Xavier           tanh: 0.1543   relu: 0.001026
He               tanh: 0.5521   relu: 1.05
```

با ReLU فقط He سیگنال را سالم نگه داشته (حدود ۱)؛ با tanh، Xavier و He هر دو سیگنال را زنده نگه می‌دارند ولی «خیلی کوچک» صفر و «خیلی بزرگ» اشباع می‌شود.

```python pytorch
layer = nn.Linear(256, 256)
nn.init.kaiming_normal_(layer.weight, nonlinearity="relu"); nn.init.zeros_(layer.bias)
```

```python tf
layer = tf.keras.layers.Dense(256, activation="relu", kernel_initializer="he_normal", bias_initializer="zeros")
```

## ۸. بریدن گرادیان (Gradient Clipping)

گاهی (مخصوصاً در RNN) گرادیان ناگهان خیلی بزرگ می‌شود (exploding gradient) و یک قدم همه‌چیز را خراب می‌کند. راه‌حل: اگر اندازه‌ی گرادیان از حدی بیشتر شد، آن را مقیاس کن.

```python pytorch
# بین backward و step:
# loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0); opt.step()
m = make_model()
F.cross_entropy(m(Xtr[:64].to(device)), ytr[:64].to(device)).backward()
print("norm قبل:", torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=0.1).item())
```

```python tf
opt = tf.keras.optimizers.Adam(1e-3, clipnorm=1.0)   # برای هر وزن؛ یا global_clipnorm=1.0 برای کل مدل
```

## ۹. تابع هزینه (Loss) مناسب

| مسئله | Loss | PyTorch | Keras |
|---|---|---|---|
| رگرسیون (قیمت، قد، فشارخون) | MSE یا MAE | `nn.MSELoss` / `nn.L1Loss` | `"mse"` / `"mae"` |
| رگرسیون با داده‌ی پرت | Huber (ترکیب) | `nn.SmoothL1Loss` / `nn.HuberLoss` | `tf.keras.losses.Huber()` |
| دسته‌بندی دودویی | Binary Cross-Entropy | `nn.BCEWithLogitsLoss` | `BinaryCrossentropy(from_logits=True)` |
| دسته‌بندی چندکلاسه | Cross-Entropy | `nn.CrossEntropyLoss` | `SparseCategoricalCrossentropy(from_logits=True)` |

> [!MED] مثال پزشکی
> پیش‌بینی «سن بیولوژیکی از روی عکس رادیوگرافی» یک رگرسیون است. اگر چند بیمار با ثبت اشتباه سن (داده‌ی پرت) داشته باشی، MSE تحت تأثیر آن‌ها زیاد منحرف می‌شود؛ Huber مقاوم‌تر است.

> [!MISTAKE] اشتباه‌های رایج این فصل
> - استفاده از نرخ یادگیری یکسان برای همه‌ی مدل‌ها بدون آزمایش.
> - مقایسه‌ی بهینه‌سازها با **یک** seed؛ نتیجه‌ی تصادفی را به‌جای ویژگی بهینه‌ساز می‌گیری. چند seed اجرا کن.
> - فراموشی `scheduler.step()` (یا قراردادن آن در جای اشتباه: per-iteration یا per-epoch).
> - `sigmoid`/`softmax` را قبل از `BCEWithLogitsLoss`/`CrossEntropyLoss` زدن.

> [!SUMMARY] جمع‌بندی فصل
> - Mini-batch SGD استاندارد است؛ Momentum زیگزاگ را کم می‌کند؛ Adam قدم هر وزن را تطبیق می‌دهد.
> - نرخ یادگیری مهم‌ترین هایپرپارامتر است؛ با warmup و cosine بهتر می‌شود.
> - مقداردهی اولیه: He برای ReLU، Xavier برای tanh/sigmoid.
> - Gradient clipping جلوی انفجار گرادیان را می‌گیرد.
> - Loss را مطابق نوع مسئله انتخاب کن و از نسخه‌های «with logits» استفاده کن.

:::lab

## تمرین‌ها

**تمرین ۱.** در ویجت «مسابقه‌ی بهینه‌سازها» نرخ SGD را ۰٫۵۵ کن. چرا زیگزاگ شدید می‌شود؟ (راهنما: انحنای جهت عمودی $=4$ است؛ شرط پایداری $\eta<2/4=0.5$.)

<details><summary>پاسخ</summary>

در جهت عمودی $L=2y^2$ و گرادیان $4y$ است؛ هر قدم $y\leftarrow y(1-4\eta)$. اگر $\eta>0.5$ آنگاه $|1-4\eta|>1$ و $y$ در هر قدم بزرگ‌تر می‌شود (واگرایی). نزدیک ۰٫۵ هم قدم‌ها علامت عوض می‌کنند و زیگزاگ می‌شود.
</details>

**تمرین ۲.** در کد مسابقه، `epochs` را ۱۵ کن و `SGD+Momentum` را با نرخ‌های `0.001`، `0.01` و `0.1` اجرا کن. کدام بهتر است؟ چه الگویی در نرخ بزرگ می‌بینی؟

<details><summary>پاسخ (راهنما)</summary>

۰٫۰۰۱ خیلی کند است، ۰٫۰۱ معمولاً خوب است، ۰٫۱ ممکن است نوسان کند یا کمی بدتر شود. مقدار دقیق به seed بستگی دارد؛ بهتر است میانگین چند seed بگیری.
</details>

**تمرین ۳.** تابع `deep_forward` را برای عمق ۵۰ و فعال‌سازی `leaky relu` اجرا کن. آیا He هنوز پایدار است؟

<details><summary>پاسخ</summary>

در عمل بله، چون He برای خانواده‌ی ReLU طراحی شده است. برای leaky ReLU با شیب $a$ مقدار دقیق $\sqrt{2/((1+a^2)n)}$ است؛ اگر $a$ کوچک باشد تفاوتش ناچیز است.
</details>

## کویز

```quiz
Q: Momentum در یک دره‌ی باریک چه کمکی می‌کند؟
+ نوسان‌های عمودی را خنثی و حرکت در راستای دره را تقویت می‌کند
- نرخ یادگیری را به صفر می‌رساند
- داده‌ها را تصادفی می‌کند
? میانگین‌گیری از گرادیان‌های قبلی، مؤلفه‌های متناوب را حذف و مؤلفه‌ی هم‌جهت را تقویت می‌کند.
```

```quiz
Q: برای شبکه‌ای با فعال‌سازی ReLU کدام مقداردهی اولیه مناسب‌تر است؟
- همه‌ی وزن‌ها صفر
- نرمال با انحراف معیار ۱
+ He (Kaiming)
? He واریانس سیگنال را در لایه‌های ReLU حفظ می‌کند.
```

```quiz
Q: چرا در شروع آموزش Transformer از warmup استفاده می‌کنیم؟
- چون GPU باید گرم شود
+ چون در اول کار آمار Adam هنوز قابل‌اعتماد نیست و قدم بزرگ می‌تواند آموزش را ناپایدار کند
- چون loss در اول کار صفر است
? افزایش تدریجی نرخ یادگیری از ناپایداری اولیه جلوگیری می‌کند.
```

```quiz
Q: برای دسته‌بندی دودویی (بیمار/سالم) با خروجی logit بدون sigmoid کدام loss درست است؟
- MSELoss
- CrossEntropyLoss با خروجی تک‌نورونی
+ BCEWithLogitsLoss
? این loss سیگموید و cross-entropy دودویی را به‌صورت پایدار ترکیب می‌کند.
```

## پروژه‌ی فصل

**«مسابقه‌ی بهینه‌سازها»**: روی کل Fashion-MNIST (نه فقط ۱۰ هزار نمونه) چهار بهینه‌ساز را هر کدام با ۳ نرخ یادگیری و ۳ seed اجرا کن.
1. جدولی از میانگین و انحراف معیار دقت اعتبارسنجی بساز؛
2. نمودار «val accuracy بر حسب epoch» برای بهترین تنظیم هر بهینه‌ساز بکش؛
3. با Cosine یا OneCycle دقت بهترین مدل را بهتر کن؛
4. در یک پاراگراف توضیح بده در پروژه‌ی بعدی خودت چه بهینه‌ساز و چه نرخی را انتخاب می‌کنی و چرا.

## پرامپت برای ایجنت

```text agent
فصل «بهینه‌سازی» را خوانده‌ام. لطفاً:
۱) Momentum و Adam را با یک مثال عددی دستی (۳ قدم، یک وزن) برایم محاسبه کن و بخواه قدم چهارم را خودم حساب کنم؛
۲) ۸ سؤال مفهومی درباره‌ی نرخ یادگیری، scheduler و مقداردهی اولیه بپرس؛
۳) یک آموزش خراب (loss نوسانی یا nan) نشانم بده تا علتش را حدس بزنم (نرخ، clipping، init، یا softmax تکراری)؛
۴) در پروژه‌ی «مسابقه‌ی بهینه‌سازها» طراحی آزمایشم را نقد کن.
```
