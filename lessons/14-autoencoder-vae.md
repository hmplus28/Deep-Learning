---
part: بخش سوم — مدرن
summary: یادگیری خودنظارتی بازنمایی — Autoencoder و گلوگاه، نویززدایی، تشخیص ناهنجاری با خطای بازسازی، VAE و ترفند reparameterization، تولید و درون‌یابی؛ همه روی Fashion-MNIST واقعی.
time: ۴ تا ۵ ساعت
level: متوسط
prereq: فصل ۷
project: AE نویززدا و تشخیص ناهنجاری روی Fashion-MNIST
---
# فصل ۱۴: Autoencoder و VAE

## این فصل چرا مهم است؟

تا این‌جا مدل‌های ما «سوپروایز» بودند: برچسب داشتیم. اما میلیاردها تصویر و گزارش در دنیا **بی‌برچسب**‌اند. سؤال این فصل: بدون برچسب، مدل چه می‌تواند یاد بگیرد؟ پاسخ زیبا: اگر مدل را مجبور کنیم داده را **فشرده کند و دوباره بسازد**، برای موفقیت ناچار است ساختارِ داده را یاد بگیرد. این ایده — یادگیری بازنمایی با بازسازی — پایه‌ی Autoencoder است، و نسخه‌ی احتمالی‌اش (VAE) یکی از ستون‌های مدل‌های مولد تا قبل از Diffusion.

فارسی‌اش را ببین: یک دانشجوی نقاشی که فقط باید «چیزی که دیده را با ۳۲ کلمه توصیف کند و نقاش دیگری از روی توصیف، آن را بازکشد». اگر توصیفِ ۳۲ کلمه‌ای خوب نباشد نقاشی بد می‌شود — پس توصیف‌ها ناخواسته «مهم‌ترین ویژگی‌ها» را یاد می‌گیرند. گلوگاه است که آموزش می‌دهد، نه برچسب.

> [!SUMMARY] بعد از این فصل می‌توانی
> - معماری Encoder/Bottleneck/Decoder را بسازی و shapeها را در هر دو فریمورک درست تنظیم کنی؛
> - AE نویززدا بسازی و توضیح بدهی چرا ورودی نویزی/هدفِ تمیز جواب می‌دهد؛
> - تشخیص ناهنجاری با خطای بازسازی را پیاده کنی و آستانه‌گذاری کنی؛
> - VAE را با KL divergence و ترفند reparameterization پیاده کنی؛
> - از فضای نهفته‌ی گاوسی تولید کنی و بین دو تصویر درون‌یابی کنی؛
> - خطرات داده‌ی مصنوعی در پزشکی را در طراحی در نظر بگیری.

## ۱. ایده‌ی Autoencoder

ساختار سه‌بخشی: **Encoder** ورودی را فشرده می‌کند؛ **Bottleneck** (فضای نهفته) بردار کوچکی است که «خلاصه» را نگه می‌دارد؛ **Decoder** از همان خلاصه، ورودی را بازمی‌سازد. هزینه فقط یک چیز است:

$$\mathcal{L} = \|x - \hat{x}\|^2$$

هیچ برچسبی نیست — خود ورودی، هدف خودش است. جادو در **گلوگاه** است: اگر نهفته همان‌قدر بزرگ باشد که ورودی است، مدل «کپی‌کردن» را یاد می‌گیرد (بی‌فایده!). گلوگاه کوچک، مدل را مجبور می‌کند «چه چیزی حذف‌شودنی است و چه چیزی نه» را یاد بگیرد.

{{img:../figures/ae-vae.svg|بالا: خط لوله‌ی Autoencoder با گلوگاه. پایین: در VAE نهفته احتمالی می‌شود (μ, σ) و خوشه‌های پیوسته می‌سازد — نمونه‌گیری از N(0,I) تصویر جدید می‌دهد. (شکل اختصاصی دوره)}}

اول ساده‌ترین نسخه: لایه‌های خطی. این نسخه در واقع رقیب PCA است (شاید همان جواب PCA را هم بدهد — تمرین۱!) و مبنای قیاس را می‌دهد:

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)                       # X داده‌ی Fashion-MNIST (۸۰۰۰ نمونه، ۲۸×۲۸)
enc = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 32))
dec = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 784), nn.Sigmoid())
opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
for ep in range(10):
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i+128]
        xb = Xtr[idx].reshape(-1, 784)
        loss = F.mse_loss(dec(enc(xb)), xb)
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    rec = dec(enc(Xva.reshape(-1, 784))).reshape(-1, 28, 28)
    mse = F.mse_loss(rec, Xva).item()
    var = Xva.var().item()
print(f"MSE بازسازی: {mse:.4f} | واریانس داده: {var:.4f} | نسبت: {mse/var:.3f}")
print("شکل فضای نهفته:", tuple(enc(Xva.reshape(-1, 784)[:1]).shape))
```

```output
MSE بازسازی: 0.0212 | واریانس داده: 0.1244 | نسبت: 0.171
شکل فضای نهفته: (1, 32)
```

تفسیر عدد: داده واریانس ۰٫۱۲۴ دارد و AE در ۳۲ بعد فقط ۱۷٪ آن را از دست می‌دهد — یعنی ۳۲ عددِ نهفته، ~۸۳٪ «اطلاعات پیکسلی» را حمل می‌کنند. حالا نسخه‌ی convolutional که برای تصویر طبیعی‌تر است:

```python pytorch
enc = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
                    nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU())       # (32, 7, 7)
dec = nn.Sequential(nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),   # 7→14
                    nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1), nn.Sigmoid()) # 14→28
opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
for ep in range(8):
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i+128]
        xb = Xtr[idx][:, None]
        loss = F.mse_loss(dec(enc(xb)), xb)
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    xb = Xva[:8][:, None]
    rec = dec(enc(xb))
    print("شکل ورودی:", tuple(xb.shape), "→ نهفته:", tuple(enc(xb).shape), "→ بازسازی:", tuple(rec.shape))
    print(f"MSE بازسازی conv-AE: {F.mse_loss(rec, xb).item():.4f}")
```

```output
شکل ورودی: (8, 1, 28, 28) → نهفته: (8, 32, 7, 7) → بازسازی: (8, 1, 28, 28)
MSE بازسازی conv-AE: 0.0080
```

```python tf
import tensorflow as tf
tf.keras.utils.set_random_seed(0)
enc = tf.keras.Sequential([tf.keras.layers.Input((28, 28, 1)),
    tf.keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu"),
    tf.keras.layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")])   # 7×7×32
dec = tf.keras.Sequential([tf.keras.layers.Input((7, 7, 32)),
    tf.keras.layers.Conv2DTranspose(16, 4, strides=2, padding="same", activation="relu"),  # 7→14
    tf.keras.layers.Conv2DTranspose(1, 4, strides=2, padding="same", activation="sigmoid")])  # 14→28
class AE(tf.keras.Model):
    def __init__(self):
        super().__init__(); self.enc, self.dec = enc, dec
    def call(self, x):
        return self.dec(self.enc(x))
ae = AE()
ae.compile(tf.keras.optimizers.Adam(1e-3), "mse")
ae.fit(Xtr_c, Xtr_c, epochs=8, batch_size=128, verbose=0)
z = enc(Xva_c[:1]); rec = ae.predict(Xva_c[:1], verbose=0)
print("نهفته:", tuple(z.shape), "→ بازسازی:", tuple(rec.shape))
print(f"MSE بازسازی conv-AE (Keras): {float(tf.reduce_mean((rec - Xva_c[:1]) ** 2)):.4f}")
```

```output
نهفته: (1, 7, 7, 32) → بازسازی: (1, 28, 28, 1)
MSE بازسازی conv-AE (Keras): 0.0292
```

shapeها در هر دو فریمورک قرینه‌اند: ۲۸→۷ در encoder و برگشت با ConvTranspose. عدد Keras بالاتر است (۰٫۰۲۹ در برابر ۰٫۰۰۸) — از تفاوت padding و مقداردهی تصادفی؛ عددِ «مرجع» بگیر نه رکورد. درس مهم‌تر: **shape قرینه اما وزن‌ها مستقل** — decoder آینه‌ی encoder نیست؛ یاد می‌گیرد.

> [!KEY] چرا MSE این‌جا بدون «تفسیر پزشکی» کار می‌کند؟
> خطای بازسازی مطلق، متأثر از شدت سیگنال است — در داده‌های پزشکی (تصویر با کنتراست متفاوت، سیگنال با دامنه‌ی متفاوت) همیشه نرمال‌سازی per-sample را قبل از مقایسه انجام بده، همان‌طور که در فصل ۳ گفتیم؛ وگرنه «ناهنجاری» ممکن است فقط «کنتراست متفاوت» باشد.

## ۲. Autoencoder نویززدا

فیلتر مدولاسیون‌دو (فصل ۷) را یادت هست؟ ایده‌ی AE نویززدا همان است اما خودآموخته: به ورودی، نویز اضافه کن؛ **هدف همان تصویر تمیز بماند**:

$$\mathcal{L} = \|x - \text{Dec}(\text{Enc}(x + \epsilon))\|^2$$

مدل نمی‌تواند نویز را «کپی» کند چون در هدف نیست؛ برای بازسازیِ تمیز باید ساختارِ واقعی را یاد بگیرد و نویز را «بعد از یادگیری ساختار» رد کنی:

```python pytorch
noisy = (Xtr[:, None] + 0.2 * torch.randn_like(Xtr[:, None])).clamp(0, 1)
opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
for ep in range(8):
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i+128]
        xb = noisy[idx]
        clean = Xtr[idx][:, None]
        loss = F.mse_loss(dec(enc(xb)), clean)      # ورودی نویزی، هدفِ تمیز
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    xb = (Xva[:8][:, None] + 0.2 * torch.randn_like(Xva[:8][:, None])).clamp(0, 1)
    rec = dec(enc(xb))
    mse_noisy = F.mse_loss(rec, xb).item()          # فاصله از ورودی نویزی
    mse_clean = F.mse_loss(rec, Xva[:8][:, None]).item()   # فاصله از تمیز
print(f"فاصله از ورودی نویزی: {mse_noisy:.4f} | فاصله از تصویر تمیز: {mse_clean:.4f}")
```

```output
فاصله از ورودی نویزی: 0.0254 | فاصله از تصویر تمیز: 0.0130
```

عدد را دو بار بخوان: خروجی مدل از **تصویر تمیز** نزدیک‌تر است تا از ورودیِ نویزی که دیده — یعنی واقعاً نویززدایی کرده، نه این‌که ورودی را بازتاب دهد.

## ۳. تشخیص ناهنجاری با خطای بازسازی

کاربرد صنعتی بزرگ AE (از کنترل کیفیت تا مانیتورینگ ECG): فقط با داده‌ی **عادی** آموزش بده؛ وقتی نمونه‌ی ناهنجار بیاید، مدل آن را «نمی‌شناسد» و بازسازیش بد است — خطا خودش امتیاز ناهنجاری می‌شود. آزمایش: AE را فقط روی صندوق‌ها (کلاس ۵) آموزش می‌دهیم و مانتوها (کلاس ۴) را نادیده می‌گیریم:

```python pytorch
# آموزش فقط روی کفش‌های صندوقی (class 5)؛ آزمون روی صندوقی در برابر مانتو (class 4)
sub = Xtr[ytr == 5]
torch.manual_seed(1)
enc = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
                    nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU())
dec = nn.Sequential(nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
                    nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1), nn.Sigmoid())
opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
for ep in range(12):
    perm = torch.randperm(len(sub))
    for i in range(0, len(sub), 128):
        idx = perm[i:i+128]
        xb = sub[idx][:, None]
        loss = F.mse_loss(dec(enc(xb)), xb)
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    err = ((dec(enc(Xva[:, None])) - Xva[:, None]) ** 2).mean(dim=(1, 2, 3))
inlier = err[yva == 5]; outlier = err[yva == 4]
print(f"خطای بازسازی صندوقی (دیده‌شده):  میانگین={inlier.mean():.4f}")
print(f"خطای بازسازی مانتو (نادیده):    میانگین={outlier.mean():.4f}")
thr = inlier.mean() + 2 * inlier.std()
flag = (outlier > thr).float().mean()
print(f"آستانه (میانگین + ۲σ صندوقی) = {thr:.4f} → {flag:.0%} مانتوها پرچم می‌خورند")
```

```output
خطای بازسازی صندوقی (دیده‌شده):  میانگین=0.0564
خطای بازسازی مانتو (نادیده):    میانگین=0.0914
آستانه (میانگین + ۲σ صندوقی) = 0.0943 → 47% مانتوها پرچم می‌خورند
```

تفسیر صادقانه: میانگین خطا مانتوها را ~۶۲٪ بالاتر نشان می‌دهد — سیگنال واقعی. اما با آستانه‌ی سختِ «میانگین+۲σ» فقط ۴۷٪ مانتوها پرچم می‌خورند: توزیع خطاها هم‌پوشانی دارد. درس‌ها: (۱) آستانه را با دقت/بازیابی (فصل ۶!) روی داده‌ی اعتبارسنجی با ناهنجاریِ معلوم انتخاب کن؛ (۲) AE قدرتمندتر می‌تواند ناهنجاری را هم بازسازی کند (ظرفیت بالا = شناسایی ضعیف‌تر)؛ (۳) برای مانیتورینگ ECG همین الگو روی سیگنال‌های فصل ۹ کار می‌کند.

> [!MED] کاربرد بالینی و دو هشدار
> الگوی «آموزش روی عادی + پرچم خطا» دقیقاً الگوی مانیتورینگ ریتم قلب و کنترل کیفیت تصویربرداری است. دو هشدار جدی: (۱) **دیده‌شدن ناهنجاری در آموزش** — اگر حتی چند نمونه‌ی بیمار در داده‌ی آموزش باشد، مدل آن‌ها را هم «عادی» یاد می‌گیرد و حساسیت می‌ریزد؛ پاکسازی و ممیزی داده حیاتی است. (۲) **پرچم ≠ تشخیص** — خروجی ابزار ناهنجاری، «نیاز به بررسی متخصص» است؛ FP بالاتر از FN به‌مراتب بهتر است (فصل ۶).

## ۴. از AE تا VAE: فضای نهفته‌ی پیوسته

AE کلاسیک یک مشکل «تولیدی» دارد: فضای نهفته‌اش **پارچه‌ای و پر‌حفره** است — بین خوشه‌ی «کفش» و «پیراهن»، نقاط ناشناخته‌ای هست که اگر از decoder بخواهی، خروجی بی‌معنا می‌دهد. پس نمی‌توانی «تصادفاً یک z بکشی و تصویر جدید بسازی».

**VAE (Variational Autoencoder)** راه‌حل می‌دهد: encoder به‌جای یک نقطه، **توزیع گاوسی** خروجی می‌دهد ($\mu, \sigma$ برای هر بعد) و کل فضای نهفته به یک **پریور استاندارد** $N(0, I)$ کشیده می‌شود. هزینه‌ی جدید، واگرایی KL بین توزیعِ یادگرفته‌شده و پریور است:

$$\mathcal{L} = \underbrace{\text{BCE}(x, \hat{x})}_{\text{بازسازی}} + \underbrace{D_{\text{KL}}\big(q(z|x)\,\|\,N(0,I)\big)}_{\text{نظم فضای نهفته}}$$

KL برای دو گاوسی شکل بسته دارد: $D_{\text{KL}} = -\tfrac{1}{2}\sum_j (1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2)$.

اما یک مانع محاسباتی: «نمونه‌گیری از توزیع» مشتق‌پذیر نیست — گرادیان از عمل تصادفی عبور نمی‌کند. **ترفند reparameterization** حلش می‌کند: به‌جای $z \sim N(\mu, \sigma^2)$، بنویس $z = \mu + \sigma \odot \epsilon$ با $\epsilon \sim N(0,1)$ — تصادفی بودن به ورودیِ خارجی منتقل می‌شود و مسیر گرادیان از μ و σ باز می‌ماند.

{{fig:ae-vae|باز خوانی شکل خط لوله: در VAE خوشه‌ها در فضای نهفته پیوسته‌اند و نمونه‌گیری از N(0,I) تصویر جدید می‌دهد.}}

## ۵. ساخت VAE

```python pytorch
d_latent = 16
enc_mu = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, d_latent))
enc_lv = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, d_latent))
dec = nn.Sequential(nn.Linear(d_latent, 256), nn.ReLU(), nn.Linear(256, 784), nn.Sigmoid())
opt = torch.optim.Adam(list(enc_mu.parameters()) + list(enc_lv.parameters()) + list(dec.parameters()), lr=1e-3)
for ep in range(10):
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i+128]
        xb = Xtr[idx].reshape(-1, 784)
        mu, logvar = enc_mu(xb), enc_lv(xb)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()    # ترفند reparameterization
        rec = dec(z)
        bce = F.binary_cross_entropy(rec, xb, reduction="sum") / len(xb)
        kld = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)).mean()
        loss = bce + kld
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    z = torch.randn(8, d_latent)                                # نمونه‌گیری از N(0, I)
    rec = dec(z).reshape(8, 28, 28)
    mu_v = enc_mu(Xva[:4].reshape(-1, 784))
    rec4 = dec(mu_v)                                     # (4, 784)
print("نهفته‌ی گاوسی: نمونه‌ی z از N(0,I) → شکل بازسازی:", tuple(rec.shape))
print(f"BCE بازسازی ۴ نمونه‌ی واقعی: {F.binary_cross_entropy(rec4, Xva[:4].reshape(-1, 784)).item():.4f}")
```

```output
نهفته‌ی گاوسی: نمونه‌ی z از N(0,I) → شکل بازسازی: (8, 28, 28)
BCE بازسازی ۴ نمونه‌ی واقعی: 0.4518
```

```python tf
import tensorflow as tf
tf.keras.utils.set_random_seed(0)
d = 16
Xtr_n = Xtr.numpy().reshape(-1, 784)
inp = tf.keras.layers.Input((784,))
h = tf.keras.layers.Dense(256, activation="relu")(inp)
mu = tf.keras.layers.Dense(d)(h)
lv = tf.keras.layers.Dense(d)(h)
class Samp(tf.keras.layers.Layer):
    def call(self, x):
        m, l = x
        return m + tf.random.normal(tf.shape(m)) * tf.exp(0.5 * l)
z = Samp()([mu, lv])
out = tf.keras.layers.Dense(784, activation="sigmoid")(tf.keras.layers.Dense(256, activation="relu")(z))

class VAELoss(tf.keras.layers.Layer):        # loss داخل مدل (الگوی درست Keras 3)
    def call(self, xs):
        x, rec, m, l = xs
        bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(x, rec) * 784)
        kld = tf.reduce_mean(-0.5 * tf.reduce_mean(1 + l - tf.square(m) - tf.exp(l), axis=1))
        self.add_loss(bce + kld)
        return rec

loss_out = VAELoss()([inp, out, mu, lv])
vae = tf.keras.Model(inp, loss_out)
vae.compile(tf.keras.optimizers.Adam(1e-3))
vae.fit(Xtr_n, epochs=10, batch_size=128, verbose=0)
mu_model = tf.keras.Model(inp, mu)              # استخراج میانگین نهفته
mu_v = mu_model.predict(Xva.numpy().reshape(-1, 784)[:4], verbose=0)
print("VAE Keras: shape mu:", tuple(mu_v.shape), "| نمونه‌گیری z از N(0,I) → خروجی (n,784)")
```

```output
VAE Keras: shape mu: (4, 16) | نمونه‌گیری z از N(0,I) → خروجی (n,784)
```

نکته‌ی مهندسی Keras: در Keras 3 نمی‌توانی تابع loss را روی KerasTensor بیرونِ مدل حساب کنی؛ الگوی استاندارد، لایه‌ای است که `add_loss` را داخل `call` انجام می‌دهد — و برای بازرسیِ μ بعد از آموزش، یک مدل جداگانه با وزن‌های مشترک می‌سازیم. (در PyTorch آزادانه forward خودت را می‌نویسی؛ این تفاوت سبکِ دو فریمورک را نشان می‌دهد.)

در نوت‌بوک، شبکه‌ی ۸ نمونه‌ی تولیدی از N(0,I) را در یک ردیف رسم کن؛ می‌بینی خروجی‌ها «لباس‌مانند»اند ولی تار — مصالحه‌ی کلاسیک VAE: KL فضای نهفته را منظم می‌کند ولی بازسازی را بلور می‌کند. وزن‌دهی KLD (β-VAE) این مصالحه را کنترل می‌کند.

## ۶. تولید و درون‌یابی

حالا دو بازی که با AE کلاسیک ممکن نبود:

**تولید**: هر $z \sim N(0, I)$ را به decoder بده — تصویر جدیدی از «دنیای داده‌ی آموزش» می‌گیری. چون KL کل فضا را به گاوسی استاندارد نزدیک کرده، هیچ حفره‌ی بی‌معنایی نیست.

**درون‌یابی (Interpolation)**: دو تصویر واقعی را بگیر ($z_1$، $z_2$) و مسیر خطی را طی کن: $\hat{x} = \text{Dec}((1-t)z_1 + tz_2)$ برای $t \in [0,1]$ و هر قدم را رسم کن. اگر فضای نهفته خوب ساخته شده باشد، گذار نرم می‌بینی: کفش کم‌کم پیراهن می‌شود — نه پرش ناگهانی. این آزمایش، «پیوسته‌بودن» فضای نهفته را مستقیماً چشمی می‌سنجد و در نوت‌بوک پروژه جای درستی برایش گذاشته‌ایم.

> [!MED] داده‌ی مصنوعی در پزشکی: فرصت و خطر
> VAE/GAN/Diffusion برای «سنتز داده‌ی پزشکی» استفاده‌ی واقعی دارند: تکمیل داده‌ی نادر (حالات کم‌شیوع)، حفظ حریم خصوصی در اشتراک‌گذاری، آموزش دانشجو. اما دو خطر جدی: (۱) **حفظ حریم خصوصی مطلق نیست** — مدل می‌تواند جزئیات نمونه‌های آموزش را «به یاد بیاورد» (membership inference / بازسازی بخشی از داده‌ی واقعی)؛ برای انتشار، ارزیابی حریم خصوصی لازم است نه صرفاً «چون سنتزی است پس امن است». (۲) **سوگیری توزیع** — داده‌ی مصنوعی توزیعِ داده‌ی آموزش را بازتولید می‌کند (حتی اغراقش می‌کند)؛ مدل آموزش‌دیده روی داده‌ی مصنوعی نمی‌تواند تنوع واقعی بیماران را ببیند. قانون عملی: داده‌ی مصنوعی برای «افزایش» و «پروتوتایپ» خوب است؛ جایگزین داده‌ی واقعی در اعتبارسنجی نهایی نیست.

```video
title: Lecture 10.1 — Autoencoders [Introduction to Autoencoder]
channel: Hugo Larochelle (درس دانشگاهی Deep Learning)
lang: en
url: https://www.youtube.com/watch?v=C0MrVovn6s4
embed: https://www.youtube-nocookie.com/embed/C0MrVovn6s4
desc: تدریس کلاسیک و دقیق ایده‌ی AE و پیوندش با PCA؛ برای تثبیت بخش ۱.
```

```video
title: Deep Learning — Lecture 11.4 (Autoencoders: Variational)
channel: Hugo Larochelle (درس دانشگاهی Deep Learning)
lang: en
url: https://www.youtube.com/watch?v=Myz8UPECgdI
embed: https://www.youtube-nocookie.com/embed/Myz8UPECgdI
desc: استدلال ریاضی VAE و ELBO — دیدنش بعد از بخش ۴ این فصل خیلی روان‌تر است.
```

## ۷. جمع‌بندی

- AE = فشرده‌سازی + بازسازی؛ بدون برچسب یاد می‌گیرد چون گلوگاه مجبورش می‌کند ساختار را کشف کند.
- AE نویززدا: ورودی نویزی، هدف تمیز — یادگیری ساختارِ مقاوم به نویز.
- ناهنجاری = خطای بازسازی؛ فقط با داده‌ی عادی آموزش بده و آستانه را با متریک‌های فصل ۶ انتخاب کن.
- VAE نهفته را احتمالی و پیوسته می‌کند: BCE + KL؛ نمونه‌گیری با ترفند reparameterization مشتق‌پذیر می‌شود.
- تولید و درون‌یابی دو آزمایشِ چشمیِ خوبِ فضای نهفته‌اند؛ و داده‌ی مصنوعی پزشکی ابزار است نه جایگزین اعتبارسنجی واقعی.

> [!MISTAKE] اشتباه‌های رایج این فصل
> - گلوگاه بزرگ‌تر از لازم: AE می‌شود کپی‌گر و همه‌ی نقش‌های بازنمایی از بین می‌رود.
> - در ConvTranspose اشتباه شکل (kernel/stride/padding): ۲۸ باز نگیرد؛ با یک نمونه‌ی shape اول چک کن.
> - در VAE فراموشی exp نصف logvar یا فراموشی KL — مدل «AE عادی با نویز» می‌شود.
> - آستانه‌ی ناهنجاری از intuition به‌جای داده؛ هم‌پوشانی توزیع‌ها را با ROC بسنج.
> - فرض «داده‌ی سنتزی = امن برای حریم خصوصی» بدون آزمون بازیابی.

:::lab

## تمرین‌ها

**تمرین ۱.** در AE خطی، چرا نسخه‌ی کاملاً خطی (بدون ReLU) با gلوگاه ۳۲بعدی، فضایی معادل PCA می‌دهد؟ در عمل یک بار ReLUها را حذف کن و MSE را مقایسه کن.

<details><summary>پاسخ (راهنما)</summary>

PCA زیرفضای خطی بهینه برای کمینه‌سازی خطای بازسازی است؛ AE خطی همان بهینه را پیدا می‌کند (تا تبدیل خطی پایه‌ای). در عمل MSE مشابه و شاید کمی بهتر از PCA می‌آید — این هم‌ارزی تاریخی، چرا AE «PCA عمومی‌شده» نامیده می‌شود.
</details>

**تمرین ۲.** در سلول ناهنجاری، آستانه را از «میانگین+۲σ» به صدک ۹۰ام خطاهای صندوقی تغییر بده و درصد پرچم مانتوها را مقایسه کن. کدام معیار برای هدفِ «حساسیت بالا در مانیتورینگ پزشکی» مناسب‌تر است؟

<details><summary>پاسخ (راهنما)</summary>

صدک ۹۰ام آستانه‌ی پایین‌تری می‌دهد و درصد پرچم مانتوها بالاتر می‌رود؛ در مانیتورینگ بالینی که FN گران است (پرش یک آریتمی)، انتخاب نقطه‌ی عملیاتی از منحنی ROC با حساسیت بالا (مثل صدک‌های پایین) منطقی‌تر است — FP را بازبینی انسانی جذب می‌کند.
</details>

**تمرین ۳.** در VAE، ضریب KL را در cost بگذار (`loss = bce + 3 * kld`) و دوباره آموزش بده و نمونه‌گیری کن. خروجی‌ها چه تغییری می‌کنند؟ این همان ایده‌ی چیست؟

<details><summary>پاسخ</summary>

KL قوی‌تر → فضای نهفته منظم‌تر/ساده‌تر → تولید از N(0,I) معنادارتر می‌شود ولی بازسازی تارتر. این تجربه‌ی دستیِ مصالحه‌ی واریانس/منظم‌سازی است که β-VAE آن را سیستماتیک می‌کند (ضریب β بر KL).
</details>

## کویز

```quiz
Q: نقش گلوگاه در Autoencoder چیست؟
- افزایش سرعت GPU با کاهش داده
+ مجبور‌کردن مدل به فشرده‌سازی؛ فقط ساختار مهم داده در بعد کوچک جا می‌شود
- جلوگیری از overfitting با Dropout
? بدون گلوگاه، مدل کپی‌گر می‌شود و بازنمایی معنادار شکل نمی‌گیرد.
```

```quiz
Q: در AE نویززدا هدف چیست؟
- همان ورودیِ نویزی
+ تصویر/سیگنال تمیز؛ مدل باید ساختار واقعی را یاد بگیرد تا نویز را حذف کند
- برچسب دسته‌ی تصویر
? هدفِ تمیز، کپی‌کردن نویز را ناممکن می‌کند.
```

```quiz
Q: ترفند reparameterization چه مشکلی را حل می‌کند؟
- کندی softmax
+ غیرمشتق‌پذیر‌بودن نمونه‌گیری تصادفی؛ تصادفی بودن به ε خارجی منتقل می‌شود
- بزرگ‌بودن واژگان توکن‌ها
? z = μ + σ⊙ε مسیر گرادیان به μ و σ باز می‌گرداند.
```

```quiz
Q: خطای بازسازی بالا برای یک نمونه‌ی جدید در AE آموزش‌دیده روی داده‌ی عادی یعنی چه؟
- حتماً مدل خراب است
+ نشانه‌ی ناهنجاری: نمونه خارج از توزیعِ «عادی»ی است که مدل یاد گرفته
- حتماً نرخ یادگیری اشتباه بوده
? مبنای تشخیص ناهنجاری بدون برچسب است.
```

## پروژه‌ی فصل

**«AE نویززدا و تشخیص ناهنجاری روی Fashion-MNIST»**:
1. conv-AE فصل را روی یک کلاس انتخابی آموزش بده؛ خطای بازسازی همه‌ی کلاس‌های نادیده را بگیر و **ROC ناهنجاری** را رسم کن (AUC گزارش کن)؛
2. آستانه را در دو نقطه‌ی ROC (حساسیت ۹۰٪ و دقت ۹۰٪) بگذار و FP/FN را جدول کن؛
3. AE نویززدای همان معماری را بساز و در نوت‌بوک ردیفِ «نویزی → بازسازی» را رسم و مقایسه‌ی چشمی گزارش کن؛
4. **درمان ECG** (اختیاری، داده‌ی فصل ۹): همین الگو را روی سیگنال سینوسی/ECG مصنوع‌ات ببر و بیات‌کوبی‌های QRS را به‌عنوان ناهنجاری پرچم بزن؛
5. گزارش با یادداشت «محدودیت‌ها»: هم‌پوشانی توزیع خطاها و ریسک دیده‌شدن ناهنجاری در آموزش.

## پرامپت برای ایجنت

```text agent
فصل «Autoencoder و VAE» را خوانده‌ام. لطفاً:
۱) طراحی آزمایش ناهنجاری من (کلاس‌ها، آستانه، متریک) را نقد کن؛
۲) یک bug بده: VAE که KL یا exp نصف logvar را جا انداخته تا دیباگش کنم؛
۳) برای پروژه‌ی ECG، طرح پاکسازی داده و انتخاب آستانه را با من مرور کن؛
۴) در گزارش حریم خصوصی داده‌ی سنتزی، نقاط ضعف استدلال من را نشان بده.
```
