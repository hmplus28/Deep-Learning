---
part: بخش سوم — مدرن
summary: بازی جاعل و کارآگاه — Generator و Discriminator، تابع هزینه‌ی تخاصمی، DCGAN در دو فریمورک، ناپایداری و Mode Collapse، ارزیابی با FID و داده‌ی مصنوعی پزشکی؛ همه با آموزش واقعی روی Fashion-MNIST.
time: ۵ تا ۶ ساعت
level: متوسط تا پیشرفته
prereq: فصل ۷ و ۱۴
project: GAN مینیاتوری و ارزیابی با FID
---
# فصل ۱۵: شبکه‌های مولد تخاصمی (GAN)

## این فصل چرا مهم است؟

تا این‌جا مدل‌های ما «تفسیرگر» بودند: از داده یاد می‌گرفتند و درباره‌ی داده‌ی جدید نظر می‌دادند. این فصل مدل‌هایی می‌سازیم که کارشان **ساختن داده‌ی جدید** است — تصویرهای هیچ‌وقت‌دیده‌شده. ایده‌ی GAN (۲۰۱۴، Goodfellow) برای رسیدن به این هدف، هوشمندانه‌ترین ترفند تاریخ یادگیری عمیق است: **دو شبکه را مقابل هم قرار بده تا یکدیگر را قوی کنند.**

شهود کلاسیک: **جاعل و کارآگاه.** جاعل (Generator) اسکناس تقلبی می‌سازد؛ کارآگاه (Discriminator) باید بگوید کدام اصل است و کدام تقلبی. هر بار که کارآگاه تقلبی را می‌گیرد، جاعلِ هوشیار روشش را عوض می‌کند؛ هر بار که جاعل فریبش می‌دهد، کارآگاه دقیق‌تر می‌شود. پس از صدها دورِ این بازی، جاعل به‌قدری خوب شده که کارآگاه (و ما) تمایز را از دست می‌دهند — همان‌جا تولیدِ باورپذیر متولد می‌شود.

> [!SUMMARY] بعد از این فصل می‌توانی
> - بازی minimax دو بازیگر را با فرمول توضیح بدهی و هزینه‌ی هر طرف را بنویسی؛
> - Generator و Discriminator را در PyTorch و Keras بسازی و حلقه‌ی آموزش تخاصمی را درست بچینی؛
> - DCGAN (نسخه‌ی convolutional) را آموزش بدهی و نشانه‌های تعادل را بخوانی؛
> - Mode Collapse و ناپایداری را تشخیص بدهی و پادزهرهای استاندارد را بدانی؛
> - کیفیت تولید را با FID اندازه بگیری و عدد را درست تفسیر کنی؛
> - فرصت‌ها و خطرهای داده‌ی مصنوعی در پزشکی را در تصمیم‌ها لحاظ کنی.

## ۱. ایده‌ی بازی دو نفره

GAN یک **بازی minimax** است، نه یک بهینه‌سازی معمولی. دو تابع داریم:

- **Generator** $G(z)$: نویزِ $z \sim N(0, I)$ را می‌گیرد و «نمونه» می‌دهد.
- **Discriminator** $D(x)$: به هر نمونه امتیاز می‌دهد — «واقعی» یا «جعلی».

و بازی این است:

$$\min_G \max_D \; \mathbb{E}_{x\sim p_{data}}[\log D(x)] + \mathbb{E}_{z\sim p_z}[\log(1 - D(G(z)))]$$

دقت کن جهت‌ها چطور متضادند: $D$ می‌خواهد هر دو جمله را درست بگوید (واقعی→۱، جعلی→۰)؛ $G$ می‌خواهد جمله‌ی دوم به هم بریزد — جعلی‌هایش امتیاز «واقعی» بگیرند. نقطه‌ی تعادل نظری جایی است که $p_g = p_{data}$ و $D$ دیگر کاری نمی‌تواند بکند ($D(x)=\tfrac12$ برای همه). در عمل ما هرگز به این تعادل نظری نمی‌رسیم — و همان oscillationهای واقعی که پایین‌تر می‌بینی، خودش بخشی از آموزش این فصل است.

## ۲. Generator و Discriminator

در عمل هر دو با BCE (فصل ۳!) آموزش می‌بینند، فقط با برچسب‌های متضاد:

- قدم D: یک batch واقعی از داده + یک batch جعلی از $G$؛ هزینه: BCE(واقعی،۱) + BCE(جعلی،۰).
- قدم G: batch جعلی تازه؛ هزینه: BCE(D(جعلی)، **۱**) — یعنی «تلاش کن D بگوید واقعی است».

> [!KEY] دو ظرافت که مدل را زنده نگه می‌دارد
> ۱) در قدمِ D، جعلی‌ها با `.detach()` از گراف G جدا می‌شوند تا گرادیان قدم D به G نریزد. ۲) نرخ یادگیری و بهینه‌ساز هر دو شبکه جدا هستند (قرارداد رایج: Adam با β₁=0.5). این‌ها جزئیات کوچکی نیستند — بدونشان آموزش می‌خوابد یا منفجر می‌شود.

ساده‌ترین نسخه — MLP-GAN — را واقعاً آموزش می‌دهیم تا دینامیک را ببینی:

```python pytorch
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)                       # Xtr داده‌ی Fashion-MNIST (۸۰۰۰ نمونه) در [0,1]
G = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 256), nn.ReLU(),
                  nn.Linear(256, 784), nn.Sigmoid())
D = nn.Sequential(nn.Linear(784, 256), nn.LeakyReLU(0.2), nn.Linear(256, 128), nn.LeakyReLU(0.2), nn.Linear(128, 1))
bce = F.binary_cross_entropy_with_logits
optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
for step in range(2000):
    ix = torch.randint(0, len(Xtr), (128,))
    real = Xtr[ix].reshape(-1, 784)
    z = torch.randn(128, 16)
    fake = G(z).detach()
    # به‌روزرسانی D: واقعی=۱، جعلی=۰
    d_loss = bce(D(real), torch.ones(len(real), 1)) + bce(D(fake), torch.zeros(len(fake), 1))
    optD.zero_grad(); d_loss.backward(); optD.step()
    # به‌روزرسانی G: فریب دادن D (برچسب ۱ برای جعلی‌ها)
    z = torch.randn(128, 16)
    g_loss = bce(D(G(z)), torch.ones(len(real), 1))
    optG.zero_grad(); g_loss.backward(); optG.step()
    if step % 500 == 0:
        print(f"step {step}: D_loss={d_loss.item():.3f}  G_loss={g_loss.item():.3f}")
with torch.no_grad():
    fake = G(torch.randn(64, 16)).reshape(-1, 28, 28)
print("میانگین روشنایی نمونه‌های ساختگی:", round(fake.mean().item(), 3),
      "| واقعی:", round(Xtr[:64].mean().item(), 3))
```

```output
step 0: D_loss=1.373  G_loss=0.785
step 500: D_loss=0.207  G_loss=2.933
step 1000: D_loss=0.573  G_loss=1.719
step 1500: D_loss=0.441  G_loss=2.955
میانگین روشنایی نمونه‌های ساختگی: 0.311 | واقعی: 0.288
```

خواندنِ صادقانه‌ی این اعداد: در step 500 کارآگاه خیلی قوی شده (D=0.۲!) و جاعل ضربه خورده (G=2.۹)؛ بعد دوباره نزدیک هم آمده‌اند — این **oscillation طبیعی بازی تخاصمی** است، نه باگ. و روشنایی میانگینِ نمونه‌های ساختگی به واقعی نزدیک شده — جاعل دارد «آمار کلی» داده را یاد می‌گیرد، هرچند MLP برای جزئیات ظریف تصویر کافی نیست؛ اینجا DCGAN وارد می‌شود.

## ۳. DCGAN

**DCGAN** (۲۰۱۵) نقشه‌ی معماری GAN برای تصویر را استاندارد کرد — همان قوانینی که هنوز هم پایه‌ی طراحی مولدهای تصویری‌اند:

- Generator با **ConvTranspose** (فصل ۱۴!) تصویر را از گلوگاه کوچک «بزرگ» می‌کند؛ Discriminator با Conv با stride بالا کوچک.
- **BatchNorm** در هر دو (به‌جز لایه‌ی خروجی G و ورودی D).
- **LeakyReLU (۰٫۲)** در D و ReLU/Tanh در G.
- بدون لایه‌ی Fully-connected وسطِ مسیر تصویری.

{{img:gan.svg|معماری GAN: Generator از نویز تصویر می‌سازد؛ Discriminator واقعی/جعلی را جدا می‌کند؛ گرادیانِ D مسیر یادگیریِ G را می‌سازد.|d2l}}

نسخه‌ی خودمان روی Fashion-MNIST: نهفته‌ی ۶۴بعدی → ۱۲۸×۷×۷ → دو ConvTranspose تا ۲۸×۲۸:

```python pytorch
torch.manual_seed(1)
class Gen(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(64, 128 * 7 * 7), nn.ReLU())
        self.up = nn.Sequential(nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),   # 7→14
                                nn.ConvTranspose2d(64, 1, 4, stride=2, padding=1), nn.Sigmoid())  # 14→28
    def forward(self, z):
        return self.up(self.proj(z).reshape(-1, 128, 7, 7))
class Disc(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.LeakyReLU(0.2),   # 28→14
                                 nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.LeakyReLU(0.2),  # 14→7
                                 nn.Flatten(), nn.Linear(64 * 7 * 7, 1))
    def forward(self, x):
        return self.net(x)
G2, D2 = Gen(), Disc()
optG2 = torch.optim.Adam(G2.parameters(), lr=2e-4, betas=(0.5, 0.999))
optD2 = torch.optim.Adam(D2.parameters(), lr=3e-4, betas=(0.5, 0.999))
for step in range(2500):
    ix = torch.randint(0, len(Xtr), (128,))
    real = Xtr[ix][:, None]
    z = torch.randn(128, 64)
    fake = G2(z).detach()
    d_loss = bce(D2(real), torch.ones(len(real), 1)) + bce(D2(fake), torch.zeros(len(fake), 1))
    optD2.zero_grad(); d_loss.backward(); optD2.step()
    z = torch.randn(128, 64)
    g_loss = bce(D2(G2(z)), torch.ones(len(real), 1))
    optG2.zero_grad(); g_loss.backward(); optG2.step()
    if step % 300 == 0:
        with torch.no_grad():
            z = torch.randn(128, 64)
            fake = G2(z)
            d_out = torch.sigmoid(D2(fake))
        print(f"step {step}: D_loss={d_loss.item():.3f}  G_loss={g_loss.item():.3f}  "
              f"میانگین امتیاز D برای جعلی‌ها={d_out.mean():.3f}")
```

```output
step 0: D_loss=1.386  G_loss=0.717  میانگین امتیاز D برای جعلی‌ها=0.491
step 300: D_loss=1.956  G_loss=0.709  میانگین امتیاز D برای جعلی‌ها=0.595
step 600: D_loss=1.299  G_loss=0.841  میانگین امتیاز D برای جعلی‌ها=0.450
step 900: D_loss=1.136  G_loss=0.781  میانگین امتیاز D برای جعلی‌ها=0.496
step 1200: D_loss=1.026  G_loss=0.958  میانگین امتیاز D برای جعلی‌ها=0.405
step 1500: D_loss=1.138  G_loss=1.379  میانگین امتیاز D برای جعلی‌ها=0.300
step 1800: D_loss=1.106  G_loss=0.763  میانگین امتیاز D برای جعلی‌ها=0.477
step 2100: D_loss=1.182  G_loss=0.922  میانگین امتیاز D برای جعلی‌ها=0.399
step 2400: D_loss=1.200  G_loss=1.073  میانگین امتیاز D برای جعلی‌ها=0.348
```

ستون «امتیاز D برای جعلی‌ها» را مثل ضربان بخوان: بین ۰٫۳ و ۰٫۶ نوسان می‌کند — گاهی کارآگاه جلو (۰٫۳)، گاهی جاعل جلو (۰٫۶). **هیچ‌کدام به صفر یا یک قفل نمی‌شوند** — این تعادل سالم است؛ اگر امتیاز جعلی‌ها به ۰ می‌چسبید یعنی D برنده‌ی دائمی شده و G یاد نمی‌گیرد (از ویدیوهای دیباگ رایج!).

نسخه‌ی Keras همان معماری با حلقه‌ی آموزش سفارشی:

```python tf
import tensorflow as tf
tf.keras.utils.set_random_seed(0)
Xn = Xtr.numpy()[..., None]                   # (N, 28, 28, 1) در [0,1] — چیدمان Keras
d_model = tf.keras.Sequential([
    tf.keras.layers.Input((28, 28, 1)),
    tf.keras.layers.Conv2D(32, 3, strides=2, padding="same"), tf.keras.layers.LeakyReLU(0.2),
    tf.keras.layers.Conv2D(64, 3, strides=2, padding="same"), tf.keras.layers.LeakyReLU(0.2),
    tf.keras.layers.Flatten(), tf.keras.layers.Dense(1)])
z_in = tf.keras.layers.Input((64,))
h = tf.keras.layers.Dense(7 * 7 * 128, activation="relu")(z_in)
h = tf.keras.layers.Reshape((7, 7, 128))(h)
h = tf.keras.layers.Conv2DTranspose(64, 4, strides=2, padding="same", activation="relu")(h)
h = tf.keras.layers.Conv2DTranspose(1, 4, strides=2, padding="same", activation="sigmoid")(h)
g_model = tf.keras.Model(z_in, h)
bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
optD3 = tf.keras.optimizers.Adam(2e-4, beta_1=0.5); optG3 = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
for step in range(1000):
    ix = tf.random.uniform((128,), 0, len(Xn), dtype=tf.int32)
    real = tf.gather(Xn, ix)
    z = tf.random.normal((128, 64))
    with tf.GradientTape() as t1, tf.GradientTape() as t2:
        fake = g_model(z)
        d_real = d_model(real)
        d_fake = d_model(fake)
        d_loss = bce(tf.ones_like(d_real), d_real) + bce(tf.zeros_like(d_fake), d_fake)
        d_gfake = d_model(g_model(z))
        g_loss = bce(tf.ones_like(d_gfake), d_gfake)
    grads = t1.gradient(d_loss, d_model.trainable_variables)
    optD3.apply_gradients(zip(grads, d_model.trainable_variables))
    grads_g = t2.gradient(g_loss, g_model.trainable_variables)
    optG3.apply_gradients(zip(grads_g, g_model.trainable_variables))
    if step % 250 == 0:
        print(f"step {step}: D_loss={float(d_loss):.3f}  G_loss={float(g_loss):.3f}")
```

```output
step 0: D_loss=1.377  G_loss=0.712
step 250: D_loss=0.914  G_loss=1.160
step 500: D_loss=1.258  G_loss=0.846
step 750: D_loss=1.215  G_loss=0.816
```

دوباره همان ضربان: D و G به نوبت جلو می‌افتند و هیچ‌کدام قفل نمی‌شود. (نسخه‌ی اول این سلول یک باگ ظریف داشت: برچسب‌های جعلی را با شکل «تصویر» می‌ساختیم نه با شکل «logits»؛ نتیجه‌اش این بود که D اصلاً از جعلی‌ها آموزش نمی‌دید و G_loss در چند صد قدم به صفر می‌چسبید — نشانه‌ی فوریِ این باگ دقیقاً همین صفرشدنِ ناگهانیِ G_loss است.)

> [!TIP] الگوی GradientTape در آموزش تخاصمی
> دو Tape مستقل: یکی برای گرادیان D (که به G نریزد)، یکی برای گرادیان G از طریق Dِ تازه‌به‌روزشده. ترتیب مهم است: اول D، بعد G — برعکسش هم کار می‌کند ولی استاندارد همین است. ترتیب آرگومان BCE در Keras برعکس PyTorch است: `loss(y_true, y_pred)` — رایج‌ترین باگ GAN فارسی‌زبان‌ها!

## ۴. مشکلات آموزش

GAN آموزش‌دادنیِ حساس است؛ سه پدیده که حتماً می‌بینی:

- **Mode Collapse**: G همه‌ی ظرفیتش را روی تولید یک یا چند نمونه‌ی «امن» می‌گذارد و تنوع توزیع را گم می‌کند. تشخیص ساده: یک batch ۱۲۸تایی بساز و انحراف معیار بین نمونه‌ها را ببین؛ یا هیستوگرام برچسبِ طبقه‌بندِ واقعیِ روی جعلی‌ها.
- **ناپایداری/عدم همگرایی**: oscillationها (که دیدی) می‌توانند به پروازِ lossها ختم شوند. پادزهرهای استاندارد: نرخ یادگیری کوچک‌تر، β₁=0.5، label smoothing (برچسب واقعی‌ها را ۰٫۹ کن)، یکی‌درمیان آموزش D بیشتر از G، و در نسخه‌های مدرن هزینه‌های جایگزین (Wasserstein / WGAN-GP).
- **D خیلی قوی**: وقتی D جعلی‌ها را همیشه می‌گیرد (امتیاز→۰)، گرادیانِ مفید برای G تمام می‌شود؛ برچسب‌های معکوس (non-saturating loss) همین را رفع می‌کنند.

## ۵. ارزیابی مدل‌های مولد

سخت‌ترین سؤال GAN: «چقدر خوب است؟» چون «درستی» تعریف عددی ساده ندارد (برخلاف accuracy). استاندارد صنعتی: **FID (Fréchet Inception Distance)** — نمونه‌های تولیدی و واقعی را از لایه‌ی InceptionV3 به بردار تبدیل کن، برای هرکدام گاوسی (میانگین + کوواریانس) بگذار و فاصله‌ی Fréchet بین دو گاوسی حساب کن:

$$\text{FID} = \|\mu_r - \mu_g\|^2 + \operatorname{Tr}\!\left(\Sigma_r + \Sigma_g - 2(\Sigma_r\Sigma_g)^{1/2}\right)$$

عدد کوچک‌تر = توزیع تولیدی نزدیک‌تر به واقعی. دو نکته‌ی تفسیری حیاتی: (۱) **همیشه یک خطِ پایه بگیر** — FID دو نیمه‌ی واقعیِ داده با هم، که «کیفیت کامل» نیست بلکه «متنوع‌بودنِ طبیعی» را نشان می‌دهد؛ عدد G بدون این مرجع بی‌معناست. (۲) FID به تعداد نمونه حساس است — مقایسه‌ها را با همان تعداد بگیر. حالا واقعی:

```python
import numpy as np, tensorflow as tf
from scipy import linalg
tf.keras.utils.set_random_seed(0)
inc = tf.keras.applications.InceptionV3(include_top=False, pooling="avg", input_shape=(75, 75, 3))
def to_inc(imgs):                                   # (N,28,28) خاکستری → (N,75,75,3)
    x = np.repeat(imgs.numpy()[..., None], 3, axis=3)      # (N,28,28,3) — چیدمان کانال-آخر
    x = tf.image.resize(x, (75, 75)).numpy()
    return tf.keras.applications.inception_v3.preprocess_input(x * 255.0)
def activations(imgs):
    return inc.predict(to_inc(imgs), batch_size=64, verbose=0)
def fid(a, b):
    m1, s1 = a.mean(0), np.cov(a, rowvar=False)
    m2, s2 = b.mean(0), np.cov(b, rowvar=False)
    diff = m1 - m2
    covmean = linalg.sqrtm(s1 @ s2, disp=False)[0].real
    return float(diff @ diff + np.trace(s1 + s2 - 2 * covmean))
real = X[6000:6256]
with torch.no_grad():
    gen = G2(torch.randn(256, 64)).reshape(-1, 28, 28)
a_real1, a_real2 = activations(real[:128]), activations(real[128:])
a_gen = activations(gen)
print(f"FID(دو نیمه‌ی واقعی) = {fid(a_real1, a_real2):.1f}   ← خط پایه‌ی متنوع‌بودن طبیعی")
print(f"FID(واقعی، ساختگی DCGAN) = {fid(a_real1, a_gen):.1f}   ← هرچه کمتر، بهتر")
```

```output
FID(دو نیمه‌ی واقعی) = 665.0   ← خط پایه‌ی متنوع‌بودن طبیعی
FID(واقعی، ساختگی DCGAN) = 1217.7   ← هرچه کمتر، بهتر
```

تفسیر صادقانه: حتی خط پایه با ۱۲۸+۱۲۸ نمونه عدد بزرگی می‌گیرد — FID در تعداد نمونه‌ی کم اریب مثبت دارد (برای اعداد مقاله‌ای چند ده هزار نمونه لازم است؛ این‌جا هدفِ «روش» است نه «رکورد»). نسبت مهم است: ۱۲۱۷٫۷ یعنی حدود ۱٫۸ برابرِ خط پایه — جاعلِ ۲۵۰۰قدمیِ CPU هنوز از توزیع واقعی دور است؛ مدلی که بهتر آموزش ببیند این نسبت را زیر ۱٫۲ می‌برد. خودِ مقایسه‌ی دو عدد، دقیقاً همان چیزی است که «بدون خط پایه نمی‌فهمی مدل خوب است یا نه» را نشان می‌دهد.

> [!MED] داده‌ی مصنوعی در پزشکی: فرصت‌ها و خطرها
> در فصل ۱۴ (VAE) این موضوع را آغاز کردیم؛ GAN همان سؤال‌ها را با قدرت بیشتر مطرح می‌کند. فرصت‌ها: تکمیل کلاس‌های نادر در تصویربرداری، حفظ حریم خصوصی در اشتراک‌گذاری، شبیه‌سازی آموزشی. خطرها — و این‌جا جدی‌تر می‌شوند: (۱) GAN می‌تواند **نمونه‌های آموزش را تقریباً کپی کند** (memorization)؛ انتشار مدل بدون آزمون حریم خصوصی ممنوع است. (۲) **سوگیری را اغراق می‌کند**: اگر زیرگروهی در داده کم باشد، تولید آن را بدتر می‌کند؛ گزارش‌های تولید-مصنوعی باید تفکیک زیرگروه بدهند. (۳) داده‌ی تولیدی برای **اعتبارسنجی نهایی بالینی جایگزین داده‌ی واقعی نمی‌شود** — فقط مکمل آموزش و prototyping است. (۴) خطر سوءاستفاده: تصاویر ساختگیِ باورپذیر، ابزار جعل است؛ واترمارک و ردیابی تولید، الزام اخلاقی است.

```video
title: What Are GANs? | Generative Adversarial Networks Tutorial
channel: Simplilearn
lang: en
url: https://www.youtube.com/watch?v=MZmNxvLDdV0
embed: https://www.youtube-nocookie.com/embed/MZmNxvLDdV0
desc: مقدمه‌ی تصویری ساختار GAN؛ برای تثبیت بخش ۱ و ۲. اصطلاح‌های موردنیاز: generator, discriminator, minimax.
```

```video
title: یادگیری عمیق: درس ۱۶ — شبکه‌های مولد خصمانه GAN (فارسی)
channel: درس دانشگاهی یادگیری عمیق فارسی
lang: fa
url: https://www.youtube.com/watch?v=A-AT__6oE0Y
desc: تدریس دانشگاهی فارسی GAN؛ مناسب برای مرور بعد از خواندن این فصل.
```

```video
title: شبکه‌های GAN (مولد تخاصمی) — قسمت ۲، مهندس خالویی (فارسی)
channel: آموزش فارسی GAN (آپارات)
lang: fa
url: https://www.aparat.com/v/q1L9V
desc: توضیح فارسی GAN برای تثبیت شهود جاعل/کارآگاه.
```

## ۶. جمع‌بندی

- GAN یک بازی minimax دو بازیگر است؛ تعادل نظری $p_g=p_{data}$ ولی در عمل oscillation است، نه همگرایی ساکن.
- قدم‌های D و G جدا با برچسب متضاد؛ `.detach()` و β₁=0.5 جزئیات حیاتی‌اند.
- DCGAN قوانین معماری مولدهای تصویری را داد؛ ما روی Fashion-MNIST تعادل D بین ۰٫۳-۰٫۶ را دیدیم.
- تشخیص Mode Collapse با بررسی تنوع؛ پادزهرهای ناپایداری از label smoothing تا WGAN-GP.
- ارزیابی با FID + خط پایه‌ی «دو نیمه‌ی واقعی»؛ عدد بدون مرجع و بدون توجه به تنوع بی‌معناست.
- در پزشکی: تولید = مکمل، نه جایگزین؛ memorization و سوگیری باید آزمون شوند.

> [!MISTAKE] اشتباه‌های رایج این فصل
> - برعکس‌کردن ترتیب y_true/y_pred در BCE یکی از فریمورک‌ها (رایج‌ترین باگ!)
> - فراموشی `.detach()` روی جعلی‌های قدم D → گرادیان‌ها قاطی می‌شوند.
> - داوری کیفیت با چشم به‌تنهایی یا با FID بدون خط پایه.
> - آموزش G خیلی بیشتر از D (یا برعکس) — تعادل بازی به هم می‌ریزد.
> - قضاوت درباره‌ی «تنوع» با یک batch کوچک؛ حداقل چند صد نمونه ببین.

:::lab

## تمرین‌ها

**تمرین ۱.** در سلول DCGAN، `.detach()` را از خط `fake = G2(z).detach()` حذف کن. چه چیزی تغییر می‌کند و چرا؟

<details><summary>پاسخ (راهنما)</summary>

گرادیان قدم D از مسیر G هم عبور می‌کند و بعد از optD.step() در قدم بعدی G با گرادیان‌های کهنه/نادرست آپدیت می‌شود؛ رفتار بازی به‌هم می‌ریزد (معمولاً D و G قفل می‌شوند یا lossها پرواز می‌کنند). این جدا‌سازی، مرز «دو بازیگر مستقل» را در محاسبه پیاده می‌کند.
</details>

**تمرین ۲.** label smoothing را اضافه کن: در هزینه‌ی D، برچسب واقعی‌ها را ۰٫۹ کن. امتیاز D برای جعلی‌ها و پایداری oscillation چه تغییری می‌کند؟

<details><summary>پاسخ (راهنما)</summary>

هدفِ «واقعی=۰٫۹» D را کمتر overconfident می‌کند؛ معمولاً oscillationها آرام‌تر و امتیاز جعلی‌ها از قفل‌شدن به ۰ دورتر می‌ماند — یکی از ارزان‌ترین پادزهرهای ناپایداری.
</details>

**تمرین ۳.** Mode Collapse را خودت بساز: نویز ورودی G را کوچک‌تر (مثلاً ۴بعدی) یا نرخ یادگیری D را خیلی بالا ببر و با std بین ۲۵۶ نمونه‌ی تولیدی مقایسه کن. آستانه‌ی چه عددی را «collapse» می‌نامی؟

<details><summary>پاسخ (راهنما)</summary>

با نویز کوچک، تنوع خروجی افت محسوس می‌کند (std بین‌نمونه‌ای کم می‌شود) — عدد دقیق آستانه دامنه‌وابسته است؛ ملاک مقایسه با std داده‌ی واقعی است. گزارش باید نسبتِ std(جعلی)/std(واقعی) را بدهد نه عدد مطلق.
</details>

## کویز

```quiz
Q: هدف هزینه‌ی Generator در GAN چیست؟
- بازسازی دقیق تصاویر واقعی
+ این‌که خروجی‌هایش امتیاز «واقعی» از D بگیرند؛ یعنی BCE(D(G(z))، ۱)
- کمینه‌کردن فاصله‌ی L2 بین تولید و داده
? G از طریق گرادیان D یاد می‌گیرد؛ هدفش فریب کارآگاه است.
```

```quiz
Q: چرا در قدم Discriminator از .detach() استفاده می‌کنیم؟
- برای کاهش مصرف حافظه
+ تا گرادیان قدم D به وزن‌های G عبور نکند؛ دو بازیگر باید مستقل آپدیت شوند
- چون BCE به آن نیاز دارد
? بدون detach، قدم D به‌ناخواسته G را هم می‌سازد/خراب می‌کند.
```

```quiz
Q: Mode Collapse یعنی چه؟
- D دیگر تفاوتی نمی‌بیند
+ G همه‌ی تنوع توزیع را گم کرده و انواع کمی از نمونه را تولید می‌کند
- loss G به صفر می‌رسد و آموزش تمام می‌شود
? تشخیص: بررسی تنوع بین نمونه‌های تولیدی؛ FID به‌تنهایی ممکن است متوجه نشود.
```

```quiz
Q: برای تفسیر درست FID، کدام مقایسه ضروری است؟
- مقایسه با FID مدل‌های SOTA مقاله‌ای
+ خط پایه: FID بین دو نیمه‌ی واقعی داده؛ عدد G بدون این مرجع بی‌معناست
- مقایسه با FID مدلِ تصادفی
? خط پایه «سقف متنوع‌بودن طبیعی» را نشان می‌دهد؛ + حساسیت به تعداد نمونه.
```

## پروژه‌ی فصل

**«GAN مینیاتوری و ارزیابی با FID»**:
1. DCGAN فصل را روی یک کلاس انتخابی Fashion-MNIST آموزش بده (۲-۳ هزار قدم)؛ شبکه‌ی ۴×۴ نمونه‌ی تولیدی را در سه checkpoint ذخیره و مقایسه‌ی چشمی گزارش کن؛
2. منحنی D_loss/G_loss و امتیاز D برای جعلی‌ها را رسم کن و «روایت بازی» را بنویس (کجا کارآگاه جلو بود؟)؛
3. تنوع را بسنج: std بین‌نمونه‌ای و نسبت به std واقعی + هیستوگرام خروجی یک طبقه‌بند واقعی روی جعلی‌ها؛
4. FID در دو checkpoint با خط پایه‌ی دو نیمه‌ی واقعی؛ جدول گزارش؛
5. **بخش پزشکی (اختیاری/فکری)**: با نوشتن آزمونِ ساده‌ی «نزدیک‌ترین همسایه‌ی واقعی»، بررسی کن آیا G نمونه‌های آموزش را کپی می‌کند (memorization) — نتیجه را در گزارش مسئولانه بنویس.

## پرامپت برای ایجنت

```text agent
فصل «GAN» را خوانده‌ام. لطفاً:
۱) حلقه‌ی آموزش تخاصمی من را نقد کن (ترتیب قدم‌ها، detach، نرخ‌ها)؛
۲) یک bug بده: GAN که ترتیب y_true/y_pred را در یکی از فریمورک‌ها عوض کرده تا پیدا کنم؛
۳) برای پروژه‌ی FID، طراحی خط پایه و تفسیر اعدادم را بسنج؛
۴) در گزارش داده‌ی مصنوعی پزشکی، ریسک‌های memorization و سوگیری طرح‌های من را مرور کن.
```
