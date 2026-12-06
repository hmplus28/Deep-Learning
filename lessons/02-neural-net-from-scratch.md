---
part: بخش اول — هسته‌ی یادگیری عمیق
summary: نورون، لایه و backpropagation را از داخل می‌بینی: اول با تصویر و آزمایش تعاملی، بعد با ساختن یک شبکه‌ی کامل فقط با NumPy و در آخر مقایسه با PyTorch و Keras.
time: ۵ تا ۶ ساعت
level: مقدماتی تا متوسط
prereq: فصل ۱
project: شبکه‌ی NumPy برای مسئله‌ی مارپیچ
---
# فصل ۲: شبکه‌ی عصبی از صفر (نورون، فعال‌سازی، Backpropagation)

## این فصل چرا مهم است؟

اگر یک بار ساختن شبکه را از داخل ببینی، دیگر `nn.Linear` و `Dense` برایت جعبه‌ی سیاه نیستند. وقتی مدل خوب یاد نمی‌گیرد، می‌فهمی مشکل از کجاست: داده؟ نرخ یادگیری؟ فعال‌سازی؟ در این فصل «موتور» یادگیری عمیق را قدم‌به‌قدم باز می‌کنیم.

> [!SUMMARY] بعد از این فصل می‌توانی
> - توضیح بدهی نورون و لایه چه می‌کنند و چرا فعال‌سازی غیرخطی لازم است؛
> - softmax و cross-entropy را بفهمی و بدانی چرا loss دسته‌بندی است؛
> - backpropagation را روی ماتریس‌ها استخراج و پیاده‌سازی کنی؛
> - درستی گرادیان‌هایت را با gradient check بسنجی؛
> - شبکه‌ی خودت را با PyTorch و Keras مقایسه کنی.

## ۱. نورون مصنوعی

> [!DEF] تعریف: نورون مصنوعی
> یک واحد محاسباتی ساده: ورودی‌ها را در **وزن‌ها** ضرب می‌کند، با هم جمع می‌کند، یک **بایاس** اضافه می‌کند و نتیجه را از یک **تابع فعال‌سازی** رد می‌کند.

{{img:neuron.svg|الهام زیستی: نورون واقعی ورودی را از دندریت‌ها می‌گیرد و خروجی را از آکسون می‌فرستد. نورون مصنوعی نسخه‌ی بسیار ساده‌شده‌ی همین ایده است.|d2l}}

{{fig:neuron|یک نورون: ورودی‌ها × وزن‌ها، جمع، افزودن بایاس، سپس عبور از تابع فعال‌سازی.}}

$$a = f\!\left(\sum_i w_i x_i + b\right) = f(\mathbf{w}^\top\mathbf{x}+b)$$

- $x_i$ ورودی‌ها، $w_i$ وزن‌ها (اهمیت هر ورودی)، $b$ بایاس (تمایل پایه)، $f$ تابع فعال‌سازی و $a$ خروجی.

> [!EXAMPLE] نورون «بروم بیرون؟»
> ورودی‌ها: هوا خوب است؟ دوستم می‌آید؟ تمرین دارم؟ وزن هر عامل نشان می‌دهد چقدر در تصمیم تأثیر دارد (تمرین داشتن وزن منفی دارد). بایاس «تمایل پایه‌ی من به بیرون رفتن» است. اگر مجموع از یک آستانه بیشتر شد، نورون «فعال» می‌شود.

> [!MED] مثال پزشکی
> فرض کن یک نورون ساده، «ریسک دیابت» را از روی قند خون، BMI و میزان ورزش برآورد می‌کند. وزن قند مثبت است (قند بالاتر ← ریسک بیشتر) و وزن ورزش منفی. خودت وزن‌ها را عوض کن و رفتار نورون را ببین (فقط آموزشی؛ مدل واقعی پزشکی با داده‌ی واقعی و اعتبارسنجی بالینی ساخته می‌شود):

```widget neuron
```

### از نورون تا لایه و شبکه

یک **لایه** مجموعه‌ای از نورون‌هاست که همه به یک ورودی نگاه می‌کنند. به‌جای حلقه روی نورون‌ها، همه را با یک ضرب ماتریسی حساب می‌کنیم:

$$Z = XW + \mathbf{b}$$

$X$ ماتریس ورودی با شکل $(N, d_{in})$ برای $N$ نمونه، $W$ وزن‌ها با شکل $(d_{in}, d_{out})$ و $Z$ خروجی لایه با شکل $(N, d_{out})$ است.

{{fig:mlp|یک شبکه‌ی MLP: لایه‌ی ورودی، دو لایه‌ی مخفی و خروجی. هر خط یک وزن قابل یادگیری است.}}

> [!KEY] عمق چه می‌کند؟
> لایه‌های اول ویژگی‌های ساده می‌سازند و لایه‌های بعدی با ترکیب آن‌ها ویژگی‌های پیچیده‌تر (مثلاً در عکس: لبه ← بافت ← عضو ← بیماری).

{{fig:dl-hierarchy|یادگیری بازنمایی: هر لایه از خروجی لایه‌ی قبل مفهوم انتزاعی‌تری می‌سازد.}}

## ۲. چرا تابع فعال‌سازی لازم است؟

> [!MISTAKE] بدون فعال‌سازی، عمق بی‌فایده است
> اگر بین لایه‌ها هیچ فعال‌سازی نباشد، دو لایه‌ی پشت‌سرهم $W_2(W_1x)=(W_2W_1)x$ فقط **یک لایه‌ی خطی** است. هزار لایه‌ی خطی = یک لایه‌ی خطی! فقط غیرخطی بودن به شبکه اجازه می‌دهد منحنی و مرز پیچیده بسازد.

{{fig:activations|فعال‌سازی‌های رایج. ReLU پیش‌فرض لایه‌های مخفی است و Sigmoid برای خروجی دودویی.}}

| فعال‌سازی | فرمول | کجا استفاده می‌شود |
|---|---|---|
| **ReLU** | $\max(0,z)$ | پیش‌فرض لایه‌های مخفی؛ ساده و سریع |
| Sigmoid | $\frac{1}{1+e^{-z}}$ | خروجی دودویی (احتمال بین ۰ و ۱) |
| Tanh | $\tanh z$ | خروجی بین −۱ و ۱؛ RNNهای قدیمی |
| GELU | $z\,\Phi(z)$ | Transformerها |
| Softmax | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ | خروجی چندکلاسه |

> [!INFO] قضیه‌ی تقریب جهانی
> یک شبکه با یک لایه‌ی مخفی «به‌اندازه‌ی کافی پهن» و فعال‌سازی غیرخطی می‌تواند هر تابع پیوسته‌ای را تقریب بزند. اما شبکه‌ی **عمیق** همان کار را با پارامتر کمتر و تعمیم بهتر انجام می‌دهد؛ برای همین «عمیق» می‌سازیم.

## ۳. Softmax و Cross-Entropy

### مشکل: خروجی خام شبکه احتمال نیست

آخرین لایه‌ی یک دسته‌بند، برای هر کلاس یک عدد خام به نام **logit** می‌دهد (می‌تواند منفی یا بزرگ باشد). ما احتمال می‌خواهیم: اعداد مثبت که جمعشان ۱ شود. **Softmax** این کار را می‌کند:

$$p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}$$

بعد باید بسنجیم مدل چقدر بد بوده. **Cross-Entropy** می‌گوید: «چقدر احتمال به کلاس درست داده‌ای؟»

$$L=-\log p_{y}$$

اگر احتمال کلاس درست ۱ باشد $L=0$؛ اگر نزدیک ۰ باشد $L\to\infty$ (جریمه‌ی سنگین برای اطمینان غلط).

> [!MED] مثال پزشکی
> مدلی عکس قفسه‌سینه را به سه دسته‌ی «سالم / ذات‌الریه / سایر» می‌دهد. خروجی softmax مثل «۷۰٪ سالم، ۲۵٪ ذات‌الریه، ۵٪ سایر» **اعتماد مدل** است، نه تشخیص قطعی. تصمیم نهایی همیشه با پزشک است.

{{img:softmaxreg.svg|یک لایه‌ی خروجی با سه کلاس: هر o یک logit است که با softmax به احتمال تبدیل می‌شود.|d2l}}

با لغزنده‌ها logit‌ها را عوض کن و تغییر احتمال‌ها و loss را ببین:

```widget softmax
```

> [!WARN] پایداری عددی
> $e^{1000}$ سرریز می‌کند. قبل از exp بیشینه را کم کن: $e^{z_i-\max z}$. جواب یکسان است ولی عدد کوچک می‌ماند. در PyTorch/TF همه‌ی توابع loss نسخه‌ی پایدار دارند.

> [!KEY] گرادیان زیبا
> برای softmax + cross-entropy گرادیان نسبت به logit‌ها فقط $\;p-\text{onehot}(y)\;$ است: «احتمالی که دادی منهای آنچه باید می‌دادی».

## ۴. Backpropagation به‌صورت قدم‌به‌قدم

در فصل ۱ دیدی که backward با chain rule گرادیان را از loss به عقب پخش می‌کند. حالا برای شبکه‌ی دولایه:

$Z_1=XW_1+b_1,\; A_1=\text{ReLU}(Z_1),\; Z_2=A_1W_2+b_2,\; P=\text{softmax}(Z_2),\; L=\frac1N\sum -\log P_{y}$

از آخر به اول:

1. $\frac{\partial L}{\partial Z_2}=\frac{1}{N}(P-Y)$ ($Y$: one-hot برچسب‌ها)
2. $\frac{\partial L}{\partial W_2}=A_1^\top\,\frac{\partial L}{\partial Z_2}$ ، $\frac{\partial L}{\partial b_2}=\sum_{n}\frac{\partial L}{\partial Z_2}$
3. $\frac{\partial L}{\partial A_1}=\frac{\partial L}{\partial Z_2}W_2^\top$
4. $\frac{\partial L}{\partial Z_1}=\frac{\partial L}{\partial A_1}\odot\mathbb{1}[Z_1>0]$ (مشتق ReLU: ۱ اگر مثبت، ۰ اگر منفی)
5. $\frac{\partial L}{\partial W_1}=X^\top\frac{\partial L}{\partial Z_1}$ ، $\frac{\partial L}{\partial b_1}=\sum_n \frac{\partial L}{\partial Z_1}$

> [!TIP] قانون شکل‌ها (بهترین ابزار دیباگ)
> گرادیان هر پارامتر **باید هم‌شکل خود پارامتر** باشد. اگر $W_1$ شکل $(d,h)$ دارد، $\partial L/\partial W_1$ هم $(d,h)$ است. اگر شکل‌ها جور درنیامد، حتماً جایی ترانهاده (transpose) اشتباه است.

حالا برای دیدن همین مسیر روی اعداد واقعی، ویجت فصل ۱ را دوباره امتحان کن:

```widget backprop
```

## ۵. ساخت شبکه با NumPy: مسئله‌ی مارپیچ

داده‌ی سه شاخه‌ی مارپیچی که با خط جدا نمی‌شوند؛ مثال عالی برای دیدن نیاز به غیرخطی بودن.

```python
import numpy as np
import matplotlib.pyplot as plt

def make_spiral(n=100, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n * k, 2)); y = np.zeros(n * k, dtype=int)
    for c in range(k):
        ix = range(n * c, n * (c + 1))
        r = np.linspace(0.0, 1, n)
        t = np.linspace(c * 4, (c + 1) * 4, n) + rng.normal(0, 0.2, n)
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = c
    return X, y

X, y = make_spiral()
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="brg", s=15); plt.title("Spiral data"); plt.show()
```

```output
(نمودار سه شاخه‌ی مارپیچی با رنگ‌های متفاوت)
```

مدل را بساز. هر متد را بخوان: `forward` پیش‌بینی می‌سازد، `backward` گرادیان‌ها را طبق همان ۵ مرحله‌ی بالا حساب می‌کند و `step` وزن‌ها را به‌روز می‌کند.

```python
class MLP:
    def __init__(self, d_in, d_hidden, d_out, seed=0):
        rng = np.random.default_rng(seed)
        # مقداردهی He برای ReLU: std = sqrt(2/fan_in)
        self.W1 = rng.normal(0, np.sqrt(2 / d_in), (d_in, d_hidden)); self.b1 = np.zeros(d_hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / d_hidden), (d_hidden, d_out)); self.b2 = np.zeros(d_out)

    def forward(self, X):
        self.X = X
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = np.maximum(0, self.Z1)
        self.Z2 = self.A1 @ self.W2 + self.b2
        e = np.exp(self.Z2 - self.Z2.max(axis=1, keepdims=True))   # پایدار
        self.P = e / e.sum(axis=1, keepdims=True)
        return self.P

    def loss(self, y):
        N = len(y)
        return -np.log(self.P[np.arange(N), y] + 1e-12).mean()

    def backward(self, y):
        N = len(y)
        dZ2 = self.P.copy(); dZ2[np.arange(N), y] -= 1; dZ2 /= N   # (P - Y)/N
        self.dW2 = self.A1.T @ dZ2;  self.db2 = dZ2.sum(axis=0)
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (self.Z1 > 0)
        self.dW1 = self.X.T @ dZ1;  self.db1 = dZ1.sum(axis=0)

    def step(self, lr):
        for p, g in [("W1","dW1"),("b1","db1"),("W2","dW2"),("b2","db2")]:
            setattr(self, p, getattr(self, p) - lr * getattr(self, g))

net = MLP(2, 64, 3)
for epoch in range(2001):
    net.forward(X); L = net.loss(y); net.backward(y); net.step(lr=1.0)
    if epoch % 400 == 0:
        acc = (net.P.argmax(1) == y).mean()
        print(f"epoch {epoch:4d}  loss {L:.4f}  acc {acc:.3f}")
```

```output
epoch    0  loss 1.0849  acc 0.307
epoch  400  loss 0.0870  acc 0.990
epoch 2000  loss 0.0351  acc 0.993
```

دقت از ۳۰٪ (حدس تصادفی) به ۹۹٪ رسید. مرز تصمیم را ببین:

```python
def plot_boundary(net, X, y):
    xx, yy = np.meshgrid(np.linspace(-1.2, 1.2, 300), np.linspace(-1.2, 1.2, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = net.forward(grid).argmax(1).reshape(xx.shape)
    plt.contourf(xx, yy, zz, cmap="brg", alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap="brg", s=15, edgecolor="k", linewidths=0.3)
    plt.title("Decision boundary"); plt.show()

plot_boundary(net, X, y)
```

> [!EXAMPLE] تجربه کن
> `d_hidden` را ۲، ۸ و ۶۴ بگذار. با ۲ نورون شبکه نمی‌تواند مارپیچ را بپیچد (Underfitting)؛ با ۶۴ مرز نرم و دقیق می‌شود. اینجا ظرفیت مدل را حس می‌کنی.

## ۶. گرادیان‌چک: از کجا بفهمیم backprop درست است؟

> [!DEF] تعریف: Gradient Check
> مشتق را به دو روش حساب می‌کنیم: (۱) تحلیلی (backprop) و (۲) عددی: $\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}{2\epsilon}$. اگر تقریباً برابر بودند، backprop درست است.

```python
def grad_check(net, X, y, eps=1e-5):
    net.forward(X); net.loss(y); net.backward(y)
    i, j = 1, 5
    old = net.W1[i, j]
    net.W1[i, j] = old + eps; net.forward(X); lp = net.loss(y)
    net.W1[i, j] = old - eps; net.forward(X); lm = net.loss(y)
    net.W1[i, j] = old
    num = (lp - lm) / (2 * eps)
    net.forward(X); net.loss(y); net.backward(y)
    print("numeric:", num, " analytic:", net.dW1[i, j])

grad_check(MLP(2, 16, 3), X, y)
```

```output
numeric: 0.004053737623355147  analytic: 0.004053737620092458
```

> [!TIP] عادت حرفه‌ای
> هر وقت لایه یا loss سفارشی نوشتی، قبل از آموزش یک gradient check بزن. باگ‌های backward بی‌صدا هستند: مدل آموزش می‌بیند ولی بد.

## ۷. همان شبکه با PyTorch و Keras

بعد از اینکه backprop را فهمیدی، فریمورک همه‌ی آن را برایت انجام می‌دهد. توجه کن: `loss.backward()` همان چیزی است که تو دستی نوشتی.

```python pytorch
import torch, torch.nn as nn, torch.nn.functional as F
Xt = torch.tensor(X, dtype=torch.float32); yt = torch.tensor(y)

model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.SGD(model.parameters(), lr=1.0)

for epoch in range(2001):
    logits = model(Xt)
    loss = F.cross_entropy(logits, yt)     # softmax + CE پایدار
    opt.zero_grad(); loss.backward(); opt.step()
    if epoch % 400 == 0:
        print(epoch, round(loss.item(), 4), (logits.argmax(1) == yt).float().mean().item())
```

```python tf
import tensorflow as tf
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(2,)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(3),               # logits
])
model.compile(optimizer=tf.keras.optimizers.SGD(1.0),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
hist = model.fit(X.astype("float32"), y, epochs=300, batch_size=len(X), verbose=0)
print(hist.history["loss"][-1], hist.history["accuracy"][-1])
```

> [!MISTAKE] softmax را دو بار نزن
> در PyTorch، `cross_entropy` **logit خام** می‌گیرد و خودش softmax پایدار را می‌زند. اگر قبلش softmax بزنی، دو بار softmax گرفته‌ای و آموزش خراب می‌شود. در Keras هم یا `from_logits=True` یا softmax در لایه‌ی آخر؛ نه هر دو.

> [!SUMMARY] جمع‌بندی فصل
> - نورون: جمع وزنی + بایاس + فعال‌سازی؛ لایه: ضرب ماتریسی $XW+b$.
> - بدون غیرخطی بودن، شبکه‌ی عمیق معادل یک لایه‌ی خطی است. ReLU پیش‌فرض است.
> - softmax logit را به احتمال تبدیل می‌کند و cross-entropy $-\log p_y$ را جریمه می‌کند؛ گرادیانش $p-y$ است.
> - backprop = chain rule از خروجی به ورودی؛ گرادیان هر پارامتر هم‌شکل خودش است.
> - gradient check درستی backward را می‌سنجد.

:::lab

## تمرین‌ها

**تمرین ۱.** مشتق sigmoid را بنویس: $\sigma'(z)=\sigma(z)(1-\sigma(z))$. چرا در شبکه‌ی عمیق باعث vanishing gradient می‌شود؟

<details><summary>پاسخ</summary>

بیشینه‌ی $\sigma'$ برابر ۰٫۲۵ است. در هر لایه گرادیان حداقل در ۰٫۲۵ ضرب می‌شود؛ بعد از ۱۰ لایه ضریب $\le 0.25^{10}\approx 10^{-6}$ و لایه‌های اولیه تقریباً یاد نمی‌گیرند. ReLU در ناحیه‌ی مثبت مشتق ۱ دارد.
</details>

**تمرین ۲.** کلاس MLP را طوری تغییر بده که دو لایه‌ی مخفی داشته باشد و gradient check را برایش اجرا کن.

<details><summary>پاسخ (راهنما)</summary>

یک جفت $W_2,b_2$ اضافه کن؛ در forward بعد از `A1` یک `Z2=A1@W2+b2; A2=relu(Z2)` و سپس لایه‌ی خروجی `W3`. در backward همان الگو را تکرار کن: `dZ3=(P-Y)/N; dW3=A2.T@dZ3; dA2=dZ3@W3.T; dZ2=dA2*(Z2>0); ...`. هر گرادیان را با gradient check تأیید کن.
</details>

**تمرین ۳.** فعال‌سازی را از ReLU به tanh عوض کن. مشتق tanh چیست و کدام خطوط تغییر می‌کنند؟

<details><summary>پاسخ</summary>

$\tanh'(z)=1-\tanh^2(z)$. در forward: `A1=np.tanh(Z1)`؛ در backward: `dZ1 = dA1 * (1 - A1**2)`.
</details>

**تمرین ۴.** مسئله‌ی XOR: چهار نقطه‌ی $(0,0),(0,1),(1,0),(1,1)$ با برچسب $0,1,1,0$. چرا یک نورون تنها نمی‌تواند و ۲ نورون مخفی می‌تواند؟

<details><summary>پاسخ</summary>

XOR با هیچ خط راستی جدا نمی‌شود (جداپذیر خطی نیست)، پس یک لایه‌ی خطی هرگز حلش نمی‌کند. با ۲ نورون مخفی و غیرخطی، فضا چنان تغییر شکل می‌دهد که جداپذیر شود.
</details>

## کویز

```quiz
Q: اگر شبکه‌ای ۱۰ لایه‌ی کاملاً خطی (بدون فعال‌سازی) داشته باشد، قدرتش معادل چیست؟
- ۱۰ برابر یک لایه
+ یک لایه‌ی خطی
- یک شبکه‌ی ReLU
? ضرب ماتریس‌های متوالی خودش یک ماتریس است.
```

```quiz
Q: گرادیان cross-entropy + softmax نسبت به logit‌ها چیست؟
+ p − y (احتمال پیش‌بینی منهای one-hot)
- y − p²
- log p
? یکی از ساده‌ترین و زیباترین نتایج در یادگیری عمیق.
```

```quiz
Q: روی خروجی مدل PyTorch قبل از F.cross_entropy چه باید اعمال شود؟
- softmax
- sigmoid
+ هیچ‌چیز؛ logit خام
? cross_entropy داخلش log-softmax پایدار دارد.
```

```quiz
Q: مدلی که برای دسته‌بندی عکس قفسه‌سینه ۹۵٪ احتمال به «سالم» می‌دهد چه می‌گوید؟
- بیمار قطعاً سالم است
+ مدل نسبت به این پیش‌بینی مطمئن است؛ ولی هنوز احتمال خطا دارد و پزشک باید تصمیم بگیرد
- مدل نباید استفاده شود
? احتمال خروجی softmax «اطمینان مدل» است و لزوماً با احتمال واقعی بیماری برابر نیست (به این می‌گویند calibration).
```

## پروژه‌ی فصل

**«مینی‌فریمورک خودت»**: کلاس‌های `Linear`، `ReLU`، `SoftmaxCE` را طوری بنویس که هر کدام `forward` و `backward` داشته باشند و بتوان شبکه را مثل `Sequential([...])` ساخت. با آن مارپیچ را حل کن و بعد روی ارقام دست‌نویس `sklearn.datasets.load_digits` دقت بالای ۹۵٪ بگیر. نتیجه را با نسخه‌ی PyTorch مقایسه کن.

## پرامپت برای ایجنت

```text agent
فصل «شبکه‌ی عصبی از صفر» را خوانده‌ام. لطفاً:
۱) backprop را یک بار دیگر با یک شبکه‌ی خیلی کوچک (۲ ورودی، ۲ مخفی، ۱ خروجی) و اعداد واقعی، قدم‌به‌قدم برایم حل کن و بخواه خودم یک قدمش را حدس بزنم؛
۲) ۸ سؤال تئوری درباره‌ی فعال‌سازی‌ها، softmax و cross-entropy بپرس؛
۳) یک باگ عمدی در backward شبکه‌ی NumPy من بگذار و بگذار با grad_check پیدایش کنم؛
۴) در پروژه‌ی «مینی‌فریمورک» کدم را review کن.
```
