# فصل ۲: شبکه‌ی عصبی از صفر (نورون، فعال‌سازی، Backpropagation)

> [!INFO] مشخصات فصل
> ⏱ ۵ تا ۶ ساعت · پیش‌نیاز: فصل ۱ · پروژه: «شبکه‌ی NumPy که مسئله‌ی مارپیچ (Spiral) را حل می‌کند»

## اهداف

- نورون، لایه و شبکه‌ی MLP را بفهمیم.
- بدانیم **چرا** بدون تابع فعال‌سازی غیرخطی عمق بی‌فایده است.
- Backpropagation را کامل و با ماتریس‌ها استخراج و پیاده‌سازی کنیم.
- Softmax و Cross-Entropy را بفهمیم.
- همه را با NumPy بسازیم و با autograd چک کنیم.

## ۱. نورون مصنوعی

یک نورون ورودی‌ها را وزن‌دار جمع می‌کند، بایاس می‌افزاید و از یک تابع فعال‌سازی عبور می‌دهد:

$$a = \sigma\!\left(\sum_i w_i x_i + b\right) = \sigma(\mathbf{w}^\top \mathbf{x} + b)$$

> [!EXAMPLE] نورون «بروم بیرون؟»
> ورودی‌ها: هوا خوب است؟ ($x_1$)، دوستم می‌آید؟ ($x_2$)، تمرین دارم؟ ($x_3$). وزن‌ها اهمیت هر عامل را نشان می‌دهند ($w_3$ منفی). بایاس «تمایل پایه» است. اگر مجموع از آستانه رد شد، نورون «فعال» می‌شود.

**لایه** مجموعه‌ای از نورون‌هاست که همه به یک ورودی نگاه می‌کنند. در فرم ماتریسی برای دسته‌ای از $N$ نمونه:

$$Z = XW + \mathbf{b},\quad X\in\mathbb{R}^{N\times d_{in}},\; W\in\mathbb{R}^{d_{in}\times d_{out}},\; Z\in\mathbb{R}^{N\times d_{out}}$$

## ۲. چرا غیرخطی بودن؟

اگر هیچ فعال‌سازی نداشته باشیم، دو لایه $W_2(W_1 x)=(W_2W_1)x$ فقط یک لایه‌ی خطی است. **عمق بدون غیرخطی بودن هیچ قدرتی اضافه نمی‌کند.**

| فعال‌سازی | فرمول | کاربرد/نکته |
|---|---|---|
| Sigmoid | $\frac{1}{1+e^{-z}}$ | خروجی دودویی؛ در لایه‌های مخفی دچار vanishing gradient |
| Tanh | $\tanh z$ | صفر-محور؛ در RNN قدیمی |
| **ReLU** | $\max(0,z)$ | پیش‌فرض لایه‌های مخفی؛ ساده و سریع |
| Leaky ReLU | $\max(0.01z, z)$ | جلوگیری از «نورون مرده» |
| GELU | $z\,\Phi(z)$ | در Transformerها |
| Softmax | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ | خروجی چندکلاسه (احتمال) |

> [!KEY] قضیه‌ی تقریب جهانی
> یک شبکه با یک لایه‌ی مخفی به‌اندازه‌ی کافی پهن و فعال‌سازی غیرخطی می‌تواند هر تابع پیوسته‌ای را تقریب بزند. اما **عمیق** بودن این کار را با پارامتر بسیار کمتر و تعمیم بهتر انجام می‌دهد.

## ۳. Softmax و Cross-Entropy

برای دسته‌بندی $C$ کلاسه، خروجی خام (logit) $z$ را با softmax به احتمال تبدیل می‌کنیم و هزینه‌ی cross-entropy را حساب می‌کنیم:

$$p_i=\frac{e^{z_i}}{\sum_j e^{z_j}},\qquad L=-\log p_{y}$$

یعنی «لگاریتم احتمالی که مدل به کلاس درست داده». اگر احتمال ۱ باشد $L=0$؛ اگر نزدیک ۰ باشد $L\to\infty$.

> [!WARN] پایداری عددی
> $e^{1000}$ سرریز می‌کند. همیشه قبل از exp، بیشینه را کم کن: $e^{z_i-\max z}$. جواب یکسان است. (در PyTorch/TF همه‌ی توابع loss نسخه‌ی پایدار دارند.)

مشتق زیبا: برای softmax + cross-entropy گرادیان نسبت به logit‌ها فقط $\;p - \text{onehot}(y)\;$ است!

## ۴. Backpropagation به‌صورت قدم‌به‌قدم

شبکه‌ی دولایه: $Z_1=XW_1+b_1,\; A_1=\text{ReLU}(Z_1),\; Z_2=A_1W_2+b_2,\; P=\text{softmax}(Z_2),\; L=\frac1N\sum -\log P_{y}$.

از آخر به اول (chain rule):

1. $\frac{\partial L}{\partial Z_2}=\frac{1}{N}(P-Y)$ (Y: one-hot)
2. $\frac{\partial L}{\partial W_2}=A_1^\top\,\frac{\partial L}{\partial Z_2}$ ، $\frac{\partial L}{\partial b_2}=\sum_{n}\frac{\partial L}{\partial Z_2}$
3. $\frac{\partial L}{\partial A_1}=\frac{\partial L}{\partial Z_2}W_2^\top$
4. $\frac{\partial L}{\partial Z_1}=\frac{\partial L}{\partial A_1}\odot\mathbb{1}[Z_1>0]$
5. $\frac{\partial L}{\partial W_1}=X^\top\frac{\partial L}{\partial Z_1}$ ، $\frac{\partial L}{\partial b_1}=\sum_n \frac{\partial L}{\partial Z_1}$

> [!TIP] قانون شکل‌ها
> گرادیان هر پارامتر **باید هم‌شکل خود پارامتر** باشد. اگر $W_1$ شکل $(d,h)$ دارد، $\partial L/\partial W_1$ هم $(d,h)$ است. این بهترین ابزار دیباگ ماتریسی است.

## ۵. ساخت شبکه با NumPy: مسئله‌ی مارپیچ

داده‌ی ۳ شاخه‌ی مارپیچی که با خط جدا نمی‌شوند؛ عالی برای دیدن نیاز به غیرخطی بودن.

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

### رسم مرز تصمیم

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
> `d_hidden` را ۲، ۸ و ۶۴ کن. با ۲ نورون شبکه نمی‌تواند مارپیچ را بپیچد (underfit)؛ با ۶۴ مرز نرم و دقیق می‌شود.

## ۶. گرادیان‌چک: چطور بفهمیم backprop درست است؟

مشتق عددی $\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}{2\epsilon}$ را با گرادیان تحلیلی مقایسه کن.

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

## ۷. همان شبکه با PyTorch و TensorFlow (مقایسه)

بعد از فهمیدن backprop، فریمورک همه‌ی آن را برایمان انجام می‌دهد.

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

> [!KEY] نکته‌ی مهم
> در PyTorch `cross_entropy` **logit** می‌گیرد، نه softmax. اگر قبلش softmax بزنی دو بار softmax گرفته‌ای و آموزش خراب می‌شود. در Keras هم یا `from_logits=True` یا softmax در لایه‌ی آخر (نه هر دو).

## ۸. تمرین‌ها

**تمرین ۱.** مشتق sigmoid را بنویس: $\sigma'(z)=\sigma(z)(1-\sigma(z))$. چرا در شبکه‌ی عمیق باعث vanishing gradient می‌شود؟

<details><summary>پاسخ</summary>

بیشینه‌ی $\sigma'$ برابر ۰٫۲۵ است. در هر لایه گرادیان حداقل در ۰٫۲۵ ضرب می‌شود؛ پس بعد از ۱۰ لایه ضریب $\le 0.25^{10}\approx 10^{-6}$ و لایه‌های اولیه تقریباً یاد نمی‌گیرند. ReLU در ناحیه‌ی مثبت مشتق ۱ دارد.
</details>

**تمرین ۲.** کلاس MLP را طوری تغییر بده که یک لایه‌ی مخفی دوم داشته باشد (۲ لایه‌ی مخفی). گرادیان‌چک را برای آن اجرا کن.

<details><summary>پاسخ (راهنما)</summary>

یک جفت $W_2,b_2$ اضافه کن، در forward بعد از `A1` یک `Z2=A1@W2+b2; A2=relu(Z2)` و سپس لایه‌ی خروجی `W3`. در backward همان الگو را یک بار دیگر تکرار کن: `dZ3=(P-Y)/N; dW3=A2.T@dZ3; dA2=dZ3@W3.T; dZ2=dA2*(Z2>0); ...`. هر گرادیان را باید با grad_check تأیید کنی.
</details>

**تمرین ۳.** در مارپیچ، فعال‌سازی را از ReLU به tanh عوض کن. مشتق tanh چیست و پیاده‌سازی را تغییر بده.

<details><summary>پاسخ</summary>

$\tanh'(z)=1-\tanh^2(z)$. در forward: `A1=np.tanh(Z1)`؛ در backward: `dZ1 = dA1 * (1 - A1**2)`.
</details>

**تمرین ۴.** XOR: داده‌ی ۴ نقطه‌ی $(0,0),(0,1),(1,0),(1,1)$ با برچسب $0,1,1,0$. با ۲ نورون مخفی آموزش بده. چرا یک نورون تنها نمی‌تواند؟

<details><summary>پاسخ</summary>

XOR با یک خط جدا نمی‌شود (جداپذیر خطی نیست)، پس یک لایه‌ی خطی هرگز حلش نمی‌کند. با ۲ نورون مخفی و غیرخطی، فضا چنان تغییر شکل می‌دهد که جداپذیر شود.
</details>

## ۹. کویز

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

## ۱۰. پروژه‌ی فصل

**«مینی‌فریمورک خودت»**: کلاس‌های `Linear`، `ReLU`، `SoftmaxCE` را طوری بنویس که هر کدام `forward` و `backward` داشته باشند و بتوان شبکه را مثل `Sequential([...])` ساخت. با آن مارپیچ را حل کن و بعد روی ارقام دست‌نویس `sklearn.datasets.load_digits` دقت بالای ۹۵٪ بگیر. نتیجه را با نسخه‌ی PyTorch مقایسه کن.

## ۱۱. پرامپت برای ایجنت

```text agent
فصل «شبکه‌ی عصبی از صفر» را خوانده‌ام. لطفاً:
۱) backprop را یک بار دیگر با یک شبکه‌ی خیلی کوچک (۲ ورودی، ۲ مخفی، ۱ خروجی) و اعداد واقعی، قدم‌به‌قدم روی کاغذ برایم حل کن و بخواه خودم یک قدمش را حدس بزنم؛
۲) ۸ سؤال تئوری درباره‌ی فعال‌سازی‌ها، softmax و cross-entropy بپرس؛
۳) یک باگ عمدی در backward شبکه‌ی NumPy من بگذار و بگذار با grad_check پیدایش کنم؛
۴) در پروژه‌ی «مینی‌فریمورک» کدم را review کن.
```
