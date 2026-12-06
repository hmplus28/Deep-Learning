# فصل ۱: تنسورها و مشتق‌گیری خودکار (Autograd)

> [!INFO] مشخصات فصل
> ⏱ ۳ تا ۴ ساعت · پیش‌نیاز: فصل ۰، NumPy · پروژه: «گرادیان کاهشی دستی روی یک تابع»

## اهداف

- تنسور را بفهمیم: shape، dtype، device و عملیات پایه (broadcasting، ضرب ماتریسی).
- تفاوت NumPy و تنسور (GPU + گرادیان) را ببینیم.
- بفهمیم **گراف محاسباتی** و **مشتق‌گیری خودکار** (`autograd` / `GradientTape`) چطور کار می‌کند.
- یک گرادیان کاهشی کامل را با دست پیاده کنیم.

## ۱. تنسور چیست؟

**تنسور** آرایه‌ی چندبعدی از اعداد است. همان `ndarray` نامپای، با دو ابرقدرت اضافه: اجرا روی GPU و محاسبه‌ی خودکار گرادیان.

| رتبه (rank) | نام | مثال | shape |
|---|---|---|---|
| 0 | اسکالر | دمای هوا: `25.0` | `()` |
| 1 | بردار | قد ۳ نفر: `[170,180,165]` | `(3,)` |
| 2 | ماتریس | جدول داده: ۱۰۰ نمونه × ۵ ویژگی | `(100,5)` |
| 3 | تنسور ۳بعدی | یک دسته تصویر خاکستری یا یک جمله با embedding | `(batch, seq, dim)` |
| 4 | تنسور ۴بعدی | دسته تصویر رنگی | `(N, C, H, W)` |

> [!EXAMPLE] یک دسته تصویر
> ۳۲ تصویر رنگی ۲۲۴×۲۲۴ در PyTorch: `(32, 3, 224, 224)`؛ در TensorFlow به‌طور پیش‌فرض: `(32, 224, 224, 3)`. **ترتیب کانال‌ها در دو فریمورک فرق دارد** (PyTorch: channels-first، TF: channels-last). این یکی از رایج‌ترین منابع باگ است.

### سه ویژگی مهم هر تنسور

- `shape`: ابعاد
- `dtype`: نوع عدد (`float32` پیش‌فرض یادگیری عمیق؛ `int64` برای برچسب‌ها)
- `device`: CPU یا GPU

## ۲. ساخت و عملیات پایه

```python pytorch
import torch

a = torch.tensor([[1., 2., 3.], [4., 5., 6.]])   # shape (2,3)
print(a.shape, a.dtype, a.device)

z = torch.zeros(2, 3); o = torch.ones(2, 3)
r = torch.randn(2, 3)                  # نرمال استاندارد
rng = torch.arange(0, 10, 2)           # [0,2,4,6,8]

print(a + 10)                          # عملیات عنصربه‌عنصر
print(a * a)                           # ضرب عنصربه‌عنصر (نه ماتریسی!)
print(a @ a.T)                         # ضرب ماتریسی (2,3)@(3,2)=(2,2)
print(a.sum(), a.mean(dim=0), a.max(dim=1))
```

```python tf
import tensorflow as tf

a = tf.constant([[1., 2., 3.], [4., 5., 6.]])    # shape (2,3)
print(a.shape, a.dtype)

z = tf.zeros((2, 3)); o = tf.ones((2, 3))
r = tf.random.normal((2, 3))
rng = tf.range(0, 10, 2)

print(a + 10)
print(a * a)                           # عنصربه‌عنصر
print(a @ tf.transpose(a))             # ضرب ماتریسی
print(tf.reduce_sum(a), tf.reduce_mean(a, axis=0), tf.reduce_max(a, axis=1))
```

> [!TIP] معادل‌ها
> `dim` در PyTorch = `axis` در TF/NumPy. `torch.sum` ≈ `tf.reduce_sum`. `x.view/reshape` ≈ `tf.reshape`.

### Shape دستکاری‌ها (پرکاربردترین مهارت)

```python pytorch
x = torch.arange(12)                # (12,)
print(x.reshape(3, 4).shape)        # (3,4)
print(x.reshape(2, -1).shape)       # -1 یعنی خودت حساب کن → (2,6)

m = torch.randn(3, 4)
print(m.unsqueeze(0).shape)         # (1,3,4)  افزودن بُعد
print(m.unsqueeze(0).squeeze(0).shape)  # (3,4)  حذف بُعد 1
print(m.T.shape, m.permute(1, 0).shape)  # جابه‌جایی محورها
print(torch.cat([m, m], dim=0).shape)    # (6,4) چسباندن
print(torch.stack([m, m], dim=0).shape)  # (2,3,4) بُعد جدید
```

```python tf
x = tf.range(12)
print(tf.reshape(x, (3, 4)).shape)
print(tf.reshape(x, (2, -1)).shape)

m = tf.random.normal((3, 4))
print(tf.expand_dims(m, 0).shape)           # (1,3,4)
print(tf.squeeze(tf.expand_dims(m, 0), 0).shape)
print(tf.transpose(m).shape, tf.transpose(m, perm=[1, 0]).shape)
print(tf.concat([m, m], axis=0).shape)      # (6,4)
print(tf.stack([m, m], axis=0).shape)       # (2,3,4)
```

## ۳. Broadcasting: جادوی بی‌صدا

وقتی دو تنسور shape متفاوت دارند، قانون این است: **از آخرین بُعد شروع کن؛ دو بُعد سازگارند اگر برابر باشند یا یکی‌شان ۱ باشد.** بُعد ۱ «کش می‌آید».

```python pytorch
A = torch.ones(3, 4)          # (3,4)
b = torch.tensor([1., 2, 3, 4])   # (4,)  → مثل (1,4) رفتار می‌کند
print((A + b).shape)          # (3,4): b به هر سطر اضافه می‌شود

col = torch.tensor([[10.], [20.], [30.]])   # (3,1)
print((A + col).shape)        # (3,4): هر سطر با یک عدد جمع می‌شود
```

```python tf
A = tf.ones((3, 4))
b = tf.constant([1., 2, 3, 4])
print((A + b).shape)
col = tf.constant([[10.], [20.], [30.]])
print((A + col).shape)
```

> [!WARN] دام کلاسیک
> `(3,)` و `(3,1)` یکی نیستند! جمع `(3,) + (3,1)` یک ماتریس `(3,3)` می‌دهد، نه بردار. اگر Loss عجیب شد، اول shape‌ها را چاپ کن.

## ۴. NumPy ⇄ Tensor و GPU

```python pytorch
import numpy as np, torch
n = np.array([1., 2., 3.])
t = torch.from_numpy(n)       # حافظه مشترک است!
n[0] = 99; print(t)           # تغییر در n در t هم دیده می‌شود
back = t.numpy()

device = "cuda" if torch.cuda.is_available() else "cpu"
big = torch.randn(1000, 1000, device=device)
print((big @ big).device)
```

```python tf
import numpy as np, tensorflow as tf
n = np.array([1., 2., 3.])
t = tf.convert_to_tensor(n)
back = t.numpy()
# TF خودش GPU را خودکار انتخاب می‌کند؛ برای اجبار:
with tf.device("/CPU:0"):
    print(tf.random.normal((2, 2)).device)
```

## ۵. گرادیان و مشتق‌گیری خودکار

### چرا گرادیان؟

یادگیری یعنی «پارامترها را کمی تغییر بده تا Loss کم شود». گرادیان $\nabla_\theta L$ **جهت بیشترین افزایش** Loss است؛ پس برعکس آن را می‌رویم:

$$\theta \leftarrow \theta - \eta \, \nabla_\theta L(\theta)$$

که $\eta$ نرخ یادگیری (learning rate) است.

> [!EXAMPLE] کوهنورد در مه
> کوهنوردی در مه غلیظ می‌خواهد به دره برسد. فقط شیب زیر پایش را حس می‌کند. هر قدم کوچک در جهت سراشیبی می‌رود. شیب = گرادیان، اندازه‌ی قدم = learning rate. قدم خیلی بزرگ ← از دره می‌پرد؛ خیلی کوچک ← تا ابد می‌رود.

### قاعده‌ی زنجیره‌ای (Chain Rule)

اگر $y = f(g(x))$ آنگاه $\frac{dy}{dx} = \frac{dy}{dg}\cdot\frac{dg}{dx}$. شبکه‌ی عمیق یک زنجیره‌ی طولانی از توابع است؛ **backpropagation همان chain rule است که از خروجی به ورودی اعمال می‌شود** و همه‌ی گرادیان‌ها را در یک گذر می‌دهد.

### گراف محاسباتی

هر عملیات روی تنسورهایی که گرادیان می‌خواهند، یک گره در گراف می‌سازد. مثال: $L = (wx + b - y)^2$

```text
w ─┐
   ├─ (×) ─ u ─┐
x ─┘           ├─ (+) ─ p ─┐
b ─────────────┘           ├─ (−) ─ e ─ (²) ─ L
y ─────────────────────────┘
```

گذر رو‌به‌جلو (forward) $L$ را می‌سازد، گذر رو‌به‌عقب (backward) مشتق $L$ نسبت به هر برگ را.

```python pytorch
import torch
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x, y = torch.tensor(3.0), torch.tensor(10.0)

L = (w * x + b - y) ** 2        # (2*3+1-10)^2 = 9
L.backward()                    # backprop
print(L.item(), w.grad.item(), b.grad.item())
# dL/dw = 2(wx+b-y)*x = 2*(-3)*3 = -18 ; dL/db = 2*(-3) = -6
```

```python tf
import tensorflow as tf
w = tf.Variable(2.0); b = tf.Variable(1.0)
x, y = tf.constant(3.0), tf.constant(10.0)

with tf.GradientTape() as tape:
    L = (w * x + b - y) ** 2
gw, gb = tape.gradient(L, [w, b])
print(L.numpy(), gw.numpy(), gb.numpy())   # 9.0 -18.0 -6.0
```

> [!KEY] تفاوت مدل ذهنی
> PyTorch: گراف **هنگام اجرا** ساخته می‌شود (define-by-run) و روی خود تنسور `.grad` جمع می‌شود. TF: باید محاسبات را داخل `GradientTape` ببری و `tape.gradient` را صدا بزنی.

### نکات حیاتی PyTorch

1. **گرادیان‌ها جمع می‌شوند** (`+=`)؛ قبل از هر `backward` باید `optimizer.zero_grad()` یا `w.grad.zero_()` بزنی.
2. برای ارزیابی/پیش‌بینی از `with torch.no_grad():` استفاده کن تا گراف ساخته نشود (سریع‌تر و کم‌حافظه).
3. `.detach()` یک تنسور را از گراف جدا می‌کند.

```python pytorch
w = torch.tensor(1.0, requires_grad=True)
for _ in range(2):
    (w * 3).backward()
print(w.grad)          # tensor(6.) نه 3 ! گرادیان‌ها جمع شدند
w.grad.zero_()
with torch.no_grad():
    y = w * 5
print(y.requires_grad) # False
```

## ۶. گرادیان کاهشی از صفر

می‌خواهیم رابطه‌ی $y = 3x + 5$ را از داده‌ی نویزی پیدا کنیم (همان مسئله‌ی فصل ۰ ولی این بار با گرادیان).

```python pytorch
import torch
torch.manual_seed(0)
x = torch.rand(200, 1) * 10
y = 3 * x + 5 + torch.randn(200, 1) * 2

w = torch.zeros(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
lr = 0.01

for step in range(500):
    y_hat = w * x + b
    loss = ((y_hat - y) ** 2).mean()          # MSE
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad.zero_(); b.grad.zero_()
    if step % 100 == 0:
        print(f"step {step:3d} loss {loss.item():.3f} w {w.item():.2f} b {b.item():.2f}")
```

```python tf
import tensorflow as tf
tf.random.set_seed(0)
x = tf.random.uniform((200, 1)) * 10
y = 3 * x + 5 + tf.random.normal((200, 1)) * 2

w = tf.Variable(tf.zeros((1,)))
b = tf.Variable(tf.zeros((1,)))
lr = 0.01

for step in range(500):
    with tf.GradientTape() as tape:
        y_hat = w * x + b
        loss = tf.reduce_mean((y_hat - y) ** 2)
    gw, gb = tape.gradient(loss, [w, b])
    w.assign_sub(lr * gw)
    b.assign_sub(lr * gb)
    if step % 100 == 0:
        print(f"step {step:3d} loss {loss.numpy():.3f} w {w.numpy()[0]:.2f} b {b.numpy()[0]:.2f}")
```

> [!TIP] آزمایش
> `lr` را ۰٫۰۰۰۱، ۰٫۰۵ و ۰٫۱ کن. با ۰٫۱ احتمالاً loss منفجر می‌شود (`nan`). این همان «قدم خیلی بزرگ» کوهنورد است.

### Seed و تکرارپذیری

```python pytorch
import random, numpy as np, torch
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
set_seed()
```

```python tf
import tensorflow as tf
tf.keras.utils.set_random_seed(42)   # python + numpy + tf را یک‌جا seed می‌کند
```

## ۷. تمرین‌ها

**تمرین ۱.** بدون اجرا: shape نتیجه‌ی `torch.randn(5,1,4) + torch.randn(3,1)` چیست؟

<details><summary>پاسخ</summary>

مقایسه از آخر: `4` با `1` ← ۴؛ `1` با `3` ← ۳؛ `5` با (نبود) ← ۵. نتیجه `(5,3,4)`.
</details>

**تمرین ۲.** به‌صورت دستی مشتق $f(x)=x^3+2x$ در $x=2$ را حساب کن و با autograd چک کن.

```python exercise
import torch
x = torch.tensor(2.0, requires_grad=True)
# TODO: f را تعریف کن، backward بزن و x.grad را چاپ کن
```

<details><summary>پاسخ</summary>

مشتق: $3x^2+2=14$.

```python
import torch
x = torch.tensor(2.0, requires_grad=True)
f = x**3 + 2*x
f.backward()
print(x.grad)   # tensor(14.)
```
</details>

**تمرین ۳.** در حلقه‌ی گرادیان کاهشی خط `w.grad.zero_()` را حذف کن. چه اتفاقی می‌افتد و چرا؟

<details><summary>پاسخ</summary>

گرادیان‌ها هر iteration روی هم جمع می‌شوند؛ قدم‌ها بزرگ و بزرگ‌تر می‌شوند و loss ناپایدار یا واگرا می‌شود. گرادیان هر مرحله باید «تازه» باشد.
</details>

**تمرین ۴ (چالشی).** با کمک `torch.autograd.grad` یا `GradientTape` مشتق مرتبه‌ی دوم $f(x)=x^4$ را در $x=1$ بگیر (باید ۱۲ شود).

<details><summary>پاسخ</summary>

```python
import torch
x = torch.tensor(1.0, requires_grad=True)
f = x**4
g, = torch.autograd.grad(f, x, create_graph=True)   # 4x^3
g2, = torch.autograd.grad(g, x)                      # 12x^2
print(g2)   # 12
```
</details>

## ۸. کویز

```quiz
Q: اگر A با shape (8,1,5) و B با shape (6,1) جمع شوند، shape نتیجه چیست؟
- (8,1,5)
+ (8,6,5)
- (6,5)
- خطا می‌دهد
? از آخر مقایسه کن: 5↔1 ← 5، 1↔6 ← 6، و 8 باقی می‌ماند؛ نتیجه (8,6,5).
```

```quiz
Q: چرا قبل از هر backward باید گرادیان‌ها را صفر کنیم؟
+ چون PyTorch گرادیان‌ها را روی .grad جمع می‌کند
- چون گرادیان قبلی غلط است
- چون GPU حافظه کم دارد
? دلیل طراحی: جمع‌شدن برای تکنیک‌هایی مثل gradient accumulation مفید است ولی پیش‌فرض ما باید صفر کردن باشد.
```

```quiz
Q: برای پیش‌بینی (inference) در PyTorch چه چیزی حافظه و زمان را کم می‌کند؟
- model.zero_grad()
+ with torch.no_grad():
- tensor.cuda()
? no_grad از ساخت گراف محاسباتی جلوگیری می‌کند.
```

## ۹. پروژه‌ی فصل

**«رگرسیون نیوتنی»**: از داده‌ی واقعی (یا ساختگی) رابطه‌ی $y = a x^2 + b x + c$ را با گرادیان کاهشی دستی پیدا کن، **بدون** `nn` یا `Optimizer`. موارد:
1. داده‌ی نویزی تولید کن؛
2. با PyTorch و سپس TensorFlow حل کن؛
3. نمودار loss و منحنی برازش را رسم کن؛
4. اثر `lr` را با سه مقدار مقایسه کن و نتیجه را بنویس.

## ۱۰. پرامپت برای ایجنت

```text agent
من فصل «تنسورها و Autograd» را خوانده‌ام. لطفاً:
۱) ۱۰ سؤال shape/broadcasting با سختی افزایشی از من بپرس و بعد از هر پاسخ، توضیح بده؛
۲) از من بخواه مشتق ۳ تابع مرکب را دستی حساب کنم و با autograd چک کنم؛
۳) سه باگ رایج (فراموشی zero_grad، mismatch در shape، استفاده از requires_grad روی int) را در کدی که عمداً خراب کرده‌ای نشانم بده تا پیدا کنم؛
۴) پروژه‌ی «رگرسیون چندجمله‌ای» را قدم‌به‌قدم کنارم بساز.
```
