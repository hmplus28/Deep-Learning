---
part: بخش سوم — مدرن
summary: معماری کامل Transformer: انکودر/دکودر، Multi-Head Attention، Positional Encoding، بلوک با Residual/LayerNorm/FFN، ماسک علّی و ساخت یک mini-GPT واقعی روی tinyshakespeare.
time: ۵ تا ۶ ساعت
level: متوسط تا پیشرفته
prereq: فصل ۱۱
project: mini-GPT و تولید متن
---
# فصل ۱۲: Transformer

## این فصل چرا مهم است؟

در فصل ۱۱ ابزار را ساختی: توجه. این فصل نشان می‌دهد چطور با همین ابزار، پرکاربردترین معماری تاریخ یادگیری عمیق ساخته شد. مقاله‌ی «Attention Is All You Need» (۲۰۱۷) ادعای جسورانه‌ای داشت: برای ترجمه به بازگشت در زمان (RNN) اصلاً نیاز نداری — **فقط توجه کافی است**. نتیجه؟ از GPT و BERT تا مدل‌های تصویری و حتی مدل‌های زیستی، تقریباً همه‌چیز امروز بر پایه‌ی Transformer است.

پرسش‌های این فصل سه تا است: ۱) بلوک Transformer دقیقاً چه اجزایی دارد و چرا همین‌ها؟ ۲) بدون RNN، مدل از کجا می‌فهمد ترتیب چیست؟ ۳) چطور یک مدل زبانی واقعی می‌سازیم و آموزش می‌دهیم؟ و برای پاسخ سومی، یک **mini-GPT** واقعی روی متن شکسپیر آموزش می‌دهیم — در همین نوت‌بوک و روی CPU.

> [!SUMMARY] بعد از این فصل می‌توانی
> - معماری کامل Transformer (انکودر/دکودر) را جزءبه‌جزء توضیح بدهی؛
> - نقش Residual، LayerNorm و FFN را در بلوک بگویی و کِی پیش‌فعال‌سازی (pre-norm) استفاده می‌شود؛
> - Positional Encoding را با فرمول و شهود توضیح بدهی؛
> - Multi-Head Attention و فلسفه‌ی «چند سر» را شرح بدهی؛
> - ماسک علّی را در دکودر درست به کار ببری؛
> - یک mini-GPT بچ‌سطح (char-level) بسازی، آموزش بدهی و با temperature نمونه‌برداری کنی؛
> - سه خانواده‌ی Transformer را مقایسه کنی: encoder-only، decoder-only و encoder-decoder.

## ۱. نگاه کلی به معماری

مقاله‌ی اصلی برای ترجمه طراحی شده بود: **Encoder** جمله‌ی مبدأ را می‌خواند و بازنمایی می‌سازد؛ **Decoder** خروجی را قدم‌به‌قدم تولید می‌کند و به هم توجه‌ی انکودر هم دسترسی دارد. اما هوشمندانه‌تر است بلوکِ پایه را ببینی، چون هر دو طرف از یک بلوک واحد ساخته شده‌اند:

{{img:transformer.svg|معماری اصلی Transformer: بلوک‌های تکرارشونده با توجه، FFN، Residual و LayerNorm؛ سمت دکودر با ماسک علّی.|d2l}}

دو تصمیم طراحی که در مقاله گرفتند و امروز هم استانداردند:
1. **همه‌چیز از توجه و MLP ساخته شده** — هیچ بازگشتی در زمان نیست؛ پس محاسبه روی کل دنباله **موازی** است (در RNN قدم‌ها پشت هم بودند).
2. **پشته‌ای از بلوک‌های هم‌شکل**: هر بلوک ورودی را با همان shape خروجی می‌دهد؛ استک کردن عمق می‌سازد، مثل بلوک‌های VGG در فصل ۸.

> [!MED] مثال کاربردی
> Transformerها امروز در پزشکی همه‌جا هستند: مدل‌های گزارش‌نویسی رادیولوژی (تصویر→متن با encoder-decoder)، تحلیل توالی پروتئین‌ها (ESM و مشابه‌ها)، و مدل‌های گفتار برای سیگنال‌های زیستی. پایه‌ی همه‌شان همین بلوک است که در ادامه می‌سازیم.

## ۲. Multi-Head Attention

فصل ۱۱ یک «سرِ» توجه ساخت. سؤال: چرا فقط یک نوع نگاه؟ در جمله، یک توکن هم‌زمان روابط چندنوعی دارد: دستوری، معنایی، ارجاعی... **Multi-Head Attention** همین را می‌گوید: بعد $d$ را به $h$ سر تقسیم کن ($d_k=d/h$)، هر سر مستقل توجه بدهد، خروجی‌ها را الحاق کن و با یک لایه‌ی خطی ترکیب کن:

$$\text{MultiHead}(Q,K,V)=\text{Concat}(\text{head}_1,\dots,\text{head}_h)W_O$$

نکته‌ی ظریف: کل محاسبات همان یک سرِ بزرگ هم‌ارز است (چون $h \cdot d_k = d$) — یعنی تقریباً مجانی چند «دیدگاه» موازی می‌خریم. سرها در آموزش معمولاً تخصص پیدا می‌کنند: یکی به کلمه‌ی قبلی، یکی به فعل جمله، یکی به توکن‌های دور.

{{img:multi-head-attention.svg|Multi-Head Attention: چند سر با پروجکشن‌های مستقل، خروجی‌ها الحاق و با W_O ترکیب می‌شوند.|d2l}}

## ۳. Positional Encoding

این‌جا گم می‌شویم اگر دقت نکنیم: توجه ذاتاً «مجموعه‌ای» است — آن توکن‌ها را جابه‌جا کنی، خروجی‌هایشان هم جابه‌جا می‌شود؛ هیچ چیز نمی‌فهمد «چه کسی اول بود». RNN به‌طور طبیعی ترتیب را داشت؛ Transformer باید ترتیب را **به ورودی تزریق** کند.

راه‌حل مقاله: به بردار هر توکن، بردار موقعیت **جمع** شود — با ترکیب سینوس/کسینوس با فرکانس‌های متفاوت:

$$PE_{(pos, 2i)}=\sin\!\left(\frac{pos}{10000^{2i/d}}\right),\qquad PE_{(pos, 2i+1)}=\cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

هر قدم یک امضای منحصربه‌فرد می‌گیرد؛ و چون فرکانس‌ها متفاوت‌اند، «تفاوت دو قدم ثابت» هم قابل استخراج است — یعنی اطلاعات نسبی هم هست. ببین:

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=110)
d_model, L = 16, 4
pos = np.arange(L)[:, None]
i = np.arange(d_model)[None, :]
PE = pos / np.power(10000, (2 * (i // 2)) / d_model)
PE[:, 0::2] = np.sin(PE[:, 0::2])
PE[:, 1::2] = np.cos(PE[:, 1::2])
print("Positional Encoding (۴ قدم × ۱۶بعد):")
print(PE[:, :8])
print("هر قدم الگوی منحصربه‌فرد خودش را دارد؛ تفاوت قدم‌ها ثابت است (نسبی‌بودن)")
```

```output
Positional Encoding (۴ قدم × ۱۶بعد):
[[ 0.    1.    0.    1.    0.    1.    0.    1.  ]
 [ 0.84  0.54  0.31  0.95  0.1   1.    0.03  1.  ]
 [ 0.91 -0.42  0.59  0.81  0.2   0.98  0.06  1.  ]
 [ 0.14 -0.99  0.81  0.58  0.3   0.96  0.09  1.  ]]
هر قدم الگوی منحصربه‌فرد خودش را دارد؛ تفاوت قدم‌ها ثابت است (نسبی‌بودن)
```

امروزه جایگزین‌های رایج: **positional embedding قابل‌آموزش** (GPT) و **RoPE** (چرخشی، در مدل‌های LLM جدید). ایده‌ی همه یکی است: بدون سیگنال موقعیت، توجه کورِ ترتیب است. در mini-GPT این فصل از embedding قابل‌آموزش استفاده می‌کنیم تا فرقش را هم ببینی.

## ۴. بلوک Transformer

بلوک پایه = **دو زیرلایه**: توجه (که کلمات به هم نگاه کنند) + **FFN** (شبکه‌ی پیش‌خورِ دو لایه که هر توکن جداگانه «پردازش می‌شود»). دور هر زیرلایه دو قهرمان قدیمی ما:

- **Residual** (فصل ۸): خروجی زیرلایه به ورودیش اضافه می‌شود؛ مسیر گرادیان باز می‌ماند و استک عمیق ممکن می‌شود.
- **LayerNorm** (فصل ۵): خروجی هر نمونه روی بعد ویژگی استاندارد می‌شود؛ بدون BN چون دنباله‌ها طول متغیر دارند و batchها کوچک‌اند.

نسخه‌ی مدرن (GPT-2 به بعد) ترتیب را برعکس کرد — **pre-norm**: اول LN بعد زیرلایه:

$$x = x + \text{Attn}(\text{LN}(x)); \qquad x = x + \text{FFN}(\text{LN}(x))$$

بیایید بلوک را در هر دو فریمورک ببینیم (با لایه‌های آماده) — و shape ورودی = shape خروجی را چک کنیم:

```python pytorch
import torch, torch.nn as nn
block = nn.TransformerEncoderLayer(
    d_model=128, nhead=4, dim_feedforward=256, dropout=0.1,
    activation="gelu", batch_first=True, norm_first=True)
x = torch.randn(2, 64, 128)              # (بچ، طول، بعد)
print("خروجی بلوک Transformer:", block(x).shape, "— همان shape ورودی؛ استک کردن ممکن است")
```

```output
خروجی بلوک Transformer: torch.Size([2, 64, 128]) — همان shape ورودی؛ استک کردن ممکن است
```

```python tf
import tensorflow as tf
x = tf.random.normal((2, 64, 128))
mha = tf.keras.layers.MultiHeadAttention(num_heads=4, key_dim=32)
ffn = tf.keras.Sequential([tf.keras.layers.Dense(256, activation="gelu"), tf.keras.layers.Dense(128)])
ln1, ln2 = tf.keras.layers.LayerNormalization(), tf.keras.layers.LayerNormalization()
h = ln1(x + mha(x, x))                    # residual + LN
h = ln2(h + ffn(h))
print("خروجی بلوک دست‌ساز:", tuple(h.shape))
```

```output
خروجی بلوک دست‌ساز: (2, 64, 128)
```

> [!TIP] FFN در مدل‌های مدرن
> نسخه‌ی مقاله FFN ساده داشت؛ امروز معمولاً با **GELU** و ساختارهای دروازه‌دار (SwiGLU) جایگزین می‌شود. نسبت رایج بعدِ داخلی ۴ برابر d است — در mini-GPT همین را گذاشتیم (512 = 4×128 برای d=128).

## ۵. Decoder و ماسک علّی

دکودر که متن تولید می‌کند، نباید آینده را ببیند — فرمول ماسک علّی را در فصل ۱۱ دیدی (مثلث بالایی به −∞). یک زیرلایه‌ی سوم هم در دکودر ترجمه‌ی کلاسیک هست: **cross-attention** — query از دکودر، key/value از انکودر؛ یعنی هر قدم تولید، به ورودی نگاه می‌کند. در مدل‌های decoder-only (GPT) این زیرلایه نیست؛ خودِ self-attention با ماسک علّی نقشش را می‌گیرد.

سه معماری کامل را همین‌جا دسته‌بندی کن — این جدول در فصل ۱۳ هم به کارت می‌آید:

| خانواده | توجه | وظیفه‌ی نمونه | نمونه |
|---|---|---|---|
| Encoder-only | دوبطرفه (بدون causal mask) | فهم متن: طبقه‌بندی، NER | BERT، RoBERTa |
| Decoder-only | یک‌طرفه با causal mask | تولید متن | GPT، Llama |
| Encoder-Decoder | انکودر دوبطرفه + دکودر ماسک‌دار + cross-attn | تبدیل ورودی به خروجی (ترجمه، خلاصه) | T5، BART |

## ۶. پروژه: mini-GPT روی tinyshakespeare

حالا همه‌ی اجزا را در یک مدل زبانی واقعی جمع می‌کنیم — بچ‌سطح (هر کاراکتر یک توکن؛ واژگان فقط ۶۵ کاراکتر!) روی متن شکسپیر (~۱٫۱ میلیون کاراکتر):

```python pytorch
import torch, torch.nn as nn, torch.nn.functional as F, math, urllib.request
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
text = urllib.request.urlopen(url).read().decode("utf-8")
print("طول متن:", len(text), "کاراکتر")
chars = sorted(set(text)); vocab = len(chars)
stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text])
ntr = int(0.9 * len(data))
Xtr, Xva = data[:ntr], data[ntr:]

def get_batch(src, block=64, batch=64):
    ix = torch.randint(len(src) - block - 1, (batch,))
    x = torch.stack([src[i:i+block] for i in ix])
    y = torch.stack([src[i+1:i+block+1] for i in ix])     # یک قدم جلوتر = هدف
    return x, y

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True, dropout=0.0)
        self.ffn = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
    def forward(self, x):
        B, T, C = x.shape
        m = torch.triu(torch.ones(T, T), diagonal=1).bool().to(x.device)   # causal mask
        h, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), attn_mask=m, need_weights=False)
        x = x + h                                   # residual
        x = x + self.ffn(self.ln2(x))               # residual
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab, d=128, heads=4, layers=2, block=64):
        super().__init__()
        self.tok = nn.Embedding(vocab, d); self.pos = nn.Embedding(block, d)
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, vocab)
    def forward(self, x):
        T = x.shape[1]
        x = self.tok(x) + self.pos(torch.arange(T))
        x = self.blocks(x); x = self.ln(x)
        return self.head(x)

torch.manual_seed(0)
model = MiniGPT(vocab)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
n_params = sum(p.numel() for p in model.parameters())
print("پارامترهای mini-GPT:", f"{n_params:,}")
for step in range(500):
    xb, yb = get_batch(Xtr)
    logits = model(xb)
    loss = F.cross_entropy(logits.reshape(-1, vocab), yb.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        with torch.no_grad():
            xb, yb = get_batch(Xva)
            vl = F.cross_entropy(model(xb).reshape(-1, vocab), yb.reshape(-1))
        print(f"step {step}: train_loss={loss.item():.3f}  val_loss={vl.item():.3f}")
```

```output
طول متن: 1115394 کاراکتر
پارامترهای mini-GPT: 421,697
step 0: train_loss=4.400  val_loss=4.311
step 100: train_loss=2.694  val_loss=2.667
step 200: train_loss=2.518  val_loss=2.499
step 300: train_loss=2.413  val_loss=2.461
step 400: train_loss=2.348  val_loss=2.390
```

دو عدد مبنا برای تفسیر: کف تصادفی برای واژگان ۶۵تایی $\ln 65 \approx 4.17$ است (loss شروع، دقیقاً همان‌جا)؛ و loss نهایی ~۲٫۴ یعنی مدل «شوکِ» هر کاراکتر بعدی را از ~۴٫۲ به ~۲٫۴ رسانده — اطلاعات واقعی یاد گرفته.

```python tf
# نسخه‌ی کوتاه Keras — برای اجرای سریع CPU؛ نسخه‌ی کامل در Colab GPU
import tensorflow as tf, numpy as np, urllib.request
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
text = urllib.request.urlopen(url).read().decode("utf-8")
chars = sorted(set(text)); vocab = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
arr = np.array([stoi[c] for c in text])
block, batch = 64, 64
def get_batch_tf():
    ix = np.random.randint(0, len(arr) - block - 1, batch)
    x = np.stack([arr[i:i+block] for i in ix]); y = np.stack([arr[i+1:i+block+1] for i in ix])
    return x, y
inp = tf.keras.layers.Input((block,))
t = tf.keras.layers.Embedding(vocab, 128)(inp)
p = tf.keras.layers.Embedding(block, 128)(tf.range(block))
t = t + p
t = tf.keras.layers.MultiHeadAttention(num_heads=4, key_dim=32)(t, t)
t = tf.keras.layers.LayerNormalization()(t)
t = tf.keras.layers.Dense(512, activation="gelu")(t)
t = tf.keras.layers.Dense(vocab)(t)
model = tf.keras.Model(inp, t)
model.compile(tf.keras.optimizers.AdamW(3e-4), tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
x, y = get_batch_tf()
model.fit(x, y, epochs=400, verbose=0)     # تکرار روی یک batch — فقط برای نمایش الگو
logits = model.predict(x[:1], verbose=0)
lv = float(tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y[:1], logits, from_logits=True)))
print("شکل logits:", logits.shape, "| loss نمونه:", round(lv, 4))
```

```output
شکل logits: (1, 64, 65) | loss نمونه: 1.1262
```

(این سلول TF عمداً یک نمایشِ «الگوی ساخت» است: فقط روی یک batch تکرار شده و loss=1.13 نشان می‌دهد همان batch را حفظ کرده — آموزش کامل را در Colab GPU با همان حلقه‌ی PyTorch نسخه‌ی متقارن انجام بده.)

### نمونه‌برداری و temperature

مدل برای هر قدم توزیع احتمال روی کاراکترها می‌دهد؛ **نمونه‌برداری** یعنی کشیدن از همان توزیع، و **temperature** ضریبی است که تیزی توزیع را تنظیم می‌کند: $p_i \propto \exp(z_i/T)$. با $T<1$ مطمئن‌تر و تکراری‌تر؛ با $T>1$ خلاق‌تر و بی‌دقتی‌تر:

```python
import numpy as np
logits = np.array([2.0, 1.0, 0.5, 0.1])
def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()
for T in (0.5, 1.0, 1.5):
    p = softmax(logits / T)
    print(f"T={T}: " + "  ".join(f"{v:.2f}" for v in p))
```

```output
T=0.5: 0.83  0.11  0.04  0.02
T=1.0: 0.57  0.21  0.13  0.09
T=1.5: 0.46  0.24  0.17  0.13
```

حالا از مدلِ آموزش‌دیده نمونه بگیر:

```python pytorch
model.eval()
ctx, _ = get_batch(Xtr, block=64, batch=1)
gen = ctx
with torch.no_grad():
    for _ in range(300):
        logits = model(gen[:, -64:])
        probs = F.softmax(logits[:, -1] / 0.8, dim=-1)
        nxt = torch.multinomial(probs, 1)
        gen = torch.cat([gen, nxt], dim=1)
print("نمونه‌ی تولیدشده با temperature=0.8:")
print("".join(itos[int(i)] for i in gen[0, -300:]))
```

```output
نمونه‌ی تولیدشده با temperature=0.8:
 the.

Whe ICENI'
HES:
The beay wher I the poire, se nofu mor thosig
And ing ler mor sar's peat oris beves me, wiolly agnd not,
Ande sit she the heg s the lul mand mak there ticin me:
Thes wat of thit me hem: touses yount her!
nor sof wint to may court abe Biesty omar wom auld liden.

HONGGORCIUS:
I
```

این خروجی زیباست، اگر درست بخوانی: ۵۰۰ قدم آموزش روی CPU، و مدل ساختار را گرفته — اسامی شخصیت‌ها با دو نقطه، سطرهای منظوم، طول خطوط شکسپیری، حتی ترکیب‌های انگلیسی‌نما. ولی کلمات هنوز خراب‌اند: «معنا» نیاز به آموزش خیلی طولانی‌تر و توکن‌های زیرکلمه‌ای دارد. در Colab GPU همین مدل را ۵ تا ۱۰ هزار قدم آموزش بده؛ متن خوانا می‌شود — خودت این پرش را ببین که بهترین درسِ «مقیاس» است.

> [!KEY] آموزش مدل زبانی = «پیش‌بینی قدم بعدی»
> کل آموزش فقط این بود: از متن، پنجره‌های ۶۴کاراکتری ببر؛ هدف، همان پنجره با یک قدم جابه‌جایی. هیچ برچسب انسانی نیست — **self-supervised**. همین اصل ساده در مقیاس، GPT می‌سازد (فصل ۱۳). و دوباره: ماسک علّی ضروری است؛ بدون آن مدل از پاسخ تقلب می‌کند و loss صفر می‌شود.

```video
title: Transformers, the tech behind LLMs | Deep Learning Chapter 5
channel: 3Blue1Brown
lang: en
url: https://www.youtube.com/watch?v=wjZofJX0v4M
embed: https://www.youtube-nocookie.com/embed/wjZofJX0v4M
desc: نمای کلی معماری Transformer با انیمیشن؛ تماشا قبل از خواندن بخش ۱ و ۴ شهود می‌دهد.
```

```video
title: Let's build GPT: from scratch, in code, spelled out
channel: Andrej Karpathy
lang: en
url: https://www.youtube.com/watch?v=kCc8FmEb1nY
embed: https://www.youtube-nocookie.com/embed/kCc8FmEb1nY
desc: ساخت همان mini-GPT این فصل، قدم‌به‌قدم و کامل — تماشایش بعد از نوشتن کد فصل عالی است. اصطلاح‌ها: bigram، block size، causal masking.
```

```video
title: درس یادگیری عمیق: ترانسفرمرها (بهار ۱۴۰۳، فارسی)
channel: درس دانشگاهی یادگیری عمیق فارسی
lang: fa
url: https://www.youtube.com/watch?v=t9RWcm6M8FQ
desc: تدریس دانشگاهی فارسی معماری Transformer؛ برای مرور بعد از فصل مناسب است.
```

## ۷. Encoder-only / Decoder-only / Encoder-Decoder

جدول بخش ۵ را حالا با یادگیری کامل بخوان: **BERT** فقط انکودر است و با ماسک‌کردن کلمات پیش‌آموزش دیده — برای «فهم»؛ **GPT** فقط دکودر با هدف «قدم بعدی» — برای «تولید»؛ **T5** هر دو را با وظایف متن به متن ترکیب می‌کند. انتخاب معماری = انتخاب نوع وظیفه، نه «کدام بهتر است». در فصل ۱۳ با بارگذاری و تنظیم دقیق همین خانواده‌ها عملی کار می‌کنیم.

> [!MISTAKE] اشتباه‌های رایج این فصل
> - فراموشی Positional Encoding: مدل بدون آن، کلمات جابه‌جاشده را یکسان می‌بیند.
> - در nn.MultiheadAttention فراموشی `attn_mask` در دکودر (تقلب از آینده) یا `batch_first=True`.
> - جمع ماسک به‌جای ضرب/where: scoreها با −۱e9 باید منفیِ بزرگ شوند؛ جمعِ صفر یعنی بدون ماسک.
> - sampling با temperature=0 در انتظار «کیفیت بهتر» — T→0 همان greedy است؛ متن تکراری می‌شود.
> - انتظار معنا از مدل ۴۰۰ هزار پارامتریِ بچ‌سطحِ ۵۰۰قدمی؛ معنا با مقیاس می‌آید.

:::lab

## تمرین‌ها

**تمرین ۱.** در mini-GPT، خط `+ self.pos(...)` را از forward حذف کن و فقط ۳۰۰ قدم آموزش بده. val_loss را با نسخه‌ی کامل مقایسه کن. تفسیر: بدون موقعیت، مدل چه می‌فهمد و چه نمی‌فهمد؟

<details><summary>پاسخ (راهنما)</summary>

loss پایین‌تر از تصادفی می‌آید (مدل از آمار هم‌نشینی کاراکترها استفاده می‌کند) ولی کف بالاتری دارد و متن تولیدی بی‌ساختارتر است — توالی‌های محلی مثل «th» را می‌آموزد ولی ساختار سطرها و شروع/پایان جمله را نمی‌تواند. این آزمایش، ضرورت PE را عددی نشان می‌دهد.
</details>

**تمرین ۲.** در بلوک دست‌ساز TF، `ln1(x + mha(x, x))` را به `x + ln1(mha(x, x))` تغییر بده — کدام نسخه pre-norm است؟ (راهنما: فصل ۸ و همین فصل)

<details><summary>پاسخ</summary>

نسخه‌ی دوم pre-norm است (نرمال‌سازی قبل از زیرلایه، residual بی‌واسطه). نسخه‌ی فعلی post-norm است. در پشته‌های عمیق pre-norm پایدارتر آموزش می‌بیند — برای همین GPT از آن استفاده می‌کند.
</details>

**تمرین ۳.** در سلول نمونه‌برداری، temperature را 0.3 و بعد 1.4 کن و از هر کدام یک نمونه بگیر. کدام متمرکزتر است؟ کدام «خلاق‌تر»؟ حدس بزن T=0 (greedy) چه متنی می‌دهد و آزمایش کن (torch.multinomial با probs یک‌هات).

<details><summary>پاسخ</summary>

T=0.3: متن تکراری و قفل روی دنباله‌های پرتکرار («the ... the ...»); T=1.4: پرش‌های عجیب‌تر و کلماتِ خراب‌تر. T=0 یعنی همیشه کاراکتر با بیشترین احتمال — deterministic؛ متن روان‌تر اما گاهی در حلقه‌های تکراری گیر می‌کند.
</details>

## کویز

```quiz
Q: چرا Transformer به Positional Encoding نیاز دارد؟
- برای کنترل نرخ یادگیری
+ چون توجه ذاتاً نسبت به ترتیب بی‌تفاوت است و بدون آن کلمات جابه‌جاشده یکسان دیده می‌شوند
- برای کاهش پارامترها
? PE با جمع روی embedding، امضای مکان را به هر قدم می‌دهد.
```

```quiz
Q: نقش FFN در بلوک Transformer چیست؟
- ارتباط توکن‌ها با هم
+ پردازش غیرخطیِ جداگانه‌ی هر توکن بعد از ترکیب اطلاعات توجه
- جلوگیری از overfitting
? attention اطلاعات را «می‌آورد»؛ FFN همان را per-token پردازش می‌کند.
```

```quiz
Q: در decoder-only (مثل GPT) با ماسک علّی، آموزش روی چه هدفی است؟
- بازسازی خود تصویر ورودی
+ پیش‌بینی توکن بعدی در همه‌ی موقعیت‌ها به‌طور موازی (هر قدم یک نمونه‌ی آموزشی)
- دسته‌بندی کل جمله
? همین هدف self-supervised در مقیاس، مدل‌های زبانی بزرگ می‌سازد.
```

```quiz
Q: temperature در نمونه‌برداری چه می‌کند؟
- تعداد قدم‌های تولید را کنترل می‌کند
+ توزیع احتمال را تیزتر (T<1) یا صاف‌تر (T>1) می‌کند
- مدل را قطعی می‌کند در هر حالت
? T→0 همان greedy؛ T بزرگ = خلاقیت/بی‌دقتی بیشتر.
```

## پروژه‌ی فصل

**«mini-GPT و تولید متن»**:
1. همین مدل را در Colab GPU تا val_loss ≤ ۱٫۶ آموزش بده (حدود ۵ هزار قدم؛ هر ۵۰۰ قدم ذخیره‌ی checkpoint)؛
2. منحنی train/val loss را بکش و «بهترین checkpoint» را نگه دار؛
3. تولید با سه temperature (0.5، 0.8، 1.2) و مقایسه‌ی کیفی در گزارش؛
4. یک آزمایش علمی: مدل بدون PE یا با یک block کوچک‌تر (۳۲) — اثر روی val_loss را گزارش کن؛
5. متن تولیدشده را صادقانه ارزیابی کن: ساختار درست اما معنا؟ کجای مقیاس (داده/پارامتر/قدم) کم است؟

## پرامپت برای ایجنت

```text agent
فصل «Transformer» را خوانده‌ام و mini-GPT را آموزش داده‌ام. لطفاً:
۱) ماتریس attention یک بلوک آموزش‌دیده‌ی من را بگیر و بپرس کدام سرها به الگوی «کلمه‌ی قبلی» و «شروع سطر» نگاه می‌کنند؛
۲) طراحی آزمایش‌های من (بدون PE، block کوچک‌تر) را نقد کن؛
۳) یک پیاده‌سازی block با bug بده (ماسک جمعی با صفر) تا دیباگش کنم؛
۴) برای تمرین تولید متن، راهبرد ارزیابی کیفی و گزارشم را بهتر کن.
```
