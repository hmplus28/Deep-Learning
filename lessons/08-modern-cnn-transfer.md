---
part: بخش دوم — بینایی و دنباله
summary: از VGG تا ResNet و ایده‌ی میان‌بر، سپس قدرت Transfer Learning: استخراج ویژگی و fine-tuning با ResNet18/MobileNetV2 روی داده‌ی واقعی گل‌ها، پایپ‌لاین و Augmentation، و Grad-CAM.
time: ۵ تا ۶ ساعت
level: متوسط
prereq: فصل ۷
project: طبقه‌بندی گل‌ها با مدل پیش‌آموزش‌دیده و گزارش Grad-CAM
---
# فصل ۸: CNNهای مدرن و Transfer Learning

## این فصل چرا مهم است؟

در فصل ۷ یک CNN از صفر ساختیم و با ۱۰ هزار تصویر به ~۸۱٪ رسیدیم. اما یک واقعیت را باید ببینیم: کسی که امروز یک مدل بینایی صنعتی می‌سازد، تقریباً هرگز از صفر آموزش نمی‌دهد. از یک مدل که قبلاً روی میلیون‌ها تصویر یاد گرفته **شروع می‌کند** و آن را برای مسئله‌ی خودش تنظیم می‌کند — به این **Transfer Learning** می‌گویند. با ۳۶۷۰ تصویرِ گل (که برای آموزش از صفر خیلی کم است)، همین تکنیک ما را به بالای ۸۸-۹۱٪ می‌رساند.

راه رسیدن به مدل‌های «پیش‌آموزش‌دیده» هم داستان مهمی دارد: چطور شبکه‌های ۱۰۰+ لایه ممکن شدند؟ پاسخ: معماری‌های مدرن. این فصل هر دو را با هم می‌بیند: اول معماری‌ها، بعد استفاده‌ی عملی از آن‌ها.

> [!SUMMARY] بعد از این فصل می‌توانی
> - ایده‌ی «بلوک» در VGG و «شاخه‌های موازی» در Inception را توضیح بدهی؛
> - بگویی ResNet چرا شبکه‌ی خیلی عمیق را ممکن کرد و residual block را بنویسی؛
> - تفاوت feature extraction و fine-tuning را بگویی و برای مسئله‌ی خودت کدام را انتخاب کنی؛
> - نرخ یادگیری را بین لایه‌ها متفاوت تنظیم کنی؛
> - پایپ‌لاین داده‌ی تصویری با Augmentation بسازی و با Keras/PyTorch مدل پیش‌آموزش‌دیده آموزش بدهی؛
> - با Grad-CAM ببینی مدل به کجای تصویر نگاه می‌کند.

## ۱. روند معماری‌ها

### VGG: تکرار یک بلوک ساده

پس از LeNet و AlexNet، در ۲۰۱۴ معماری **VGG** یک درس ماندگار داد: به‌جای طراحی لایه‌های متفاوت، یک **بلوک** استاندارد بساز (چند کانولوشن ۳×۳ + یک MaxPool) و آن را تکرار کن؛ با هر تکرار، تعداد کانال‌ها را دو برابر کن:

{{img:vgg.svg|معماری VGG: بلوک‌های تکرارشونده‌ی Conv-ReLU با MaxPooling بین آن‌ها؛ کانال‌ها لایه‌به‌لایه زیاد و ابعاد مکانی کم می‌شوند.|d2l}}

چرا دو کانولوشن ۳×۳ به‌جای یک ۵×۵؟ همان بحث فصل ۷: میدان دید یکسان (۵×۵)، پارامتر کمتر و یک ReLU بیشتر (غیرخطی بیشتر). VGG هنوز به‌خاطر سادگیِ ساختارش منبع عالی برای آموزش است.

```python pytorch
import torch, torch.nn as nn, torch.nn.functional as F

def vgg_block(nc_in, nc_out, n_conv):
    layers = []
    for _ in range(n_conv):
        layers += [nn.Conv2d(nc_in, nc_out, 3, padding=1), nn.ReLU()]
        nc_in = nc_out
    layers += [nn.MaxPool2d(2)]
    return nn.Sequential(*layers)

block = vgg_block(3, 64, 2)
print(block(torch.randn(1, 3, 64, 64)).shape)
```

```python tf
import tensorflow as tf

def vgg_block(nc_in, nc_out, n_conv):
    layers = []
    for _ in range(n_conv):
        layers += [tf.keras.layers.Conv2D(nc_out, 3, padding="same", activation="relu")]
        nc_in = nc_out
    layers += [tf.keras.layers.MaxPooling2D(2)]
    return tf.keras.Sequential(layers)

block = vgg_block(3, 64, 2)
print(tuple(block(tf.random.normal((1, 64, 64, 3))).shape))
```

```output
torch.Size([1, 64, 32, 32])
```

دقت کن ورودی ۶۴×۶۴ شد ۳۲×۳۲ (pooling) و کانال‌ها از ۳ به ۶۴ رسیدند — همان الگوی «مکانی↓، کانال↑».

### Inception: شاخه‌های موازی

**Inception/GoogLeNet** (۲۰۱۴) پرسش دیگری پرسید: «چرا باید خودمان انتخاب کنیم فیلتر ۳×۳ بهتر است یا ۵×۵ یا pooling؟» بلوک Inception هر چهار را **موازی** اجرا می‌کند و خروجی‌ها را در بعد کانال به هم می‌چسباند؛ شبکه در آموزش خودش می‌فهمد به کدام مقیاس‌ها بیشتر «توجه» کند. ایده‌ی «شاخه‌های موازی که بعد ادغام می‌شوند» بعداً در خیلی از معماری‌ها (از ResNeXt تا چند بخش Transformer) بازآمد.

## ۲. ResNet و اتصال میان‌بر

### چرا شبکه‌ی عمیق‌تر گاهی بدتر می‌شود

منطق می‌گوید لایه‌ی بیشتر = ظرفیت بیشتر = نتیجه بهتر. اما آزمایش‌ها چیزی دیگر می‌گفتند: یک شبکه‌ی ۵۶لایه‌ی معمولی، روی داده‌ی آموزش هم بدتر از ۲۰لایه‌اش بود — نه overfitting، بلکه **نمی‌توانست حتی آموزش بخورد**. مشکل: در backprop، گرادیان باید از ده‌ها ضرب عبور کند و حتی با BN، مسیرِ «یاد گرفتنِ تابع همانی» (که لایه‌های اضافه حداقل باید یاد بگیرند تا ضرر نکنند) به‌طرز عجیبی سخت بود.

### ایده‌ی میان‌بر: راه مستقیم برای گرادیان

**ResNet** (۲۰۱۵) راه‌حل ساده و درخشانی داشت: به خروجی بلوک، ورودی را هم **اضافه** کن:

$$y = F(x) + x$$

حالا اگر بلوک چیزی مفیدی یاد نگرفته باشد، کافی است $F(x)$ را به سمت صفر برود — بلوک عملاً «همانی» می‌شود و به شبکه آسیب نمی‌زند. و در backprop، گرادیان از همان میان‌بر مستقیم عبور می‌کند: $1 + \partial F/\partial x$ — جمله‌ی «۱» یعنی همیشه یک مسیر باز برای گرادیان هست؛ مشکل vanishing در شبکه‌های بسیار عمیق عملاً حل شد. شبکه‌های ۱۵۲لایه‌ای ممکن شدند و ResNet هنوز اسکلتِ خیلی از مدل‌های بینایی است.

{{img:resnet-block.svg|بلوک ResNet: دو کانولوشن با یک میان‌بر که ورودی را مستقیم به خروجی اضافه می‌کند؛ بعد از جمع، ReLU.|d2l}}

```python pytorch
import torch, torch.nn as nn, torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
    def forward(self, x):
        return F.relu(x + self.c2(F.relu(self.c1(x))))   # میان‌بر: ورودی به خروجی «اضافه» می‌شود

rb = ResBlock(32)
print(rb(torch.randn(1, 32, 56, 56)).shape)
```

```python tf
import tensorflow as tf

def res_block(x, ch):
    y = tf.keras.layers.Conv2D(ch, 3, padding="same", activation="relu")(x)
    y = tf.keras.layers.Conv2D(ch, 3, padding="same")(y)
    return tf.keras.layers.ReLU()(x + y)                 # میان‌بر

x = tf.random.normal((1, 56, 56, 32))
print(tuple(res_block(x, 32).shape))
```

```output
torch.Size([1, 32, 56, 56])
```

یک جزئیات مهم: جمع کردن $F(x)+x$ فقط وقتی ممکن است که ابعاد و کانال‌ها یکسان باشند. اگر بعد از بلوک بخواهی کانال را دو برابر کنی، میان‌بر یا padding می‌گیرد یا با یک کانولوشن ۱×۱ ورودی را «هم‌اندازه» می‌کند (به این‌ها میان‌بر غیرهمانی گفته می‌شود).

> [!THINK] کمی فکر کن
> اگر به‌جای «اضافه کردن»، میان‌بر را «الحاق (concat)» می‌کردیم چه می‌شد؟ خروجی هر بلوک پهن‌تر می‌شد و پارامترهای بعدی هم؛ شبکه‌های DenseNet دقیقاً همین را کردند و برای مدل‌های کوچک جالب است — ایده‌ی واحد «لایه‌ها نباید در هزینه‌ی اطلاعاتِ قبلی، از نو بسازند».

## ۳. Transfer Learning

حالا اصل ماجرا. شبکه‌ای مثل ResNet18 را روی ImageNet (۱٫۲ میلیون تصویر، ۱۰۰۰ کلاس) آموزش داده‌اند؛ لایه‌های اولش آشکارسازهای لبه/رنگ/بافت و لایه‌های میانی‌اش شکل‌ها و قطعات‌اند — دانشی که تقریباً برای «هر» مسئله‌ی تصویری مفید است. دو راه استفاده:

> [!DEF] تعریف: دو راهبرد
> **Feature Extraction (استخراج ویژگی)**: بدنه‌ی مدل منجمد می‌شود (`requires_grad=False` / `trainable=False`)؛ فقط یک سرِ جدید (لایه‌ی خروجی برای کلاس‌های خودت) آموزش می‌بیند. سریع، کم‌داده، کم‌ریسکِ overfitting.
> **Fine-tuning (تنظیم دقیق)**: بعد از آموزش سر، بخشی از بدنه را با **نرخ یادگیری کوچک** باز می‌کنی تا با داده‌ی تو هم تطبیق پیدا کند. داده‌ی بیشتر و دوره‌های بیشتر می‌خواهد ولی معمولاً دقت بالاتر.

### چه زمانی کدام؟

| وضعیت | راهبرد |
|---|---|
| داده‌ی کم (چند صد تا چند هزار) + مسئله شبیه ImageNet (اشیاء/عکس طبیعی) | فقط feature extraction — معمولاً کافی است |
| داده‌ی متوسط + تفاوت دامنه (تصویر پزشکی، سنجش از دور) | سر آموزش ← بعد آخرین بلوک با نرخ کوچک باز شود |
| داده‌ی زیاد + دامنه‌ی خیلی متفاوت | fine-tuning گسترده‌تر یا حتی آموزش از صفر |

قانون طلایی نرخ یادگیری لایه‌ها: **سرِ جدید نرخ بزرگ‌تر (مثلاً ۱e-3)، لایه‌های باز‌شده‌ی بدنه نرخ کوچک‌تر (مثلاً ۱e-4 یا کمتر)** — دانشِ عمومی بدنه را «تکان شدید» نده؛ فقط تطبیق بده. در PyTorch این کار با گروه‌های پارامتر در optimizer انجام می‌شود؛ در Keras با منجمدکردن انتخابی لایه‌ها و یک نرخ واحدِ کوچک برای مرحله‌ی fine-tune.

```video
title: Using Transfer Learning With Neural Networks (PyTorch)
channel: deeplizard
lang: en
url: https://www.youtube.com/watch?v=WhD4iDEW4w4
embed: https://www.youtube-nocookie.com/embed/WhD4iDEW4w4
desc: پیاده‌سازی گام‌به‌گام transfer learning با PyTorch. اصطلاح‌های موردنیاز: pretrained model، freezing، fine-tuning.
```

```video
title: آموزش یادگیری انتقال Transfer Learning (فارسی)
channel: آموزش یادگیری انتقال (آپارات)
lang: fa
url: https://www.aparat.com/v/n51w2qo
desc: توضیح فارسی مفهوم یادگیری انتقالی برای تثبیت این بخش.
```

```video
title: آموزش یادگیری انتقال Transfer Learning (فارسی، یوتیوب)
channel: ویدئوی فارسی آموزش یادگیری انتقال
lang: fa
url: https://www.youtube.com/watch?v=GL_qxUKX1uo
desc: توضیح فارسی ایده‌ی fine-tuning و استخراج ویژگی؛ جایگزین/مکمل ویدئوی آپارات بالا.
```

## ۴. پایپ‌لاین داده و Augmentation برای تصویر

با مدل پیش‌آموزش‌دیده، پایپ‌لاین ورودی باید **همان قراردادهای آموزش اولیه‌ی مدل** را رعایت کند؛ وگرنه مدل وارد ورودیِ «غریبه» می‌شود و به‌جای کمک، ضرر می‌کند. این‌جا سه قانون وجود دارد که در آزمایش همین فصل نقش اصلی دارند:

1. **نرمال‌سازی مطابق مدل**: ResNet18 با میانگین/انحراف ImageNet (`[0.485,…]`/`[0.229,…]`) و MobileNetV2 با بازه‌ی `[-1, 1]`. اگر این را جا بیندازی، دقت به‌طرز عجیبی می‌ریزد (در آزمایش زیر با عدد واقعی می‌بینی!).
2. **اندازه‌ی ورودی**: ۲۲۴×۲۲۴ برای ResNet؛ MobileNetV2 از اندازه‌های کوچک‌تر هم پشتیبانی می‌کند (ما ۱۶۰ می‌گذاریم تا روی CPU سریع بماند).
3. **Augmentation فقط روی داده‌ی آموزش**: چرخش جزئی، برش تصادفی، آینه‌ی افقی. روی val/test نه!

```python pytorch
from torchvision import transforms as T
train_tf = T.Compose([
    T.RandomResizedCrop(224, scale=(0.8, 1.0)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])   # قرارداد ImageNet
eval_tf = T.Compose([T.Resize(232), T.CenterCrop(224), T.ToTensor(),
                     T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
```

```python tf
aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.03),
    tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)])   # بازه‌ی [-1,1] برای MobileNetV2
```

> [!TIP] ترتیب در Keras
> در Keras لایه‌های augmentation/نرمال‌سازی را می‌توانی **داخل مدل** بگذاری؛ در آموزش فعالند و در `predict` خودکار خاموش می‌شوند — یک منبع کم‌حاشیه‌خطا که «پیش‌پردازش» را همراه مدل جابه‌جا می‌کند.

## ۵. پروژه: طبقه‌بندی گل‌ها (tf_flowers)

داده: مجموعه‌ی **tf_flowers** — ۳۶۷۰ عکس رنگی از ۵ نوع گل؛ برای آموزش از صفر خیلی کم است، برای transfer learning مناسب. اول داده را دانلود می‌کنیم (در Colab همان‌جا می‌آید):

```python
import tensorflow as tf, pathlib
path = tf.keras.utils.get_file("flower_photos",
    origin="https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz",
    untar=True)
DATA_DIR = pathlib.Path(path) / "flower_photos"
print("مسیر داده:", DATA_DIR)
```

### PyTorch: استخراج ویژگی با ResNet18

استراتژی این‌جا آموزشی و سریع است: ویژگی ۵۱۲بعدی هر تصویر را **یک بار** با بدنه‌ی منجمد استخراج می‌کنیم و فقط یک لایه‌ی خطی را روی آن آموزش می‌دهیم — روی CPU هم سبک است:

```python pytorch
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import datasets, transforms, models
device = "cuda" if torch.cuda.is_available() else "cpu"

tfm = transforms.Compose([transforms.Resize(232), transforms.CenterCrop(224), transforms.ToTensor(),
                          transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
ds = datasets.ImageFolder(DATA_DIR, tfm)
classes = ds.classes
print("کلاس‌ها:", classes, "| تعداد تصاویر:", len(ds))
ntr = int(0.8 * len(ds))
tr, va = torch.utils.data.random_split(ds, [ntr, len(ds) - ntr], generator=torch.Generator().manual_seed(0))

backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(device).eval()
backbone.fc = nn.Identity()   # بردار ویژگی ۵۱۲بعدی به‌جای خروجی ۱۰۰۰کلاسه‌ی ImageNet

@torch.no_grad()
def extract(split):
    X, Y = [], []
    for i in range(len(split)):
        img, lab = split[i]
        f = backbone(img[None].to(device))             # استخراج ویژگی ۵۱۲بعدی
        X.append(f.flatten(1).squeeze(0).cpu()); Y.append(lab)
    return torch.stack(X), torch.tensor(Y)

print("استخراج ویژگی آموزش...")
Xtr, ytr = extract(tr)
print("استخراج ویژگی اعتبارسنجی...")
Xva, yva = extract(va)
print("shape ویژگی هر تصویر:", tuple(Xtr.shape[1:]))

head = nn.Linear(512, len(classes)).to(device)
opt = torch.optim.Adam(head.parameters(), lr=1e-3)
for ep in range(20):
    head.train(); perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i+128]
        xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
        loss = F.cross_entropy(head(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        va_acc = (head(Xva.to(device)).argmax(1).cpu() == yva).float().mean().item()
print(f"دقت اعتبارسنجی بعد از {ep+1} epoch فقط آموزشِ سر: {va_acc:.3f}")
```

```output
کلاس‌ها: ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips'] | تعداد تصاویر: 3670
استخراج ویژگی آموزش...
استخراج ویژگی اعتبارسنجی...
shape ویژگی هر تصویر: (512,)
دقت اعتبارسنجی بعد از 20 epoch فقط آموزشِ سر: 0.910
```

> [!KEY] نتیجه
> با **۳۶۷۰** تصویر و فقط آموزشِ یک لایه‌ی خطی: **۹۱٪**. همان CNN فصل ۷ روی ۱۰ هزار تصویرِ ساده‌تر (خاکستری ۲۸×۲۸) به ۸۱٪ رسید. این قدرت دانشِ پیش‌آموزش‌دیده است — و کل محاسبه‌ی سنگین (استخراج ویژگی) فقط یک بار انجام می‌شود.

### Keras: MobileNetV2 با tf.data

حالا همان کار با پایپ‌لاین استاندارد Keras — و یک داستان مهم از خطای واقعی:

```python tf
import tensorflow as tf, pathlib
IMG, BS = 160, 32
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training", seed=0,
    image_size=(IMG, IMG), batch_size=BS)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=0,
    image_size=(IMG, IMG), batch_size=BS)
print("کلاس‌ها:", train_ds.class_names)

base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3),
    include_top=False, weights="imagenet", pooling="avg")
base.trainable = False                       # feature extraction: بدنه منجمد
model = tf.keras.Sequential([tf.keras.layers.Rescaling(1.0/127.5, offset=-1),
    base, tf.keras.layers.Dense(5)])   # ورودی [-1,1] مطابق پیش‌آموزش MobileNetV2
model.compile(tf.keras.optimizers.Adam(1e-3),
              tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
h = model.fit(train_ds.prefetch(tf.data.AUTOTUNE),
              validation_data=val_ds.prefetch(tf.data.AUTOTUNE), epochs=8, verbose=2)
print("دقت اعتبارسنجی:", round(h.history["val_accuracy"][-1], 3))
```

```output
Found 3670 files belonging to 5 classes.
Using 2936 files for training.
Found 3670 files belonging to 5 classes.
Using 734 files for validation.
کلاس‌ها: ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']
Epoch 8/8
دقت اعتبارسنجی: 0.88
```

> [!KEY] درس پایپ‌لاین (از خطای واقعی!)
> در اولین اجرای همین سلول، لایه‌ی `Rescaling` را فراموش کرده بودم و ورودی بازه‌ی `[0,255]` به MobileNetV2 می‌رسید — مدلی که با `[-1,1]` پیش‌آموزش دیده. نتیجه؟ دقت اعتبارسنجی فقط **۶۵٫۳٪**. با همان مدل و همان داده و همان epochها، فقط با اصلاح نرمال‌سازی: **۸۸٪**. این یعنی «پایپ‌لاین باید قراردادهای مدل را رعایت کند» یک توصیه‌ی کلی نیست؛ چند ده درصد دقت تعیین می‌کند. (تفاوت با ۹۱٪ PyTorch هم طبیعی است: ورودی ۱۶۰ در برابر ۲۲۴ با CenterCrop استاندارد و epochهای بیشتر برای head.)

### الگوی fine-tuning (مرحله‌ی بعد)

وقتی از feature extraction راضی شدی و اگر داده‌ات کافی است، بخشی از بدنه را با نرخ کوچک باز کن. الگو را ببین (اجرا نمی‌خواهد؛ فقط ساختار مهم است، ولی این‌جا هم اجرا می‌شود):

```python pytorch
from torchvision import models
net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for p in net.parameters(): p.requires_grad = False          # بدنه منجمد
net.fc = nn.Linear(512, 5)                                   # سر جدید
for p in net.fc.parameters(): p.requires_grad = True
n_trainable = sum(p.requires_grad for p in net.parameters())
print("پارامترهای قابل‌آموزش با سرِ منجمد:", n_trainable)

# مرحله‌ی بعد (fine-tuning): باز کردن بدنه با نرخ‌های متفاوت
for p in net.layer4.parameters(): p.requires_grad = True
opt = torch.optim.AdamW([
    {"params": net.layer4.parameters(), "lr": 1e-4},        # بدنه: نرخ کوچک
    {"params": net.fc.parameters(),     "lr": 1e-3},        # سر: نرخ بزرگ‌تر
])
groups = {g["lr"]: sum(p.numel() for p in g["params"]) for g in opt.param_groups}
print("پارامتر هر گروه:", {f"lr={k}": f"{v:,}" for k, v in groups.items()})
```

```output
پارامترهای قابل‌آموزش با سرِ منجمد: 2
پارامتر هر گروه: {'lr=0.0001': '8,393,728', 'lr=0.001': '2,565'}
```

```python tf
IMG = 160
base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
base.trainable = True
for l in base.layers[:100]: l.trainable = False          # فقط لایه‌های انتهایی باز می‌شوند
model = tf.keras.Sequential([base,
    tf.keras.layers.GlobalAveragePooling2D(), tf.keras.layers.Dense(5)])
model.compile(tf.keras.optimizers.Adam(1e-5),            # نرخ خیلی کوچک برای بدنه
              tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
print("لایه‌های بازِ بدنه:", sum(l.trainable for l in base.layers), "از", len(base.layers))
```

```output
لایه‌های بازِ بدنه: 54 از 154
```

## ۶. تفسیرپذیری: Grad-CAM

مدل می‌گوید «این تصویر dandelion است» — ولی **کجای تصویر** را برای این تصمیم دید؟ **Grad-CAM** این را با خود گرادیان جواب می‌دهد: گرادیانِ کلاسِ هدف را به آخرین لایه‌ی کانولوشن برگردان؛ اهمیت هر کانال = میانگین گرادیان‌های مکانی‌اش؛ بعد میانگین وزن‌دارِ activationها با آن وزن‌ها = نقشه‌ی گرمای ۷×۷ (برای ResNet18 با ورودی ۲۲۴). جاهایی که مدل برای «گل» دقت کرده باید روشن باشد:

```python pytorch
acts, grads = [], []
def fwd_hook(m, i, o): acts.append(o.detach())
def bwd_hook(m, gi, go): grads.append(go[0].detach())
layer = backbone.layer4[-1].conv2
h1 = layer.register_forward_hook(fwd_hook)
h2 = layer.register_full_backward_hook(bwd_hook)

img, lab = va[0]
logits = head(backbone(img[None].to(device)))       # backbone → ویژگی → head → logits
logits[0, lab].backward()
A, dA = acts[0][0], grads[0][0]                    # هر دو (512, 7, 7)
w = dA.mean(dim=(1, 2))                            # اهمیت هر کانال
cam = F.relu((w[:, None, None] * A).sum(0))        # نقشه‌ی ۷×۷
cam = (cam - cam.min()) / (cam.max() - cam.min())
print("برچسب واقعی:", classes[lab], "| پیش‌بینی:", classes[int(logits[0].argmax())])
print("شکل CAM:", tuple(cam.shape), "| محل بیشترین توجه (سطر, ستون):", [int(v) for v in torch.unravel_index(cam.argmax(), cam.shape)])
h1.remove(); h2.remove()
```

```output
برچسب واقعی: dandelion | پیش‌بینی: dandelion
شکل CAM: (7, 7) | محل بیشترین توجه (سطر, ستون): [3, 1]
```

برای دیدن نقشه، در نوت‌بوک CAM را به اندازه‌ی تصویر بزرگ کن و روی آن بگذار:

```python
import matplotlib.pyplot as plt
heat = torch.nn.functional.interpolate(cam[None, None], size=(224, 224), mode="bilinear")[0, 0]
plt.imshow(heat.numpy(), cmap="inferno", alpha=0.55)   # روی نمایش خود عکس overlay می‌شود
plt.axis("off"); plt.show()
```

> [!MED] چرا Grad-CAM در پزشکی حیاتی است
> اگر مدل «ضایعه‌ی مشکوک» می‌گوید ولی نقشه‌ی توجه‌اش گوشه‌ی تصویرِ بی‌ربط یا فلزِ دستگاه است، مدل احتمالاً shortcut آموخته — همان نشت/سوگیری فصل ۵ و ۶. در گزارش‌های مدل پزشکی، Grad-CAM (یا مشابه‌هایش) نه «اثر درستی»، بلکه یک **بررسی سلامت رفتار** است؛ تصمیم نهایی همیشه با متخصص و با داده‌ی مستقل.

در Keras همین منطق با `GradientTape` نوشته می‌شود: `with tf.GradientTape() as tape: logits = model(img); tape.watch(...)` و بعد همان میانگین وزن‌دار activation×gradient؛ کل الگو یک‌به‌یک قابل‌انتقال است.

## ۷. تغییر دامنه در پزشکی

تمام قدرت transfer learning با یک شرط بزرگ می‌آید: **شباهت دامنه‌ی مبدأ و مقصد**. ImageNet عکس طبیعی رنگی است؛ رادیوگرافی خاکستری با توزیع شدت کاملاً متفاوت است. تجربه‌ی عملی:

- حتی برای دامنه‌های دور، مبدأ معمولاً بهتر از صفر است — ولی «کدام لایه‌ها را وصل کنیم» مسئله‌ی آزمایش است؛ گاهی فقط نیمه‌ی اول شبکه مفید است.
- domain shift (فصل ۵) این‌جا خودش را نشان می‌دهد: مدلِ تنظیم‌شده روی دستگاه A ممکن است روی دستگاه B افت کند؛ اعتبارسنجی روی داده‌ی بیرونی استاندارد طلایی گزارش‌های پزشکی است.
- برای داده‌ی پزشکی خودپردازش (self-supervised pretraining) روی داده‌های بی‌برچسبِ همان دامنه، راهبردی به‌روز و مؤثر است — در فصل ۱۴ با ایده‌ی «آموزش بدون برچسب» آشنا می‌شویم.

> [!MISTAKE] اشتباه‌های رایج این فصل
> - فراموشی نرمال‌سازی مدل پیش‌آموزش‌دیده (با عدد واقعی دیدی چه می‌کند).
> - fine-tuning کل بدنه با نرخ بزرگ — دانش ImageNet را نابود می‌کند؛ نرخ لایه‌ای را رعایت کن.
> - Augmentation روی val/test.
> - تفسیر Grad-CAM به‌عنوان «اثر درستی مدل» — فقط ابزار بازبینی رفتار است.
> - مقایسه‌ی دو مدل با پایپ‌لاین‌های متفاوت (۲۲۴+CenterCrop در برابر ۱۶۰) و نتیجه‌گیری درباره‌ی «بهتر بودن» معماری.

:::lab

## تمرین‌ها

**تمرین ۱.** در سلول PyTorch، خط `backbone.fc = nn.Identity()` را حذف کن و extract را اجرا کن. چه خطایی می‌گیری و چرا؟ (راهنما: shape خروجی ResNet18 کامل چیست؟)

<details><summary>پاسخ</summary>

خطای matmul: خروجی backbone (1, 1000) است (لایه‌ی fc پیش‌فرض ImageNet) و head ما (512→5) با 1000 سازگار نیست. Identity کردن یعنی «لایه‌ی دسته‌بندی ImageNet را بردار و بردار ویژگی ۵۱۲بعدی را نگه دار».
</details>

**تمرین ۲.** در سلول Keras، `Rescaling` را عمداً حذف کن و فقط ۳ epoch اجرا کن؛ دقت val را با اجرای کامل مقایسه کن. این آزمایش چه چیزی را ثابت می‌کند؟

<details><summary>پاسخ (راهنما)</summary>

باید چیزی حدود ۶۰-۶۵٪ ببینی (اجرای فصل: ۶۵٫۳٪) در برابر ۸۸٪ با نرمال‌سازی درست. ثابت می‌کند که وقتی از مدل پیش‌آموزش‌دیده استفاده می‌کنی، پایپ‌لاینِ ورودی بخشی از «مدل» است، نه جزئیات جانبی.
</details>

**تمرین ۳.** در بلوک Residual، اگر به‌جای جمع، خروجی را با ورودی «میانگین» بگیریم (`(F(x)+x)/2`)، مسیر گرادیان در backprop چه تغییری می‌کند؟ راهنما: ضریب روی مسیر میان‌بر چه می‌شود؟

<details><summary>پاسخ</summary>

میان‌بر می‌شود ½·x؛ در backprop جمله‌ی مستقیم گرادیان ½ می‌شود (به‌جای ۱). عملاً گرادیانِ عبوری از میان‌بر نصف می‌شود و مزیت «مسیرِ باز و کامل» تضعیف می‌گردد؛ برای همین جمعِ ساده با ضریب ۱ انتخاب درست‌تری است. (به این بحث «rescaling روی shortcut» در ادبیات ResNet اشاره شده است.)
</details>

## کویز

```quiz
Q: تفاوت اصلی feature extraction با fine-tuning چیست؟
- در fine-tuning از مدل بدون وزن استفاده می‌شود
+ در feature extraction بدنه منجمد است و فقط سر آموزش می‌بیند؛ در fine-tuning بخشی از بدنه با نرخ کوچک باز می‌شود
- feature extraction فقط برای متن است
? انتخاب بین این دو با میزان داده و شباهت دامنه تعیین می‌شود.
```

```quiz
Q: چرا در ResNet «اضافه کردن» میان‌بر گرادیان را نجات می‌دهد؟
- چون تعداد پارامترها را کم می‌کند
+ چون گرادیان یک مسیر مستقیم با ضریب ۱ به لایه‌های قبلی دارد
- چون ReLU را حذف می‌کند
? جمله‌ی ۱ در 1+∂F/∂x یعنی گرادیان حتی اگر F مفید نباشد، سرکوب نمی‌شود.
```

```quiz
Q: مدل پیش‌آموزش‌دیده‌ای با نرمال‌سازی خاص خودش (مثلاً [-1,1]) را با ورودی [0,255] آموزش بدهی، انتظار داری چه شود؟
- هیچ؛ مدل خودش تطبیق می‌یابد
- فقط کمی کند شدن آموزش
+ افت شدید دقت، چون توزیع ورودی با آنچه مدل یاد گرفته سازگار نیست
? در آزمایش فصل همین باعث افت از ۸۸٪ به ۶۵٪ شد.
```

```quiz
Q: Grad-CAM چه چیزی را نشان می‌دهد؟
- دقت مدل روی هر کلاس
+ نقشه‌ی گرمای ناحیه‌های مؤثر تصویر در تصمیم کلاس هدف، از activation و گرادیان آخرین لایه‌ی کانولوشن
- وزن‌های لایه‌ی اول
? ابزار بازبینی رفتار است؛ نه اثبات صحت مدل.
```

## پروژه‌ی فصل

**«طبقه‌بندی گل‌ها با مدل پیش‌آموزش‌دیده»**:
1. Pipeline کامل بساز: train_tf با Augmentation، eval_tf بدون آن (فقط PyTorch؛ در Keras با لایه‌های داخل مدل)؛
2. مدل را با MobileNetV2/ResNet18 به دقت val ≥ ۹۰٪ برسان (fine-tuning آخرین بلوک مجاز است)؛
3. برای ۱۰ تصویر اشتباه، Grad-CAM رسم کن و الگوی اشتباه‌ها را در یک پاراگراف تحلیل کن؛
4. گزارش: جدول سه پیکربندی (head-only، +augmentation، +fine-tune) با دقت val؛ یادداشت محدودیت‌ها (کلاس‌های مشابه، کوچکی داده).
5. اگر GPU در Colab داری، همان پروژه را با ورودی ۲۲۴ تکرار کن و اثر رزولوشن را گزارش کن.

## پرامپت برای ایجنت

```text agent
فصل «CNNهای مدرن و Transfer Learning» را خوانده‌ام. لطفاً:
۱) برای مسئله‌ی من (توضیح می‌دهم: نوع داده، تعداد نمونه) بگو کدام راهبرد — feature extraction یا fine-tuning — و با چه نرخ‌های لایه‌ای؛
۲) یک تمرین حسابی درباره‌ی تعداد پارامتر بلوک VGG در برابر بلوک Residual بده تا خودم حساب کنم؛
۳) کد Grad-CAM من را نقد کن (لایه‌ی هدف، جهت گرادیان‌ها)؛
۴) در پروژه‌ی فصل، طراحی آزمایشم را نقد کن.
```
