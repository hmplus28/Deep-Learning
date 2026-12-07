---
part: بخش اول — هسته‌ی یادگیری عمیق
summary: درست سنجیدن مدل: ماتریس درهم‌ریختگی، Precision/Recall، ROC و AUC، داده‌ی نامتوازن، پیش‌پردازش داده‌ی جدولی و یک پروژه‌ی کامل پزشکی روی داده‌ی واقعی — از baseline تا انتخاب آستانه.
time: ۵ تا ۶ ساعت
level: متوسط
prereq: فصل ۳ تا ۵
project: پیش‌بینی بدخیمی با گزارش کامل متریک‌ها
---
# فصل ۶: ارزیابی، متریک‌ها و پروژه‌ی داده‌ی جدولی

## این فصل چرا مهم است؟

در فصل‌های قبل معیارمان «دقت (Accuracy)» بود؛ همه‌جا یک عدد. اما یک سؤال ساده این عدد را زیر سؤال می‌برد: فرض کن بیماری‌ای با شیوع ۱٪ غربالگری می‌شود و مدلی ساخته‌ای که همیشه می‌گوید «سالم». دقتش ۹۹٪ است! هیچ بیماری را پیدا نکرده ولی ۹۹٪. این یعنی Accuracy به‌تنهایی می‌تواند شما را کاملاً گول بزند — به‌خصوص در پزشکی که معمولاً کلاس «مهم» همان کلاسِ کمیاب است.

در این فصل یاد می‌گیریم مدل را **درست** بسنجیم: ماتریس درهم‌ریختگی و متریک‌های خفاش‌بین (Recall و Precision و هم‌خانواده‌هایشان)، منحنی ROC و مفهوم آستانه‌ی تصمیم، و بعد همه‌ی این‌ها را در یک پروژه‌ی واقعی روی داده‌ی جدولی نمونه‌های تومور به کار می‌بریم — از پیش‌پردازش تا baseline و MLP و گزارش نهایی.

> [!SUMMARY] بعد از این فصل می‌توانی
> - توضیح بدهی چرا Accuracy روی داده‌ی نامتوازن فریبنده است؛
> - ماتریس درهم‌ریختگی را بخوانی و Sensitivity، Specificity، Precision و F1 را محاسبه و تفسیر کنی؛
> - نقش آستانه‌ی تصمیم را بفهمی و بر اساس «هزینه‌ی خطاها» انتخابش کنی؛
> - ROC/AUC و منحنی Precision-Recall را بخوانی؛
> - با class weight و نمونه‌برداری مجدد داده‌ی نامتوازن را مدیریت کنی؛
> - داده‌ی جدولی را درست پیش‌پردازش کنی (مقیاس‌دهی، ویژگی دسته‌ای، مقدار گمشده) و بدون نشت؛
> - یک پروژه‌ی کامل را با baseline، MLP، دیباگ و گزارش متریک‌ها اجرا کنی.

## ۱. چرا Accuracy کافی نیست؟

بیایید با یک حساب ساده شروع کنیم. بیماری با شیوع ۱٪: از ۱۰٬۰۰۰ نفر فقط ۱۰۰ نفر بیمارند. مدلِ «همه سالم‌اند» ۹٬۹۰۰ نفر را درست می‌گوید و فقط ۱۰۰ بیمار واقعی را از دست می‌دهد؛ دقتش = ۹۹٪. اگر همین مدل را با «دقت» به مدیر بیمارستان معرفی کنی چه می‌شود؟ عدد عالی، کاربرد صفر.

درس بزرگ‌تر این است: **هر متریک یک زاویه‌ی دید است و انتخاب متریک، یک تصمیمِ دامنه‌ای است نه فنی.** برای غربالگری پزشکی، از دست دادن بیمار (FN) خیلی گران‌تر از هشدار اشتباه (FP) است؛ برای فیلتر اسپم برعکس. پس قبل از انتخاب متریک بپرس: «کدام خطا برای کاربرِ نهایی گران‌تر است؟»

## ۲. ماتریس درهم‌ریختگی و متریک‌ها

### چهار خانه که همه‌چیز را می‌گویند

برای دسته‌بندی دودویی، پیش‌بینی‌های مدل در کنار واقعیت یک جدول ۲×۲ می‌سازند؛ به آن **ماتریس درهم‌ریختگی (Confusion Matrix)** می‌گویند. بیایید با یک مثال ملموس حساب کنیم: مدل غربالگری روی ۲۰۰ بیمار ارزیابی شده؛ ۴۰ نفر واقعاً بیمارند. مدل ۴۰ نفر از بیمارها را «بیمار» پیش‌بینی کرده که ۳۰ نفرش درست بوده و ۱۰ نفر را از دست داده؛ و ۱۶۰ نفر سالم را ۱۵ بار اشتباهاً «بیمار» زده است. کلاس مثبت = «بیمار» (چیزی که دنبالش هستیم):

{{fig:roc-cm|چپ: ماتریس درهم‌ریختگی مثال عددی فصل — TP و TN سبز، FN (بیمارِ از دست‌رفته) قرمز، FP (هشدار اشتباه) نارنجی. راست: منحنی ROC؛ خط مورب یعنی مدل تصادفی، و AUC مساحت زیر منحنی است. (شکل اختصاصی دوره)}}

حالا متریک‌ها را از همین چهار عدد می‌سازیم. با کد حسابشان می‌کنیم تا هم فرمول‌ها بمانند و هم ببینی چطور از خانه‌های ماتریس درمی‌آیند:

```python
TP, FN, FP, TN = 30, 10, 15, 145
sens = TP / (TP + FN); spec = TN / (TN + FP); prec = TP / (TP + FP)
f1 = 2 * prec * sens / (prec + sens); acc = (TP + TN) / (TP + FN + FP + TN)
print(f"Sensitivity (Recall) = {sens:.3f}")
print(f"Specificity          = {spec:.3f}")
print(f"Precision            = {prec:.3f}")
print(f"F1                   = {f1:.3f}")
print(f"Accuracy             = {acc:.3f}")
```

```output
Sensitivity (Recall) = 0.750
Specificity          = 0.906
Precision            = 0.667
F1                   = 0.706
Accuracy             = 0.875
```

> [!KEY] هر متریک یک سؤال است
> - **Sensitivity / Recall (حساسیت، فراخوانی)** = TP/(TP+FN): «از همه‌ی بیمارانِ واقعی، چند نفر را پیدا کردم؟»
> - **Specificity (ویژگی)** = TN/(TN+FP): «از سالم‌ها، چند نفر را آرام گذاشتم؟»
> - **Precision (دقت مثبت)** = TP/(TP+FP): «از همه‌ی آن‌ها که گفتم بیمار، واقعاً چند نفر بیمار بودند؟»
> - **F1** = میانگین هارمونیک Recall و Precision؛ وقتی یک عدد برای توازن دو طرف می‌خواهی.
> - **Accuracy** فقط وقتی کلاس‌ها متوازن‌اند قابل‌اعتماد است.

دو متریکِ Recall و Precision را اشتباه نگیر — این دو «هم‌سایه» در دو جهت کشیده می‌شوند: اگر مدل پرخطرتر شود و به همه تردید کند، Recall بالا می‌رود و Precision پایین؛ اگر محافظه‌کار شود، برعکس. عدد نهایی هر مدل، جای توازن این دو است.

### آستانه‌ی تصمیم: عددی که خودت انتخاب می‌کنی

مدل برای هر نمونه یک **احتمال** می‌دهد (مثلاً ۰٫۶۳ «احتمال بدخیمی»)؛ ما با یک **آستانه (Threshold)** این احتمال را به برچسب تبدیل می‌کنیم — پیش‌فرض ۰٫۵. اما ۰٫۵ هیچ قدوسیتی ندارد! آستانه را پایین ببری (مثلاً ۰٫۲)، مدل راحت‌تر «بیمار» می‌گوید: Recall بالا، Precision پایین‌تر. آستانه را بالا ببری، برعکس. در بخش ۴ همین پروژه می‌بینی که با جابه‌جا کردن آستانه، Recall از ۰٫۹۵۶ تا ۱٫۰۰۰ و Precision از ۰٫۹۳۸ تا ۰٫۹۷۷ تغییر می‌کند — بدون دست زدن به مدل!

در غربالگری پزشکی معمولاً آستانه را پایین می‌آورند چون FN گران است؛ و نمونه‌های مثبت بعداً با آزمایش قطعی (مثلاً بیوپسی) فیلتر می‌شوند. این همان تفکیک «مدل آموزشی» از «سیستم بالینی» است: سیستم، مدل + آستانه + فرایند پیگیری است.

ویجت زیر همین تصمیم را بازی می‌کند: امتیاز ریسک دو گروه (سالم/بیمار) را با آستانه جابه‌جا کن و ببین ماتریس درهم‌ریختگی و چهار متریک چطور با هم تغییر می‌کنند:

```widget threshold
```

```video
title: ماتریس درهم‌ریختگی (Confusion Matrix) — دوره‌ی فارسی یادگیری ماشین در پایتون
channel: سری آموزش یادگیری ماشین در پایتون
lang: fa
url: https://www.youtube.com/watch?v=zVtSDBvaQIY
desc: تدریس فارسی ماتریس درهم‌ریختگی با مثال حل‌شده؛ برای تثبیت همین بخش مناسب است.
```

### ROC و AUC

حالا می‌خواهیم مدل را **مستقل از آستانه** بسنجیم. منحنی **ROC** این کار را می‌کند: برای هر آستانه‌ی ممکن، یک نقطه روی محورهایی با x = نرخ هشدار اشتباه (FPR = 1−Specificity) و y = نرخ کشف (TPR) رسم می‌شود؛ اتصال همه‌ی نقاط، منحنی را می‌سازد. **AUC** (مساحت زیر منحنی) خلاصه‌ی آن است:

- AUC = ۱: مدل بی‌نقص — همیشه بیمار را بالاتر از سالم امتیاز می‌دهد.
- AUC = ۰٫۵: مدل تصادفی است (خط مورب نمودار).
- AUC تفسیر زیبا و مهمی دارد: «احتمال این‌که مدل به یک نمونه‌ی مثبتِ تصادفی، امتیاز بالاتری از یک نمونه‌ی منفیِ تصادفی بدهد.»

در داده‌ی خیلی نامتوازن، منحنی **Precision-Recall** گزارش به‌خوابی‌تری می‌دهد چون خانه‌های TN فراوان را از معادله خارج می‌کند؛ در مقالات پزشکی هر دو را گزارش می‌کنند.

```video
title: ROC and AUC, Clearly Explained!
channel: StatQuest with Josh Starmer
lang: en
url: https://www.youtube.com/watch?v=4jRBRDbJemM
embed: https://www.youtube-nocookie.com/embed/4jRBRDbJemM
desc: ساخت منحنی ROC ذره‌ذره با آستانه‌های مختلف و معنی AUC. اصطلاح‌های موردنیاز: true positive rate، false positive rate، threshold.
```

```video
title: یادگیری ماشین | معیارهای دقت عملکرد در هوش مصنوعی (فارسی)
channel: سری آموزش یادگیری ماشین (آپارات)
lang: fa
url: https://www.aparat.com/v/s03r203
desc: مرور فارسی معیارهای ارزیابی (Accuracy، Precision، Recall و…) برای مرور سریع پس از این فصل.
```

## ۳. داده‌ی نامتوازن

وقتی یک کلاس خیلی کم باشد (بیماری نادر، تقلب بانکی، نقص تولید)، دو مشکل بلافاصله می‌آید: اول، Accuracy بی‌معنا می‌شود (همان مثال ۹۹٪)؛ دوم، loss در آموزش عملاً کلاسِ پرجمعیت را یاد می‌گیرد چون «بیشتر دیده» و کمتر خطا می‌سازد. دو راه‌حل اصلی:

### class weights

در loss، خطای کلاس کمیاب را **سنگین‌تر** بشمار: وزن کلاس معمولاً متناسب با معکوس فراوانی‌اش می‌گیرد ($w_c \approx N/(K \cdot n_c)$). در PyTorch با `pos_weight` در `BCEWithLogitsLoss` (برای دودویی) یا `weight` در `CrossEntropyLoss`؛ در Keras با آرگومان `class_weight` در `fit`. مدل دیگر برای «میانگین خطای کم» تقلب نمی‌کند؛ باید کلاس کمیاب را هم بلد باشد.

### نمونه‌برداری مجدد (Resampling)

یا داده را متوازن کن: **Over-sampling** (تکرار/سنتز کلاس کمیاب — SMOTE نمونه‌های جدید می‌سازد) یا **Under-sampling** (کم‌کردن کلاس پرجمعیت). نکته‌ی مهم: هر دستکاری‌ای از داده فقط روی **داده‌ی آموزش**؛ val و test باید توزیع واقعی دنیا را نشان بدهند، وگرنه عدد گزارش دروغ می‌شود.

در آزمایش فصل (بخش ۴) هر دو را روی داده‌ای که عمداً نامتوازنش کرده‌ایم می‌بینی و اثرشان را روی Recall و Precision سنجیده می‌شود.

## ۴. پیش‌پردازش داده‌ی جدولی

داده‌ی جدولی (سطر = نمونه، ستون = ویژگی) دنیای واقعی پزشکی، بانکی و صنعتی است و سه درد کلاسیک دارد:

### مقیاس‌دهی (Scaling)

ستون‌ها واحدهای ناهمگون دارند. در همین پروژه‌ی فصل ببین:

```python
i1 = list(data.feature_names).index("mean area")
i2 = list(data.feature_names).index("mean smoothness")
print(f"mean area        : {X[:, i1].min():.0f} تا {X[:, i1].max():.0f}")
print(f"mean smoothness  : {X[:, i2].min():.3f} تا {X[:, i2].max():.3f}")
```

```output
mean area        : 144 تا 2501
mean smoothness  : 0.053 تا 0.163
```

«مساحت» تا ۲۵۰۱ و «صافی» حداکثر ۰٫۱۶۳ — مرتبه‌ی ۱۰۰۰۰ برابر تفاوت! گرادیانِ وزنِ مساحت غول می‌شود و بهینه‌سازی کج و معوج می‌رود. راه‌حل: **استانداردسازی** ($x'=(x-\mu)/\sigma$ با آمارِ هر ستون از **داده‌ی آموزش**) یا min-max. یادت هست: آمار فقط از train — همان نشت فصل ۵. در Keras می‌توانی لایه‌ی `Normalization` را داخل مدل بگذاری (adapt فقط روی train)؛ در PyTorch معمولاً با sklearn از قبل انجام می‌شود.

### ویژگی‌های دسته‌ای (Categorical)

ستون‌هایی مثل «نوع بیمه» یا «شهر» عدد نیستند؛ برچسب‌اند. دو راه: **One-hot** برای دسته‌های کم (۱۰-۲۰ تا)؛ **Embedding** برای دسته‌های زیاد (کد پزشک، کد بیمارستان، کد کالا) — هر دسته یک بردار کوتاهِ قابل‌آموزش می‌گیرد که روابط بین دسته‌ها را هم یاد می‌گیرد (فصل ۱۰ به‌طور کامل درباره‌ی embedding حرف می‌زند):

```python pytorch
emb = nn.Embedding(num_embeddings=150, embedding_dim=8)   # ۱۵۰ پزشک، هر کدام بردار ۸بعدی
doctor_vec = emb(torch.tensor([4]))   # shape: (1, 8)
```

```python tf
emb = tf.keras.layers.Embedding(150, 8)
doctor_vec = emb(tf.constant([[4]]))
```

### داده‌ی گمشده (Missing)

در داده‌ی بالینی طبیعی است که آزمایشی برای همه انجام نشده باشد. گزینه‌ها: حذف سطر (وقتی کم است)، جای‌گذاری (Imputation) با میانه/مد، یا گذاشتن «مقدار نشانگرِ گمشده» به‌عنوان ستون جدا تا مدل خودش الگوی گم‌شدن را بفهمد — گاهی همان گم‌شدن، اطلاعات است! مهم: جای‌گذاری با آمارِ train، نه کل داده.

```python
from sklearn.impute import SimpleImputer
imp = SimpleImputer(strategy="median").fit(Xtr)   # فقط روی train
Xtr_i = imp.transform(Xtr)
```

## ۵. پروژه‌ی کامل: Breast Cancer Wisconsin

حالا همه‌چیز را در یک پروژه‌ی واقعی جمع می‌کنیم. داده: **Breast Cancer Wisconsin (Diagnostic)** — ۵۶۹ نمونه‌ی تومور پستان با ۳۰ ویژگی عددی از تصاویر ریزنگاری (FNA)، برچسب: بدخیم/خوش‌خیم. این داده برای آموزش عالی است چون واقعی است، جدولی است و روی CPU در چند ثانیه آموزش می‌بیند.

> [!MED] جایگاه واقعی این مدل
> این نمونه‌ی آموزشی است، نه ابزار بالینی: داده‌ی آن از یک مطالعه‌ی خاص با تجهیزات و جمعیت مشخص آمده. مدل واقعی بالینی باید روی جمعیت هدف خودش اعتبارسنجی مستقل شود و خروجی‌اش «تخمینی برای کمک به پزشک» است، نه تشخیص.

### شناخت داده و تقسیم

```python
from sklearn.datasets import load_breast_cancer
import numpy as np
data = load_breast_cancer()
X, y = data.data, data.target
print("ابعاد X:", X.shape)
vals, cnts = np.unique(y, return_counts=True)
print("بدخیم (malignant):", int(cnts[0]), " | خوش‌خیم (benign):", int(cnts[1]))
```

```output
ابعاد X: (569, 30)
بدخیم (malignant): 212  | خوش‌خیم (benign): 357
```

نسبت ۲۱۲ به ۳۵۷ کمی نامتوازن است ولی شدید نیست. با `stratify=y` تقسیم می‌کنیم تا نسبت کلاس‌ها در train و test حفظ شود، و **آمار مقیاس‌دهی را فقط از train** می‌گیریم (قانون ضدنشت فصل ۵ را عملاً رعایت کن).

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
sc = StandardScaler().fit(Xtr)            # آمار فقط از train (نشت ممنوع)
Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
lr = LogisticRegression(max_iter=1000).fit(Xtr_s, ytr)
print("baseline (Logistic Regression) accuracy:", round(lr.score(Xte_s, yte), 3))
```

```output
baseline (Logistic Regression) accuracy: 0.958
```

**چرا baseline؟** همیشه اول یک مدل ساده و شفاف بسنج؛ این هم معیار مقایسه است («MLP باید بهتر از ۰٫۹۵۸ شود، وگرنه پیچیدگیِ اضافه بی‌دلیل است») و هم زنگ خطر: اگر MLP نتواند از یک مدل خطی جلو بزند، مشکل از جای دیگری است (داده، تقسیم، آموزش).

### تابع گزارش استاندارد

قبل از آموزش، یک تابع گزارش می‌سازیم که همه‌ی متریک‌های فصل را با هم چاپ کند؛ هم در HTML و هم در نوت‌بوک‌ها از آن استفاده می‌کنیم:

```python
from sklearn.metrics import confusion_matrix, recall_score, precision_score, f1_score, roc_auc_score

def report(y_true, prob, name=""):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    print(f"--- {name} (آستانه‌ی ۰٫۵)")
    print(f"TP={tp}  FN={fn}  FP={fp}  TN={tn}")
    print(f"recall={recall_score(y_true, pred):.3f}  precision={precision_score(y_true, pred):.3f}  "
          f"F1={f1_score(y_true, pred):.3f}  AUC={roc_auc_score(y_true, prob):.3f}")
    print("آستانه:   ", "  ".join(f"{t:.1f}" for t in [0.1, 0.3, 0.5, 0.7, 0.9]))
    rec = [recall_score(y_true, prob >= t) for t in [0.1, 0.3, 0.5, 0.7, 0.9]]
    pre = [precision_score(y_true, prob >= t, zero_division=0) for t in [0.1, 0.3, 0.5, 0.7, 0.9]]
    print("recall:   ", "  ".join(f"{v:.3f}".ljust(5) for v in rec))
    print("precision:", "  ".join(f"{v:.3f}".ljust(5) for v in pre))
```

### آموزش MLP — PyTorch

```python pytorch
import torch, torch.nn as nn
torch.manual_seed(0)
Xtr_t = torch.tensor(Xtr_s, dtype=torch.float32); ytr_t = torch.tensor(ytr, dtype=torch.float32)
Xte_t = torch.tensor(Xte_s, dtype=torch.float32)
model = nn.Sequential(nn.Linear(30, 64), nn.ReLU(), nn.Dropout(0.2),
                      nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
lossf = nn.BCEWithLogitsLoss()
for ep in range(120):
    model.train(); perm = torch.randperm(len(Xtr_t))
    for i in range(0, len(Xtr_t), 64):
        idx = perm[i:i+64]
        loss = lossf(model(Xtr_t[idx]).squeeze(1), ytr_t[idx])
        opt.zero_grad(); loss.backward(); opt.step()
model.eval()
with torch.no_grad():
    prob_pt = torch.sigmoid(model(Xte_t).squeeze(1)).numpy()
report(yte, prob_pt, "MLP PyTorch")
```

```output
--- MLP PyTorch (آستانه‌ی ۰٫۵)
TP=86  FN=4  FP=3  TN=50
recall=0.956  precision=0.966  F1=0.961  AUC=0.993
آستانه:    0.1  0.3  0.5  0.7  0.9
recall:    1.000  0.978  0.956  0.956  0.956
precision: 0.957  0.967  0.966  0.977  0.977
```

### آموزش MLP — Keras

```python tf
import tensorflow as tf
tf.keras.utils.set_random_seed(0)
model = tf.keras.Sequential([tf.keras.layers.Input((30,)),
    tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dense(1)])
model.compile(tf.keras.optimizers.AdamW(1e-3, weight_decay=1e-2),
              tf.keras.losses.BinaryCrossentropy(from_logits=True))
model.fit(Xtr_s, ytr, epochs=120, batch_size=64, verbose=0)
logits = model.predict(Xte_s, verbose=0).ravel()
prob_tf = tf.sigmoid(tf.constant(logits)).numpy()
report(yte, prob_tf, "MLP Keras")
```

```output
--- MLP Keras (آستانه‌ی ۰٫۵)
TP=87  FN=3  FP=3  TN=50
recall=0.967  precision=0.967  F1=0.967  AUC=0.994
آستانه:    0.1  0.3  0.5  0.7  0.9
recall:    0.989  0.967  0.967  0.956  0.956
precision: 0.967  0.967  0.967  0.966  0.977
```

(هر دو فریمورک به نتیجه‌ی مشابه رسیدند — همان‌طور که باید؛ اختلاف جزئی از تصادفی‌بودن مقداردهی و ترتیب batchهاست.)

> [!KEY] خواندن نتیجه مثل یک حرفه‌ای
> ۱) هر دو مدل از baseline (۰٫۹۵۸) جلو زدند — پس پیچیدگی MLP این‌جا توجیه دارد. ۲) در آستانه‌ی ۰٫۵ هنوز ۳-۴ بیمار از دست رفته (FN). ۳) جدول آستانه‌ها نشان می‌دهد با آستانه‌ی ۰٫۱، Recall به ۱٫۰۰۰ می‌رسد به قیمت ~۴-۵ هشدار اشتباه بیشتر — برای غربالگری، این معامله‌ی معمولاً قبولی است؛ و چون عدد نهایی گزارش به انتخاب آستانه وابسته است، همیشه آستانه را کنار متریک‌ها بنویس.

### داده‌ی نامتوازن به‌صورت عملی

حالا عمداً وضعیت را سخت می‌کنیم: نصف بیمارانِ بدخیمِ **آموزش** را حذف می‌کنیم تا نسبت بدخیم به حدود ۲۳٪ برسد (شبیه‌سازی بیماری کمیاب) و اثر `class weight` را می‌بینیم. توجه: test دست‌نخورده و با توزیع واقعی می‌ماند.

```python pytorch
pos = np.where(ytr == 0)[0]          # 0 = بدخیم (کلاس کمیاب این شبیه‌سازی)
rng = np.random.default_rng(0); drop = rng.choice(pos, size=len(pos)//2, replace=False)
keep = np.setdiff1d(np.arange(len(ytr)), drop)
Ximb, yimb = Xtr_s[keep], ytr[keep]
print("نسبت کلاس بدخیم در آموزشِ نامتوازن:", round((yimb == 0).mean(), 3))

imb = nn.Sequential(nn.Linear(30, 64), nn.ReLU(), nn.Linear(64, 1))
opt2 = torch.optim.AdamW(imb.parameters(), lr=1e-3)
for ep in range(120):
    imb.train(); perm = torch.randperm(len(Ximb))
    for i in range(0, len(Ximb), 64):
        idx = perm[i:i+64]
        xb = torch.tensor(Ximb[idx], dtype=torch.float32); yb = torch.tensor(yimb[idx], dtype=torch.float32)
        loss = nn.BCEWithLogitsLoss()(imb(xb).squeeze(1), yb)
        opt2.zero_grad(); loss.backward(); opt2.step()
imb.eval()
with torch.no_grad():
    p1 = torch.sigmoid(imb(torch.tensor(Xte_s, dtype=torch.float32)).squeeze(1)).numpy()
report(yte, p1, "بدون class weight")

w = torch.tensor((yimb == 1).mean() / (yimb == 0).mean())
imb2 = nn.Sequential(nn.Linear(30, 64), nn.ReLU(), nn.Linear(64, 1))
opt3 = torch.optim.AdamW(imb2.parameters(), lr=1e-3)
for ep in range(120):
    imb2.train(); perm = torch.randperm(len(Ximb))
    for i in range(0, len(Ximb), 64):
        idx = perm[i:i+64]
        xb = torch.tensor(Ximb[idx], dtype=torch.float32); yb = torch.tensor(yimb[idx], dtype=torch.float32)
        loss = nn.BCEWithLogitsLoss(pos_weight=w)(imb2(xb).squeeze(1), yb)
        opt3.zero_grad(); loss.backward(); opt3.step()
imb2.eval()
with torch.no_grad():
    p2 = torch.sigmoid(imb2(torch.tensor(Xte_s, dtype=torch.float32)).squeeze(1)).numpy()
report(yte, p2, "با class weight")
```

```output
نسبت کلاس بدخیم در آموزشِ نامتوازن: 0.231
--- بدون class weight (آستانه‌ی ۰٫۵)
TP=89  FN=1  FP=4  TN=49
recall=0.989  precision=0.957  F1=0.973  AUC=0.992
--- با class weight (آستانه‌ی ۰٫۵)
TP=90  FN=0  FP=5  TN=48
recall=1.000  precision=0.947  F1=0.973  AUC=0.991
```

```python tf
imb_tf = tf.keras.Sequential([tf.keras.layers.Input((30,)),
    tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dense(1)])
imb_tf.compile(tf.keras.optimizers.AdamW(1e-3), tf.keras.losses.BinaryCrossentropy(from_logits=True))
imb_tf.fit(Ximb, yimb, epochs=120, batch_size=64, verbose=0)
p1t = tf.sigmoid(tf.constant(imb_tf.predict(Xte_s, verbose=0).ravel())).numpy()
report(yte, p1t, "بدون class weight")

w_tf = (yimb == 1).mean() / (yimb == 0).mean()
imb_tf2 = tf.keras.Sequential([tf.keras.layers.Input((30,)),
    tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dense(1)])
imb_tf2.compile(tf.keras.optimizers.AdamW(1e-3), tf.keras.losses.BinaryCrossentropy(from_logits=True))
imb_tf2.fit(Ximb, yimb, epochs=120, batch_size=64, verbose=0, class_weight={0: 1.0, 1: float(w_tf)})
p2t = tf.sigmoid(tf.constant(imb_tf2.predict(Xte_s, verbose=0).ravel())).numpy()
report(yte, p2t, "با class weight")
```

```output
--- بدون class weight (آستانه‌ی ۰٫۵)
TP=89  FN=1  FP=5  TN=48
recall=0.989  precision=0.947  F1=0.967  AUC=0.993
--- با class weight (آستانه‌ی ۰٫۵)
TP=90  FN=0  FP=5  TN=48
recall=1.000  precision=0.947  F1=0.973  AUC=0.993
```

صادقانه تفسیر کنیم: این داده «آسان» است (ویژگی‌ها اطلاعات قوی دارند)، پس حتی بدون وزن، Recall بالا ماند. اما الگوی مورد انتظار را می‌بینی: با class weight، FN از ۱ به ۰ رسید (Recall = ۱٫۰۰۰) و در عوض یکی دو هشدار اشتباه بیشتر — دقیقاً همان جابه‌جایی توازن Recall/Precision که انتظار داشتیم. روی داده‌های نادرتر و سخت‌تر، این اختلاف بسیار بزرگ‌تر می‌شود؛ و وقتی مدلِ بدون وزن کلاسِ کمیاب را کلاً فراموش می‌کند، وزن‌دهی می‌تواند مدل را از «بی‌فایده» نجات دهد.

## ۶. دیباگ و ردیابی آزمایش‌ها

### اولین دیباگِ همیشگی: overfit کردن یک batch

وقتی شبکه یاد نمی‌گیرد، قبل از هر حدسی این تست را بزن: فقط **۳۲ نمونه** بگیر و تا وقتی loss نزدیک صفر روی همان آموزش بده. اگر نتوانی حتی ۳۲ نمونه را حفظ کنی، مشکل از «دقت مدل» نیست؛ یک باگ در خط لوله است: برچسب‌ها ناهماهنگ، loss نامناسب، گرادیان صفر، داده قبل از آموزش خراب، و… 

```python pytorch
xb = torch.tensor(Xtr_s[:32], dtype=torch.float32); yb = torch.tensor(ytr[:32], dtype=torch.float32)
dbg = nn.Sequential(nn.Linear(30, 64), nn.ReLU(), nn.Linear(64, 1))
optd = torch.optim.Adam(dbg.parameters(), lr=1e-2)
for step in range(300):
    loss = nn.BCEWithLogitsLoss()(dbg(xb).squeeze(1), yb)
    optd.zero_grad(); loss.backward(); optd.step()
print("loss بعد از ۳۰۰ قدم روی ۳۲ نمونه:", round(loss.item(), 4))
```

```python tf
dbg_tf = tf.keras.Sequential([tf.keras.layers.Input((30,)),
    tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dense(1)])
dbg_tf.compile(tf.keras.optimizers.Adam(1e-2), tf.keras.losses.BinaryCrossentropy(from_logits=True))
h = dbg_tf.fit(Xtr_s[:32], ytr[:32], epochs=300, batch_size=32, verbose=0)
print("loss بعد از ۳۰۰ epoch روی ۳۲ نمونه:", round(h.history["loss"][-1], 4))
```

```output
loss بعد از ۳۰۰ قدم روی ۳۲ نمونه: 0.0
```

هر دو به صفر رسیدند — خط لوله سالم است و هر مشکل بعدی، مشکل «داده/تنظیم» است نه «کد».

### ردیابی آزمایش‌ها با TensorBoard

بعد از چند روز آزمایش، دیگر یادت نیست کدام run با کدام تنظیمات بود. **TensorBoard** این را حل می‌کند: loss و متریک‌ها را با پارامترهای هر اجرا ثبت می‌کند و مقایسه‌ی منحنی‌ها را ممکن می‌سازد. در Colab هم کار می‌کند:

```python pytorch
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter("runs/ch6")
# داخل حلقه‌ی آموزش: writer.add_scalar("train/loss", loss.item(), step)
# در پایان: writer.add_hparams({"lr": 1e-3, "wd": 1e-2}, {"auc": 0.993})
writer.close()
```

```python tf
logdir = "logs/ch6"
tb = tf.keras.callbacks.TensorBoard(log_dir=logdir, histogram_freq=1)
# model.fit(..., callbacks=[tb])
```

```text
# اجرای داشبورد (خارج از نوت‌بوک): tensorboard --logdir runs
# در Colab: %load_ext tensorboard  سپس  %tensorboard --logdir runs
```

> [!TIP] حداقل‌های تکرارپذیری
> برای هر run این‌ها را ثابت و ثبت کن: seed (همه‌ی تصادفی‌ها)، نسخه‌ی کتابخانه‌ها، کلیدِ تقسیم داده (random_state)، و مسیرِ داده. بدون این چهار مورد، «تکرار آزمایش» یعنی شانس دوباره.

## ۷. محدودیت‌ها و اخلاق در پزشکی

این فصل را با مسئولیتش ببندیم. چند واقعیتی که هر گزارش مدل پزشکی باید کنارش بنویسد:

- **جمعیت و تجهیز**: داده‌ی این پروژه از جمعیت و دستگاه‌های خاصی آمده. روی جمعیت دیگر یا دستگاه دیگر (domain shift فصل ۵) عملکرد ممکن است بیفتد؛ اعتبارسنجی خارجی مستقل لازم است.
- **نشت در سطح بیمار**: اگر از هر بیمار چند نمونه داری، تقسیم باید بیماربه‌بیمار باشد؛ در این داده هر نمونه مستقل است ولی در داده‌ی واقعی تقریباً هیچ‌وقت نیست.
- **آستانه = تصمیم بالینی**: انتخاب آستانه، توازن FN/FP را می‌چیند و این توازن باید با هزینه‌ی واقعی بالینی و با مشارکت متخصص تعیین شود، نه با «بهینه‌سازی عددی صرف».
- **خروجی مدل هرگز تشخیص قطعی نیست**: احتمالِ خروجی یک ورودیِ تصمیم برای متخصص است؛ سیستم‌های بالینی واقعی باید مسیرِ تأیید انسانی، ثبت وقایع و بازبینی دوره‌ای داشته باشند.
- **سوگیری داده**: اگر گروهی از بیماران (مثلاً گروه سنی یا قومیتی خاص) در داده کم باشند، مدل برای آن‌ها ضعیف‌تر عمل می‌کند و «دقتِ میانگین» این را پنهان می‌کند — متریک را به تفکیک زیرگروه‌ها هم گزارش کن.

> [!MISTAKE] اشتباه‌های رایج این فصل
> - گزارش فقط Accuracy روی داده‌ی نامتوازن.
> - انتخاب آستانه‌ی نهایی روی **test** (test باید خنثی بماند؛ آستانه را روی val انتخاب کن).
> - مقیاس‌دهی با آمار کل داده (نشت).
> - متوازن‌کردن test با oversampling و بعد گزارش دقتِ متوازن به‌جای دقت واقعی.
> - حذف سطرهای دارای مقدار گمشده بدون نگاه به الگوی گم‌شدن (گاهی همان الگو سیگنال است).

:::lab

## تمرین‌ها

**تمرین ۱.** با همان مثال عددی فصل (TP=30, FN=10, FP=15, TN=145)، اگر آستانه را پایین ببریم و مدل دو بیمارِ سالمِ بیشتر را «بیمار» بزند و در عوض دو بیمارِ واقعی را هم کشف کند، اعداد جدید را حساب کن و Recall، Precision و Accuracy را با حالت قبل مقایسه کن.

<details><summary>پاسخ</summary>

اوضاع جدید: TP=32, FN=8, FP=17, TN=143. Recall = 32/40 = ۰٫۸۰۰ (بالا از ۰٫۷۵۰)، Precision = 32/49 ≈ ۰٫۶۵۳ (پایین از ۰٫۶۶۷)، Accuracy = 175/200 = ۰٫۸۷۵ (بدون تغییر!) — این آخرین مورد مهم‌ترین درس است: Accuracy حتی با حرکت درستِ مدل ثابت می‌ماند و هیچ‌چیز از بهبود را نشان نمی‌دهد.
</details>

**تمرین ۲.** در کد پروژه، به‌جای آستانه‌ی ۰٫۵، تابع `report` را با آستانه‌ی ۰٫۲ صدا بزن (فقط خط `pred = ...` را عوض کن). چه تغییر انتظار داری و چرا؟ در داده‌ی واقعی غربالگری، کدام ترجیح دارد؟

<details><summary>پاسخ (راهنما)</summary>

Recall بالاتر می‌رود و Precision کمی پایین (مدل حریص‌تر به کشف بیمار می‌شود) — همان الگوی جدول آستانه‌ها. برای غربالگری (مرحله‌ی اول، با آزمایش تأییدی بعدش) این معمولاً درست است؛ برای تشخیص نهایی که هزینه‌ی هشدار اشتباه سنگین است، آستانه‌ی بالاتر منطقی‌تر است.
</details>

**تمرین ۳.** یک مدل روی داده‌ی بیمارستانی دقت test = ۰٫۹۴ داده، ولی وقتی روی داده‌ی بیمارستان دیگر آزمایش می‌شود دقت می‌شود ۰٫۷۱. سه فرضیه‌ی محتمل بگو و برای هرکدام یک آزمون پیشنهاد بده تا کدام درست است را تشخیص بدهی.

<details><summary>پاسخ</summary>

۱) نشت در تقسیم (نمونه‌های هم‌بیمار در train و test): تقسیم را بیماربه‌بیمار تکرار کن؛ اگر دقت test افت کرد، فرضیه تأیید شد. ۲) domain shift (دستگاه/پروتکل متفاوت): توزیع ویژگی‌های دو بیمارستان را مقایسه کن (مثلاً هیستوگرام ویژگی‌های کلیدی)؛ اگر توزیع‌ها جابه‌جا هستند، بازتنظیم نرمال‌سازی یا آموزش با داده‌ی بیمارستان دوم لازم است. ۳) تفاوت جمعیت (شیوع/ترکیب دموگرافیک): متریک‌ها را به تفکیک زیرگروه در هر بیمارستان حساب کن؛ اگر در زیرگروه‌های مشابه عملکرد یکسان است، مسئله شیوع و آستانه است نه مدل.
</details>

## کویز

```quiz
Q: مدلی با AUC=۰٫۹۸ روی داده‌ای با شیوع ۱٪ در آستانه‌ی ۰٫۵ ممکن است چه مشکل عملی داشته باشد؟
- چون AUC بالاست، عملاً هیچ
+ Precision پایین و هشدارهای اشتباه زیاد — چون تعداد نمونه‌های منفی بسیار زیاد است
- Recall آن حتماً پایین است
? AUC مستقل از شیوع است؛ در شیوع کم، حتی FPR کوچک یعنی FPهای زیاد در برابر TPهای کم.
```

```quiz
Q: در غربالگری پزشکی معمولاً کدام خطا گران‌تر است و آستانه را به کدام سمت می‌برد؟
- FP؛ آستانه بالا
+ FN (بیمارِ از دست‌رفته)؛ آستانه پایین
- هر دو هم‌ارزند؛ آستانه ۰٫۵ پیش‌فرض بهینه است
? کشف‌نکردن بیمار هزینه‌ی سلامتی بزرگی دارد؛ هشدار اشتباه با آزمایش تأییدی فیلتر می‌شود.
```

```quiz
Q: کدام مورد نشت داده است؟
- استانداردسازی با میانگین و انحرافِ train و اعمال همان روی test
+ جای‌گذاری مقادیر گمشده با میانه‌ی کل داده قبل از تقسیم
- استفاده از class_weight در fit
? آمار محاسبه‌شده از test به پیش‌پردازشِ آموزش سرریز شده است.
```

```quiz
Q: برای ویژگی «کد بیمارستان» با ۵۰۰ مقدار یکتا در مدل جدولی چه پیشنهاد می‌دهی؟
- one-hot با ۵۰۰ ستون
- حذف ستون چون عدد نیست
+ embedding با بعد کوچک (مثلاً ۸ تا ۱۶)
? one-hot برای این تعداد دسته پرحجم و پراکنده می‌شود؛ embedding روابط بین دسته‌ها را هم یاد می‌گیرد.
```

## پروژه‌ی فصل

**«پیش‌بینی بدخیمی با گزارش کامل متریک‌ها»**: همان پروژه‌ی فصل را خودت کامل کن و یک گزارش تمیز بده:
1. Baseline و MLP (یا MLP بهترشده‌ی خودت) را مقایسه کن — با حداقل ۳ seed و گزارش میانگین±انحراف؛
2. منحنی ROC و Precision-Recall را رسم کن (matplotlib) و AUC هر دو را گزارش کن؛
3. آستانه را روی **val** (تقسیم مجدد train به train/val) انتخاب کن به‌طوری که Recall ≥ ۰٫۹۸ باشد، بعد همان آستانه را فقط یک بار روی test امتیاز بده؛
4. جدول ماتریس درهم‌ریختگی نهایی + یادداشت «محدودیت‌ها» (جمعیت، آستانه، عدم‌قطعیت) بنویس — دقیقاً به همان سبکی که فصل گفت گزارش بالینی باید داشته باشد.

## پرامپت برای ایجنت

```text agent
فصل «ارزیابی و متریک‌ها» را خوانده‌ام. لطفاً:
۱) یک ماتریس درهم‌ریختگی فرضی بده تا من همه‌ی متریک‌ها را دستی حساب کنم و جواب‌هایم را چک کنی؛
۲) برای سناریوی «غربالگری سرطان با شیوع ۲٪» بپرس چه آستانه‌ای انتخاب می‌کنم و چرا، و تصمیمم را نقد کن؛
۳) سه تکه کد خراب بده (نشت داده، ارزیابی روی train، آستانه‌ی انتخاب‌شده روی test) تا bug را پیدا کنم؛
۴) در پروژه‌ی فصل، طراحی آزمایش و گزارشم را نقد کن.
```
