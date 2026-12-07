---
part: بخش سوم — مدرن
summary: پیش‌آموزش و تنظیم دقیق؛ خانواده‌ی BERT/GPT/T5؛ Hugging Face Hub، Tokenizer و Pipeline؛ fine-tune با Trainer؛ LoRA و PEFT؛ استفاده‌ی مسئولانه از LLM.
time: ۴ تا ۵ ساعت
level: متوسط
prereq: فصل ۱۲
project: تنظیم دقیق DistilBERT روی طبقه‌بندی متن (در Colab)
---
# فصل ۱۳: مدل‌های پیش‌آموزش‌دیده و Hugging Face

## این فصل چرا مهم است؟

در فصل ۱۲ ساختیم و یک mini-GPT آموزش دادیم؛ خوب هم کار کرد. اما یک واقعیت اقتصادی وجود دارد: آموزش یک مدل زبانی مدرن از صفر با میلیون‌ها دلار GPU ممکن می‌شود. چرا هر بار «چرخ را دوباره اختراع» کنیم وقتی کسی قبلاً روی تریلیون‌ها کلمه، معنای زبان را یاد گرفته؟ **پیش‌آموزش‌دیده (Pretrained)** یعنی همان مدل؛ و کارِ ما فقط «تنظیم دقیق» است — همان ایده‌ی Transfer Learning فصل ۸، این‌بار برای زبان.

اکوسیستم استاندارد این کار **Hugging Face** است: صدها هزار مدل آماده، ابزارهای یکدست (Tokenizer، Trainer، Pipeline) و یک API مشترک برای همه‌ی معماری‌ها. این فصل هم مفهوم را عمیق می‌کند و هم کد عملی برای کار در Colab می‌دهد.

> [!WARN] درباره‌ی اجرای کد این فصل
> سلول‌های که کتابخانه‌ی `transformers` را از Hugging Face دانلود می‌کنند، فقط در **Colab** اجرا می‌شوند (در محیط ساخت این دوره، دسترسی به huggingface.co بسته است). هر کد اجرا نشدنی این‌جا با این برچسب مشخص شده؛ بقیه‌ی سلول‌ها واقعاً اجرا شده‌اند. مبحث به‌دلیل این برچسب کامل و دقیق است، فقط اجرا را برای محیط GPUColab آماده کرده‌ایم.

> [!SUMMARY] بعد از این فصل می‌توانی
> - توضیح بدهی پیش‌آموزش (MLM / قدم‌بعدی) و تنظیم دقیق چه فرقی با هم دارند؛
> - سه خانواده را برای وظیفه‌ی درست انتخاب کنی: encoder-only، decoder-only، encoder-decoder؛
> - از Hugging Face Hub مدل/توکنایزر بارگذاری کنی و Pipeline را به کار ببری؛
> - با Trainer یک DistilBERT را روی داده‌ی خودت fine-tune کنی و ارزیابی کنی؛
> - با LoRA/PEFT تنظیم دقیق سبک انجام بدهی و بدانی کِی به کار می‌آید؛
> - خروجی LLM را مسئولانه تفسیر کنی: توهم، سوگیری، حریم خصوصی.

## ۱. پیش‌آموزش و تنظیم دقیق چیست؟

دو مرحله‌ای که کل اکوسیستم مدرن روی آن بنا شده:

> [!DEF] تعریف
> **پیش‌آموزش (Pretraining)**: آموزش مدل روی داده‌ی بی‌برچسبِ عظیم با یک هدفِ خودنظارتی. دو هدف کلاسیک: **MLM (Masked Language Modeling)** در BERT — بعضی توکن‌ها را پنهان کن و بگو چی بود (فهم دوبطرفه)؛ **پیش‌بینی قدم بعدی** در GPT (فهم یک‌طرفه؛ فصل ۱۲ با همین آموزش دیدیم).
> **تنظیم دقیق (Fine-tuning)**: ادامه‌ی آموزش مدل پیش‌آموزش‌دیده روی داده‌ی کوچکِ برچسب‌دارِ وظیفه‌ی شما.

چرا این ترکیب جادویی است؟ پیش‌آموزش «زبان را عمومی» یاد می‌گیرد (دستور، معنا، دانش جهان) بدون نیاز به برچسب — چون برچسب، خودِ متن است. تنظیم دقیق فقط باید «وظیفه‌ی خاص» را یاد بدهد؛ پس با داده‌ی خیلی کم جواب می‌دهد. در فصل ۱۰ با ۶ هزار نقد IMDB از صفر به ~۸۵٪ رسیدیم؛ با یک BERT پیش‌آموزش‌دیده، همین مقدار داده به ۹۰٪+ می‌رسد — و با کمتر از آن هم.

> [!MED] چرا در پزشکی این الگو حیاتی است
> داده‌ی برچسب‌دار پزشکی گران و نادر است (نیاز به متخصص). با مدل پیش‌آموزش‌دیده، چند صد گزارش برچسب‌دار می‌تواند طبقه‌بند قابل‌قبول بسازد. دو ملاحظه‌ی جدی: (۱) مدل‌های عمومیِ پیش‌آموزش‌دیده، اصطلاحات بالینی را خوب نمی‌شناسند — نسخه‌های پیش‌آموزش‌شده روی متن پزشکی (مثل ClinicalBERT و مشابه‌ها) مبدأ بهتری‌اند؛ (۲) حریم خصوصی: مدل/توکنایزر را روی داده‌ی واقعی بیمار فقط در محیط مصوب آموزش بده.

## ۲. خانواده‌ی مدل‌ها

فصل ۱۲ دسته‌بندی معماری را دیدی؛ حالا کاربردی‌اش کن:

| خانواده | هدف پیش‌آموزش | نقطه‌ی قوت | کاربرد مناسب | نمونه |
|---|---|---|---|---|
| Encoder-only | MLM | فهم عمیق متن | طبقه‌بندی، NER، جست‌وجو | BERT، RoBERTa، DistilBERT، **ParsBERT** (فارسی) |
| Decoder-only | قدم بعدی | تولید متن | چت‌بات، خلاصه، کدنویسی | GPT، Llama، Qwen |
| Encoder-Decoder | denoising / seq2seq | تبدیل ورودی→خروجی | ترجمه، خلاصه | T5، BART |

قاعده‌ی انتخاب ساده: «فهم» → encoder؛ «تولید» → decoder؛ «ورودی به خروجی» → هر دو. برای فارسی، ParsBERT و مدل‌های فارسیِ امتحان‌شده در Hub مبدأ‌های خوبی‌اند.

## ۳. Hugging Face Hub، Tokenizer و Pipeline

سه مفهوم که همه‌ی اکوسیستم روی آن‌ها بنا شده:

**Hub** — مخزن مدل‌ها/داده‌ها؛ هر مدل یک صفحه با کارت مدل (مجوز، داده، محدودیت‌ها). **Tokenizer** — رابط بین متن و مدل؛ فصل ۱۰ گفت word-level ضعیف است. راه‌حل مدرن: **توکن زیرکلمه‌ای (BPE/WordPiece)** — کلمات پرتکرار توکن کامل، بقیه به قطعات کوچک شکسته می‌شوند. الگوریتم را دستی ببین؛ با شمارش فراوانی‌ها، جفت‌های پرتکرار ادغام می‌شوند:

```python
import collections
corpus = ["low low low lower", "lower newest newest newest newest newest newest widest widest widest"]
word_freq = collections.Counter(w for s in corpus for w in s.split())
def get_pairs(splits):
    pairs = collections.Counter()
    for w, f in word_freq.items():
        for a, b in zip(splits[w], splits[w][1:]):
            pairs[(a, b)] += f
    return pairs
splits = {w: list(w) for w in word_freq}
for step in range(5):
    pairs = get_pairs(splits)
    if not pairs: break
    best = max(pairs, key=pairs.get)
    new_sym = best[0] + best[1]
    for w in splits:
        out, i = [], 0
        while i < len(splits[w]):
            if i < len(splits[w])-1 and (splits[w][i], splits[w][i+1]) == best:
                out.append(new_sym); i += 2
            else:
                out.append(splits[w][i]); i += 1
        splits[w] = out
    print(f"merge {step+1}: {best} → توکن جدید «{new_sym}»")
print("واژگان نهایی:", sorted(set(t for w in splits for t in splits[w])))
```

```output
واژگان اولیه: ['d', 'e', 'i', 'l', 'n', 'o', 'r', 's', 't', 'w']
merge 1: ('e', 's') → توکن جدید «es»
merge 2: ('es', 't') → توکن جدید «est»
merge 3: ('n', 'e') → توکن جدید «ne»
merge 4: ('ne', 'w') → توکن جدید «new»
merge 5: ('new', 'est') → توکن جدید «newest»
واژگان نهایی: ['d', 'e', 'est', 'i', 'l', 'newest', 'o', 'r', 'w']
```

ببین اتفاقی که افتاد: «newest» (۶ بار) و «widest» (۳ بار) هر دو به «est» ختم می‌شوند — الگوریتم خودش «پسوند est» را کشف کرد. این یعنی واژگانِ با اندازه‌ی محدود، کلمات جدید را هم می‌پوشاند: کلمه‌ای که هرگز ندیده مدل آن را با قطعات شناخته‌شده می‌سازد.

**Pipeline** — بسته‌بندیِ «توکنایزر + مدل + پس‌پردازش» در چند خط. سه pipeline پرکاربرد برای شروع (کد زیر فقط در Colab اجرا می‌شود):

```python
# فقط در Colab — نیاز به اینترنت و transformers
from transformers import pipeline
clf = pipeline("sentiment-analysis")                     # پیش‌فرض: DistilBERT انگلیسی
print(clf("This movie was surprisingly good!"))
# [{'label': 'POSITIVE', 'score': 0.9998}]
ner = pipeline("ner", grouped_entities=True)             # شناسایی موجودیت‌ها
print(ner("Dr. Sarah Mitchell prescribed aspirin at Massachusetts General Hospital."))
fill = pipeline("fill-mask", model="bert-base-uncased")  # پر کردن [MASK]
print(fill("The patient was diagnosed with [MASK].")[0]["token_str"])
```

## ۴. تنظیم دقیق DistilBERT

حالا سناریوی استاندارد صنعتی: داده‌ی برچسب‌دار کوچک داری (مثلاً نظرات با برچسب)؛ مدل encoder-only سبک (DistilBERT = BERT سریع‌تر با ~۶۶M پارامتر) را fine-tune می‌کنی. کد کامل (فقط در Colab):

```python
# فقط در Colab — نیاز به اینترنت و transformers/datasets
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import load_dataset
import numpy as np

dataset = load_dataset("imdb")                          # یا داده‌ی خودت با load_dataset("csv", data_files=...)
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tok(b):
    return tokenizer(b["text"], truncation=True, padding="max_length", max_length=256)

ds = dataset.map(tok, batched=True)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

args = TrainingArguments("out", eval_strategy="epoch", learning_rate=2e-5,
                         per_device_train_batch_size=16, num_train_epochs=2, report_to=[])
trainer = Trainer(model=model, args=args, train_dataset=ds["train"].shuffle(seed=0).select(range(6000)),
                  eval_dataset=ds["test"].select(range(2000)))
trainer.train()
pred = trainer.predict(ds["test"].select(range(2000))).predictions.argmax(1)
print("دقت test:", float((pred == ds["test"].select(range(2000))["label"]).mean()))
# خروجی مرجع با این تنظیمات: دقت ~۰٫۹۰-۰٫۹۲ — با ۶ هزار نمونه
```

نکات کلیدی همین قطعه که باید بلد باشی:
- **نرخ یادگیری کوچک** (2e-5) — دقیقاً همان منطق فصل ۸ برای بدنه‌ی پیش‌آموزش‌دیده؛ مدل زبانی با نرخ بزرگ تخریب می‌شود.
- **epochs کم** (۲-۳) — fine-tune سریع overfit می‌کند؛ eval هر epoch و بهترین checkpoint.
- **truncation/padding** مطابق فصل ۱۰؛ فقط max_length که GPU را سبک کند.
- متریک را خودت بده (در Trainer ساده، `compute_metrics` با F1 — فصل ۶ را به یاد بیاور؛ برای داده‌ی نامتوازن accuracy کافی نیست).

> [!KEY] مدل = توکنایزر + وزن‌ها
> وقتی مدل را ذخیره/اشتراک می‌گذاری، توکنایزر را هم همراهش ببر (`tokenizer.save_pretrained`); مدل بدون توکنایزرِ خودش، ورودی‌اش بی‌معنا می‌شود. این یکی از رایج‌ترین خطاهای استقرار است.

```video
title: آموزش Huggingface و ParsBERT برای پردازش متن فارسی
channel: آموزش فارسی Hugging Face و ParsBERT
lang: fa
url: https://www.youtube.com/watch?v=P0DusRvNXns
desc: پیاده‌سازی فارسی با ParsBERT؛ برای پروژه‌ی فارسی این فصل نقطه‌ی شروع خوبی است.
```

```video
title: آموزش فاین‌تیون مدل‌های Huggingface به ساده‌ترین شکل ممکن
channel: سری آموزش فارسی فاین‌تیون
lang: fa
url: https://www.youtube.com/watch?v=PXLdpq2kjGY
desc: مرور فارسی گام‌های fine-tune با کتابخانه‌ی transformers.
```

```video
title: Instruction-Tuning with Hugging Face
channel: آموزش انگلیسی Hugging Face
lang: en
url: https://www.youtube.com/watch?v=tHIPjZHycvo
desc: تنظیم دستوری (instruction tuning) با HF؛ برای ورود به دنیای LLM پس از این فصل مناسب است. اصطلاح‌های موردنیاز: adapter، instruction format.
```

## ۵. روش‌های سبک: LoRA و PEFT

Fine-tune کامل یعنی به‌روزرسانی همه‌ی پارامترها — برای مدل‌های بزرگ گران و برای هر وظیفه یک کپی کامل. **PEFT** (Parameter-Efficient Fine-Tuning) راه‌حل استاندارد است: فقط «افزونه‌های کوچک» آموزش می‌بیند و بدنه منجمد می‌ماند. محبوب‌ترین: **LoRA (Low-Rank Adaptation)** — به‌جای تغییر ماتریس وزن $W$، یک به‌روزرسانی رتبه‌پایین اضافه می‌شود:

$$W' = W + \Delta W, \qquad \Delta W = BA,\ \ B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k},\ r \ll \min(d,k)$$

با $r=8$ یا ۱۶، پارامترهای قابل‌آموزش به کمتر از ۱٪ مدل می‌رسند؛ کیفیت معمولاً نزدیک fine-tune کامل است. مزیت عملی بزرگ: برای هر وظیفه فقط چند مگابایت «افزونه» نگه می‌داری و مدل پایه‌ی واحد را سوییچ می‌کنی:

```python
# فقط در Colab — نیاز به peft
from peft import LoraConfig, get_peft_model, TaskType
lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, target_modules=["q_lin", "v_lin"])
model = get_peft_model(AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2), lora)
model.print_trainable_parameters()
# trainable params: 1,474,566 || all params: 68,044,034 || trainable%: 2.17
```

(عدد چاپی نمونه از تنظیم رایج DistilBERT+LoRA؛ با r و target_modules تو تغییر می‌کند.)

در پزشکی همین کاربرد مهمی دارد: مدل پایه‌ی عمومی را نگه می‌داری و برای هر بیمارستان/وظیفه فقط adapter سبک آموزش می‌دهی — حریم خصوصی هم بهتر کنترل می‌شود چون داده‌ی بیمار از بدنه‌ی منتشرشده عبور نمی‌کند.

## ۶. استفاده‌ی مسئولانه از LLM

مدل‌های زبانی بزرگ قوی‌اند و «مطمئن» به نظر می‌رسند — خطر همین است. سه مطلب جدی که هر گزارش/محصولی باید رعایت کند:

- **توهم (Hallucination)**: مدل واقعاً «جواب نمی‌دهد»؛ «محتمل‌ترین ادامه‌ی متن» می‌دهد. پس می‌تواند با اعتمادبه‌نفس کامل، منبع یا واقعیت نادرست بسازد. در کارهای واقعی: اتصال به منبع مستند (RAG)، خروجی با تأیید انسانی، و هرگز اتکای منفرد به خروجی مدل.
- **سوگیری (Bias)**: مدل از داده‌ی پیش‌آموزش، سوگیری‌های جامعه را هم یاد می‌گیرد؛ در حوزه‌ی پزشکی یعنی عملکرد متفاوت روی زیرگروه‌ها — متریک را تفکیک‌شده بسنج (فصل ۶) و آزمون‌های سوگیری طراحی کن.
- **حریم خصوصی**: ارسال متن بیمار به API مدل‌های عمومی، انتشار داده است. در محیط بالینی: مدل درون‌سازمانی، توافق‌نامه‌ی پردازش داده، و logهای خام را مثل داده‌ی بیمار مدیریت کن.

و یادآوری دو فصل: خروجی مدل «تخمین آماری» است نه تشخیص؛ و ردیابی آزمایش‌ها (فصل ۶) در کار با LLMها هم لازم است — کدام نسخه، کدام prompt، کدام داده.

> [!MISTAKE] اشتباه‌های رایج این فصل
> - fine-tune با نرخ یادگیری معمولی (1e-3) — مدل زبانی تخریب می‌شود؛ 1e-5 تا 5e-5.
> - فراموشی ذخیره‌ی توکنایزر همراه مدل.
> - متریک accuracy روی داده‌ی نامتوازن؛ F1/ROC-AUC با فصل ۶.
> - LoRA با r بزرگ و انتظار معجزه؛ یا آموزش روی همه‌ی ماژول‌ها بدون ضرورت.
> - اتکای منفرد به خروجی LLM در موضوع حساس (پزشکی، حقوقی) بدون تأیید انسانی.

:::lab

## تمرین‌ها

**تمرین ۱.** در کد BPE، تعداد mergeها را به ۸ برسان. کدام جفت بعدی ادغام می‌شود؟ حدس بزن «low» و «lower» کجا مشترک می‌شوند و آزمایش کن.

<details><summary>پاسخ (راهنما)</summary>

بعد از «newest»، جفت‌های پرتکرار «l→o» و سپس «lo→w» ادغام می‌شوند تا «low» یک توکن شود و «lower» به «low + er» بشکند. ببین الگو: توکن‌های به‌دست‌آمده معنا-دارِ آماری‌اند، نه واژگانی.
</details>

**تمرین ۲.** در کد Trainer، `learning_rate=2e-5` را به `1e-3` تغییر بده و در Colab اجرا کن. چه چیزی مشاهده می‌کنی و چرا؟

<details><summary>پاسخ (راهنما)</summary>

loss آموزشی نوسان/اوج می‌کند و val به‌مراتب بدتر از حالت مرجع می‌شود — مدل پیش‌آموزش‌دیده با نرخ بزرگ «فراموش» می‌کند (catastrophic forgetting). همان درس فصل ۸: بدنه‌ی پیش‌آموزش‌دیده با نرخ کوچک تطبیق می‌خورد نه بازنویسی.
</details>

**تمرین ۳.** فرض کن می‌خواهی برای سه بیمارستان، سه طبقه‌بند گزارش متنی داری و فقط ۵۰۰ گزارش برچسب‌دار برای هرکدام. مقایسه کن: (الف) سه fine-tune کامل، (ب) یک مدل پایه + سه LoRA adapter. از نظر هزینه، استقرار و حریم خصوصی چه تفاوتی می‌کند؟

<details><summary>پاسخ</summary>

(الف) سه کپی کامل مدل (هر کدام ~۶۶M پارامتر برای DistilBERT؛ برای مدل‌های بزرگ میلیاردها)، سه هزینه‌ی GPU و سه ریسک جداگانه‌ی انتشار وزن‌های آلوده به داده. (ب) یک مدل پایه‌ی مشترک + سه افزونه‌ی چندMB؛ استقرار ساده‌تر و data path محدودتر به adapter. با ۵۰۰ نمونه هم LoRA معمولاً به fine-tune کامل نزدیک است. انتخاب پیش‌فرض منطقی: (ب).
</details>

## کویز

```quiz
Q: هدف پیش‌آموزش BERT چیست؟
- دسته‌بندی احساس نظرات
+ MLM: پنهان‌کردن توکن‌ها و حدس‌زدن‌شان بر اساس دو طرف متن
- ترجمه‌ی جمله به جمله
? همین هدفِ خودنظارتی، فهمِ دوبطرفه‌ی زبان را می‌سازد.
```

```quiz
Q: مزیت اصلی توکن زیرکلمه‌ای (BPE) نسبت به word-level چیست؟
- سرعت بیشترِ GPU
+ پوشش کلمات ناشناخته با ترکیب قطعات شناخته‌شده و واژگانِ کوچکِ کنترل‌شده
- دقت بیشتر در عدد‌ها
? کلمه‌ی جدید با قطعات آماری-معنادار شکسته می‌شود؛ `<unk>` تقریباً حذف می‌شود.
```

```quiz
Q: در LoRA چه چیزی آموزش می‌بیند؟
- همه‌ی وزن‌های مدل پایه
+ فقط ماتریس‌های رتبه‌پایین (BA) اضافه‌شده به بعضی لایه‌ها؛ بدنه منجمد است
- فقط لایه‌ی خروجی
? پارامتر قابل‌آموزش معمولاً <۲٪؛ افزونه‌ها سبک و سوییچ‌پذیرند.
```

```quiz
Q: مدل زبانی با اعتماد بالا یک منبع ناموجود را ارجاع می‌دهد. این پدیده و پاسخ درست به آن؟
- باگ نرم‌افزاری؛ انتظار اصلاح در نسخه بعد
+ توهم؛ مدل «محتمل‌ترین ادامه» تولید می‌کند — راه‌حل: منبع‌دهی (RAG)، خروجی با تأیید انسانی، عدم اتکای منفرد
- نشانه‌ی overfitting؛ با epoch بیشتر حل می‌شود
? خروجی LLM توزیع احتمال است، نه بانک اطلاعاتی.
```

## پروژه‌ی فصل

**«تنظیم دقیق DistilBERT (در Colab)»**:
1. با کد بخش ۴، DistilBERT را روی IMDB (۶ هزار نمونه) fine-tune کن و دقت test را با مدل فصل ۱۰ مقایسه کن؛ جدول: هزینه (زمان GPU)، دقت، نرخ یادگیری؛
2. یک تحلیل خطا از ۱۰ نمونه‌ی اشتباه بده و ببین مدل کجاها شکست می‌خورد؛
3. نسخه‌ی LoRA (بخش ۵) را با r=8 و r=16 بسنج و دقت/حجم افزونه را مقایسه کن؛
4. **اختیاری فارسی**: با ParsBERT روی یک دیتاست فارسی کوچک همین کار را تکرار کن (ویدئوی اول بخش ۴ راهنماست)؛
5. گزارش را با یادداشت «محدودیت‌ها و مسئولیت»: توهم مصداق ندارد (طبقه‌بند) ولی سوگیری و زیرگروه‌ها را چک کن.

## پرامپت برای ایجنت

```text agent
فصل «مدل‌های پیش‌آموزش‌دیده و Hugging Face» را خوانده‌ام. لطفاً:
۱) برای وظیفه‌ای که توصیف می‌کنم (داده، حجم، زبان) بگو کدام خانواده‌ی مدل و کدام نقطه‌ی شروع از Hub؛
۲) یک چک‌لیست fine-tune بده (نرخ، epochs، متریک، توکنایزر) تا طرح من را با آن بسنجی؛
۳) یک سناریوی توهم LLM در کاربرد من بساز تا راهکارهای کاهش را با هم مرور کنیم؛
۴) کد Trainer من را نقد کن (پارامترها، ارزیابی، ذخیره‌سازی).
```
