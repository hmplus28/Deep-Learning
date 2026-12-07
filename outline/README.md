# راهنمای ایجنت (برای همه‌ی فایل‌های این پوشه)

این پوشه «اسکلت خام» فصل‌های دوره است. هر فایل مشخص می‌کند فصل چه عنوان، زیرفصل، کد، تصویر و پروژه‌ای باید داشته باشد. ایجنتی که فصل را می‌نویسد باید:

1. ابتدا `TEACHING_STYLE.md` را بخواند و دقیقاً رعایت کند. نمونه‌ی مرجع: بخش «نورون مصنوعی» در `lessons/02-neural-net-from-scratch.md`.
2. درس را در `lessons/<id>.md` بنویسد (همان `id` فایل اسکلت). **این پوشه‌ی `outline/` وارد سایت نمی‌شود.**
3. ساختار درس را همان عنوان‌ها و زیرعنوان‌های اسکلت بگیرد (می‌تواند زیرعنوان اضافه کند، ولی سرفصل اصلی را حذف یا جابه‌جا نکند).
4. کدها را روی PyTorch و TensorFlow هر دو اجرا کند و خروجی نمونه را از اجرای واقعی بگذارد.
5. بعد از نوشتن: `python3 build.py`، بررسی رندر (فارسی، فرمول، تصویر، موبایل) و کامیت.

## قالب فایل درس

```markdown
---
part: ...
summary: ...
time: ...
level: ...
prereq: ...
project: ...
---
# فصل N: عنوان
## ... (درسنامه با h2/h3)
:::lab            ← پنل «اجرای عملی» (Colab) را اینجا نشان می‌دهد؛ بعد از درسنامه و قبل از تمرین‌ها
## تمرین‌ها
## کویز
## پروژه‌ی فصل
## پرامپت برای ایجنت
```

## نشانه‌گذاری‌های سایت

| نشانه | کاربرد |
|---|---|
| ` ```python ` | کد مشترک (در هر دو نوت‌بوک) |
| ` ```python pytorch ` + ` ```python tf ` پشت‌سرهم | تب PyTorch/TensorFlow |
| ` ```output ` | خروجی نمونه‌ی واقعی |
| ` ```quiz ` | خط `Q:`، گزینه‌ها با `- ` و پاسخ درست با `+ `، توضیح با `?` |
| ` ```text agent ` | پرامپت قابل‌کپی برای ایجنت |
| ` ```widget نام ` | ویجت تعاملی: `gd` `broadcast` `backprop` `overfit` `softmax` `batch` `trainloop` `neuron` `optimizers` `conv` `threshold` `attention` |
| `> [!TIP]` `[!KEY]` `[!DEF]` `[!EXAMPLE]` `[!MED]` `[!MISTAKE]` `[!WARN]` `[!INFO]` `[!THINK]` `[!SUMMARY]` | باکس‌های رنگی (کم و سنجیده) |
| `{{img:فایل.svg\|کپشن\|کلید_منبع}}` | تصویر خارجی منبع‌دار از `assets/images/` (منبع در `assets/images/credits.json`) |
| `{{fig:نام\|کپشن}}` | شکل اختصاصی از `figures/` (تولید با `tools/gen_figures.py`) |
| `$...$` و `$$...$$` | فرمول KaTeX |

## تصاویر موجود و آماده در `assets/images/` (CC BY-SA 4.0، کتاب d2l.ai)

`correlation` `conv-pad` `conv-stride` `pooling` `lenet` `dropout2` `resnet-block` `residual-block` `vgg` `rnn` `lstm-3` `gru-3` `deep-rnn` `attention-output` `seq2seq-attention-details` `transformer` `multi-head-attention` `bert-one-seq` `gan` `neuron` `singleneuron` `softmaxreg` (همه با پسوند `.svg`).

شکل‌های اختصاصی موجود در `figures/`: `ml-paradigm` `dl-hierarchy` `tensor-ranks` `broadcast` `comp-graph` `neuron` `mlp` `activations` `train-cycle` `data-pipeline` `curves` `lr-schedules`.

## محدودیت‌های محیط ساخت (برای تست کد)

دسترسی به `raw.githubusercontent.com`، `storage.googleapis.com` (Keras datasets و وزن‌ها) و PyPI هست؛ `huggingface.co`، وزن‌های PyTorch Hub و ویکی‌مدیا ممکن است بسته باشند. در این صورت کد را در حد امکان با وزن تصادفی تست کن و در درس صریحاً بنویس چه چیزی فقط در Colab اجرا می‌شود.
