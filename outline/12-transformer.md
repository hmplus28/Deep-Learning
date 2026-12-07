---
part: بخش سوم — مدرن
summary: تمام اجزای Transformer (Multi-Head، Positional Encoding، Residual و LayerNorm) و ساخت یک مدل زبانی حرف‌به‌حرف.
time: ۶ تا ۸ ساعت
level: پیشرفته
prereq: فصل ۱۱
project: mini-GPT و تولید متن
---
# اسکلت فصل 12: معماری Transformer و ساخت یک GPT کوچک

> **وضعیت:** باقی‌مانده — ننوشته
> **قبل از شروع:** `outline/README.md` و `TEACHING_STYLE.md` را بخوان. خروجی را در `lessons/12-transformer.md` بساز.

## عنوان نهایی درس
`# فصل 12: معماری Transformer و ساخت یک GPT کوچک`

## سرفصل‌ها و زیرفصل‌ها (ترتیب اجباری)

1. **نگاه کلی به معماری**
   - Encoder و Decoder
2. **Multi-Head Attention**
3. **Positional Encoding**
4. **بلوک Transformer**
   - Residual، LayerNorm، FFN
5. **Decoder و ماسک علّی**
6. **پروژه: mini-GPT**
   - داده‌ی tinyshakespeare
   - آموزش
   - نمونه‌برداری و temperature
7. **Encoder-only/Decoder-only/Encoder-Decoder**
   - BERT، GPT، T5

بعد از درسنامه: `:::lab` ← «تمرین‌ها» ← «کویز» ← «پروژه‌ی فصل» ← «پرامپت برای ایجنت».

## برنامه‌ی کد (روی PyTorch و TensorFlow)
- **آزمایش عملی:** mini-GPT با PyTorch و نسخه‌ی کوتاه Keras (آموزش چند دقیقه‌ای روی GPU Colab)
- **داده:** tinyshakespeare (raw.githubusercontent.com/karpathy/char-rnn)

## تصاویر و ویجت‌ها
- **تصاویر پیشنهادی:** transformer.svg، multi-head-attention.svg (d2l)
- **ویجت تعاملی:** (اختیاری)

## نکات پزشکی (با احتیاط علمی؛ خروجی مدل ≠ تشخیص)
- مدل‌های زبانی در پزشکی: توهم و محدودیت

## پروژه‌ی فصل
- mini-GPT و تولید متن

## موضوع‌های کویز
- ماسک علّی، LayerNorm، نقش positional encoding

## چک‌لیست پذیرش
- [ ] با مسئله/نیاز شروع می‌شود و همه‌ی اصطلاحات معرفی شده‌اند
- [ ] مثال ادامه‌دار + نمونه‌ی عددی مرحله‌به‌مرحله دارد
- [ ] کدها روی هر دو فریمورک اجرا و خروجی واقعی گذاشته شده
- [ ] تصاویر منبع‌دار (یا اختصاصی با ذکر دلیل)، بدون خروج از کادر
- [ ] جمع‌بندی، تمرین با پاسخ، کویز و پرامپت ایجنت دارد
- [ ] `python3 build.py` بدون خطا و رندر در موبایل/دسکتاپ بررسی شد
