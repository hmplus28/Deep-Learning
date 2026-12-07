# راهنمای مشارکت در محتوای دوره

قبل از نوشتن یا ویرایش هر درس، این دو فایل را کامل بخوان و رعایت کن:

1. **Skill دائمی پروژه:** [`.agents/skills/deep-learning-lesson-author/SKILL.md`](.agents/skills/deep-learning-lesson-author/SKILL.md) — هویت مدرس، لحن، روش تدریس، مثال‌محوری، فرمول، تصویر، ویدئو، مثال پزشکی و چک‌لیست انتشار.
2. **استاندارد تدریس:** [`TEACHING_STYLE.md`](TEACHING_STYLE.md) — قوانین دائمی آموزشی و محتوایی (نمونه‌ی مرجع پیاده‌شده: بخش «نورون مصنوعی» در `lessons/02-neural-net-from-scratch.md`).

- درس‌ها: `lessons/*.md`؛ بعد از ویرایش `python3 build.py` را اجرا کن.
- تصاویر خارجی: `assets/images/` + ثبت منبع در `assets/images/credits.json`.
- شکل‌های اختصاصی: `tools/gen_figures.py` ← `figures/`.
- ویدئوها: کارت ` ```video ` در درس + ثبت در `VIDEO_SOURCES.md` (فقط ویدئوی بررسی‌شده و معتبر).
- کدها را روی PyTorch و TensorFlow اجرا کن و خروجی نمونه را از اجرای واقعی بگذار.
- فایل‌های موقت (`data/`، وزن مدل‌ها) را کامیت نکن.
- بعد از تکمیل هر فصل، همان‌جا commit و push کن؛ توکن یا secret در هیچ فایلی نباشد.
