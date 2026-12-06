# فهرست کامل فصل‌ها و زیرفصل‌ها

> مرجع خام برای ایجنت‌ها. جزئیات هر فصل در فایل همنام داخل `outline/`. راهنمای نوشتن: `outline/README.md` و `TEACHING_STYLE.md`.


## فصل 0: نقشه‌ی راه، محیط کار و ذهنیت درست  
*شروع مسیر · ۱ تا ۲ ساعت · وضعیت: نوشته‌شده — نیاز به بازنویسی با TEACHING_STYLE.md*  
فایل: `outline/00-roadmap.md` ← `lessons/00-roadmap.md`

- **یادگیری عمیق چیست؟**
  - از برنامه‌نویسی کلاسیک تا یادگیری
  - «عمیق» یعنی چه؟ (یادگیری بازنمایی)
  - چرا الان؟ داده، سخت‌افزار، الگوریتم
  - کِی DL و کِی ML کلاسیک؟
- **نقشه‌ی دوره و روش کار پروژه‌محور**
- **راه‌اندازی Google Colab**
  - GPU، نصب نسخه‌ها، محدودیت‌ها
- **مرور سریع ML**
  - اجزای مسئله‌ی نظارت‌شده
  - رگرسیون و دسته‌بندی
  - Train/Validation/Test
  - Overfitting و Underfitting

## فصل 1: تنسورها و مشتق‌گیری خودکار (Autograd)  
*بخش اول — هسته‌ی یادگیری عمیق · ۳ تا ۴ ساعت · وضعیت: نوشته‌شده — نیاز به بازنویسی با TEACHING_STYLE.md*  
فایل: `outline/01-tensors-autograd.md` ← `lessons/01-tensors-autograd.md`

- **تنسور چیست؟**
  - رتبه‌ها: اسکالر تا ۴بعدی
  - shape, dtype, device
  - ساخت و عملیات پایه
  - reshape و جابه‌جایی محورها
- **Broadcasting**
  - قاعده‌ی «از راست هم‌تراز کن»
  - دام (3,) در برابر (3,1)
- **NumPy، CPU و GPU**
- **گرادیان**
  - شهود (کوهنورد در مه)
  - نرخ یادگیری
- **قاعده‌ی زنجیره‌ای و گراف محاسباتی**
  - autograd در PyTorch و GradientTape
  - zero_grad, no_grad, detach
- **اولین مدل: گرادیان کاهشی از صفر**
  - seed و تکرارپذیری

## فصل 2: شبکه‌ی عصبی از صفر (نورون، فعال‌سازی، Backpropagation)  
*بخش اول — هسته‌ی یادگیری عمیق · ۵ تا ۶ ساعت · وضعیت: نوشته‌شده — بخش «نورون مصنوعی» با استاندارد جدید بازنویسی شده (نمونه‌ی مرجع)؛ بقیه‌ی بخش‌ها باید هم‌سبک شوند*  
فایل: `outline/02-neural-net-from-scratch.md` ← `lessons/02-neural-net-from-scratch.md`

- **نورون مصنوعی**
  - ایده از کجا آمد؟
  - وزن، بایاس و بقیه‌ی اجزا
  - محاسبه و مثال عددی
  - نقش بایاس و فعال‌سازی
  - از نورون تا لایه و شبکه
- **چرا تابع فعال‌سازی لازم است؟**
  - ReLU, Sigmoid, tanh, GELU
  - قضیه‌ی تقریب جهانی
- **Softmax و Cross-Entropy**
  - پایداری عددی
  - گرادیان p−y
- **Backpropagation قدم‌به‌قدم**
  - قانون شکل‌ها
- **ساخت شبکه با NumPy: مسئله‌ی مارپیچ**
  - مرز تصمیم
- **گرادیان‌چک**
- **همان شبکه با PyTorch و Keras**

## فصل 3: آموزش مدل با PyTorch و Keras (حلقه‌ی آموزش حرفه‌ای)  
*بخش اول — هسته‌ی یادگیری عمیق · ۵ تا ۶ ساعت · وضعیت: نوشته‌شده — نیاز به بازنویسی با TEACHING_STYLE.md*  
فایل: `outline/03-training-pytorch-keras.md` ← `lessons/03-training-pytorch-keras.md`

- **چرخه‌ی آموزش**
  - Mini-batch، epoch، iteration
  - پنج گام هر iteration
- **داده: Dataset/DataLoader و tf.data**
  - اشتباه‌های رایج، نشت داده
- **تعریف مدل**
  - nn.Module
  - Sequential/Functional/Subclassing
- **آموزش**
  - حلقه‌ی دستی PyTorch
  - compile + fit
  - حلقه‌ی سفارشی با GradientTape
- **ارزیابی، منحنی یادگیری**
- **ذخیره و بارگذاری**

## فصل 4: بهینه‌سازی — SGD، Momentum، Adam و نرخ یادگیری  
*بخش اول — هسته‌ی یادگیری عمیق · ۴ تا ۵ ساعت · وضعیت: نوشته‌شده با سبک قبلی — نیاز به بازنویسی لحن با TEACHING_STYLE.md*  
فایل: `outline/04-optimization.md` ← `lessons/04-optimization.md`

- **گرادیان کاهشی؛ سه نسخه**
- **نرخ یادگیری**
- **Momentum**
- **Adam و AdamW**
- **مسابقه‌ی واقعی روی Fashion-MNIST**
- **زمان‌بندی نرخ یادگیری**
  - Step, Cosine, Warmup, OneCycle
- **مقداردهی اولیه**
  - Xavier و He
- **Gradient Clipping**
- **تابع هزینه‌ی مناسب**

## فصل 5: تعمیم‌پذیری و Regularization  
*بخش اول — هسته‌ی یادگیری عمیق · ۴ تا ۵ ساعت · وضعیت: باقی‌مانده — ننوشته*  
فایل: `outline/05-generalization-regularization.md` ← `lessons/05-generalization-regularization.md`

- **Bias و Variance؛ Overfitting و Underfitting**
  - ظرفیت مدل و اندازه‌ی داده
  - خواندن منحنی‌های یادگیری
- **تقسیم داده و اعتبارسنجی**
  - Train/Val/Test
  - Cross-validation
  - نشت داده
- **Weight Decay و L1/L2**
- **Dropout**
  - چرا کار می‌کند
  - train در برابر eval
- **Early Stopping**
- **Batch Normalization و Layer Normalization**
  - تفاوت و جای هر کدام
- **Data Augmentation**
- **چک‌لیست مقابله با Overfitting**

## فصل 6: ارزیابی، متریک‌ها و پروژه‌ی داده‌ی جدولی  
*بخش اول — هسته‌ی یادگیری عمیق · ۵ تا ۶ ساعت · وضعیت: باقی‌مانده — ننوشته*  
فایل: `outline/06-evaluation-tabular-project.md` ← `lessons/06-evaluation-tabular-project.md`

- **چرا Accuracy کافی نیست؟**
- **ماتریس درهم‌ریختگی و متریک‌ها**
  - Sensitivity/Recall, Specificity, Precision, F1
  - آستانه‌ی تصمیم
  - ROC و AUC، PR curve
- **داده‌ی نامتوازن**
  - class weights
  - نمونه‌برداری مجدد
- **پیش‌پردازش داده‌ی جدولی**
  - مقیاس‌دهی
  - ویژگی‌های دسته‌ای و embedding
  - داده‌ی گمشده
- **پروژه‌ی کامل: Breast Cancer Wisconsin**
  - شناخت داده
  - baseline ساده (Logistic Regression)
  - MLP در PyTorch و Keras
  - ارزیابی و انتخاب آستانه
- **دیباگ و ردیابی آزمایش‌ها**
  - overfit کردن یک batch
  - TensorBoard
  - تکرارپذیری
- **محدودیت‌ها و اخلاق در پزشکی**

## فصل 7: شبکه‌های کانولوشنی (CNN)  
*بخش دوم — بینایی و دنباله · ۵ تا ۶ ساعت · وضعیت: باقی‌مانده — ننوشته*  
فایل: `outline/07-cnn.md` ← `lessons/07-cnn.md`

- **چرا MLP برای تصویر کافی نیست؟**
  - تعداد پارامتر، از دست رفتن ساختار مکانی
- **عملیات کانولوشن**
  - فیلتر و نقشه‌ی ویژگی
  - محاسبه‌ی دستی
  - فیلتر لبه‌یاب
- **Padding و Stride**
  - فرمول اندازه‌ی خروجی
- **کانال‌ها و چند فیلتر**
  - (N,C,H,W) در برابر (N,H,W,C)
- **Pooling**
- **میدان دید (Receptive Field)**
- **معماری LeNet**
- **ساخت و آموزش CNN**
  - PyTorch
  - Keras
- **دیدن آنچه شبکه یاد گرفته**
  - فیلترها و feature map‌ها

## فصل 8: CNNهای مدرن و یادگیری انتقالی (Transfer Learning)  
*بخش دوم — بینایی و دنباله · ۵ تا ۶ ساعت · وضعیت: باقی‌مانده — ننوشته*  
فایل: `outline/08-modern-cnn-transfer.md` ← `lessons/08-modern-cnn-transfer.md`

- **روند معماری‌ها**
  - VGG و ایده‌ی بلوک
  - Inception (ایده‌ی شاخه‌های موازی)
- **ResNet و اتصال میان‌بر**
  - چرا شبکه‌ی عمیق‌تر گاهی بدتر می‌شود
  - residual block
- **Transfer Learning**
  - feature extraction در برابر fine-tuning
  - چه زمانی کدام؟
  - نرخ یادگیری لایه‌ها
- **پایپ‌لاین داده و Augmentation برای تصویر**
- **پروژه: طبقه‌بندی گل‌ها**
  - PyTorch (torchvision)
  - Keras (MobileNetV2)
- **تفسیرپذیری: Grad-CAM**
- **تغییر دامنه در پزشکی**

## فصل 9: داده‌ی دنباله‌ای: RNN، LSTM و GRU  
*بخش دوم — بینایی و دنباله · ۵ تا ۶ ساعت · وضعیت: باقی‌مانده — ننوشته*  
فایل: `outline/09-rnn-lstm-gru.md` ← `lessons/09-rnn-lstm-gru.md`

- **داده‌ی دنباله‌ای**
  - مثال‌ها: ECG، علائم حیاتی در زمان، متن
- **RNN ساده**
  - حالت پنهان
  - باز کردن در زمان (BPTT)
- **مشکل حافظه‌ی بلندمدت**
  - vanishing/exploding gradient
- **LSTM**
  - دروازه‌های فراموشی، ورودی، خروجی
  - سلول حافظه
- **GRU و مقایسه با LSTM**
- **RNN عمیق و دوطرفه**
- **پیش‌بینی سری زمانی**
  - پنجره‌بندی داده
- **طبقه‌بندی دنباله**
  - padding/masking

## فصل 10: متن و Embedding  
*بخش دوم — بینایی و دنباله · ۴ تا ۵ ساعت · وضعیت: باقی‌مانده — ننوشته*  
فایل: `outline/10-text-embeddings.md` ← `lessons/10-text-embeddings.md`

- **از متن تا عدد**
  - Tokenization
  - واژگان و توکن‌های ویژه
  - one-hot و محدودیتش
- **Embedding**
  - شهود: نقشه‌ی معنایی
  - لایه‌ی Embedding
  - Word2Vec/GloVe (ایده)
- **طبقه‌بند متن ساده**
  - میانگین embedding
  - طول متغیر، padding و mask
- **طبقه‌بند با LSTM**
- **پروژه: تحلیل احساس IMDB**
  - PyTorch
  - Keras
- **حریم خصوصی و متن پزشکی**

## فصل 11: مکانیزم توجه (Attention)  
*بخش سوم — مدرن · ۴ تا ۵ ساعت · وضعیت: باقی‌مانده — ننوشته*  
فایل: `outline/11-attention.md` ← `lessons/11-attention.md`

- **محدودیت seq2seq**
  - گلوگاه بردار ثابت
- **شهود توجه**
  - جست‌وجو در کتابخانه (Q, K, V)
- **Scaled Dot-Product Attention**
  - مراحل و فرمول
  - چرا تقسیم بر √d
- **Self-Attention**
  - ارجاع‌های دور
- **ماسک‌ها**
  - padding mask و causal mask
- **پیاده‌سازی از صفر**
  - PyTorch
  - TensorFlow
  - مقایسه با پیاده‌سازی رسمی

## فصل 12: معماری Transformer و ساخت یک GPT کوچک  
*بخش سوم — مدرن · ۶ تا ۸ ساعت · وضعیت: باقی‌مانده — ننوشته*  
فایل: `outline/12-transformer.md` ← `lessons/12-transformer.md`

- **نگاه کلی به معماری**
  - Encoder و Decoder
- **Multi-Head Attention**
- **Positional Encoding**
- **بلوک Transformer**
  - Residual، LayerNorm، FFN
- **Decoder و ماسک علّی**
- **پروژه: mini-GPT**
  - داده‌ی tinyshakespeare
  - آموزش
  - نمونه‌برداری و temperature
- **Encoder-only/Decoder-only/Encoder-Decoder**
  - BERT، GPT، T5

## فصل 13: مدل‌های پیش‌آموزش‌دیده و Hugging Face  
*بخش سوم — مدرن · ۴ تا ۵ ساعت · وضعیت: باقی‌مانده — ننوشته (نیاز به اینترنت و Colab؛ در محیط ساخت دسترسی به huggingface.co ممکن است بسته باشد)*  
فایل: `outline/13-pretrained-huggingface.md` ← `lessons/13-pretrained-huggingface.md`

- **پیش‌آموزش و تنظیم دقیق چیست؟**
- **خانواده‌ی مدل‌ها**
  - BERT، GPT، T5
- **Hugging Face Hub، Tokenizer و Pipeline**
- **تنظیم دقیق DistilBERT**
  - داده‌ی متنی
  - Trainer
  - ارزیابی
- **روش‌های سبک: LoRA و PEFT**
- **استفاده‌ی مسئولانه از LLM**
  - توهم، سوگیری، حریم خصوصی

## فصل 14: Autoencoder و VAE  
*بخش سوم — مدرن · ۴ تا ۵ ساعت · وضعیت: باقی‌مانده — ننوشته*  
فایل: `outline/14-autoencoder-vae.md` ← `lessons/14-autoencoder-vae.md`

- **ایده‌ی Autoencoder**
  - Encoder, Bottleneck, Decoder
- **Autoencoder نویززدا**
- **تشخیص ناهنجاری با خطای بازسازی**
- **از AE تا VAE**
  - فضای نهفته‌ی پیوسته
  - KL divergence و ترفند reparameterization
- **ساخت VAE**
  - PyTorch
  - Keras
- **تولید و درون‌یابی**

## فصل 15: شبکه‌های مولد تخاصمی (GAN)  
*بخش سوم — مدرن · ۴ تا ۵ ساعت · وضعیت: باقی‌مانده — ننوشته*  
فایل: `outline/15-gan.md` ← `lessons/15-gan.md`

- **ایده‌ی بازی دو نفره**
  - جاعل و کارآگاه
- **Generator و Discriminator**
  - تابع هزینه
- **DCGAN**
  - PyTorch
  - Keras
- **مشکلات آموزش**
  - Mode Collapse، ناپایداری
- **ارزیابی مدل‌های مولد**
  - FID
- **داده‌ی مصنوعی در پزشکی**
  - فرصت‌ها و خطرها

## فصل 16: مدل‌های Diffusion  
*بخش سوم — مدرن · ۴ تا ۶ ساعت · وضعیت: باقی‌مانده — ننوشته*  
فایل: `outline/16-diffusion.md` ← `lessons/16-diffusion.md`

- **شهود: از وضوح به نویز و برگشت**
- **فرایند رو‌به‌جلو و برنامه‌ی نویز**
- **فرایند معکوس و شبکه‌ی نویزیاب**
  - پیش‌بینی نویز
- **آموزش و نمونه‌برداری (DDPM)**
- **پیاده‌سازی نمونه‌ی ۲بعدی**
  - PyTorch
  - Keras
- **از DDPM تا Stable Diffusion**
  - Latent Diffusion، شرط‌گذاری متنی
- **اخلاق و محدودیت‌ها**

## فصل 17: استقرار، مسئولیت‌پذیری و پروژه‌ی پایانی  
*بخش سوم — مدرن · ۶ تا ۱۰ ساعت · وضعیت: باقی‌مانده — ننوشته*  
فایل: `outline/17-deployment-capstone.md` ← `lessons/17-deployment-capstone.md`

- **ذخیره و خروجی گرفتن مدل**
  - state_dict و SavedModel
  - TorchScript، ONNX، TFLite
- **سرویس‌دهی**
  - FastAPI
  - Gradio
- **پایش و تکرارپذیری (MLOps)**
  - Data drift، نسخه‌بندی
- **هوش مصنوعی مسئولانه**
  - سوگیری، حریم خصوصی، تفسیرپذیری
  - الزامات و محدودیت‌ها در پزشکی
- **پروژه‌ی پایانی**
  - گزینه‌های پیشنهادی
  - معیارهای ارزیابی
