#!/usr/bin/env python3
"""Generates the teaching diagrams in figures/*.svg (theme-aware via CSS variables)."""
import math, pathlib

OUT = pathlib.Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)


def svg(w, h, body):
    return (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img">'
            '<defs><marker id="ar" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" style="fill:var(--mute)"/></marker>'
            '<marker id="arb" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" style="fill:var(--brand)"/></marker>'
            '<marker id="arp" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" style="fill:var(--pink)"/></marker></defs>' + body + "</svg>")


def box(x, y, w, h, label, fill="var(--soft)", stroke="var(--line)", color=None, size=14, bold=False, rx=12):
    st = f"fill:{color}" if color else ""
    fw = "font-weight:700;" if bold else ""
    lines = label.split("\n")
    ty = y + h / 2 + 5 - (len(lines) - 1) * 9
    t = "".join(f'<tspan x="{x+w/2}" dy="{0 if i==0 else 18}">{l}</tspan>' for i, l in enumerate(lines))
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" style="fill:{fill};stroke:{stroke};stroke-width:1.6"/>'
            f'<text x="{x+w/2}" y="{ty}" text-anchor="middle" style="font-size:{size}px;{fw}{st}">{t}</text>')


def wrap(s, maxc):
    words, lines, cur = s.split(" "), [], ""
    for w_ in words:
        if len(cur) + len(w_) + 1 > maxc and cur:
            lines.append(cur); cur = w_
        else:
            cur = (cur + " " + w_).strip()
    return lines + [cur]


def text(x, y, s, size=13, anchor="middle", color=None, bold=False, width=560):
    st = f"fill:{color};" if color else ""
    maxc = int(width / (size * 0.62))
    lines = wrap(s, maxc) if len(s) > maxc else [s]
    t = "".join(f'<tspan x="{x}" dy="{0 if i==0 else round(size*1.5)}">{l}</tspan>' for i, l in enumerate(lines))
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" style="font-size:{size}px;{st}{"font-weight:700;" if bold else ""}">{t}</text>'


def arrow(x1, y1, x2, y2, cls="ar", dash=False, color="var(--mute)"):
    d = "stroke-dasharray:5 4;" if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" style="stroke:{color};stroke-width:2;{d}" marker-end="url(#{cls})"/>'


def write(name, s):
    (OUT / f"{name}.svg").write_text(s, encoding="utf-8")


# 1) classic programming vs machine learning ---------------------------------
b = ""
b += text(300, 24, "برنامه‌نویسی کلاسیک", 15, bold=True)
b += box(20, 40, 110, 44, "داده", "var(--info)", "var(--infob)") + box(20, 100, 110, 44, "قانون\n(ما می‌نویسیم)", "var(--warn)", "var(--warnb)")
b += box(250, 62, 110, 60, "برنامه", "var(--ex)", "var(--exb)", bold=True) + box(480, 70, 100, 44, "جواب", "var(--tip)", "var(--tipb)")
b += arrow(130, 62, 250, 80) + arrow(130, 122, 250, 105) + arrow(360, 92, 480, 92)
b += text(300, 190, "یادگیری ماشین", 15, bold=True)
b += box(20, 206, 110, 44, "داده", "var(--info)", "var(--infob)") + box(20, 266, 110, 44, "جواب‌های درست\n(برچسب)", "var(--tip)", "var(--tipb)")
b += box(250, 228, 110, 60, "یادگیری", "var(--ex)", "var(--exb)", bold=True) + box(480, 236, 100, 44, "قانون", "var(--warn)", "var(--warnb)")
b += arrow(130, 228, 250, 246) + arrow(130, 288, 250, 271) + arrow(360, 258, 480, 258)
b += text(300, 335, "مثال پزشکی: به‌جای نوشتن قانون «اگر سایه در ریه ← ذات‌الریه»، هزاران عکس برچسب‌دار می‌دهیم تا مدل قانون را خودش پیدا کند.", 12.5, color="var(--mute)")
write("ml-paradigm", svg(600, 350, b))

# 2) representation hierarchy ---------------------------------------------------
b = ""
cols = [("ورودی", "پیکسل‌های خام", "var(--soft)"), ("لایه‌ی ۱", "لبه‌ها و خط‌ها", "var(--info)"), ("لایه‌ی ۲", "بافت و شکل‌های ساده", "var(--ex)"),
        ("لایه‌ی ۳", "اجزا: چشم، گوش، سایه", "var(--tip)"), ("خروجی", "گربه ۹۶٪", "var(--key)")]
for i, (t, s, f) in enumerate(cols):
    x = 14 + i * 118
    b += box(x, 50, 100, 120, "", f, "var(--line)")
    b += text(x + 50, 36, t, 13, bold=True) + text(x + 50, 196, s, 11.5, color="var(--mute)")
    for k in range(5 - (i == 4) * 3):
        yy = 72 + k * 22 + (i == 4) * 30
        b += f'<circle cx="{x+50}" cy="{yy}" r="7" style="fill:var(--brand);opacity:{0.35+0.12*((k+i)%5)}"/>'
    if i < 4:
        b += arrow(x + 102, 110, x + 116, 110)
b += text(300, 230, "هر لایه از خروجی لایه‌ی قبل، مفهوم‌های انتزاعی‌تری می‌سازد — به این «یادگیری بازنمایی» می‌گویند.", 12.5, color="var(--mute)")
write("dl-hierarchy", svg(600, 245, b))

# 3) tensor ranks ---------------------------------------------------------------
b = ""


def cell(x, y, n=1, m=1, s=18, fill="var(--brand)", op=.8):
    r = ""
    for i in range(n):
        for j in range(m):
            r += f'<rect x="{x+j*s}" y="{y+i*s}" width="{s-2}" height="{s-2}" rx="3" style="fill:{fill};opacity:{op - 0.04*((i+j)%4)}"/>'
    return r


b += cell(30, 60) + text(39, 120, "اسکالر", 13, bold=True) + text(39, 138, "shape = ()", 11, color="var(--mute)") + text(39, 156, "دمای بدن", 11, color="var(--mute)")
b += cell(120, 60, 1, 5, fill="var(--blue)") + text(165, 120, "بردار", 13, bold=True) + text(165, 138, "shape = (5,)", 11, color="var(--mute)") + text(165, 156, "علائم یک بیمار", 11, color="var(--mute)")
b += cell(250, 42, 4, 5, fill="var(--brand2)") + text(295, 140, "ماتریس", 13, bold=True) + text(295, 158, "shape = (4,5)", 11, color="var(--mute)") + text(295, 176, "جدول ۴ بیمار × ۵ ویژگی", 11, color="var(--mute)")
for k in range(3):
    b += cell(410 + k * 14, 50 - k * 10, 4, 4, 16, "var(--accent)", .6)
b += text(445, 140, "تنسور ۳بعدی", 13, bold=True) + text(445, 158, "shape = (3,4,4)", 11, color="var(--mute)") + text(445, 176, "۳ کانال رنگی یک تصویر", 11, color="var(--mute)")
b += text(300, 218, "تنسور ۴بعدی در پزشکی: یک دسته (batch) از عکس‌های سی‌تی‌اسکن", 14, bold=True)
b += box(130, 232, 340, 54, "(N, C, H, W)  =  (32, 1, 256, 256)", "var(--ex)", "var(--exb)", size=16, bold=True)
b += text(300, 306, "۳۲ تصویر · ۱ کانال خاکستری · ارتفاع ۲۵۶ · عرض ۲۵۶   (در TensorFlow ترتیب: N,H,W,C)", 12, color="var(--mute)")
write("tensor-ranks", svg(600, 320, b))

# 4) broadcasting ----------------------------------------------------------------
b = text(300, 22, "Broadcasting: بردار (4,) به هر سطر ماتریس (3,4) اضافه می‌شود", 14, bold=True)
b += cell(20, 50, 3, 4, 26, "var(--blue)") + text(72, 150, "A  shape (3,4)", 12.5)
b += text(150, 98, "+", 26, bold=True)
b += cell(180, 50, 1, 4, 26, "var(--accent)") + text(232, 170, "B  shape (4,)", 12.5)
for r in range(1, 3):
    b += cell(180, 50 + r * 26, 1, 4, 26, "var(--accent)", .3)
b += text(232, 150, "(سطرهای کم‌رنگ = کپی‌های B)", 11.5, color="var(--mute)")
b += text(345, 98, "=", 26, bold=True) + cell(380, 50, 3, 4, 26, "var(--brand2)") + text(432, 150, "نتیجه  (3,4)", 12.5)
b += text(300, 188, "قاعده: shape‌ها را از راست هم‌تراز کن؛ هر بُعد باید برابر باشد یا یکی‌شان ۱.", 12.5, color="var(--mute)")
b += box(60, 200, 480, 38, "A: (3, 4)     B: (4,) ← می‌شود (1, 4)\nهم‌تراز از راست ✓ ← نتیجه (3, 4)", "var(--tip)", "var(--tipb)", size=12.5)
write("broadcast", svg(600, 255, b))

# 5) computation graph -----------------------------------------------------------
b = text(300, 20, "گراف محاسباتی L = (w·x + b − y)²", 14, bold=True)
N = {"w": (50, 40), "x": (50, 110), "u": (170, 75), "b": (170, 150), "p": (290, 110), "y": (290, 30), "e": (400, 70), "L": (500, 100)}
lab = {"w": "w", "x": "x", "u": "u = w·x", "b": "b", "p": "p = u+b", "y": "y", "e": "e = p−y", "L": "L = e²"}
for k, (x, y) in N.items():
    b += box(x, y, 78, 34, lab[k], "var(--panel)", "var(--brand)", size=12.5, bold=True)
for a, c in [("w", "u"), ("x", "u"), ("u", "p"), ("b", "p"), ("p", "e"), ("y", "e"), ("e", "L")]:
    xa, ya = N[a]; xc, yc = N[c]
    b += arrow(xa + 78, ya + 17, xc - 2, yc + 17, "arb", color="var(--brand)")
b += text(300, 205, "→ مسیر آبی: forward (محاسبه‌ی مقدار)", 12.5, color="var(--brand)", bold=True)
b += text(300, 226, "← مسیر برگشتی: backward؛ گرادیان از L شروع می‌شود و با قاعده‌ی زنجیره‌ای به w و b می‌رسد", 12.5, color="var(--pink)", bold=True)
b += arrow(560, 188, 40, 188, "arp", dash=True, color="var(--pink)")
write("comp-graph", svg(600, 240, b))

# 6) artificial neuron ------------------------------------------------------------
b = ""
ys = [40, 100, 160]
for i, y in enumerate(ys):
    b += f'<circle cx="60" cy="{y}" r="20" style="fill:var(--info);stroke:var(--infob);stroke-width:1.6"/>' + text(60, y + 5, f"x{i+1}", 14, bold=True)
    b += f'<line x1="80" y1="{y}" x2="250" y2="100" style="stroke:var(--mute);stroke-width:1.6"/>'
    t_ = 0.42
    b += text(80 + 170 * t_, y + (100 - y) * t_ - 7, f"w{i+1}", 13, color="var(--accent)", bold=True)
b += f'<circle cx="270" cy="100" r="34" style="fill:var(--ex);stroke:var(--exb);stroke-width:2"/>' + text(270, 96, "Σ", 24, bold=True) + text(270, 116, "جمع وزنی", 10.5, color="var(--mute)")
b += text(270, 160, "+ b (بایاس)", 13, color="var(--pink)", bold=True)
b += arrow(306, 100, 360, 100)
b += box(360, 70, 90, 60, "f(z)\nفعال‌سازی", "var(--tip)", "var(--tipb)", bold=True)
b += arrow(450, 100, 520, 100) + text(555, 105, "خروجی a", 14, bold=True)
b += text(300, 205, "a = f( w₁x₁ + w₂x₂ + w₃x₃ + b )", 15, bold=True)
write("neuron", svg(600, 220, b))

# 7) MLP ---------------------------------------------------------------------------
layers = [3, 5, 5, 2]
names = ["ورودی", "لایه‌ی مخفی ۱", "لایه‌ی مخفی ۲", "خروجی"]
xs = [70, 230, 390, 530]
b = ""
pos = []
for li, n in enumerate(layers):
    pos.append([(xs[li], 40 + (200 - (n - 1) * 40) / 2 + k * 40 - 10) for k in range(n)])
for li in range(len(layers) - 1):
    for (x1, y1) in pos[li]:
        for (x2, y2) in pos[li + 1]:
            b += f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" style="stroke:var(--line);stroke-width:1.2"/>'
cols = ["var(--blue)", "var(--brand)", "var(--brand)", "var(--brand2)"]
for li, pts in enumerate(pos):
    for (x, y) in pts:
        b += f'<circle cx="{x}" cy="{y}" r="14" style="fill:{cols[li]};opacity:.9"/>'
    b += text(xs[li], 255, names[li], 12.5, bold=True) + text(xs[li], 272, f"{layers[li]} نورون", 11, color="var(--mute)")
b += text(300, 18, "هر نورون به همه‌ی نورون‌های لایه‌ی بعد وصل است (لایه‌ی Dense / Linear)", 12.5, color="var(--mute)")
write("mlp", svg(600, 285, b))

# 8) activation functions (computed) ----------------------------------------------
def plot(fn, x0, y0, w, h, xr, yr, color, title):
    d = ""
    for i in range(101):
        xv = xr[0] + (xr[1] - xr[0]) * i / 100
        yv = fn(xv)
        yv = max(yr[0], min(yr[1], yv))
        px = x0 + w * i / 100
        py = y0 + h - h * (yv - yr[0]) / (yr[1] - yr[0])
        d += ("M" if i == 0 else "L") + f"{px:.1f},{py:.1f}"
    zx = x0 + w * (0 - xr[0]) / (xr[1] - xr[0])
    zy = y0 + h - h * (0 - yr[0]) / (yr[1] - yr[0])
    return (f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" style="fill:var(--panel);stroke:var(--line)"/>'
            f'<line x1="{x0}" y1="{zy}" x2="{x0+w}" y2="{zy}" style="stroke:var(--line)"/><line x1="{zx}" y1="{y0}" x2="{zx}" y2="{y0+h}" style="stroke:var(--line)"/>'
            f'<path d="{d}" style="fill:none;stroke:{color};stroke-width:3"/>' + text(x0 + w / 2, y0 - 8, title, 13, bold=True))


b = plot(lambda z: max(0, z), 15, 30, 130, 110, (-4, 4), (-1.2, 4), "var(--brand)", "ReLU")
b += plot(lambda z: 1 / (1 + math.exp(-z)), 160, 30, 130, 110, (-6, 6), (-.2, 1.2), "var(--accent)", "Sigmoid")
b += plot(math.tanh, 305, 30, 130, 110, (-4, 4), (-1.3, 1.3), "var(--brand2)", "tanh")
b += plot(lambda z: z * 0.5 * (1 + math.erf(z / math.sqrt(2))), 450, 30, 130, 110, (-4, 4), (-1.2, 4), "var(--pink)", "GELU")
for x, s in [(80, "max(0,z) — پیش‌فرض"), (225, "خروجی بین ۰ و ۱"), (370, "خروجی بین −۱ و ۱"), (515, "نرم‌شده‌ی ReLU")]:
    b += text(x, 160, s, 11.5, color="var(--mute)")
write("activations", svg(600, 175, b))

# 9) training cycle -------------------------------------------------------------------
b = ""
cx, cy, r = 300, 135, 95
steps = [("۱ Forward", "pred = model(x)", "var(--info)", "var(--infob)"), ("۲ Loss", "loss = L(pred, y)", "var(--warn)", "var(--warnb)"),
         ("۳ zero_grad", "پاک کردن گرادیان قبلی", "var(--soft)", "var(--mute)"), ("۴ Backward", "loss.backward()", "var(--key)", "var(--keyb)"), ("۵ Update", "optimizer.step()", "var(--tip)", "var(--tipb)")]
for i, (t, s, f, st) in enumerate(steps):
    a = -math.pi / 2 + i * 2 * math.pi / 5
    x, y = cx + 215 * math.cos(a) * 1.0, cy + r * math.sin(a)
    b += box(x - 72, y - 24, 144, 48, f"{t}\n{s}", f, st, size=12, bold=False)
    a2 = -math.pi / 2 + (i + 1) * 2 * math.pi / 5
    x2, y2 = cx + 215 * math.cos(a2), cy + r * math.sin(a2)
    b += arrow(x + (x2 - x) * .38, y + (y2 - y) * .38 + (8 if y2 > y else -8), x + (x2 - x) * .62, y + (y2 - y) * .62 + (8 if y2 > y else -8), "arb", color="var(--brand)")
b += text(cx, cy + 2, "هر batch", 15, bold=True) + text(cx, cy + 22, "یک دور", 12, color="var(--mute)")
write("train-cycle", svg(600, 270, b))

# 10) data pipeline ----------------------------------------------------------------------
b = ""
items = [("Dataset\n(همه‌ی داده)", "var(--info)", "var(--infob)"), ("DataLoader\nshuffle + batch", "var(--ex)", "var(--exb)"), ("Model\n(لایه‌ها)", "var(--tip)", "var(--tipb)"),
         ("Loss\n(خطا)", "var(--warn)", "var(--warnb)"), ("Optimizer\n(به‌روزرسانی)", "var(--key)", "var(--keyb)")]
for i, (t, f, s) in enumerate(items):
    x = 10 + i * 118
    b += box(x, 40, 102, 62, t, f, s, size=12.5, bold=True)
    if i < 4:
        b += arrow(x + 104, 71, x + 117, 71)
b += text(60, 128, "۶۰٬۰۰۰ تصویر", 11.5, color="var(--mute)") + text(178, 128, "(128,1,28,28)", 11.5, color="var(--mute)") + text(296, 128, "logits (128,10)", 11.5, color="var(--mute)")
b += text(414, 128, "یک عدد", 11.5, color="var(--mute)") + text(532, 128, "وزن‌ها تغییر می‌کنند", 11.5, color="var(--mute)")
b += f'<path d="M532,36 C532,6 60,6 60,36" style="fill:none;stroke:var(--brand);stroke-width:2;stroke-dasharray:5 4" marker-end="url(#arb)"/>' + text(300, 20, "تکرار برای batch بعدی", 11.5, color="var(--brand)", bold=True)
b += text(300, 160, "یک epoch = وقتی همه‌ی batch‌ها یک بار از این مسیر گذشته باشند", 12.5, color="var(--mute)")
write("data-pipeline", svg(600, 175, b))

# 11) learning curves (computed) ---------------------------------------------------------------
def curve(f, x0, y0, w, h, color, dash=False):
    d = ""
    for i in range(41):
        t = i / 40
        v = f(t)
        d += ("M" if i == 0 else "L") + f"{x0 + w*t:.1f},{y0 + h - h*v:.1f}"
    return f'<path d="{d}" style="fill:none;stroke:{color};stroke-width:3;{"stroke-dasharray:6 4;" if dash else ""}"/>'


panels = [("سالم ✓", lambda t: .85 * math.exp(-3.2 * t) + .12, lambda t: .88 * math.exp(-3 * t) + .16),
          ("Overfitting", lambda t: .85 * math.exp(-4 * t) + .02, lambda t: .75 * math.exp(-3 * t) + .15 + .55 * max(0, t - .35) ** 1.3),
          ("Underfitting", lambda t: .9 - .1 * t - .15 * math.exp(-8 * t) * 0, lambda t: .92 - .1 * t)]
b = ""
for i, (t, ft, fv) in enumerate(panels):
    x0 = 20 + i * 195
    b += f'<rect x="{x0}" y="30" width="170" height="120" rx="10" style="fill:var(--panel);stroke:var(--line)"/>'
    b += curve(ft, x0 + 8, 38, 154, 104, "var(--blue)") + curve(fv, x0 + 8, 38, 154, 104, "var(--accent)", True)
    b += text(x0 + 85, 22, t, 13.5, bold=True) + text(x0 + 85, 168, "epoch ←", 11, color="var(--mute)")
b += text(100, 190, "─ آبی: loss آموزش", 12, color="var(--blue)", bold=True) + text(300, 190, "- - نارنجی: loss اعتبارسنجی (val)", 12, color="var(--accent)", bold=True)
b += text(300, 212, "فاصله‌ی زیاد بین دو منحنی = بیش‌برازش؛ هر دو بالا = کم‌برازش", 12, color="var(--mute)")
write("curves", svg(600, 225, b))
print("figures:", sorted(p.name for p in OUT.glob("*.svg")))


# 12) learning-rate schedules (computed) ---------------------------------------------------
def lr_fig():
    W, H, x0, y0, w, h = 600, 200, 40, 20, 520, 130
    steps = 100
    scheds = [("ثابت", lambda t: 1.0, "var(--mute)"),
              ("Step decay", lambda t: 0.5 ** int(t * 4), "var(--accent)"),
              ("Cosine", lambda t: 0.5 * (1 + math.cos(math.pi * t)), "var(--brand)"),
              ("Warmup + Cosine", lambda t: (t / 0.1) if t < 0.1 else 0.5 * (1 + math.cos(math.pi * (t - 0.1) / 0.9)), "var(--brand2)")]
    b = f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" style="fill:var(--panel);stroke:var(--line)"/>'
    for i, (name, fn, col) in enumerate(scheds):
        d = ""
        for k in range(steps + 1):
            t = k / steps
            d += ("M" if k == 0 else "L") + f"{x0 + w*t:.1f},{y0 + h - h*0.92*fn(t) - 4:.1f}"
        b += f'<path d="{d}" style="fill:none;stroke:{col};stroke-width:3"/>'
        b += text(x0 + 70 + i * 135, 172, "─ " + name, 12.5, color=col, bold=True)
    b += text(x0 + w / 2, 196, "گام آموزش (iteration) ←", 12, color="var(--mute)") + text(22, 85, "lr", 12, color="var(--mute)")
    write("lr-schedules", svg(W, H, b))


lr_fig()


# 13) confusion matrix + ROC (chapter 6) --------------------------------------
def roc_fig():
    b = ""
    # --- confusion matrix (left) -------------------------------------------
    mx, my, cw, ch = 70, 80, 128, 62
    b += text(mx + cw + 15, my - 30, "پیش‌بینی مدل", 13, bold=True)
    b += text(mx + cw / 2, my - 8, "بیمار", 12.5, bold=True, color="var(--brand)")
    b += text(mx + cw + cw / 2, my - 8, "سالم", 12.5, bold=True, color="var(--brand)")
    b += text(mx - 26, my + ch / 2 - 8, "واقعاً", 12, color="var(--mute)") + text(mx - 26, my + ch / 2 + 10, "بیمار", 12, bold=True)
    b += text(mx - 26, my + ch + ch / 2 - 8, "واقعاً", 12, color="var(--mute)") + text(mx - 26, my + ch + ch / 2 + 10, "سالم", 12, bold=True)
    cells = [(0, 0, "TP", "۳۰", "var(--tip)"), (0, 1, "FN", "۱۰", "var(--mist)"),
             (1, 0, "FP", "۱۵", "var(--warn)"), (1, 1, "TN", "۱۴۵", "var(--tip)")]
    for r, c, en, num, col in cells:
        x, y = mx + c * cw, my + r * ch
        b += f'<rect x="{x}" y="{y}" width="{cw-4}" height="{ch-4}" rx="10" style="fill:{col};stroke:var(--line)"/>'
        b += text(x + cw / 2 - 2, y + 24, en, 13, bold=True)
        b += text(x + cw / 2 - 2, y + 44, num + " بیمار", 12.5)
    b += text(mx + cw - 2, my + ch * 2 + 26, "مثال عددی فصل: از ۲۰۰ بیمار؛ بدخیم = کلاس مثبت", 12, color="var(--mute)")
    # --- ROC (right) --------------------------------------------------------
    x0, y0, w, h = 370, 55, 210, 150
    b += f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" style="fill:var(--panel);stroke:var(--line)"/>'
    pts = [(0, 0), (0.02, 0.75), (0.05, 0.9), (0.1, 0.95), (0.2, 0.98), (0.4, 0.99), (1, 1)]
    px = lambda t: x0 + w * t
    py = lambda v: y0 + h - h * v
    poly = " ".join(f"{px(a):.1f},{py(v):.1f}" for a, v in pts) + f" {px(1):.1f},{py(0):.1f}"
    b += f'<polygon points="{poly}" style="fill:var(--brand2);opacity:.16"/>'
    b += f'<polyline points="{" ".join(f"{px(a):.1f},{py(v):.1f}" for a, v in pts)}" style="fill:none;stroke:var(--brand);stroke-width:3"/>'
    b += f'<line x1="{px(0)}" y1="{py(0)}" x2="{px(1)}" y2="{py(1)}" style="stroke:var(--mute);stroke-width:1.6;stroke-dasharray:5 4"/>'
    b += text(px(0.58), py(0.42), "خط تصادفی (AUC=۰٫۵)", 11, color="var(--mute)")
    b += text(px(0.36), py(0.80), "منحنی مدل خوب (AUC≈۰٫۹۹)", 11.5, bold=True, color="var(--brand)")
    b += text(x0 + w / 2, y0 + h + 24, "نرخ هشدار اشتباه (FPR) ←", 12, color="var(--mute)")
    b += f'<text x="{x0 - 10}" y="{y0 + h / 2}" transform="rotate(-90 {x0 - 10} {y0 + h / 2})" text-anchor="middle" style="font-size:12px;fill:var(--mute)">نرخ کشف بیمار (TPR) ←</text>'
    write("roc-cm", svg(620, 250, b))


roc_fig()


# 14) text -> embedding map (chapter 10) --------------------------------------
def emb_fig():
    b = ""
    # pipeline: جمله -> توکن -> id -> بردار
    steps = [("جمله", "«فیلم خوب بود»"), ("توکن‌ها", "فیلم · خوب · بود"),
             ("شناسه", "[۴، ۶، ۲]"), ("بردارها", "۳ بردار ۴بعدی")]
    x0, y0 = 30, 40
    for i, (h, s) in enumerate(steps):
        x = x0 + i * 145
        b += box(x, y0, 130, 52, h, "var(--ex)", "var(--exb)", bold=True, size=13)
        b += text(x + 65, y0 + 72, s, 12, color="var(--mute)")
        if i < 3:
            b += arrow(x + 132, y0 + 26, x + 143, y0 + 26, "arb", color="var(--brand)")
    # semantic map
    mx, my, mw, mh = 60, 130, 220, 110
    b += f'<rect x="{mx}" y="{my}" width="{mw}" height="{mh}" rx="10" style="fill:var(--panel);stroke:var(--line)"/>'
    pts = {"خوب": (30, 35, "var(--tipb)"), "عالی": (55, 22, "var(--tipb)"), "دوست‌داشتم": (28, 62, "var(--tipb)"),
           "بد": (165, 78, "var(--mistb)"), "افتضاح": (185, 92, "var(--mistb)"), "خسته‌کننده": (150, 55, "var(--mistb)")}
    for w, (dx, dy, col) in pts.items():
        b += f'<circle cx="{mx+dx}" cy="{my+dy}" r="4" style="fill:{col}"/>'
        b += text(mx + dx, my + dy - 9, w, 11, color=col, bold=True)
    b += text(mx + mw / 2, my + mh + 22, "نقشه‌ی معنایی ۲بعدیِ شهودی: کلمات هم‌معنا نزدیک هم", 12, color="var(--mute)")
    # angle intuition
    ax, ay = 350, 130
    b += f'<rect x="{ax}" y="{my}" width="{mw}" height="{mh}" rx="10" style="fill:var(--panel);stroke:var(--line)"/>'
    o = (ax + 60, my + 75)
    b += f'<line x1="{o[0]}" y1="{o[1]}" x2="{o[0]+90}" y2="{o[1]-45}" style="stroke:var(--tipb);stroke-width:3"/>'
    b += f'<line x1="{o[0]}" y1="{o[1]}" x2="{o[0]+100}" y2="{o[1]+20}" style="stroke:var(--mistb);stroke-width:3"/>'
    b += text(o[0] + 95, o[1] - 52, "خوب", 11.5, color="var(--tipb)", bold=True)
    b += text(o[0] + 108, o[1] + 26, "بد", 11.5, color="var(--mistb)", bold=True)
    b += text(o[0] - 14, o[1] + 5, "مبدأ", 10.5, color="var(--mute)")
    b += text(ax + mw / 2, my + mh + 22, "«زاویه‌ی» دو بردار = شباهت معنایی (cosine)", 12, color="var(--mute)")
    write("emb-map", svg(620, 270, b))


emb_fig()


# 15) AE -> VAE pipeline (chapter 14) -----------------------------------------
def ae_fig():
    b = ""
    # AE pipeline
    b += box(30, 30, 110, 46, "ورودی\n۲۸×۲۸", "var(--panel)", "var(--line)", bold=True)
    b += arrow(142, 53, 168, 53)
    b += box(170, 30, 130, 46, "Encoder\nفشرده‌سازی", "var(--panel)", "var(--line)", bold=True)
    b += arrow(302, 53, 328, 53)
    b += box(330, 22, 120, 62, "Bottleneck\nz (۳۲ بعدی)", "var(--soft)", "var(--brand)", bold=True)
    b += arrow(452, 53, 478, 53)
    b += box(480, 30, 130, 46, "Decoder\nبازسازی", "var(--panel)", "var(--line)", bold=True)
    b += arrow(612, 53, 638, 53)
    b += box(640, 30, 110, 46, "خروجی\n~ورودی", "var(--panel)", "var(--line)", bold=True)
    b += text(390, 112, "هزینه = فاصله‌ی خروجی از ورودی (MSE)", 12.5, color="var(--mute)")
    # VAE: probabilistic latent
    b += text(390, 148, "در VAE همان گلوگاه احتمالی می‌شود: μ و σ — نمونه‌گیری z ~ N(μ, σ²)", 13, color="var(--ink)", bold=True)
    b += box(150, 170, 480, 120, "", "var(--panel)", "var(--line)")
    # small gaussian blobs
    for i, (cx, cy, lbl) in enumerate([(240, 210, "خوشه‌ی\nکفش"), (390, 200, "خوشه‌ی\nپیراهن"), (540, 215, "خوشه‌ی\nکیف")]):
        b += f'<ellipse cx="{cx}" cy="{cy}" rx="55" ry="26" style="fill:var(--soft);stroke:var(--tipb);stroke-dasharray:4 3"/>'
        b += f'<circle cx="{cx}" cy="{cy}" r="5" style="fill:var(--tipb)"/>'
        b += text(cx, cy + 46, lbl, 11.5, color="var(--tipb)")
    b += arrow(636, 228, 672, 228, "ar")
    b += text(690, 232, "z جدید\nاز N(0,I)", 11.5, color="var(--mistb)")
    b += text(390, 312, "نمونه‌گیری از فضای پیوسته → تولید تصویر جدید؛ درون‌یابی بین دو z → گذار نرم", 12.5, color="var(--mute)")
    write("ae-vae", svg(780, 335, b))


ae_fig()


# 16) 3-class spiral dataset (chapter 02) -------------------------------------
def spiral_fig():
    import numpy as np
    # همان تابع make_spiral درس (n=100, k=3, seed=0) — شکل باید دقیقاً همان داده باشد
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
    W, H = 560, 340
    cx, cy, sc = W / 2, 160, 120
    cols = ["var(--brand)", "var(--tipb)", "var(--mistb)"]
    b = ""
    # محورهای کم‌رنگ
    b += f'<line x1="{cx-250}" y1="{cy}" x2="{cx+250}" y2="{cy}" style="stroke:var(--line);stroke-width:1"/>'
    b += f'<line x1="{cx}" y1="{cy-130}" x2="{cx}" y2="{cy+130}" style="stroke:var(--line);stroke-width:1"/>'
    b += text(cx + 252, cy + 4, "x₁", 12, color="var(--mute)")
    b += text(cx + 12, cy - 136, "x₂", 12, color="var(--mute)")
    for c in range(3):
        m = y == c
        for xi, yi in X[m]:
            b += f'<circle cx="{cx + xi*sc:.1f}" cy="{cy - yi*sc:.1f}" r="3.2" style="fill:{cols[c]};fill-opacity:0.85"/>'
    # راهنما
    for i, (lx, lbl) in enumerate([(430, "کلاس ۰"), (490, "کلاس ۱"), (550, "کلاس ۲")]):
        b += f'<circle cx="{lx}" cy="{H-34}" r="5" style="fill:{cols[i]}"/>'
        b += text(lx + 4, H - 14, lbl, 12, color="var(--ink)")
    b += text(W / 2, 20, "۳۰۰ نمونه در ۳ شاخه‌ی مارپیچی — بدون مرز خطی", 13, color="var(--ink)", bold=True)
    write("spiral", svg(W, H, b))


spiral_fig()


# 17) diffusion forward/reverse on 2D spiral (chapter 16) ----------------------
def diff_fig():
    import numpy as np
    rngd = np.random.default_rng(0)
    n, k = 160, 3
    X = np.zeros((n * k, 2))
    for c in range(k):
        ix = range(n * c, n * (c + 1))
        r = np.linspace(0.0, 1, n)
        t = np.linspace(c * 4, (c + 1) * 4, n) + rngd.normal(0, 0.2, n)
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
    T = 200
    beta = np.linspace(1e-4, 0.02, T)
    abar = np.cumprod(1.0 - beta)
    rng = np.random.default_rng(3)
    W, H = 640, 150
    ts = [0, 50, 100, 199]
    cols = ["var(--brand)", "var(--tipb)", "var(--mistb)"]
    b = ""
    cx0, cy0, sc = 70, 78, 58
    for i, t in enumerate(ts):
        cx = cx0 + i * 165
        if t == 0:
            pts = X
        else:
            e = rng.normal(size=X.shape)
            pts = np.sqrt(abar[t]) * X + np.sqrt(1 - abar[t]) * e
        for (xi, yi), c in zip(pts, [cols[0]] * n + [cols[1]] * n + [cols[2]] * n):
            b += f'<circle cx="{cx + xi*sc:.1f}" cy="{cy0 - yi*sc:.1f}" r="1.7" style="fill:{c};fill-opacity:0.8"/>'
        lbl = "t=0\nداده" if t == 0 else ("t=199\nنویز" if t == 199 else f"t={t}")
        b += text(cx, 142, lbl.replace("\n", " · "), 11.5, color="var(--mute)")
        if i < 3:
            b += arrow(cx + 72, cy0, cx + 92, cy0, "arb", color="var(--mute)")
    b += text(W / 2, 20, "رو‌به‌جلو: داده به‌تدریج در نویز حل می‌شود (فرم بسته‌ی q)", 13, color="var(--ink)", bold=True)
    b += arrow(80, 30, 560, 30, "ar", color="var(--brand)")
    b += text(W / 2, 46, "معکوس: شبکه‌ی نویزیاب، گام‌به‌گام نویز را برمی‌دارد ← تولید", 12, color="var(--brand)")
    write("diffusion-2d", svg(W, H, b))


diff_fig()
