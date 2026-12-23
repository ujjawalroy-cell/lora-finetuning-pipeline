"""Build the LoRA / QLoRA guide PDF."""
import os
import sys
import hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle, PageBreak, KeepTogether, XPreformatted,
                                NextPageTemplate, CondPageBreak)
from reportlab.platypus.tableofcontents import TableOfContents

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")
EQ = os.path.join(HERE, "eqs")
SNIP = os.path.join(HERE, "snippets")
OUT = sys.argv[1]
os.makedirs(EQ, exist_ok=True)

# ------------------------------------------------------------------ fonts
fd = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
for name, f in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf"),
                ("DV-BI", "DejaVuSans-BoldOblique.ttf"), ("DVM", "DejaVuSansMono.ttf"), ("DVM-B", "DejaVuSansMono-Bold.ttf"),
                ("DVS", "DejaVuSerif.ttf"), ("DVS-B", "DejaVuSerif-Bold.ttf"), ("DVS-I", "DejaVuSerif-Italic.ttf"),
                ("DVS-BI", "DejaVuSerif-BoldItalic.ttf")]:
    pdfmetrics.registerFont(TTFont(name, os.path.join(fd, f)))
for fam, r, b, i, bi in [("DV", "DV", "DV-B", "DV-I", "DV-BI"), ("DVS", "DVS", "DVS-B", "DVS-I", "DVS-BI")]:
    addMapping(fam, 0, 0, r); addMapping(fam, 1, 0, b); addMapping(fam, 0, 1, i); addMapping(fam, 1, 1, bi)
addMapping("DVM", 0, 0, "DVM"); addMapping("DVM", 1, 0, "DVM-B"); addMapping("DVM", 0, 1, "DVM"); addMapping("DVM", 1, 1, "DVM-B")

INK = colors.HexColor("#1F2937")
MUTED = colors.HexColor("#6B7280")
ACCENT = colors.HexColor("#E8833A")
PURPLE = colors.HexColor("#7A5AF8")
BLUE = colors.HexColor("#2F6FDE")
TEAL = colors.HexColor("#0E7490")

# ------------------------------------------------------------------ styles
body = ParagraphStyle("body", fontName="DVS", fontSize=10, leading=14.6, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=7)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=16, bulletIndent=5, spaceAfter=3.5, alignment=TA_LEFT)
H1 = ParagraphStyle("H1", fontName="DV-B", fontSize=19, leading=24, textColor=INK, spaceBefore=4, spaceAfter=10)
H2 = ParagraphStyle("H2", fontName="DV-B", fontSize=13.2, leading=17, textColor=ACCENT, spaceBefore=12, spaceAfter=6)
H3 = ParagraphStyle("H3", fontName="DV-B", fontSize=10.8, leading=14, textColor=INK, spaceBefore=8, spaceAfter=4)
caption = ParagraphStyle("cap", fontName="DV-I", fontSize=8.6, leading=11.5, textColor=MUTED, alignment=TA_CENTER, spaceBefore=3, spaceAfter=12)
code_style = ParagraphStyle("code", fontName="DVM", fontSize=7.9, leading=10.2, textColor=INK,
                            backColor=colors.HexColor("#F6F8FA"), borderColor=colors.HexColor("#D0D7DE"),
                            borderWidth=0.6, borderPadding=(7, 7, 7, 7), leftIndent=7, rightIndent=7,
                            spaceBefore=8, spaceAfter=14)
cell = ParagraphStyle("cell", fontName="DV", fontSize=8.6, leading=11.2, textColor=INK)
cellb = ParagraphStyle("cellb", parent=cell, fontName="DV-B", textColor=colors.white)
qstyle = ParagraphStyle("q", fontName="DV-B", fontSize=10.2, leading=14, textColor=INK, spaceBefore=9, spaceAfter=3)
astyle = ParagraphStyle("a", parent=body, leftIndent=12, spaceAfter=4)

story = []
P = lambda t, s=body: story.append(Paragraph(t, s))


def bullets(items, style=bullet):
    for it in items:
        story.append(Paragraph(it, style, bulletText="•"))
    story.append(Spacer(1, 4))


def h1(t):
    story.append(PageBreak()); story.append(Paragraph(t, H1))


def h2(t):
    story.append(CondPageBreak(4 * cm)); story.append(Paragraph(t, H2))


def h3(t):
    story.append(CondPageBreak(3 * cm)); story.append(Paragraph(t, H3))


def figure(fname, cap, width=16.5 * cm):
    path = os.path.join(FIG, fname)
    _t = Image(path)
    img = Image(path, width=width, height=width * _t.imageHeight / _t.imageWidth)
    story.append(KeepTogether([img, Paragraph(cap, caption)]))


def eq(latex, size=15, label=None):
    """Render a display equation with matplotlib mathtext and embed it."""
    key = hashlib.md5((latex + str(size)).encode()).hexdigest()[:12]
    path = os.path.join(EQ, key + ".png")
    if not os.path.exists(path):
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${latex}$", fontsize=size, color="#1F2937")
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=True)
        plt.close(fig)
    _t = Image(path)
    w, h = _t.imageWidth / 300 * 72 * 0.84, _t.imageHeight / 300 * 72 * 0.84
    maxw = 15.5 * cm
    if w > maxw:
        h, w = h * maxw / w, maxw
    img = Image(path, width=w, height=h)
    if label:
        t = Table([[img, Paragraph(f"({label})", ParagraphStyle("el", parent=cell, alignment=2, textColor=MUTED))]],
                  colWidths=[15.2 * cm, 1.2 * cm])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (0, 0), "CENTER")]))
        story.append(Spacer(1, 2)); story.append(t); story.append(Spacer(1, 6))
    else:
        img.hAlign = "CENTER"
        story.append(Spacer(1, 2)); story.append(img); story.append(Spacer(1, 8))


def callout(title, text, color=ACCENT, bg="#FFF4EB"):
    t = Table([[Paragraph(f"<font name='DV-B' color='{color.hexval().replace('0x', '#')}'>{title}</font><br/>{text}",
                          ParagraphStyle("co", parent=body, fontSize=9.6, leading=13.6, spaceAfter=0))]],
              colWidths=[16.4 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                           ("LINEBEFORE", (0, 0), (0, -1), 3, color),
                           ("LEFTPADDING", (0, 0), (-1, -1), 11), ("RIGHTPADDING", (0, 0), (-1, -1), 11),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)]))
    story.append(Spacer(1, 3)); story.append(t); story.append(Spacer(1, 10))


TOKCOL = [(Token.Comment, "#6A737D"), (Token.Literal.String, "#0A7F3F"), (Token.Literal.Number, "#B35900"),
          (Token.Keyword, "#CF222E"), (Token.Name.Builtin, "#8250DF"), (Token.Name.Function, "#6639BA"),
          (Token.Name.Class, "#6639BA"), (Token.Name.Decorator, "#8250DF"), (Token.Operator.Word, "#CF222E")]


def code(src):
    out = []
    for ttype, val in lex(src.rstrip("\n"), PythonLexer()):
        v = val.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        col = next((c for t, c in TOKCOL if ttype in t), None)
        bold = ttype in Token.Keyword
        if col:
            v = f"<font color='{col}'>{'<b>' if bold else ''}{v}{'</b>' if bold else ''}</font>"
        out.append(v)
    story.append(XPreformatted("".join(out), code_style))


def snippet(name):
    with open(os.path.join(SNIP, name), encoding="utf-8") as f:
        code(f.read())


def table(rows, widths, header_bg=INK, zebra=True, fs=None):
    st = cell if fs is None else ParagraphStyle("cx", parent=cell, fontSize=fs, leading=fs * 1.32)
    stb = cellb if fs is None else ParagraphStyle("cxb", parent=cellb, fontSize=fs, leading=fs * 1.32)
    data = [[Paragraph(c, stb) for c in rows[0]]] + [[Paragraph(c, st) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=widths, repeatRows=1)
    sty = [("BACKGROUND", (0, 0), (-1, 0), header_bg), ("VALIGN", (0, 0), (-1, -1), "TOP"),
           ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#E5E7EB")),
           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
           ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]
    if zebra:
        for i in range(2, len(data), 2):
            sty.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F9FAFB")))
    t.setStyle(TableStyle(sty))
    story.append(Spacer(1, 4)); story.append(t); story.append(Spacer(1, 10))


# ================================================================== CONTENT
# ---------------- cover
story.append(Spacer(1, 4.2 * cm))
story.append(Paragraph("A DEEP DIVE", ParagraphStyle("k", fontName="DV-B", fontSize=11, textColor=ACCENT, leading=14)))
story.append(Spacer(1, 6))
story.append(Paragraph("LoRA &amp; QLoRA Fine-Tuning", ParagraphStyle("t", fontName="DV-B", fontSize=34, leading=40, textColor=INK)))
story.append(Spacer(1, 8))
story.append(Paragraph("Intuition, mathematics, from-scratch code, production recipes and interview questions",
                       ParagraphStyle("st", fontName="DVS", fontSize=14.5, leading=20, textColor=MUTED)))
story.append(Spacer(1, 1.2 * cm))
_tmp = Image(os.path.join(FIG, "fig1_architecture.png")); img = Image(os.path.join(FIG, "fig1_architecture.png"), width=16.5 * cm, height=16.5 * cm * _tmp.imageHeight / _tmp.imageWidth)
story.append(img)
story.append(Spacer(1, 1.2 * cm))
cover_rows = [["What you will learn", ""],
              ["Part I", "Why parameter-efficient fine-tuning, and the low-rank intuition"],
              ["Part II", "LoRA mathematics: decomposition, SVD, initialization, scaling, gradients, merging"],
              ["Part III", "QLoRA mathematics: blockwise quantization, NF4, double quantization, paged optimizers"],
              ["Part IV", "Runnable code: LoRA from scratch, NF4 from scratch, Hugging Face PEFT + bitsandbytes"],
              ["Part V", "Hyperparameters, variants, pitfalls and 32 interview questions with answers"]]
t = Table([[Paragraph(a, ParagraphStyle("c1", parent=cell, fontName="DV-B", textColor=ACCENT)), Paragraph(b, cell)] for a, b in cover_rows[1:]],
          colWidths=[2.2 * cm, 14.2 * cm])
t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#E5E7EB")), ("TOPPADDING", (0, 0), (-1, -1), 4),
                       ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
story.append(t)
story.append(NextPageTemplate("main"))
story.append(PageBreak())

# ---------------- TOC
story.append(Paragraph("Contents", ParagraphStyle("H1c", parent=H1)))
toc = TableOfContents()
toc.levelStyles = [ParagraphStyle("t1", fontName="DV-B", fontSize=10.5, leading=16, leftIndent=0, textColor=INK, spaceBefore=4),
                   ParagraphStyle("t2", fontName="DVS", fontSize=9.4, leading=13, leftIndent=16, textColor=INK)]
story.append(toc)

# ================= 1. motivation
h1("1. Why Parameter-Efficient Fine-Tuning?")
P("A pretrained large language model (LLM) already knows grammar, facts, reasoning patterns and a lot of world knowledge. "
  "<b>Fine-tuning</b> adapts it to a narrower goal: following instructions, writing in a company's style, extracting fields "
  "from invoices, answering in a domain such as law or medicine. The classical approach, <b>full fine-tuning</b>, "
  "updates every one of the model's parameters with gradient descent. For modern models this is expensive in three ways:")
bullets([
    "<b>Compute and memory.</b> Training with AdamW in mixed precision needs about <b>16 bytes per parameter</b> "
    "(weights, gradients, FP32 master weights and two optimizer moments). A 7B model needs ≈ 108 GB before a single "
    "activation is stored, which means several 80 GB GPUs.",
    "<b>Storage and serving.</b> Every task produces a full copy of the model. Ten customer-specific 70B models means "
    "ten 140 GB checkpoints, and they cannot share GPU memory at serving time.",
    "<b>Forgetting and instability.</b> Moving all weights freely on a small dataset can overwrite general capabilities "
    "(<i>catastrophic forgetting</i>) and overfit quickly.",
])
P("<b>Parameter-efficient fine-tuning (PEFT)</b> methods freeze the pretrained weights and train only a small number of "
  "new or selected parameters. The main families are:")
table([["Family", "Idea", "Examples", "Inference overhead"],
       ["Additive: adapters", "Insert small bottleneck MLPs between layers", "Houlsby adapters, Pfeiffer adapters", "Yes: extra sequential layers"],
       ["Additive: soft prompts", "Learn continuous prompt or prefix vectors", "Prompt tuning, prefix tuning, P-tuning", "Uses up context length"],
       ["Selective", "Train a chosen subset of existing weights", "BitFit (biases only), last-k layers", "None"],
       ["Reparameterization", "Express the weight update in a cheap low-dimensional form", "<b>LoRA</b>, DoRA, AdaLoRA, VeRA", "<b>None after merging</b>"]],
      [3.3 * cm, 5.0 * cm, 4.6 * cm, 3.5 * cm])
P("LoRA (<i>Low-Rank Adaptation</i>, Hu et al., 2021) became the default PEFT method because it combines very few "
  "trainable parameters, quality close to full fine-tuning, and <b>no extra inference latency</b>. QLoRA (Dettmers et al., 2023) "
  "then made it possible to fine-tune a 65B model on a single 48 GB GPU by storing the frozen base model in 4 bits.")

# ================= 2. intuition
h1("2. The Intuition Behind LoRA")
h2("2.1 Fine-tuning is a small nudge, not a rewrite")
P("Think of a pretrained weight matrix <i>W</i><sub>0</sub> as a large, well-organized library. Fine-tuning for a new task "
  "does not rebuild the library. It adds a few new shelves and moves some books. The change Δ<i>W</i> = <i>W</i><sub>ft</sub> − <i>W</i><sub>0</sub> "
  "is <b>structured</b>: it mostly acts along a few directions in weight space, for example \"be more formal\", \"prefer JSON output\" "
  "or \"pay attention to clause numbers\".")
P("This idea has empirical support. Aghajanyan et al. (2020) showed that pretrained language models have a very low "
  "<b>intrinsic dimension</b>. If you optimize only <i>d</i> parameters, randomly projected into the full parameter space, "
  "you can reach 90% of full fine-tuning performance with <i>d</i> in the hundreds or low thousands, even for models with "
  "hundreds of millions of weights. Larger and better-pretrained models have an even <i>smaller</i> intrinsic dimension.")
callout("Hypothesis behind LoRA",
        "The weight update needed during adaptation has a low <b>intrinsic rank</b>. So instead of learning a dense "
        "<i>d</i> × <i>k</i> matrix Δ<i>W</i>, we can learn it directly in factored form Δ<i>W</i> = <i>BA</i> with a tiny inner dimension <i>r</i>.")
h2("2.2 What “low rank” means geometrically")
P("A <i>d</i> × <i>k</i> matrix of rank <i>r</i> maps every input into an <i>r</i>-dimensional subspace of the output space. "
  "Its action is a sum of <i>r</i> rank-1 pieces <i>u</i><sub>i</sub><i>v</i><sub>i</sub><super>T</super>. Each piece reads one "
  "direction <i>v</i><sub>i</sub> of the input (\"how much of feature <i>i</i> is present?\") and writes along one direction "
  "<i>u</i><sub>i</sub> of the output. A rank-8 update can only learn 8 such read/write pairs per layer. "
  "That turns out to be enough for most adaptation tasks, because the model already has the features it needs and "
  "only has to re-weight and re-route them.")
figure("fig3_spectrum.png",
       "Figure 1. Left: the singular values of a structured update fall off sharply, while a random matrix has a flat spectrum. "
       "Right: a handful of directions captures almost all of the update's energy. LoRA bets that real fine-tuning updates look like the orange curve.")
h2("2.3 Two analogies that help in interviews")
bullets([
    "<b>Compression analogy.</b> A photo can be stored with only its top few singular vectors and still look right. "
    "LoRA stores the fine-tuning <i>change</i> in that compressed form from the start, instead of computing the full change and compressing it afterwards.",
    "<b>Steering analogy.</b> The pretrained model is a car that can already drive. Full fine-tuning rebuilds the engine. "
    "LoRA adds a small steering correction that can be removed or swapped (adapter hot-swapping), while the car stays the same.",
])

# ================= 3. LoRA math
h1("3. The Mathematics of LoRA")
h2("3.1 Formulation")
P("Take any linear layer in the network (an attention projection or an MLP projection) with pretrained weight "
  "<i>W</i><sub>0</sub>. For an input <i>x</i> the layer computes <i>h</i> = <i>W</i><sub>0</sub><i>x</i>. "
  "LoRA freezes <i>W</i><sub>0</sub> and adds a trainable low-rank update:")
eq(r"h \;=\; W_0x + \Delta W x \;=\; W_0 x + \frac{\alpha}{r}\,B A\,x", 17, "1")
eq(r"W_0 \in \mathbb{R}^{d\times k},\qquad B \in \mathbb{R}^{d\times r},\qquad A \in \mathbb{R}^{r\times k},\qquad r \ll \min(d,k)", 14, "2")
P("<i>A</i> is the <b>down-projection</b>: it compresses the <i>k</i>-dimensional input into <i>r</i> numbers. "
  "<i>B</i> is the <b>up-projection</b>: it expands those <i>r</i> numbers into a <i>d</i>-dimensional correction. "
  "α is a constant scaling hyperparameter (Section 3.4). During training only <i>A</i> and <i>B</i> receive gradients.")
figure("fig1_architecture.png", "Figure 2. Full fine-tuning (left) updates the whole matrix. LoRA (right) keeps W<sub>0</sub> frozen and learns a parallel rank-r bypass BA.")
figure("fig2_decomposition.png", "Figure 3. Shapes in the factorization. A d × k update is replaced by two thin matrices with r(d + k) entries in total.", 15.5 * cm)

h2("3.2 Rank, SVD and the best low-rank approximation")
P("Since <i>BA</i> passes through an <i>r</i>-dimensional bottleneck, its rank is bounded:")
eq(r"\mathrm{rank}(BA)\;\leq\;\min(\mathrm{rank}(B),\,\mathrm{rank}(A))\;\leq\; r", 15, "3")
P("Every matrix has a <b>singular value decomposition</b> (SVD), with orthonormal <i>u</i><sub>i</sub>, <i>v</i><sub>i</sub> and "
  "σ<sub>1</sub> ≥ σ<sub>2</sub> ≥ … ≥ 0:")
eq(r"\Delta W \;=\; U\Sigma V^{T} \;=\; \sum_{i=1}^{\min(d,k)} \sigma_i\, u_i v_i^{T}", 15, "4")
P("The <b>Eckart–Young–Mirsky theorem</b> says the best rank-<i>r</i> approximation in Frobenius (and spectral) norm is "
  "obtained by keeping the top <i>r</i> terms, and the error is exactly the energy in the discarded singular values:")
eq(r"\min_{\mathrm{rank}(M)\leq r}\;\|\Delta W - M\|_F^2 \;=\; \sum_{i>r}\sigma_i^2,\qquad M^{*} = \sum_{i=1}^{r}\sigma_i u_i v_i^T", 15, "5")
P("So if the true fine-tuning update has rapidly decaying singular values, a rank-<i>r</i> factorization loses almost nothing. "
  "LoRA never computes an SVD. It parameterizes the update as <i>BA</i> and lets gradient descent find a good rank-<i>r</i> "
  "subspace directly. In the LoRA paper, the subspaces learned with <i>r</i> = 8 and <i>r</i> = 64 overlapped strongly in their "
  "top directions, which suggests that a few directions carry most of the useful signal.")
P("Note that the factorization is <b>not unique</b>: for any invertible <i>r</i> × <i>r</i> matrix <i>G</i>, "
  "(<i>BG</i>)(<i>G</i><super>−1</super><i>A</i>) = <i>BA</i>. Only the product matters. This symmetry is the reason methods "
  "like LoRA+ use different learning rates for <i>A</i> and <i>B</i>.")

h2("3.3 Initialization: why B = 0 and A is random")
eq(r"A_{ij} \sim \mathcal{N}(0,\sigma^2)\ \ \mathrm{(or\ Kaiming\ uniform)},\qquad B = 0\quad\Rightarrow\quad \Delta W = BA = 0\ \ \mathrm{at}\ t=0", 14, "6")
bullets([
    "<b>Function preservation.</b> At step 0 the adapted model is <i>exactly</i> the pretrained model. Training starts from the known-good point instead of a randomly perturbed one.",
    "<b>Why not both zero?</b> Then ∂<font name='DV'>ℒ</font>/∂<i>A</i> ∝ <i>B</i><super>T</super>(…) = 0 and ∂<font name='DV'>ℒ</font>/∂<i>B</i> ∝ (…)(<i>Ax</i>)<super>T</super> = 0. Both gradients vanish forever. This is a saddle point, and symmetry is never broken.",
    "<b>Why not both random?</b> Then Δ<i>W</i> ≠ 0 at the start, which injects noise into a well-tuned network and can harm early training.",
    "<b>One random, one zero</b> gives a zero product but a non-zero gradient for <i>B</i>. After the first step <i>B</i> ≠ 0, and <i>A</i> starts learning too. (Choosing <i>A</i> = 0 and <i>B</i> random works symmetrically. PEFT follows the paper's convention.)",
])

h2("3.4 The scaling factor α / r")
P("The update is multiplied by <i>s</i> = α / <i>r</i>. In the paper α is fixed to the first <i>r</i> tried and never tuned. "
  "The purpose is to <b>decouple the learning rate from the rank</b>. With Adam, each step changes every entry of <i>A</i> and "
  "<i>B</i> by roughly the learning rate η, regardless of gradient scale. A larger <i>r</i> sums more rank-1 terms, so the "
  "magnitude of <i>BAx</i> grows with <i>r</i>. Dividing by <i>r</i> keeps the size of the update roughly constant when you change the "
  "rank, so you do not have to retune η every time.")
bullets([
    "Common practice: α = <i>r</i> (<i>s</i> = 1) or α = 2<i>r</i> (<i>s</i> = 2), e.g. <i>r</i> = 16, α = 32.",
    "Increasing α is (almost) equivalent to increasing the learning rate of the adapter.",
    "<b>rsLoRA</b> (Kalajdzievski, 2023) shows that 1/<i>r</i> over-shrinks large ranks, so they learn too slowly. "
    "The rank-stabilized factor below keeps activations and gradients at a stable scale as <i>r</i> grows, which makes high ranks useful again "
    "(<font name='DVM'>use_rslora=True</font> in PEFT).",
])
eq(r"\gamma_r^{\mathrm{LoRA}} = \frac{\alpha}{r}\qquad\longrightarrow\qquad \gamma_r^{\mathrm{rsLoRA}} = \frac{\alpha}{\sqrt{r}}", 15, "7")

h2("3.5 Forward and backward pass")
P("For a batch, write the inputs as columns of <i>X</i> ∈ ℝ<super>k×n</super> and let <i>G</i> = ∂<font name='DV'>ℒ</font>/∂<i>H</i> ∈ ℝ<super>d×n</super> be "
  "the gradient arriving from the next layer. With <i>H</i> = <i>W</i><sub>0</sub><i>X</i> + <i>s</i><i>BAX</i>:")
eq(r"\frac{\partial\mathcal{L}}{\partial B} = s\,G\,(AX)^{T}\in\mathbb{R}^{d\times r},\qquad \frac{\partial\mathcal{L}}{\partial A} = s\,B^{T}G\,X^{T}\in\mathbb{R}^{r\times k}", 15, "8")
eq(r"\frac{\partial\mathcal{L}}{\partial X} = W_0^{T}G + s\,A^{T}B^{T}G\qquad(\mathrm{needed\ for\ backprop;\ no\ }\partial\mathcal{L}/\partial W_0\ \mathrm{is\ formed})", 13, "9")
P("Three practical consequences follow from these equations:")
bullets([
    "At <i>t</i> = 0, <i>B</i> = 0, so ∂<font name='DV'>ℒ</font>/∂<i>A</i> = 0 and only <i>B</i> moves in the first step (Section 3.3).",
    "The <i>d</i> × <i>k</i> gradient ∂<font name='DV'>ℒ</font>/∂<i>W</i><sub>0</sub> = <i>GX</i><super>T</super> is never computed or stored. That removes "
    "about one third of the backward FLOPs for frozen layers and all of their gradient and optimizer memory.",
    "Activations still have to be stored to compute ∂<font name='DV'>ℒ</font>/∂<i>X</i>, so <b>LoRA does not reduce activation memory</b>. Use gradient checkpointing for that.",
    "Compute the adapter as (<i>XA</i><super>T</super>)<i>B</i><super>T</super>, which costs <i>O</i>(<i>nr</i>(<i>d</i> + <i>k</i>)), and never form <i>BA</i> (<i>O</i>(<i>dk</i>)) during training.",
])

h2("3.6 Counting parameters")
eq(r"|\Theta_{\mathrm{LoRA}}| = r\,(d+k)\qquad\mathrm{vs.}\qquad |\Theta_{\mathrm{full}}| = d\,k,\qquad \mathrm{ratio} = \frac{r(d+k)}{dk}", 15, "10")
P("<b>Worked example: one layer.</b> <i>d</i> = <i>k</i> = 4096, <i>r</i> = 8: full = 16,777,216, LoRA = 8 × 8192 = 65,536, "
  "which is 0.39%, or 256× fewer.")
P("<b>Worked example: a whole 7B Llama-style model</b> (32 layers, hidden 4096, MLP 11008, LoRA on q, k, v, o, gate, up and down). "
  "Per layer and per unit of rank: 4·(4096+4096) + 2·(4096+11008) + (11008+4096) = 78,080. Over 32 layers that is 2,498,560·<i>r</i>, "
  "so <i>r</i> = 16 gives ≈ <b>40 M</b> trainable parameters, about 0.6% of 6.74 B.")
figure("fig4_params.png", "Figure 4. Trainable parameter count grows linearly in r but stays two to three orders of magnitude below full fine-tuning.")

h2("3.7 Merging: zero inference latency")
P("Because the adapter is linear and sits in parallel with <i>W</i><sub>0</sub>, it can be folded into the weight after training:")
eq(r"W_{\mathrm{merged}} = W_0 + \frac{\alpha}{r}BA\qquad\Rightarrow\qquad h = W_{\mathrm{merged}}\,x", 16, "11")
P("The merged model has exactly the original architecture and speed. This is LoRA's main advantage over adapters, which add "
  "sequential layers and latency. To switch tasks, subtract <i>sBA</i> and add <i>sB</i>'<i>A</i>'. Alternatively, keep adapters "
  "unmerged and serve many of them on one shared base model (S-LoRA, vLLM multi-LoRA, Punica). This trades a small amount "
  "of compute for massive memory sharing.")

h2("3.8 Which matrices to adapt?")
P("The original paper adapted only the attention projections <i>W</i><sub>q</sub> and <i>W</i><sub>v</sub> and found that, "
  "for a fixed parameter budget, <b>adapting more matrix types at a lower rank beats adapting fewer at a higher rank</b>. "
  "Later work, QLoRA especially, found that applying LoRA to <b>all linear layers</b> (including the MLP projections) "
  "is the most important factor for matching full fine-tuning quality. Rank matters much less. Embeddings and the LM head "
  "are usually left frozen, unless you add new tokens, in which case train them fully via "
  "<font name='DVM'>modules_to_save</font>.")

# ================= 4. memory
h1("4. Anatomy of Fine-Tuning Memory")
P("To see why LoRA and QLoRA matter, account for every byte. With mixed-precision AdamW, each <b>trainable</b> parameter costs:")
eq(r"2_{\ \mathrm{BF16\ weight}} + 2_{\ \mathrm{BF16\ grad}} + 4_{\ \mathrm{FP32\ master}} + (4 + 4)_{\ \mathrm{Adam}\ m,\,v} \;=\; 16\ \mathrm{bytes}", 14, "12")
P("A <b>frozen</b> parameter costs only its storage: 2 bytes in BF16, or about 0.52 bytes in NF4 with double quantization. "
  "Activations come on top of this. They scale with batch × sequence length × hidden size × layers, and gradient "
  "checkpointing reduces them.")
figure("fig5_memory.png", "Figure 5. Static memory for a 6.74B-parameter model. LoRA removes almost all gradient and optimizer memory. "
       "QLoRA also shrinks the frozen weights about 3.9×.")
table([["Setup (7B model)", "Weights", "Grad + optimizer", "Total (no activations)", "Fits on"],
       ["Full FT, BF16 + AdamW", "13.5 GB + 27 GB master", "67 GB", "≈ 108 GB", "2× A100-80GB"],
       ["LoRA r=16, BF16 base", "13.5 GB", "≈ 0.6 GB", "≈ 14 GB", "A100-40GB / 24 GB with care"],
       ["QLoRA r=16, NF4 + DQ base", "≈ 3.5 GB", "≈ 0.6 GB", "≈ 4 GB", "16 GB consumer GPU (T4, 4080)"]],
      [4.2 * cm, 3.6 * cm, 2.7 * cm, 3.0 * cm, 2.9 * cm])

# ================= 5. QLoRA intuition
h1("5. QLoRA: The Intuition")
P("Once LoRA removed gradient and optimizer memory, the <b>frozen base weights</b> became the dominant cost: 13.5 GB for 7B "
  "and 130 GB for 65B in BF16. QLoRA's question: <i>since the base model is never updated, why store it in 16 bits?</i>")
callout("Core idea of QLoRA",
        "Store the frozen base model in a carefully designed <b>4-bit</b> format. Dequantize each layer to BF16 <i>just in time</i> "
        "for its matrix multiply. Back-propagate <i>through</i> the quantized weights into BF16 LoRA adapters. The adapters can "
        "learn to compensate for quantization error, and with the right 4-bit format nothing measurable is lost.",
        PURPLE, "#F3F0FF")
P("QLoRA introduces three techniques:")
bullets([
    "<b>4-bit NormalFloat (NF4)</b>: a 4-bit data type whose 16 levels match the bell-shaped distribution of neural network weights.",
    "<b>Double Quantization (DQ)</b>: quantizing the quantization constants themselves, which saves about 0.37 bits per parameter.",
    "<b>Paged Optimizers</b>: using NVIDIA unified memory to move optimizer states to CPU RAM during memory spikes, such as long sequences with gradient checkpointing, to avoid out-of-memory crashes.",
])
P("With these, the paper fine-tuned LLaMA-65B on a single 48 GB GPU and matched 16-bit full fine-tuning on benchmarks. "
  "Its Guanaco models reached about 99% of ChatGPT's performance on the Vicuna benchmark (as judged by GPT-4) after 24 hours of training.")

# ================= 6. QLoRA math
h1("6. The Mathematics of QLoRA")
h2("6.1 Quantization basics: absmax scaling")
P("Quantization maps a high-precision tensor onto a small set of discrete levels. The simplest symmetric scheme, "
  "<b>absmax quantization</b>, scales the tensor so its largest magnitude hits the largest code. For INT8:")
eq(r"X^{\mathrm{Int8}} = \mathrm{round}\!\left(\frac{127}{\mathrm{absmax}(X^{\mathrm{FP32}})}\,X^{\mathrm{FP32}}\right) = \mathrm{round}\!\left(c^{\mathrm{FP32}}\cdot X^{\mathrm{FP32}}\right)", 14, "13")
eq(r"\mathrm{dequant}(c^{\mathrm{FP32}}, X^{\mathrm{Int8}}) = \frac{X^{\mathrm{Int8}}}{c^{\mathrm{FP32}}} \approx X^{\mathrm{FP32}}", 14, "14")
P("<i>c</i> is the <b>quantization constant</b> (the scale). Its weakness is <b>outliers</b>. One large weight inflates "
  "absmax, so every other weight gets squeezed into a few codes near zero and most of the 2<super>b</super> codes go unused.")
h2("6.2 Blockwise quantization")
P("The fix is to quantize <b>independent blocks</b> of <i>B</i> consecutive weights, each with its own constant "
  "<i>c</i><sub>b</sub> = absmax(<i>X</i><sub>b</sub>). An outlier then only harms its own block. Smaller blocks lower the error "
  "but add more constants: with an FP32 constant per block of 64, the overhead is 32/64 = 0.5 bits per parameter. QLoRA uses <b><i>B</i> = 64</b>.")
figure("fig7_blockerr.png", "Figure 6. Smaller blocks isolate outliers and reduce error. At every block size NF4 has roughly half the MSE of uniform INT4. (Measured on 2<super>20</super> Gaussian weights with 0.1% outliers.)", 14.5 * cm)

h2("6.3 4-bit NormalFloat (NF4)")
P("Uniform INT4 spaces its 16 levels evenly on [−1, 1]. Pretrained weights, however, are approximately <b>zero-mean "
  "normal</b>. After absmax normalization most of them sit near 0, so the outer levels are rarely used and the levels "
  "near 0 are overloaded. <b>Quantile quantization</b> is the information-theoretically optimal choice: place levels so "
  "that each bin receives the <i>same expected number of values</i>. For a known distribution with quantile function "
  "<i>Q</i><sub>X</sub> (the inverse CDF), the levels are midpoints between consecutive quantiles:")
eq(r"q_i = \frac{1}{2}\left(Q_X\!\left(\frac{i}{2^{k}+1}\right) + Q_X\!\left(\frac{i+1}{2^{k}+1}\right)\right)", 16, "15")
P("Since the distribution is known in advance (standard normal, after normalization), the levels can be computed <b>once</b>. "
  "Expensive per-tensor quantile estimation is not needed. NF4 makes two refinements:")
bullets([
    "<b>Exact zero.</b> Zero padding and zero-valued weights must be representable without error. NF4 builds the levels "
    "asymmetrically: 8 quantiles for the positive half and 7 for the negative half, plus an exact 0, giving 16 values in total.",
    "<b>Normalization to [−1, 1].</b> The quantiles are divided by their max, so the absmax-normalized block "
    "<i>X</i><sub>b</sub> / absmax(<i>X</i><sub>b</sub>) lines up with the levels. The extreme quantiles use an offset "
    "(≈ 0.9677) instead of probabilities 0 and 1, which would map to ±∞.",
])
eq(r"\mathrm{code}_j = \mathrm{argmin}_{\,i}\left|\,\frac{X_j}{\mathrm{absmax}(X_b)} - q_i\right|,\qquad \hat X_j = \mathrm{absmax}(X_b)\cdot q_{\mathrm{code}_j}", 15, "16")
table([["Code", "0", "1", "2", "3", "4", "5", "6", "7"],
       ["NF4", "−1.0000", "−0.6962", "−0.5251", "−0.3949", "−0.2844", "−0.1848", "−0.0911", "0.0000"],
       ["Code", "8", "9", "10", "11", "12", "13", "14", "15"],
       ["NF4", "0.0796", "0.1609", "0.2461", "0.3379", "0.4407", "0.5626", "0.7230", "1.0000"]],
      [1.6 * cm] + [1.85 * cm] * 8, zebra=False, fs=8.2)
figure("fig6_nf4.png", "Figure 7. Left: NF4 levels (purple) are dense where weights are dense; INT4 levels (orange ticks) are uniform. "
       "Right: with NF4 the 16 codes are used far more evenly, so more information is stored per bit.")

h2("6.4 Double quantization")
P("With blocks of 64 and FP32 constants, the constants alone cost 0.5 bits per parameter. That is 4 GB of overhead on a 65B "
  "model. Double quantization treats the constants <i>c</i><sub>2</sub> as a tensor and quantizes them again: they are "
  "mean-centered (they are all positive), then quantized to 8-bit floats in blocks of 256, each block with one FP32 "
  "second-level constant <i>c</i><sub>1</sub>.")
eq(r"\mathrm{no\ DQ:}\ \frac{32}{64} = 0.5\ \mathrm{bits/param}\qquad\longrightarrow\qquad \mathrm{DQ:}\ \frac{8}{64} + \frac{32}{64\cdot 256} \approx 0.127\ \mathrm{bits/param}", 14, "17")
P("Savings: 0.373 bits × 65 × 10<super>9</super> / 8 ≈ <b>3 GB</b> for a 65B model. The total storage per base weight becomes "
  "about 4.127 bits, so a 7B model's frozen weights need ≈ 3.5 GB.")
figure("fig8_dq.png", "Figure 8. Double quantization: the per-block FP32 scales are themselves quantized to FP8 in groups of 256.")

h2("6.5 Paged optimizers")
P("Gradient checkpointing recomputes activations during the backward pass, which produces short memory spikes on long "
  "sequences. Normally a spike means a CUDA out-of-memory error. Paged optimizers allocate the optimizer states in "
  "<b>NVIDIA unified memory</b>, which the driver pages automatically between GPU and CPU RAM, like virtual memory pages "
  "between RAM and disk. States are evicted to CPU during a spike and paged back when the optimizer step needs them. "
  "Since LoRA's optimizer states are small, the transfer cost is minor. In Hugging Face this is <font name='DVM'>optim=\"paged_adamw_8bit\"</font> or <font name='DVM'>\"paged_adamw_32bit\"</font>.")

h2("6.6 The QLoRA forward and backward pass")
P("Following the paper's row-vector convention, for one linear layer with LoRA factors <i>L</i><sub>1</sub> ∈ ℝ<super>h×r</super>, "
  "<i>L</i><sub>2</sub> ∈ ℝ<super>r×o</super> and scale <i>s</i>:")
eq(r"Y^{\mathrm{BF16}} = X^{\mathrm{BF16}}\;\mathrm{doubleDequant}\!\left(c_1^{\mathrm{FP32}},\,c_2^{\mathrm{8bit}},\,W^{\mathrm{NF4}}\right) + s\,X^{\mathrm{BF16}}L_1^{\mathrm{BF16}}L_2^{\mathrm{BF16}}", 14, "18")
eq(r"\mathrm{doubleDequant}(c_1, c_2, W^{\mathrm{NF4}}) = \mathrm{dequant}\!\left(\mathrm{dequant}(c_1, c_2),\,W^{4\mathrm{bit}}\right) = W^{\mathrm{BF16}}", 14, "19")
P("The important distinction is between the <b>storage dtype</b> (NF4) and the <b>compute dtype</b> (BF16). "
  "Weights are never used in arithmetic in 4-bit form. In the backward pass:")
eq(r"\frac{\partial E}{\partial L_1},\ \frac{\partial E}{\partial L_2}\ \ \mathrm{are\ computed\ and\ stored};\qquad \frac{\partial E}{\partial X} = \frac{\partial E}{\partial Y}\left(W^{\mathrm{BF16}}\right)^{T} + \ldots\ \ \mathrm{uses\ the\ dequantized\ } W", 13, "20")
P("No gradient with respect to <i>W</i> is ever needed, because it is frozen. That is why a non-differentiable rounding step "
  "in storage does not matter: the gradient flows through the <i>dequantized</i> matrix, which is an ordinary constant in the graph.")
figure("fig9_qlora_flow.png", "Figure 9. QLoRA dataflow for one linear layer. NF4 weights are dequantized just in time, while gradients reach only the BF16 LoRA matrices and the layer input.")
callout("Trade-off to remember",
        "QLoRA saves memory but costs <b>speed</b>. Every forward and backward pass dequantizes every layer, so training is typically "
        "about 30–40% slower per step than BF16 LoRA. Choose QLoRA when memory is the bottleneck, and plain LoRA when you have enough GPU memory.",
        PURPLE, "#F3F0FF")

# ================= 7. code
h1("7. Code: From Scratch to Production")
P("All code in 7.1–7.3 was executed for this guide (PyTorch 2.x, CPU) and the printed outputs are shown in comments. "
  "Sections 7.4–7.5 need a CUDA GPU and the <font name='DVM'>transformers</font>, <font name='DVM'>peft</font>, "
  "<font name='DVM'>trl</font> and <font name='DVM'>bitsandbytes</font> libraries. Argument names occasionally change between "
  "library versions, so check the docs for the version you have pinned.")
h2("7.1 A LoRA linear layer from scratch")
snippet("01_lora_linear.py")
h2("7.2 Injecting LoRA into a model and verifying the math")
P("This snippet checks three properties from Section 3: the output is unchanged at initialization (because <i>B</i> = 0), "
  "the trainable parameter count matches <i>r</i>(<i>d</i> + <i>k</i>) per layer (4 × 8 × 1024 = 32,768), and merging is exact.")
snippet("02_inject.py")
h2("7.3 NF4 quantization and double quantization from scratch")
P("This reproduces the bitsandbytes NF4 table (matched to within 10<super>−7</super>), quantizes a 4096 × 4096 matrix in blocks "
  "of 64, double-quantizes the constants and reports the storage cost. "
  "Output: <font name='DVM'>relative error: 0.0920   storage: 4.127 bits/param</font>, which matches the 0.127 overhead derived in Section 6.4.")
snippet("03_nf4.py")
h2("7.4 QLoRA fine-tuning with Hugging Face PEFT + bitsandbytes")
snippet("04_qlora_hf.py")
P("For Llama-3.1-8B (GQA with 1024-dimensional k/v projections, MLP 14336), LoRA <i>r</i> = 16 on all seven projections gives "
  "32 × 16 × (2·8192 + 2·5120 + 3·18432) = 41.9 M trainable parameters, about 0.52%.")
h2("7.5 Merging the adapter and exporting")
snippet("05_merge.py")
callout("Merging a QLoRA adapter",
        "The adapter was trained against the <i>dequantized NF4</i> weights, not the original BF16 weights. Merging into the BF16 base "
        "therefore introduces a small mismatch. It is usually negligible, but always evaluate the merged model. If you then "
        "re-quantize (e.g. GPTQ, AWQ or GGUF for deployment), evaluate again.", BLUE, "#EEF4FF")

# ================= 8. hyperparams
h1("8. Practical Hyperparameter Guide")
table([["Hyperparameter", "Typical range", "Guidance"],
       ["Rank r", "8–64 (16 is a good default)", "Bigger tasks, more data, new domains or new skills (code, math) benefit from higher r. Tiny style or format tasks work with 4–8. Watch for overfitting if r is large and data is small."],
       ["α (lora_alpha)", "r or 2r", "Acts as an adapter learning-rate multiplier. Fix the α/r ratio while sweeping r, or use rsLoRA for large ranks."],
       ["Target modules", "all linear layers", "Adapting all attention and MLP projections matters more than rank. Attention-only (q, v) is the cheapest fallback."],
       ["Learning rate", "1e-4 – 3e-4", "About 10× higher than full fine-tuning (1e-5), because the adapter starts at zero and has few parameters. Too high gives loss spikes."],
       ["LoRA dropout", "0.0 – 0.1", "0.05–0.1 for small datasets. 0 for large datasets or when speed matters."],
       ["Epochs", "1–3", "Instruction data overfits fast. Monitor eval loss and stop early."],
       ["Batch / grad accumulation", "effective 16–128", "Use gradient accumulation to reach the effective batch size on small GPUs."],
       ["Scheduler / warmup", "cosine or linear, 3% warmup", "Constant LR also works for short runs."],
       ["Quantization (QLoRA)", "nf4, double quant, bf16 compute", "Use fp16 compute on GPUs without BF16 (e.g. T4, V100)."],
       ["max_grad_norm", "0.3 – 1.0", "QLoRA paper used 0.3."]],
      [3.3 * cm, 3.6 * cm, 9.5 * cm])

h1("9. The LoRA Family: Important Variants")
table([["Method", "Key idea", "When it helps"],
       ["AdaLoRA (2023)", "Parameterizes the update as an SVD (PΛQ) and prunes singular values, so rank is adaptively allocated across layers under a budget.", "Fixed parameter budget, heterogeneous layers"],
       ["rsLoRA (2023)", "Scale by α/√r instead of α/r so high ranks do not learn too slowly.", "Using large r (≥ 64)"],
       ["LoRA+ (2024)", "Use a larger learning rate for B than for A (ratio ≈ 16), because their optimal step sizes differ in wide networks.", "Faster convergence, same cost"],
       ["DoRA (2024)", "Decompose W into magnitude m and direction V/‖V‖. Train m directly and apply LoRA to the direction: W' = m (W<sub>0</sub>+BA)/‖W<sub>0</sub>+BA‖.", "Closes more of the gap to full FT, especially at low rank"],
       ["VeRA (2024)", "Share frozen random A, B across layers and learn only small scaling vectors.", "Extreme parameter savings"],
       ["PiSSA (2024)", "Initialize A, B from the top singular vectors of W<sub>0</sub> and freeze the residual.", "Faster convergence; less quantization error with a quantized residual"],
       ["LoftQ (2023)", "Jointly choose the quantized Q and the LoRA init so that Q + BA ≈ W<sub>0</sub>, instead of starting from Q with BA = 0.", "Low-bit (2–3 bit) QLoRA"],
       ["QA-LoRA (2023)", "Group-wise operators so the merged model stays quantized.", "Need a quantized model after merging"],
       ["S-LoRA / multi-LoRA serving", "Keep one base model in memory, page thousands of adapters, batch requests across adapters.", "Multi-tenant serving"]],
      [3.2 * cm, 8.7 * cm, 4.5 * cm])

h2("Common pitfalls")
bullets([
    "<b>Loss does not move:</b> forgot to call <font name='DVM'>get_peft_model</font>, set the wrong <font name='DVM'>target_modules</font> names for the architecture "
    "(e.g. <font name='DVM'>c_attn</font> in GPT-2, <font name='DVM'>query_key_value</font> in Falcon), or set the LR too low. Always print trainable parameters.",
    "<b>Gradient checkpointing with a frozen model breaks backprop:</b> enable input gradients (<font name='DVM'>model.enable_input_require_grads()</font>), which <font name='DVM'>prepare_model_for_kbit_training</font> does for you.",
    "<b>Padding side and EOS:</b> a missing pad token, or never training on an EOS token, makes the model ramble at inference time.",
    "<b>Chat template mismatch:</b> train and serve with the same prompt format. Mask the prompt tokens if you only want to learn the responses.",
    "<b>FP16 overflow:</b> prefer BF16. With FP16 on older GPUs, keep LayerNorms in FP32.",
    "<b>Merging into a 4-bit model:</b> load the base in BF16 before merging (Section 7.5).",
])

# ================= 10. interview
h1("10. Frequently Asked Interview Questions")
P("Questions are grouped from foundational to advanced. The answers are written to be said out loud in about one minute. "
  "Lead with the intuition, then give the equation or number.")

QA = [
 ("Basic", "What problem does LoRA solve, and how?",
  "Full fine-tuning updates every weight, which needs about 16 bytes per parameter of GPU memory and a full model copy per task. "
  "LoRA freezes the pretrained weights and learns each weight update as a product of two small matrices, "
  "Δ<i>W</i> = <i>BA</i> with rank <i>r</i> <font name='DV'>≪</font> <i>d</i>. That cuts trainable parameters by 100–10,000×, removes most gradient and optimizer "
  "memory, produces task adapters of a few MB, and adds no inference latency once merged."),
 ("Basic", "Write the LoRA forward pass and explain each term.",
  "<i>h</i> = <i>W</i><sub>0</sub><i>x</i> + (α/<i>r</i>)<i>BAx</i>. <i>W</i><sub>0</sub> (<i>d</i>×<i>k</i>) is the frozen pretrained weight. "
  "<i>A</i> (<i>r</i>×<i>k</i>) projects the input down to <i>r</i> dimensions, <i>B</i> (<i>d</i>×<i>r</i>) projects back up, and α/<i>r</i> is "
  "a scaling constant. Only <i>A</i> and <i>B</i> are trained."),
 ("Basic", "Why does a low-rank update work at all? What is the intrinsic-rank hypothesis?",
  "Pretrained models already have rich features. Adapting them to a task mostly re-weights a few directions, so the change in weights "
  "has low intrinsic rank. Aghajanyan et al. showed that fine-tuning can be done in a random subspace of only a few hundred dimensions. "
  "LoRA's own experiments show that very small ranks (even 1–8) perform close to full fine-tuning, and that subspaces "
  "learned at different ranks share their top directions."),
 ("Basic", "How many trainable parameters does LoRA add to a 4096 × 4096 layer with r = 8?",
  "<i>r</i>(<i>d</i> + <i>k</i>) = 8 × 8192 = 65,536, compared with 16,777,216 for the full matrix: 0.39%, or 256× fewer."),
 ("Basic", "Does LoRA add inference latency?",
  "No, if you merge: <i>W</i> = <i>W</i><sub>0</sub> + (α/<i>r</i>)<i>BA</i> has the original shape. Unmerged adapters add two small matmuls per layer, "
  "a small cost that is worth paying when serving many adapters on one base model. Adapter layers (Houlsby), by contrast, "
  "add sequential computation that cannot be merged."),
 ("Basic", "Compare LoRA with prompt tuning, prefix tuning and adapters.",
  "Prompt and prefix tuning learn virtual tokens or key/value prefixes. They are tiny, but use up context length, can be "
  "unstable, and lag behind at smaller model sizes. Adapters insert bottleneck MLPs and add latency. LoRA modifies the weights "
  "through a mergeable low-rank delta: no context cost and no latency, with quality closest to full fine-tuning."),
 ("Intermediate", "Why is B initialized to zero and A randomly? What happens with other choices?",
  "<i>B</i> = 0 makes Δ<i>W</i> = 0, so training starts exactly at the pretrained model. With <i>A</i> random, ∂<font name='DV'>ℒ</font>/∂<i>B</i> = <i>sG</i>(<i>Ax</i>)<super>T</super> ≠ 0, "
  "so learning can start. If both are zero, both gradients are zero forever (a saddle point). If both are random, the model starts "
  "with a random perturbation that damages its pretrained behavior."),
 ("Intermediate", "What is the role of α and why divide by r? What does rsLoRA change?",
  "α/<i>r</i> scales the adapter's output. Dividing by <i>r</i> keeps the update magnitude roughly constant as rank changes, so the learning rate "
  "does not need retuning, and α acts as an adapter learning-rate multiplier. rsLoRA shows that 1/<i>r</i> over-shrinks high ranks, so "
  "they learn too slowly. Scaling by α/√<i>r</i> keeps learning stable, so larger ranks actually help."),
 ("Intermediate", "Write the gradients of the loss with respect to A and B.",
  "With <i>H</i> = <i>W</i><sub>0</sub><i>X</i> + <i>sBAX</i> and <i>G</i> = ∂<font name='DV'>ℒ</font>/∂<i>H</i>: ∂<font name='DV'>ℒ</font>/∂<i>B</i> = <i>sG</i>(<i>AX</i>)<super>T</super> and ∂<font name='DV'>ℒ</font>/∂<i>A</i> = <i>sB</i><super>T</super><i>GX</i><super>T</super>. "
  "The gradient for <i>W</i><sub>0</sub> (<i>GX</i><super>T</super>) is never formed. ∂<font name='DV'>ℒ</font>/∂<i>X</i> = <i>W</i><sub>0</sub><super>T</super><i>G</i> + <i>sA</i><super>T</super><i>B</i><super>T</super><i>G</i> is still computed so backprop can continue."),
 ("Intermediate", "Does LoRA reduce activation memory? Does it make each step faster?",
  "Activation memory: essentially no. Activations are still needed to back-propagate to earlier layers. Use gradient checkpointing for that. "
  "Speed: a moderate gain, because the weight-gradient matmul (about 1/3 of backward FLOPs) is skipped for frozen weights and the optimizer "
  "step is tiny. The LoRA paper reported about 25% higher training throughput on GPT-3 175B. The big win is memory, not FLOPs."),
 ("Intermediate", "Which layers should you apply LoRA to, and how do you choose r?",
  "Apply it to all linear layers (q, k, v, o, gate, up, down) when you can. The QLoRA paper found this matters more than rank. "
  "Start with <i>r</i> = 16, α = 32. Raise <i>r</i> for harder or more different tasks and larger datasets, and lower it for style or format tasks. "
  "Validate empirically: if training loss is low but eval loss rises, lower <i>r</i>, add dropout or use less data. If the model "
  "underfits, raise <i>r</i> or the LR."),
 ("Intermediate", "Why is the learning rate for LoRA higher than for full fine-tuning?",
  "The adapter starts at zero, has few parameters, and is scaled by α/<i>r</i>. Each step changes the function much less than a "
  "full-weight step at the same LR. Typical values are 1e-4 to 3e-4 for LoRA and 1e-5 to 5e-5 for full FT."),
 ("Intermediate", "Is LoRA better or worse than full fine-tuning?",
  "It is usually comparable on instruction tuning and classification. On tasks that need a lot of new knowledge or skills (continued pretraining, "
  "code, math), full fine-tuning learns more. Biderman et al. (2024) summarized this as \"LoRA learns less and forgets less\": "
  "the low-rank constraint is also a regularizer that better preserves the base model's abilities."),
 ("Intermediate", "How do you serve many LoRA adapters efficiently?",
  "Keep one copy of the base model in GPU memory and load adapters (MBs each) on demand. Batch requests for different adapters together "
  "with custom kernels that compute <i>x</i><sub>i</sub><i>B</i><sub>i</sub><i>A</i><sub>i</sub> per request (S-LoRA, Punica, vLLM/TGI multi-LoRA). Alternatively, merge one adapter per deployment."),
 ("Basic", "What is QLoRA in one sentence? What are its three contributions?",
  "QLoRA fine-tunes LoRA adapters on top of a frozen base model stored in 4 bits, back-propagating through the dequantized weights. "
  "Its contributions are NF4 (an information-theoretically optimal 4-bit type for normally distributed weights), double quantization "
  "(quantizing the scales) and paged optimizers (unified memory to survive memory spikes)."),
 ("Intermediate", "What is NF4, and why is it better than INT4 or FP4 for weights?",
  "NF4 places its 16 levels at quantiles of a standard normal, normalized to [−1, 1], so each level is expected to receive the same "
  "number of weights. That is optimal quantile quantization for normal data. Weights are roughly normal, so uniform INT4 wastes "
  "codes in the sparse tails and crowds values near zero. NF4 gives lower error and better perplexity than INT4 and FP4 at the same bit width."),
 ("Advanced", "Why does NF4 have an asymmetric set of levels?",
  "With 16 codes you cannot have a symmetric set that also includes an exact zero. NF4 uses 8 positive and 7 negative quantiles "
  "plus 0, so zero (padding, zero weights) is exact. The extreme quantiles use an offset (≈ 0.9677) because the normal's 0 and 1 quantiles are infinite."),
 ("Intermediate", "What is blockwise quantization and why is it needed?",
  "Each block of <i>B</i> weights (64 in QLoRA) gets its own absmax scale. A single outlier then only degrades its own block "
  "instead of the whole tensor. The trade-off is constant overhead: 32 bits / 64 = 0.5 bits per parameter with FP32 scales."),
 ("Advanced", "Explain double quantization and compute its savings.",
  "The per-block FP32 scales are quantized again: mean-centered, quantized to FP8 in blocks of 256, with one FP32 scale per 256. "
  "Overhead goes from 32/64 = 0.5 to 8/64 + 32/(64·256) ≈ 0.127 bits per parameter, a saving of 0.373 bits, or ≈ 3 GB on a 65B model."),
 ("Intermediate", "What are paged optimizers?",
  "Optimizer states are allocated in CUDA unified memory. When GPU memory spikes (for example from gradient checkpointing on long sequences), pages are "
  "automatically evicted to CPU RAM and brought back for the update step, so the run continues instead of hitting an OOM error."),
 ("Advanced", "In QLoRA, are gradients or matmuls computed in 4-bit? How can you back-propagate through a quantized weight?",
  "No. NF4 is only the storage type. Each layer is dequantized to BF16 (the compute dtype) right before its matmul. The base weight is frozen, "
  "so no gradient with respect to it is required. We only need ∂<i>E</i>/∂<i>X</i> = ∂<i>E</i>/∂<i>Y</i> · <i>W</i><super>BF16 T</super>, where the dequantized weight is "
  "a constant. The non-differentiable rounding happened offline and is never differentiated."),
 ("Intermediate", "Estimate the memory needed to fine-tune a 7B model with full FT, LoRA and QLoRA.",
  "Full FT with AdamW in mixed precision: 16 B/param × 7B ≈ 108–112 GB plus activations. LoRA: 14 GB for BF16 weights plus about 0.6 GB for "
  "a 40M-parameter adapter. QLoRA: 7B × 4.127/8 ≈ 3.5 GB plus the adapter, so about 4–6 GB plus activations. That fits a 16 GB GPU."),
 ("Intermediate", "Does QLoRA hurt quality compared to 16-bit LoRA? Is it slower?",
  "In the paper, NF4 + DQ QLoRA matched 16-bit LoRA and 16-bit full fine-tuning on GLUE, Super-NaturalInstructions and MMLU, "
  "as long as LoRA was applied to all linear layers. It is slower per step (roughly 30–40%) because of the on-the-fly dequantization."),
 ("Advanced", "How do you merge a QLoRA adapter? What can go wrong?",
  "Reload the base model in BF16, attach the adapter and call <font name='DVM'>merge_and_unload()</font>. The adapter was trained against the "
  "NF4-dequantized weights, so merging into the original BF16 weights causes a small mismatch. Merging directly into 4-bit weights would "
  "need re-quantization and adds more error. Evaluate after merging, and again after any deployment quantization (GPTQ, AWQ, GGUF)."),
 ("Intermediate", "What does prepare_model_for_kbit_training do?",
  "It freezes base parameters, casts small sensitive modules (LayerNorm, and the output head where relevant) to FP32 for stability, enables "
  "input gradients so that gradient checkpointing works with a frozen embedding layer, and turns on gradient checkpointing."),
 ("Advanced", "Why does initialization matter more in QLoRA? What is LoftQ?",
  "In QLoRA the starting point is Q(<i>W</i><sub>0</sub>) + 0, which already differs from <i>W</i><sub>0</sub> by quantization error. At 4 bits this error is small, "
  "but at 2–3 bits it hurts. LoftQ alternates quantization and SVD to choose Q and the LoRA init (<i>B</i>, <i>A</i>) so that Q + <i>BA</i> ≈ <i>W</i><sub>0</sub>. "
  "PiSSA instead initializes the adapter from the principal singular components of <i>W</i><sub>0</sub>."),
 ("Advanced", "Explain DoRA.",
  "DoRA writes <i>W</i> = <i>m</i> · <i>V</i>/‖<i>V</i>‖<sub>c</sub> (column-wise magnitude × direction). It trains the magnitude vector <i>m</i> directly and "
  "applies LoRA to the direction: <i>W</i>' = <i>m</i> · (<i>W</i><sub>0</sub> + <i>BA</i>)/‖<i>W</i><sub>0</sub> + <i>BA</i>‖<sub>c</sub>. Weight-change analysis shows full FT "
  "adjusts magnitude and direction in a decoupled way, which plain LoRA struggles to do. DoRA is mergeable and often beats LoRA at the same rank."),
 ("Advanced", "The factorization BA is not unique. Why does that matter?",
  "For any invertible <i>G</i>, (<i>BG</i>)(<i>G</i><super>−1</super><i>A</i>) = <i>BA</i>. The parameterization has a symmetry and the balance between <i>A</i> and <i>B</i> "
  "depends on the optimizer dynamics. LoRA+ shows that the efficient step size for <i>B</i> should be much larger than for <i>A</i> "
  "in wide models, and setting η<sub>B</sub> ≈ 16 η<sub>A</sub> speeds up training."),
 ("Advanced", "Can you apply LoRA to convolutions or embeddings? What about new tokens?",
  "Yes. Any linear map works. For convolutions, factor the kernel reshaped to a matrix. For embeddings, <i>A</i> acts as a lookup table "
  "and <i>B</i> as a projection. When adding new tokens, the new embedding rows start untrained, so train the embedding and LM head fully "
  "(PEFT's <font name='DVM'>modules_to_save</font>) or initialize them sensibly (e.g. the mean of existing embeddings)."),
 ("Advanced", "Your LoRA run's loss is flat. How do you debug it?",
  "1) Print trainable parameters. Zero means <font name='DVM'>target_modules</font> did not match. 2) Check that the LR is not too low "
  "for LoRA (use about 2e-4). 3) Check that gradients reach the adapters (non-zero <i>B</i>.grad after step 1). 4) Check the label masking and that the loss "
  "is not computed only on padding. 5) With gradient checkpointing, make sure input gradients are enabled. 6) Check α/<i>r</i>: a huge <i>r</i> with a small α makes the update tiny."),
 ("Coding", "Implement a LoRA layer in PyTorch (whiteboard).",
  "See Section 7.1. The key points interviewers look for: freeze the base weight, <i>A</i> random and <i>B</i> zeros, the scaling α/<i>r</i>, computing "
  "(<i>x</i><i>A</i><super>T</super>)<i>B</i><super>T</super> without materializing <i>BA</i>, dropout on the adapter input, and a merge/unmerge method."),
 ("Coding", "Quantize a tensor to NF4 with block size 64 and dequantize it.",
  "See Section 7.3. Reshape to (−1, 64), compute absmax per row, divide, take argmin over the 16 NF4 levels, store uint8 codes "
  "(packed two per byte in practice) and the scales. Dequantize with level[code] × absmax."),
]
for i, (lvl, q, a) in enumerate(QA, 1):
    col = {"Basic": "#0E7490", "Intermediate": "#2F6FDE", "Advanced": "#7A5AF8", "Coding": "#E8833A"}[lvl]
    story.append(KeepTogether([
        Paragraph(f"Q{i}. {q} <font name='DV' size='7.5' color='{col}'>[{lvl.upper()}]</font>", qstyle),
        Paragraph(a, astyle)]))

# ================= 11. cheat sheet
h1("11. One-Page Cheat Sheet")
table([["Concept", "Formula / number"],
       ["LoRA update", "h = W<sub>0</sub>x + (α/r) BAx;  A ∈ ℝ<super>r×k</super> random, B ∈ ℝ<super>d×r</super> = 0"],
       ["Trainable params per layer", "r(d + k)  vs  dk"],
       ["Rank bound", "rank(BA) ≤ r;  best rank-r error = Σ<sub>i&gt;r</sub> σ<sub>i</sub><super>2</super> (Eckart–Young)"],
       ["Gradients", "∂<font name='DV'>ℒ</font>/∂B = sG(AX)<super>T</super>,  ∂<font name='DV'>ℒ</font>/∂A = sB<super>T</super>GX<super>T</super>"],
       ["Scaling", "LoRA: α/r;  rsLoRA: α/√r"],
       ["Merge", "W = W<sub>0</sub> + (α/r)BA, so zero added latency"],
       ["Memory per trainable param (AdamW, mixed)", "16 bytes"],
       ["NF4 levels", "quantiles of N(0, 1), 8 positive + 7 negative + exact 0, normalized to [−1, 1]"],
       ["Blockwise quantization", "block 64, scale = absmax(block)"],
       ["Double quantization", "0.5 → 0.127 bits/param (≈ 3 GB saved at 65B)"],
       ["QLoRA storage", "≈ 4.127 bits/weight, so 7B ≈ 3.5 GB"],
       ["QLoRA compute", "storage NF4, compute BF16, gradients only for adapters"],
       ["Defaults", "r = 16, α = 32, dropout 0.05, LR 2e-4, all linear layers, cosine, paged_adamw_8bit"]],
      [5.2 * cm, 11.2 * cm])
h2("References")
for r in [
    "Hu, E. et al. (2021). <i>LoRA: Low-Rank Adaptation of Large Language Models.</i> arXiv:2106.09685.",
    "Dettmers, T. et al. (2023). <i>QLoRA: Efficient Finetuning of Quantized LLMs.</i> arXiv:2305.14314.",
    "Aghajanyan, A. et al. (2020). <i>Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.</i> arXiv:2012.13255.",
    "Dettmers, T. et al. (2022). <i>8-bit Optimizers via Block-wise Quantization.</i> arXiv:2110.02861.",
    "Kalajdzievski, D. (2023). <i>A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA.</i> arXiv:2312.03732.",
    "Hayou, S. et al. (2024). <i>LoRA+: Efficient Low Rank Adaptation of Large Models.</i> arXiv:2402.12354.",
    "Liu, S.-Y. et al. (2024). <i>DoRA: Weight-Decomposed Low-Rank Adaptation.</i> arXiv:2402.09353.",
    "Zhang, Q. et al. (2023). <i>AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning.</i> arXiv:2303.10512.",
    "Li, Y. et al. (2023). <i>LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models.</i> arXiv:2310.08659.",
    "Meng, F. et al. (2024). <i>PiSSA: Principal Singular Values and Singular Vectors Adaptation.</i> arXiv:2404.02948.",
    "Biderman, D. et al. (2024). <i>LoRA Learns Less and Forgets Less.</i> arXiv:2405.09673.",
    "Sheng, Y. et al. (2023). <i>S-LoRA: Serving Thousands of Concurrent LoRA Adapters.</i> arXiv:2311.03285.",
]:
    story.append(Paragraph(r, bullet, bulletText="•"))


# ================================================================== doc template
class Doc(BaseDocTemplate):
    def __init__(self, fn, **kw):
        super().__init__(fn, **kw)
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("cover", [frame], onPage=self.cover_page),
                               PageTemplate("main", [frame], onPage=self.main_page)])

    def cover_page(self, c, d):
        c.saveState()
        c.setFillColor(ACCENT); c.rect(0, A4[1] - 0.9 * cm, A4[0], 0.9 * cm, stroke=0, fill=1)
        c.setFillColor(PURPLE); c.rect(0, A4[1] - 1.15 * cm, A4[0], 0.25 * cm, stroke=0, fill=1)
        c.restoreState()

    def main_page(self, c, d):
        c.saveState()
        c.setStrokeColor(colors.HexColor("#E5E7EB")); c.setLineWidth(0.6)
        c.line(self.leftMargin, A4[1] - 1.45 * cm, A4[0] - self.rightMargin, A4[1] - 1.45 * cm)
        c.setFont("DV", 8); c.setFillColor(MUTED)
        c.drawString(self.leftMargin, A4[1] - 1.25 * cm, "LoRA & QLoRA Fine-Tuning: Intuition, Mathematics & Code")
        c.drawRightString(A4[0] - self.rightMargin, 1.1 * cm, f"{d.page}")
        c.restoreState()

    def afterFlowable(self, f):
        if isinstance(f, Paragraph):
            if f.style.name == "H1":
                key = f"h{id(f)}"
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(f.getPlainText(), key, 0)
                self.notify("TOCEntry", (0, f.getPlainText(), self.page, key))
            elif f.style.name == "H2":
                key = f"h{id(f)}"
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(f.getPlainText(), key, 1)
                self.notify("TOCEntry", (1, f.getPlainText(), self.page, key))


doc = Doc(OUT, pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm, topMargin=2.1 * cm, bottomMargin=1.9 * cm,
          title="LoRA & QLoRA Fine-Tuning: Intuition, Mathematics & Code", author="LoRA fine-tuning pipeline docs",
          subject="Parameter-efficient fine-tuning")
doc.multiBuild(story)
print("built", OUT)
