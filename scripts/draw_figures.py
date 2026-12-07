#!/usr/bin/env python3
"""Draw the diagrams in DecoderOnlyTransformer.ipynb as SVG files.

Usage, from the repo's top folder: python scripts/draw_figures.py images
"""
import html
import math
import re
import sys
from pathlib import Path

SANS = "'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "Menlo, Consolas, 'DejaVu Sans Mono', monospace"

# The paper's Figure 1 palette
EMBED = "#F8D9D8"
ATTN = "#FBDDB7"
NORM = "#F1F3C3"
FF = "#CBE6F3"
LINEAR = "#DCDCF4"
SOFTMAX = "#CDEBD3"
STACK = "#F1F1F1"
PLAIN = "#ECECEC"
INK = "#222222"
GREY = "#5F6368"
LIGHT = "#A0A4A8"
RED = "#C0392B"


class Fig:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def add(self, s):
        self.parts.append(s)

    def svg(self):
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" font-family="{SANS}">'
        )
        marker = (
            '<defs><marker id="head" viewBox="0 0 10 10" refX="10" refY="5" '
            'markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto">'
            f'<path d="M0,0.5 L10,5 L0,9.5 z" fill="{INK}"/></marker></defs>'
        )
        bg = f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>'
        return "\n".join([head, marker, bg, *self.parts, "</svg>\n"])


def rich(s, size):
    "Plain text, with `backticked` parts set in a monospace font."
    out = []
    for i, part in enumerate(re.split(r"`([^`]*)`", s)):
        if not part:
            continue
        if i % 2:
            out.append(f'<tspan font-family="{MONO}" font-size="{size - 1}">{html.escape(part)}</tspan>')
        else:
            out.append(html.escape(part))
    return "".join(out)


def text(f, x, y, s, size=13, anchor="start", fill=INK, weight=None, italic=False):
    a = f'x="{x}" y="{y}" font-size="{size}" fill="{fill}"'
    if anchor != "start":
        a += f' text-anchor="{anchor}"'
    if weight:
        a += f' font-weight="{weight}"'
    if italic:
        a += ' font-style="italic"'
    f.add(f"<text {a}>{rich(s, size)}</text>")


def box(f, cx, y, w, h, fill, lines, size=13, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    f.add(
        f'<rect x="{cx - w / 2}" y="{y}" width="{w}" height="{h}" rx="5" '
        f'fill="{fill}" stroke="{INK}" stroke-width="1.2"{d}/>'
    )
    lh = size * 1.18
    y0 = y + h / 2 - (len(lines) - 1) * lh / 2 + size * 0.36
    for i, s in enumerate(lines):
        text(f, cx, round(y0 + i * lh, 1), s, size, anchor="middle")


def line(f, pts, head=False, color=INK, width=1.3, dash=None):
    p = " ".join(f"{x},{y}" for x, y in pts)
    a = f'points="{p}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"'
    if head:
        a += ' marker-end="url(#head)"'
    if dash:
        a += f' stroke-dasharray="{dash}"'
    f.add(f"<polyline {a}/>")


def plus(f, cx, cy, r=9):
    f.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fff" stroke="{INK}" stroke-width="1.2"/>')
    f.add(
        f'<path d="M{cx - r + 3},{cy} H{cx + r - 3} M{cx},{cy - r + 3} V{cy + r - 3}" '
        f'stroke="{INK}" stroke-width="1.2"/>'
    )


def pos_enc(f, cx, cy, r=13):
    "The paper's positional-encoding symbol: a sine wave in a circle."
    pts = []
    for i in range(25):
        t = i / 24
        pts.append(f"{cx - r + 4 + t * (2 * r - 8):.1f},{cy - 5 * math.sin(2 * math.pi * t):.1f}")
    f.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fff" stroke="{INK}" stroke-width="1.2"/>')
    f.add(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{INK}" stroke-width="1.1"/>')


def paper_sublayer(f, cx, w, y_start, y_split, kind, lines, h, side):
    """One sublayer as the paper draws it: the block, its Add & Norm and the
    residual arrow around both. kind is "attn" (three inputs from below),
    "cross" (only the query from below; the caller draws K and V) or "ff".
    Returns (top of the Add & Norm, bottom of the block)."""
    rx = cx + side * (w / 2 + 18)
    if kind == "attn":
        y_prong = y_split - 12
        bottom = y_prong - 12
        line(f, [(cx, y_start), (cx, y_prong)])
        line(f, [(cx - 40, y_prong), (cx + 40, y_prong)])
        for dx in (-40, 0, 40):
            line(f, [(cx + dx, y_prong), (cx + dx, bottom)], head=True)
    elif kind == "cross":
        bottom = y_split - 24
        line(f, [(cx, y_start), (cx, bottom)], head=True)
    else:
        bottom = y_split - 14
        line(f, [(cx, y_start), (cx, bottom)], head=True)
    top = bottom - h
    box(f, cx, top, w, h, FF if kind == "ff" else ATTN, lines)
    an_bottom = top - 14
    an_top = an_bottom - 22
    line(f, [(cx, top), (cx, an_bottom)], head=True)
    box(f, cx, an_top, w, 22, NORM, ["Add & Norm"])
    line(f, [(cx, y_split), (rx, y_split), (rx, an_top + 11), (cx + side * w / 2, an_top + 11)], head=True)
    return an_top, bottom


def callout(f, tx, ty, x, y, lines):
    "A grey leader from the point (tx, ty) to a short note at (x, y)."
    line(f, [(tx, ty), (x - 6, y - 4)], color=LIGHT, width=0.9)
    f.add(f'<circle cx="{tx}" cy="{ty}" r="2.2" fill="{LIGHT}"/>')
    for i, s in enumerate(lines):
        text(f, x, y + i * 15, s, size=12.5 if i == 0 else 11.5, fill=INK if i == 0 else GREY)


# ---------------------------------------------------------------------------
# Figure 1: the paper's Transformer, and the decoder-only model this notebook builds
# ---------------------------------------------------------------------------

def figure_1():
    f = Fig(1020, 676)
    W = 130  # box width, left panel
    XE, XD = 135, 345  # encoder and decoder centres
    PLUS_Y, EMB_Y, EMB_H = 548, 572, 40

    text(f, 16, 26, "The paper's Transformer (its Figure 1)", 15, weight="bold")
    text(f, 16, 45, "Faded, in red dashes: what this notebook removes", 12.5, fill=GREY)

    # --- Encoder (faded) ---------------------------------------------------
    f.add('<g opacity="0.33">')
    enc_top_y = 294
    f.add(f'<rect x="40" y="{enc_top_y}" width="172" height="{524 - enc_top_y}" rx="10" fill="{STACK}" stroke="{INK}" stroke-width="1.2"/>')
    an1, _ = paper_sublayer(f, XE, W, PLUS_Y - 9, 512, "attn", ["Multi-Head", "Attention"], 40, -1)
    an2, _ = paper_sublayer(f, XE, W, an1, an1 - 14, "ff", ["Feed", "Forward"], 40, -1)
    text(f, 34, 414, "N×", 14, anchor="end")
    plus(f, XE, PLUS_Y)
    pos_enc(f, XE - 40, PLUS_Y)
    line(f, [(XE - 27, PLUS_Y), (XE - 9, PLUS_Y)])
    text(f, 74, PLUS_Y - 3, "Positional", 12, anchor="end")
    text(f, 74, PLUS_Y + 12, "Encoding", 12, anchor="end")
    line(f, [(XE, EMB_Y), (XE, PLUS_Y + 9)], head=True)
    box(f, XE, EMB_Y, W, EMB_H, EMBED, ["Input", "Embedding"])
    line(f, [(XE, 630), (XE, EMB_Y + EMB_H)], head=True)
    text(f, XE, 645, "Inputs", 13, anchor="middle")
    # the encoder's output, on its way to the decoder's middle sublayer
    cross_split = 384
    cross_prong = cross_split - 12
    cross_bottom = cross_split - 24
    line(f, [(XE, an2), (XE, 280), (242, 280), (242, cross_prong), (XD - 24, cross_prong)])
    for x in (XD - 48, XD - 24):
        line(f, [(x, cross_prong), (x, cross_bottom)], head=True)
    f.add("</g>")
    f.add(f'<rect x="10" y="266" width="224" height="396" rx="12" fill="none" stroke="{RED}" stroke-width="1.6" stroke-dasharray="7 5"/>')
    text(f, 122, 259, "removed: the encoder", 12, anchor="middle", fill=RED)

    # --- Decoder -----------------------------------------------------------
    f.add(f'<rect x="268" y="166" width="172" height="358" rx="10" fill="{STACK}" stroke="{INK}" stroke-width="1.2"/>')
    d_an1, _ = paper_sublayer(f, XD, W, PLUS_Y - 9, 512, "attn", ["Masked", "Multi-Head", "Attention"], 54, 1)
    f.add('<g opacity="0.33">')
    d_an2, _ = paper_sublayer(f, XD, W, d_an1, d_an1 - 14, "cross", ["Multi-Head", "Attention"], 40, 1)
    f.add("</g>")
    f.add(f'<rect x="270" y="{d_an2 - 6}" width="168" height="{d_an1 - 14 + 8 - d_an2 + 6}" rx="8" fill="none" stroke="{RED}" stroke-width="1.6" stroke-dasharray="7 5"/>')
    d_an3, _ = paper_sublayer(f, XD, W, d_an2, d_an2 - 14, "ff", ["Feed", "Forward"], 40, 1)
    text(f, 448, 350, "N×", 14)
    plus(f, XD, PLUS_Y)
    pos_enc(f, XD + 40, PLUS_Y)
    line(f, [(XD + 27, PLUS_Y), (XD + 9, PLUS_Y)])
    text(f, 404, PLUS_Y - 3, "Positional", 12)
    text(f, 404, PLUS_Y + 12, "Encoding", 12)
    line(f, [(XD, EMB_Y), (XD, PLUS_Y + 9)], head=True)
    box(f, XD, EMB_Y, W, EMB_H, EMBED, ["Output", "Embedding"])
    line(f, [(XD, 630), (XD, EMB_Y + EMB_H)], head=True)
    text(f, XD, 645, "Outputs", 13, anchor="middle")
    text(f, XD, 660, "(shifted right)", 13, anchor="middle")
    line(f, [(XD, d_an3), (XD, 148)], head=True)
    box(f, XD, 124, W, 24, LINEAR, ["Linear"])
    line(f, [(XD, 124), (XD, 110)], head=True)
    box(f, XD, 86, W, 24, SOFTMAX, ["Softmax"])
    line(f, [(XD, 86), (XD, 74)], head=True)
    text(f, XD, 68, "Output Probabilities", 13, anchor="middle")
    # where the removed sublayer was, label it
    text(f, 274, d_an2 - 9, "removed", 12, fill=RED)

    # --- divider -----------------------------------------------------------
    line(f, [(484, 60), (484, 664)], color="#DDDDDD", width=1)

    # --- Right panel: this notebook ---------------------------------------
    XR, WR = 625, 150
    text(f, 500, 26, "This notebook: decoder-only", 15, weight="bold")
    text(f, 500, 45, "The same drawing, labelled with the code that builds each part", 12.5, fill=GREY)

    f.add(f'<rect x="520" y="280" width="192" height="244" rx="10" fill="{STACK}" stroke="{INK}" stroke-width="1.2"/>')
    r_an1, r_mha_bottom = paper_sublayer(f, XR, WR, PLUS_Y - 9, 512, "attn", ["Masked", "Multi-Head", "Attention"], 54, -1)
    r_an2, r_ff_bottom = paper_sublayer(f, XR, WR, r_an1, r_an1 - 14, "ff", ["Feed", "Forward"], 40, -1)
    text(f, 514, 406, "N×", 14, anchor="end")
    plus(f, XR, PLUS_Y)
    pos_enc(f, XR + 40, PLUS_Y)
    line(f, [(XR + 27, PLUS_Y), (XR + 9, PLUS_Y)])
    line(f, [(XR, EMB_Y), (XR, PLUS_Y + 9)], head=True)
    box(f, XR, EMB_Y, WR, EMB_H, EMBED, ["Embedding"])
    line(f, [(XR, 630), (XR, EMB_Y + EMB_H)], head=True)
    text(f, XR, 645, "`source`, then `target`, as one sequence", 13, anchor="middle")
    text(f, XR, 660, "(`Batch.target`)", 13, anchor="middle")
    line(f, [(XR, r_an2), (XR, 262)], head=True)
    box(f, XR, 240, WR, 22, NORM, ["LayerNorm"], dash="4 3")
    line(f, [(XR, 240), (XR, 226)], head=True)
    box(f, XR, 202, WR, 24, LINEAR, ["Linear"])
    line(f, [(XR, 202), (XR, 188)], head=True)
    box(f, XR, 164, WR, 24, SOFTMAX, ["Softmax"])
    line(f, [(XR, 164), (XR, 152)], head=True)
    text(f, XR, 146, "Next-token log-probabilities", 13, anchor="middle")

    # callouts
    CX = 742
    line(f, [(704, 164), (709, 164), (709, 226), (704, 226)], color=LIGHT, width=0.9)
    callout(f, 709, 195, CX, 188, ["`Generator`", "Linear to vocabulary size, then log_softmax"])
    callout(f, 700, 251, CX, 240, ["`Decoder.norm`, an `nn.LayerNorm`", "not in the paper's figure: see Figure 2"])
    callout(f, 712, 284, CX, 288, ["`Decoder`: N copies of `DecoderLayer`", "made by `clones`; N = 2 for the copy task"])
    callout(f, 700, r_an2 + 11, CX, 336, ["`sublayer[1]`, a `SublayerConnection`", "residual + norm around `feed_forward`"])
    callout(f, 700, r_ff_bottom - 20, CX, 380, ["`PositionwiseFeedForward` (`feed_forward`)", "Linear, ReLU, Linear, at each position"])
    callout(f, 700, r_an1 + 11, CX, 424, ["`sublayer[0]`, a `SublayerConnection`", "residual + norm around `self_attn`"])
    callout(f, 700, r_mha_bottom - 27, CX, 468, ["`MultiHeadedAttention` (`self_attn`)", "masked by `subsequent_mask`: no looking ahead"])
    callout(f, XR + 53, PLUS_Y, CX, 536, ["`PositionalEncoding`", "adds a sine/cosine pattern for each position"])
    callout(f, 700, EMB_Y + 20, CX, 586, ["`Embeddings`", "token → vector. These two make `target_embed`"])
    return f


# ---------------------------------------------------------------------------
# Figure 2: what a sublayer is, and where the norm goes
# ---------------------------------------------------------------------------

def figure_2():
    f = Fig(960, 560)
    CX, W = 330, 150
    RX = CX + 100  # residual lines

    text(f, 24, 30, "One `DecoderLayer`, as the code runs it", 15, weight="bold")
    text(f, 24, 49, "Two sublayers, each wrapped in a `SublayerConnection`: norm, sublayer, add", 12.5, fill=GREY)

    # output at the top
    text(f, CX, 82, "output x: (batch, seq, 512), on to the next layer", 12.5, anchor="middle")

    # sublayer[1]: feed-forward
    top1 = 104
    f.add(f'<rect x="236" y="{top1}" width="214" height="152" rx="10" fill="none" stroke="{LIGHT}" stroke-width="1.3" stroke-dasharray="6 4"/>')
    plus(f, CX, 124)
    line(f, [(CX, 115), (CX, 90)], head=True)
    line(f, [(CX, 146), (CX, 133)], head=True)
    box(f, CX, 146, W, 40, FF, ["Feed", "Forward"])
    line(f, [(CX, 202), (CX, 186)], head=True)
    box(f, CX, 202, W, 22, NORM, ["LayerNorm"])
    split1 = 244
    line(f, [(CX, split1), (RX, split1), (RX, 124), (CX + 9, 124)], head=True)
    text(f, 226, 166, "`sublayer[1]`", 13, anchor="end")
    text(f, 226, 183, "a `SublayerConnection`", 12, anchor="end", fill=GREY)
    text(f, 226, 199, "wrapping `feed_forward`", 12, anchor="end", fill=GREY)

    # sublayer[0]: masked self-attention
    top0 = 270
    f.add(f'<rect x="236" y="{top0}" width="214" height="180" rx="10" fill="none" stroke="{LIGHT}" stroke-width="1.3" stroke-dasharray="6 4"/>')
    plus(f, CX, 290)
    line(f, [(CX, 281), (CX, 224)], head=True)  # up into the next sublayer
    line(f, [(CX, 312), (CX, 299)], head=True)
    box(f, CX, 312, W, 54, ATTN, ["Masked", "Multi-Head", "Attention"])
    prong = 384
    line(f, [(CX, 396), (CX, prong)])
    line(f, [(CX - 40, prong), (CX + 40, prong)])
    for dx, name in ((-40, "Q"), (0, "K"), (40, "V")):
        line(f, [(CX + dx, prong), (CX + dx, 366)], head=True)
        text(f, CX + dx + 5, 380, name, 10, fill=GREY)
    box(f, CX, 396, W, 22, NORM, ["LayerNorm"])
    split0 = 438
    line(f, [(CX, 490), (CX, 418)], head=True)
    line(f, [(CX, split0), (RX, split0), (RX, 290), (CX + 9, 290)], head=True)
    text(f, 226, 336, "`sublayer[0]`", 13, anchor="end")
    text(f, 226, 353, "a `SublayerConnection`", 12, anchor="end", fill=GREY)
    text(f, 226, 369, "wrapping `self_attn`,", 12, anchor="end", fill=GREY)
    text(f, 226, 385, "masked by `target_mask`", 12, anchor="end", fill=GREY)

    text(f, CX, 506, "input x: (batch, seq, 512)", 12.5, anchor="middle")
    for mid in (184, 364):  # label the residual lines
        f.add(f'<text transform="translate({RX + 4},{mid}) rotate(90)" font-size="10.5" '
              f'text-anchor="middle" fill="{GREY}" font-style="italic">residual</text>')

    # --- divider -----------------------------------------------------------
    line(f, [(500, 20), (500, 540)], color="#DDDDDD", width=1)

    # --- Right: post-norm vs pre-norm --------------------------------------
    text(f, 520, 30, "Where the norm goes", 15, weight="bold")
    text(f, 520, 49, "A sublayer is the attention or the feed-forward", 12.5, fill=GREY)

    PX, QX, BW = 625, 840, 120
    for x, title, sub in ((PX, "The paper", "sublayer, add, then norm"), (QX, "This code", "norm, sublayer, then add")):
        text(f, x, 88, title, 14, anchor="middle", weight="bold")
        text(f, x, 105, sub, 12, anchor="middle", fill=GREY)

    # paper: x -> sublayer -> add -> norm
    f.add(f'<rect x="{PX - 66}" y="{180}" width="132" height="86" rx="8" fill="#FAFBE6" stroke="#B9BC5A" stroke-width="1.2" stroke-dasharray="5 4"/>')
    text(f, PX - 72, 226, "Add & Norm", 12, anchor="end", fill=GREY)
    line(f, [(PX, 188), (PX, 132)], head=True)
    text(f, PX, 126, "out", 12.5, anchor="middle")
    box(f, PX, 188, BW, 22, NORM, ["LayerNorm"])
    line(f, [(PX, 241), (PX, 210)], head=True)
    plus(f, PX, 250)
    line(f, [(PX, 284), (PX, 259)], head=True)
    box(f, PX, 284, BW, 40, PLAIN, ["sublayer"])
    line(f, [(PX, 380), (PX, 324)], head=True)
    line(f, [(PX, 346), (PX + 74, 346), (PX + 74, 250), (PX + 9, 250)], head=True)
    text(f, PX, 396, "x", 12.5, anchor="middle")
    text(f, PX, 428, "`LayerNorm(x + Sublayer(x))`", 12.5, anchor="middle")
    text(f, PX, 445, "the paper, section 3.1", 11.5, anchor="middle", fill=GREY)

    # code: x -> norm -> sublayer -> add
    line(f, [(QX, 214), (QX, 132)], head=True)
    text(f, QX, 126, "out", 12.5, anchor="middle")
    plus(f, QX, 223)
    line(f, [(QX, 248), (QX, 232)], head=True)
    box(f, QX, 248, BW, 40, PLAIN, ["sublayer"])
    line(f, [(QX, 310), (QX, 288)], head=True)
    box(f, QX, 310, BW, 22, NORM, ["LayerNorm"])
    line(f, [(QX, 380), (QX, 332)], head=True)
    line(f, [(QX, 346), (QX + 74, 346), (QX + 74, 223), (QX + 9, 223)], head=True)
    text(f, QX, 396, "x", 12.5, anchor="middle")
    text(f, QX, 428, "`x + sublayer(self.norm(x))`", 12.5, anchor="middle")
    text(f, QX, 445, "`SublayerConnection.forward`", 11.5, anchor="middle", fill=GREY)

    notes = [
        "Norm first means each layer ends with an add, not a norm, so `Decoder`",
        "applies one last `LayerNorm` after the stack (`self.norm`).",
        "The add works because every sublayer keeps x's shape: (batch, seq, 512).",
    ]
    for i, s in enumerate(notes):
        text(f, 520, 490 + i * 18, s, 12.5, fill=GREY)
    return f


# ---------------------------------------------------------------------------
# Shared pieces for figures 3-5
# ---------------------------------------------------------------------------

GREEN = "#2E8B57"
# one colour per attention head
HEADS = ["#EF9A9A", "#FFCC80", "#FFF59D", "#A5D6A7", "#80DEEA", "#90CAF9", "#B39DDB", "#F48FB1"]


def tok(f, x, y, s, fill, w=34, h=28, stroke=INK, sw=1.2, color=INK, size=14, dash=None, weight=None):
    "A token box with its top-left corner at (x, y)."
    d = f' stroke-dasharray="{dash}"' if dash else ""
    f.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')
    wt = f' font-weight="{weight}"' if weight else ""
    f.add(
        f'<text x="{x + w / 2}" y="{y + h / 2 + size * 0.36:.1f}" font-family="{MONO}" font-size="{size}" '
        f'fill="{color}" text-anchor="middle"{wt}>{html.escape(str(s))}</text>'
    )


def legend(f, x, y, items):
    "Swatches with labels, in a row: items are (fill, stroke, stroke width, label)."
    for fill, stroke, sw, label in items:
        f.add(f'<rect x="{x}" y="{y - 11}" width="16" height="14" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
        text(f, x + 22, y, label, 12, fill=GREY)
        x += 22 + len(label) * 6.3 + 26
    return x


def bracket(f, x1, x2, y, tick, color=GREY):
    "A horizontal bracket from x1 to x2 at y, with end ticks of length tick (negative points up)."
    line(f, [(x1, y + tick), (x1, y), (x2, y), (x2, y + tick)], color=color, width=1.1)


def mat(f, x, yc, w, fill, rows=4, rh=6):
    "A (tokens x numbers) block, one row per token, centred vertically on yc."
    y = yc - rows * rh / 2
    f.add(f'<rect x="{x}" y="{y}" width="{w}" height="{rows * rh}" fill="{fill}" stroke="{INK}" stroke-width="0.8"/>')
    for r in range(1, rows):
        f.add(f'<line x1="{x + 0.5}" y1="{y + r * rh}" x2="{x + w - 0.5}" y2="{y + r * rh}" stroke="#ffffff" stroke-width="1"/>')


def weights_grid(f, x, yc, colour, n=4, cs=6):
    "One head's (seq, seq) attention weights: the causal mask leaves the upper triangle empty."
    y = yc - n * cs / 2
    for i in range(n):
        for j in range(n):
            fill = colour if j <= i else "#ffffff"
            f.add(f'<rect x="{x + j * cs}" y="{y + i * cs}" width="{cs}" height="{cs}" fill="{fill}" stroke="{LIGHT}" stroke-width="0.5"/>')
    f.add(f'<rect x="{x}" y="{y}" width="{n * cs}" height="{n * cs}" fill="none" stroke="{INK}" stroke-width="0.8"/>')


# ---------------------------------------------------------------------------
# Figure 3: the tensor shapes through MultiHeadedAttention.forward
# ---------------------------------------------------------------------------

def figure_3():
    PX, SX, GW, GAP = 205, 600, 32, 8  # pill centre, sketch left edge, head width, gap between heads
    pills = [
        "`x`: `(batch, seq, 512)`",
        "`query`, `key`, `value`: each `(batch, seq, 512)`",
        "`(batch, seq, 8, 64)`",
        "`(batch, 8, seq, 64)`",
        "`(batch, 8, seq, 64)`",
        "`(batch, seq, 512)`",
        "output: `(batch, seq, 512)`",
    ]
    ops = [
        (["`lin(x)`, three times"], ["the first three of `self.linears`, one each for query,", "key and value; self-attention passes x as all three"]),
        (["`.view(batch_size, -1, self.h, self.d_k)`"], ["cuts each token's 512 numbers into 8 heads of 64"]),
        (["`.transpose(1, 2)`"], ["swaps the seq and head axes: each head gets its own sequence"]),
        (["`attention(query, key, value, mask=mask)`"], ["each head attends on its own, with its own weights"]),
        (["`.transpose(1, 2).contiguous()`", "`.view(batch_size, -1, self.h * self.d_k)`"], ["puts the 8 heads side by side again"]),
        (["`self.linears[-1](x)`"], ["one last Linear mixes the heads together"]),
    ]
    gaps = [max(48, 15 * (len(c) + len(n)) + 18) for c, n in ops]
    gaps[3] = 92  # room for the weights
    ys = [106]
    for g in gaps:
        ys.append(ys[-1] + 30 + g)
    f = Fig(940, ys[-1] + 52)

    text(f, 24, 30, "Inside `MultiHeadedAttention.forward`: the tensor shapes", 15, weight="bold")
    text(f, 24, 49, "`d_model` = 512 numbers per token, split across `h` = 8 heads of `d_k` = 64", 12.5, fill=GREY)

    for i, (s, y) in enumerate(zip(pills, ys)):
        plain = re.sub(r"`", "", s)
        box(f, PX, y - 15, len(plain) * 7.4 + 28, 30, "#F7F7F7", [s], size=12.5)
    for (code, notes), y0, y1 in zip(ops, ys, ys[1:]):
        line(f, [(PX, y0 + 15), (PX, y1 - 15)], head=True)
        n = len(code) + len(notes)
        mid = (y0 + y1) / 2
        first = mid - (n - 1) * 15 / 2 + 4
        for k, s in enumerate(code):
            text(f, PX + 16, first + k * 15, s, 12.5)
        for k, s in enumerate(notes):
            text(f, PX + 16, first + (len(code) + k) * 15, s, 11.5, fill=GREY)

    # sketches, one sequence of 4 tokens
    y0, y1, y2, y3, y4, y5, y6 = ys
    mat(f, SX, y0, 256, "#E3E3E3")
    text(f, SX + 128, y0 - 18, "512 numbers per token", 11, anchor="middle", fill=GREY)
    text(f, SX - 10, y0 + 4, "4 tokens", 11, anchor="end", fill=GREY)
    for d, grey in ((2, "#D2D2D2"), (1, "#DADADA"), (0, "#E3E3E3")):  # query, key, value
        mat(f, SX + d * 8, y1 - d * 6, 256, grey)
    for k, c in enumerate(HEADS):
        mat(f, SX + k * GW, y2, GW, c)
    text(f, SX + 128, y2 - 18, "8 heads × 64", 11, anchor="middle", fill=GREY)
    for k, c in enumerate(HEADS):
        line(f, [(SX + k * GW + GW / 2, y2 + 13), (SX + k * (GW + GAP) + GW / 2, y3 - 13)], color=LIGHT, width=0.9)
        mat(f, SX + k * (GW + GAP), y3, GW, c)
    yg = (y3 + y4) / 2
    text(f, SX, yg - 20, "the weights, `(batch, 8, seq, seq)`: `self.attention_weights`", 11, fill=GREY)
    for k, c in enumerate(HEADS):
        weights_grid(f, SX + k * (GW + GAP) + 4, yg, c)
    for k, c in enumerate(HEADS):
        mat(f, SX + k * (GW + GAP), y4, GW, c)
        line(f, [(SX + k * (GW + GAP) + GW / 2, y4 + 13), (SX + k * GW + GW / 2, y5 - 13)], color=LIGHT, width=0.9)
    for k, c in enumerate(HEADS):
        mat(f, SX + k * GW, y5, GW, c)
    mat(f, SX, y6, 256, "#D9D2E9")
    text(f, PX, y6 + 34, "the same shape as x, so the residual add works", 11.5, anchor="middle", fill=GREY)
    return f


# ---------------------------------------------------------------------------
# Figure 4: greedy_decode, step by step
# ---------------------------------------------------------------------------

def figure_4():
    f = Fig(960, 478)
    text(f, 24, 30, "`greedy_decode`, step by step", 15, weight="bold")
    text(f, 24, 49, "Copying `[1, 7, 4, 9]` with `max_len=4` and `start_symbol=1`, as a trained model would", 12.5, fill=GREY)
    x = legend(f, 24, 78, [(EMBED, INK, 1.2, "the source"), (FF, INK, 1.2, "the output so far"), (FF, GREEN, 2.4, "just appended")])
    f.add(f'<circle cx="{x + 8}" cy="74" r="3.2" fill="{LIGHT}"/>')
    text(f, x + 20, 78, "an output vector the step doesn't use", 12, fill=GREY)

    X0, P, BW = 110, 42, 34
    source, out = [1, 7, 4, 9], [1, 7, 4, 9]  # the output: the start symbol, then the copy
    XA = X0 + 7 * P + 8  # where the "next_word" arrows end
    tops = [140, 234, 328]
    for s, top in enumerate(tops):
        seq = source + out[: s + 1]
        n = len(seq)
        text(f, 24, top + 19, f"step {s + 1}", 13)
        for i, t in enumerate(seq):
            x = X0 + i * P
            cx = x + BW / 2
            new = s > 0 and i == n - 1
            tok(f, x, top, t, EMBED if i < 4 else FF, stroke=GREEN if new else INK, sw=2.4 if new else 1.2)
            if i < n - 1:
                f.add(f'<circle cx="{cx}" cy="{top - 12}" r="3.2" fill="{LIGHT}"/>')
            else:
                line(f, [(cx, top - 1), (cx, top - 16)], head=True, width=1.2)
                f.add(f'<rect x="{cx - 12}" y="{top - 38}" width="24" height="21" rx="4" fill="{SOFTMAX}" stroke="{GREEN}" stroke-width="1.4"/>')
                text(f, cx, top - 22.5, f"`{out[s + 1]}`", 15, anchor="middle", weight="bold")
                line(f, [(cx + 12, top - 27.5), (XA, top - 27.5)], head=True, width=1.2)
                text(f, XA + 8, top - 23, f"`next_word` = {out[s + 1]}", 12.5)

    # the end: the whole sequence, and what's returned
    top = 402
    text(f, 24, top + 19, "after step 3", 13)
    seq = source + out
    for i, t in enumerate(seq):
        new = i == len(seq) - 1
        tok(f, X0 + i * P, top, t, EMBED if i < 4 else FF, stroke=GREEN if new else INK, sw=2.4 if new else 1.2)
    bracket(f, X0 + 4 * P, X0 + 7 * P + BW, top + 38, -6)
    text(f, X0 + 4 * P, top + 56, "returned: `seq[:, source.size(1) :]`, the start symbol and the copy", 12.5)

    # the loop body, on the right
    BX, BY, BWID, BH = 548, 112, 396, 200
    f.add(f'<rect x="{BX}" y="{BY}" width="{BWID}" height="{BH}" rx="8" fill="#FAFAFA" stroke="{LIGHT}" stroke-width="1.1"/>')
    text(f, BX + 14, BY + 24, "Each step runs the loop body once:", 12.5, weight="bold")
    body = [
        ("`out = model.forward(seq, subsequent_mask(seq.size(1)))`", "runs the whole sequence: an output vector at every position"),
        ("`log_probs = model.generator(out[:, -1])`", "only the last position's vector goes on"),
        ("`next_word = log_probs.argmax(dim=1, keepdim=True)`", "the likeliest next token (green)"),
        ("`seq = torch.cat([seq, next_word], dim=1)`", "appended, ready for the next step"),
    ]
    for k, (code, note) in enumerate(body):
        y = BY + 50 + k * 38
        f.add(f'<text x="{BX + 14}" y="{y}" font-family="{MONO}" font-size="11" fill="{INK}">{html.escape(code.strip("`"))}</text>')
        text(f, BX + 14, y + 15, note, 11.5, fill=GREY)
    return f


# ---------------------------------------------------------------------------
# Figure 5: one training example, as Batch builds it
# ---------------------------------------------------------------------------

def figure_5():
    f = Fig(980, 372)
    text(f, 24, 30, "One training example, as `Batch` builds it", 15, weight="bold")
    text(f, 24, 49, "`Batch(source, target, pad=0)` with source = target = `[1, 7, 4, 9]`: the example printed above", 12.5, fill=GREY)

    X0, P, BW, BH = 250, 50, 36, 28
    LX, NX = 232, 664  # row labels (right-aligned), notes
    seq = [1, 7, 4, 9, 1, 7, 4, 9]
    SRC = 4
    fill = lambda i: EMBED if i < SRC else FF  # by where the token came from

    def notes(y, lines):
        for k, s in enumerate(lines):
            text(f, NX, y + k * 15, s, 12.5 if k == 0 else 11.5, fill=INK if k == 0 else GREY)

    # the sequence
    top = 104
    bracket(f, X0, X0 + 3 * P + BW, top - 10, 6)
    bracket(f, X0 + 4 * P, X0 + 7 * P + BW, top - 10, 6)
    text(f, X0 + (3 * P + BW) / 2, top - 16, "`source`", 13, anchor="middle")
    text(f, X0 + 4 * P + (3 * P + BW) / 2, top - 16, "`target`", 13, anchor="middle")
    text(f, LX, top + 19, "sequence", 13, anchor="end")
    for i, t in enumerate(seq):
        tok(f, X0 + i * P, top, t, fill(i), w=BW, h=BH)
    notes(top + 12, ["`seq = torch.cat([source, target], dim=1)`", "the source, then the target, as one sequence"])

    # the input: all but the last token
    top = 172
    text(f, LX, top + 19, "input", 13, anchor="end")
    for i in range(7):
        tok(f, X0 + i * P, top, seq[i], fill(i), w=BW, h=BH)
    notes(top + 12, ["`batch.target = seq[:, :-1]`", "all but the last token: the model's input"])

    # each position predicts the token after it
    text(f, LX, 226, "predicts", 11.5, anchor="end", fill=GREY, italic=True)
    for i in range(7):
        cx = X0 + i * P + BW / 2
        scored = i >= SRC
        line(f, [(cx, 201), (cx, 242)], head=True, color=INK if scored else LIGHT, dash=None if scored else "3 3")

    top = 244
    text(f, LX, top + 19, "next token", 13, anchor="end")
    for i in range(7):
        tok(f, X0 + i * P, top, seq[i + 1], fill(i + 1), w=BW, h=BH)
    notes(top + 12, ["`seq[:, 1:]`", "all but the first: the token after each position"])

    for i in range(7):
        cx = X0 + i * P + BW / 2
        scored = i >= SRC
        line(f, [(cx, 273), (cx, 314)], head=True, color=INK if scored else LIGHT, dash=None if scored else "3 3")

    # the labels: the source half set to pad
    top = 316
    text(f, LX, top + 19, "label", 13, anchor="end")
    for i in range(7):
        if i < SRC:
            tok(f, X0 + i * P, top, 0, PLAIN, w=BW, h=BH, stroke=LIGHT, color=GREY, dash="3 2")
        else:
            tok(f, X0 + i * P, top, seq[i + 1], fill(i + 1), w=BW, h=BH, stroke=GREEN, sw=2.4)
    notes(top + 5, ["`batch.target_y`", "the source half set to `pad` (0), which the loss skips:", "only the copy is scored (green)"])
    return f


if __name__ == "__main__":
    out = Path(sys.argv[1])
    figures = {
        "decoder-only-architecture.svg": figure_1,
        "decoder-only-sublayer.svg": figure_2,
        "decoder-only-multihead.svg": figure_3,
        "decoder-only-greedy-decode.svg": figure_4,
        "decoder-only-batch.svg": figure_5,
    }
    for name, make in figures.items():
        (out / name).write_text(make().svg())
    print("wrote", ", ".join(figures), "to", out)
