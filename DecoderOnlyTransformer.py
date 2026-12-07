# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The Annotated Transformer, decoder-only
#
# This notebook builds the core of a Transformer: a decoder-only (GPT-style) model, written with the Annotated Transformer's code and trained on its copy task. Every part here is one the model needs. The paper's own model is this core plus an encoder, for translation, and some training extras; the last section says what each one does, and when you'd want it.
#
# Without an encoder, the source has nowhere else to go, so it goes into the same sequence as the target: the model reads `source` then `target` as one sequence and predicts each next token. The causal mask is the only thing that stops it from looking ahead.

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ## Explainer: Encoder-decoder vs decoder-only

# %% [markdown]
#
# Here is that difference drawn out, for translating German into English:
#
# ```
# Encoder-decoder:  German ---------> embed -> ENCODER
#                                                 |
#                                                 v
#                   English so far -> embed -> DECODER -> generator -> next word
#
# Decoder-only:     German + English so far -> embed -> DECODER -> generator -> next word
# ```
#
# So both models have the whole German sentence before they write any English. What differs is how the German words are read: which other words each one can look at while its own vector is built. In each grid, a row is a word, and ✓ marks the words it can look at:
#
# ```
# Encoder (no mask)                            Decoder-only (causal mask)
#            Ich   liebe   dich  nicht                    Ich   liebe   dich  nicht
# Ich         ✓      ✓      ✓      ✓           Ich         ✓      ·      ·      ·
# liebe       ✓      ✓      ✓      ✓           liebe       ✓      ✓      ·      ·
# dich        ✓      ✓      ✓      ✓           dich        ✓      ✓      ✓      ·
# nicht       ✓      ✓      ✓      ✓           nicht       ✓      ✓      ✓      ✓
# ```
#
# "Ich liebe dich nicht" means "I don't love you". In the encoder, the vector for "liebe" can already take in the "nicht" at the end, which flips its meaning. In the decoder-only model it can't, because "nicht" comes later. The decoder-only model can still translate correctly: the English comes after all the German, so every English position can see every German word. It just has to combine "liebe" and "nicht" while writing the English, instead of starting from German vectors that have already done it.
#
# The copy task below works the same way, with the source in place of the German and its copy in place of the English.
#
# **Nuance:** this is only a choice of mask. If you unmask the German part of a decoder-only model, it reads the source both ways too. That setup is called a *prefix LM*.

# %%
import copy
import math
import time

import altair as alt
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.functional import log_softmax

_ = torch.manual_seed(0)

# %% [markdown]
# # Part 1: Model Architecture
#
# ## Model Architecture
#
# The original's `EncoderDecoder` with the encoder removed. `forward` embeds the sequence and runs the decoder; like the original, it returns the decoder's output, and the `generator` turns that into next-token log-probabilities.
#
# ![The paper's Transformer diagram with the encoder and the decoder's middle sublayer faded out, next to the decoder-only model labelled with the code that builds each part](images/decoder-only-architecture.svg)
#
# **Figure 1.** Left: the paper's diagram, with what this notebook removes faded and dashed in red: the whole encoder, and the decoder's middle sublayer, which attends to the encoder's output (`src_attn` in the original). Right: what's left, labelled with the code that builds each part. The source still goes through an embedding: it just enters at the front of the decoder's own sequence.

# %%
class DecoderOnly(nn.Module):
    """
    A standard decoder-only architecture: the original's EncoderDecoder
    without the encoder.
    """

    def __init__(self, decoder, target_embed, generator):
        super().__init__()
        self.decoder = decoder
        self.target_embed = target_embed # This is the embedding lookup table
        self.generator = generator # Converts vector to p dist of next token

    def forward(self, target, target_mask):
        "Take in and process a masked sequence."
        return self.decoder(self.target_embed(target), target_mask)


# %%
class Generator(nn.Module):
    "Define standard linear + softmax generation step."

    def __init__(self, d_model, vocab):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab) # nn.Linear(in_features, out_features): y=xAT+b

    def forward(self, x):
        return log_softmax(self.proj(x), dim=-1)


# %% [markdown]
# ## Decoder Stack
#
# The decoder is a stack of $N$ identical layers.

# %%
def clones(module, N):
    "Produce N identical layers."
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


# %%
class Decoder(nn.Module):
    "Generic N layer decoder with masking."

    def __init__(self, layer, N):
        super().__init__()
        self.layers = clones(layer, N)
        self.norm = nn.LayerNorm(layer.size)

    def forward(self, x, target_mask):
        for layer in self.layers:
            x = layer(x, target_mask)
        return self.norm(x)


# %% [markdown]
# A *sublayer* is the paper's name for each block inside a layer: the attention, or the feed-forward. `SublayerConnection` wraps one sublayer in a layer norm and a residual connection, and each `DecoderLayer` holds two of them in `self.sublayer`.
#
# ![One DecoderLayer as two dashed SublayerConnection boxes, each running norm, sublayer, add; beside it, the paper's order (sublayer, add, then norm) next to this code's (norm, sublayer, then add)](images/decoder-only-sublayer.svg)
#
# **Figure 2.** Left: one `DecoderLayer`, as the code runs it. Right: the paper normalises after the residual add ("Add & Norm"); this code normalises before the sublayer.
#
# Each sublayer is wrapped as `x + sublayer(norm(x))`. We could apply dropout to the sublayer's output here.

# %%
class SublayerConnection(nn.Module):
    """
    A residual connection followed by a layer norm.
    Note for code simplicity the norm is first as opposed to last.
    """

    def __init__(self, size):
        super().__init__()
        self.norm = nn.LayerNorm(size)

    def forward(self, x, sublayer):
        "Apply residual connection to any sublayer with the same size."
        return x + sublayer(self.norm(x))


# %% [markdown]
# The original's `DecoderLayer` has three sublayers: masked self-attention, attention over the encoder's output (`src_attn`), and feed-forward. With no encoder, the middle one goes. What's left is exactly the original's `EncoderLayer`; what makes it a decoder is that it's given the causal mask below.

# %%
class DecoderLayer(nn.Module):
    "Decoder is made of self-attn and feed forward (defined below)"

    def __init__(self, size, self_attn, feed_forward):
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size), 2)

    def forward(self, x, target_mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, target_mask))
        return self.sublayer[1](x, self.feed_forward)


# %% [markdown]
# The mask is unchanged: position $i$ may look at positions $0 \dots i$ and nothing later. In the original it applies to the target only. Here it applies to the whole sequence, so it's the only mask the model needs.

# %%
def subsequent_mask(size):
    "Mask out subsequent positions."
    attn_shape = (1, size, size)
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(
        torch.uint8
    )
    return subsequent_mask == 0


subsequent_mask(5).int()


# %% [markdown]
# ## Attention
#
# The original's code, minus dropout on the attention weights.

# %%
def attention(query, key, value, mask=None):
    "Compute 'Scaled Dot Product Attention'"
    # Attn = soft(QK/√dk)V
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k) 
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    attention_weights = scores.softmax(dim=-1)
    return torch.matmul(attention_weights, value), attention_weights


# %% [markdown]
# `MultiHeadedAttention` runs 8 of these attentions side by side. Each head gets its own 64-number slice of every token's projected vector, so each can learn to look for something different.
#
# ![The tensor shapes through MultiHeadedAttention.forward: each token's 512 numbers are cut into 8 coloured heads of 64, each head attends separately with its own masked weights, and the heads are joined back into 512](images/decoder-only-multihead.svg)
#
# **Figure 3.** The tensor shapes through `MultiHeadedAttention.forward`, with `d_model` = 512 and `h` = 8. The sketches follow one sequence of 4 tokens, one row per token; query, key and value all take the same path. Each head (a colour) gets 64 of the 512 numbers for every token and attends with its own masked weights. The last Linear mixes the heads' outputs back together.

# %%
class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model):
        "Take in model size and number of heads."
        super().__init__()
        assert d_model % h == 0
        # We assume d_v always equals d_k
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attention_weights = None

    def forward(self, query, key, value, mask=None):
        "Implements Figure 2"
        if mask is not None:
            # Same mask applied to all h heads.
            mask = mask.unsqueeze(1)
        batch_size = query.size(0)

        # 1) Do all the linear projections in batch from d_model => h x d_k
        query, key, value = [
            lin(x).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        # 2) Apply attention on all the projected vectors in batch.
        x, self.attention_weights = attention(query, key, value, mask=mask)

        # 3) "Concat" using a view and apply a final linear.
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)
        return self.linears[-1](x)


# %% [markdown]
# Of the original's three uses of attention (encoder self-attention, decoder self-attention and encoder-decoder attention), only masked decoder self-attention is left.
#
# ## Position-wise Feed-Forward Networks

# %%
class PositionwiseFeedForward(nn.Module):
    "Implements FFN equation."

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.w_2(self.w_1(x).relu())


# %% [markdown]
# ## Embeddings and Softmax
#
# Unchanged. There is now only one embedding, because the source and the target share a single sequence.

# %%
class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super().__init__()
        self.lookup_table = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lookup_table(x) * math.sqrt(self.d_model)


# %% [markdown]
# ## Positional Encoding
#
# The original's sine and cosine encoding, minus dropout.

# %%
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        # Compute the positional encodings once in log space.
        positional_encoding = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        positional_encoding[:, 0::2] = torch.sin(position * div_term)
        positional_encoding[:, 1::2] = torch.cos(position * div_term)
        positional_encoding = positional_encoding.unsqueeze(0)
        self.register_buffer("positional_encoding", positional_encoding)

    def forward(self, x):
        return x + self.positional_encoding[:, : x.size(1)].requires_grad_(False)


# %% [markdown]
# ## Full Model
#
# The original passes copies (`c = copy.deepcopy`) so that each decoder layer's two attention sublayers, `self_attn` and `src_attn`, aren't the same module. With one attention sublayer per layer that can't happen, and `clones` already gives every layer its own copy.

# %%
def make_model(vocab, N=6, d_model=512, d_ff=2048, h=8):
    "Helper: Construct a model from hyperparameters."
    self_attn = MultiHeadedAttention(h, d_model)
    feed_forward = PositionwiseFeedForward(d_model, d_ff)
    model = DecoderOnly(
        Decoder(DecoderLayer(d_model, self_attn, feed_forward), N),
        nn.Sequential(Embeddings(d_model, vocab), PositionalEncoding(d_model)),
        Generator(d_model, vocab),
    )

    # This was important from their code.
    # Initialize parameters with Glorot / fan_avg.
    for param in model.parameters():
        if param.dim() > 1:
            nn.init.xavier_uniform_(param)
    return model


# %% [markdown]
# The original's copy-task model, `make_model(11, 11, N=2)`, has 14,731,787 parameters. The same width and depth here has fewer than half as many, because the encoder and `src_attn` are gone:

# %%
f"{sum(param.numel() for param in make_model(11, N=2).parameters()):,} parameters"


# %% [markdown]
# ## Inference
#
# The original encodes the source once, then runs the decoder on its growing output. Here there is nothing to encode: the source and the start symbol form the opening of the sequence, and each predicted token is appended to it. (This is the original's `greedy_decode`, moved up from "A First Example" so the test below can use it.)
#
# ![greedy_decode in three steps: each step runs the model over the whole sequence, takes the last position's prediction and appends it, so the sequence grows from 1 7 4 9 1 to 1 7 4 9 1 7 4 9](images/decoder-only-greedy-decode.svg)
#
# **Figure 4.** `greedy_decode` copying `[1, 7, 4, 9]` with `max_len=4`, as a trained model would. Each step runs the model over the whole sequence, which gives an output vector at every position (the grey dots), but only the last position's goes through the generator. Its likeliest token is appended, and the next step runs the whole, longer sequence again.

# %%
@torch.no_grad()  # generating needs no gradients
def greedy_decode(model, source, max_len, start_symbol):
    seq = torch.cat([source, torch.full_like(source[:, :1], start_symbol)], dim=1)
    for i in range(max_len - 1):
        out = model.forward(seq, subsequent_mask(seq.size(1)))
        log_probs = model.generator(out[:, -1])
        next_word = log_probs.argmax(dim=1, keepdim=True)
        seq = torch.cat([seq, next_word], dim=1)
    return seq[:, source.size(1) :]  # the output only, like the original


def inference_test():
    test_model = make_model(11, 2)
    source = torch.LongTensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    print("Example Untrained Model Prediction:", greedy_decode(test_model, source, 10, 1))


def run_tests():
    for _ in range(3):
        inference_test()


run_tests()


# %% [markdown]
# # Part 2: Model Training
#
# ## Batches and Masking
#
# This is where the decoder-only change shows up in training. `Batch` joins `source` and `target` into one sequence, then does what the original does with its `tgt`: the input is the sequence without its last token, and `target_y` is the sequence without its first. Predictions of the source are random guesses, so their targets are set to `pad`, which the loss ignores, as the original does for padding. The original's `src_mask` is gone; the causal `target_mask` covers everything.

# %%
class Batch:
    """Object for holding a batch of data with mask during training."""

    def __init__(self, source, target, pad=2):  # 2 = <blank>
        seq = torch.cat([source, target], dim=1)  # one sequence: source, then target
        self.target = seq[:, :-1]
        self.target_y = seq[:, 1:].clone()
        self.target_y[:, : source.size(1)] = pad  # only score the target half
        self.target_mask = self.make_std_mask(self.target, pad)
        self.ntokens = (self.target_y != pad).data.sum()

    @staticmethod
    def make_std_mask(target, pad):
        "Create a mask to hide padding and future words."
        target_mask = (target != pad).unsqueeze(-2)
        target_mask = target_mask & subsequent_mask(target.size(-1)).type_as(
            target_mask.data
        )
        return target_mask


example = Batch(torch.LongTensor([[1, 7, 4, 9]]), torch.LongTensor([[1, 7, 4, 9]]), pad=0)
print("target:  ", example.target[0].tolist())
print("target_y:", example.target_y[0].tolist())


# %% [markdown]
# Above, with `0` as padding as in the copy task: the first four positions hold `source`, and their targets (the rest of `source`, then the start symbol) are set to `0`, so they aren't scored. From there on, each position predicts the next token of the copy.
#
# ![The example sequence 1 7 4 9 1 7 4 9, the input (all but its last token), the next token at each position (all but its first), and the labels, where the source positions are set to 0 and only the last three are scored](images/decoder-only-batch.svg)
#
# **Figure 5.** The same example, position by position. The input is the sequence without its last token, and each position is trained to predict the token after it. The labels at the source positions are set to `pad`, which the loss skips, so only the copy is scored.
#
# ## Training Loop
#
# The original's loop minus the scheduler, gradient accumulation, `TrainState` and progress logging. Instead of `DummyOptimizer` and `DummyScheduler`, leaving out the optimizer means evaluate only.

# %%
def run_epoch(data_iter, model, loss_compute, optimizer=None):
    "Train a single epoch, or just evaluate if there is no optimizer"
    total_tokens = 0
    total_loss = 0
    for batch in data_iter:
        out = model.forward(batch.target, batch.target_mask)
        loss, loss_node = loss_compute(out, batch.target_y, batch.ntokens)
        if optimizer is not None:
            loss_node.backward()
            optimizer.step()
            optimizer.zero_grad()
        total_loss += loss
        total_tokens += batch.ntokens
    return total_loss / total_tokens


# %% [markdown]
# ## Optimizer and Regularization
#
# Plain Adam at a fixed learning rate. No warmup schedule (`rate`), no dropout and no label smoothing: see the end of the notebook for when you'd want them back.
#
# # A First Example
#
# ## Synthetic Data
#
# The original's copy-task data, minus some redundant copying. Every sequence starts with `1`, which doubles as the start symbol.

# %%
def data_gen(vocab, batch_size, nbatches):
    "Generate random data for a source-target copy task."
    for i in range(nbatches):
        data = torch.randint(1, vocab, size=(batch_size, 10))
        data[:, 0] = 1
        yield Batch(data, data, 0)


# %% [markdown]
# ## Loss Computation
#
# Unchanged.

# %%
class SimpleLossCompute:
    "A simple loss compute and train function."

    def __init__(self, generator, criterion):
        self.generator = generator
        self.criterion = criterion

    def __call__(self, x, y, norm):
        x = self.generator(x)
        loss = (
            self.criterion(
                x.contiguous().view(-1, x.size(-1)), y.contiguous().view(-1)
            )
            / norm
        )
        return loss.data * norm, loss


# %% [markdown]
# ## Train the Simple Copy Task
#
# The original's `example_simple_model`, with the same model size, data, batch size and number of epochs. The original's copy task already turns label smoothing off (`smoothing=0.0`), and `LabelSmoothing` with no smoothing is just `nn.NLLLoss`.

# %%
vocab = 11
criterion = nn.NLLLoss(ignore_index=0, reduction="sum")
model = make_model(vocab, N=2)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_compute = SimpleLossCompute(model.generator, criterion)

start = time.time()
batch_size = 80
for epoch in range(20):
    run_epoch(data_gen(vocab, batch_size, 20), model, loss_compute, optimizer)
    with torch.no_grad():
        eval_loss = run_epoch(data_gen(vocab, batch_size, 5), model, loss_compute)
    print(f"Epoch {epoch:2d} | eval loss per token {eval_loss:.4f} | {time.time() - start:4.0f}s")

# %% [markdown]
# The original ends by decoding `[0, 1, …, 9]` with start symbol `0`. `0` is the padding token and never appears in the training data, so here the example is `[1, …, 10]` with start symbol `1`, like every training sequence:

# %%
source = torch.LongTensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
greedy_decode(model, source, max_len=10, start_symbol=1)

# %% [markdown]
# And on 1,000 new random sequences:

# %%
source = torch.randint(1, vocab, size=(1000, 10))
source[:, 0] = 1
out = greedy_decode(model, source, max_len=10, start_symbol=1)
print(f"Copied exactly: {(out == source).all(dim=1).float().mean().item():.1%}")


# %% [markdown]
# ## Attention Visualization
#
# The original's `get_decoder_self`, reading the weights each layer keeps from its last forward pass. In each map, rows are the positions doing the looking and columns are the positions being looked at; the causal mask leaves everything above the diagonal empty. Labels are `position:token`. The interesting part is the bottom half, where the model writes the copy.

# %%
def get_decoder_self(model, layer):
    return model.decoder.layers[layer].self_attn.attention_weights


def visualize(model, seq):
    "Every head's self-attention weights for one sequence."
    with torch.no_grad():
        model.forward(seq, subsequent_mask(seq.size(1)))  # records the weights
    labels = [f"{i}:{t}" for i, t in enumerate(seq[0].tolist())]
    rows = []
    for layer in range(len(model.decoder.layers)):
        weights = get_decoder_self(model, layer)
        for head in range(weights.size(1)):
            for r in range(len(labels)):
                for c in range(r + 1):
                    rows.append({"panel": f"layer {layer}, head {head}", "row": labels[r], "col": labels[c], "value": weights[0, head, r, c].item()})
    panels = list(dict.fromkeys(row["panel"] for row in rows))  # in layer, head order
    return (
        alt.Chart(pd.DataFrame(rows))
        .mark_rect()
        .encode(
            x=alt.X("col:O", sort=labels, title=None),
            y=alt.Y("row:O", sort=labels, title=None),
            color=alt.Color("value:Q", scale=alt.Scale(scheme="blues")),
        )
        .properties(width=230, height=230)
        .facet(facet=alt.Facet("panel:N", title=None, sort=panels), columns=4)
    )


source = torch.LongTensor([[1, 3, 4, 1, 5, 9, 2, 6, 5, 3]])
seq = torch.cat([source, greedy_decode(model, source, max_len=10, start_symbol=1)], dim=1)
visualize(model, seq[:, :-1])

# %% [markdown]
# To copy, the position that predicts output token $j$ has to find source token $j$, which sits 9 positions back. (Output token 0 is the start symbol, which the model is given rather than asked for.) For each head, this counts how often a position in the copy half puts its largest weight on that source token:

# %%
q = torch.arange(10, 19)  # positions in the copy half of seq[:, :-1]
for layer in range(len(model.decoder.layers)):
    weights = get_decoder_self(model, layer)[0][:, q]  # (heads, 9 positions, keys)
    hits = (weights.argmax(dim=-1) == q - 9).float().mean(dim=-1)
    print(f"layer {layer}: " + "  ".join(f"head {h}: {x:.0%}" for h, x in enumerate(hits.tolist())))

# %% [markdown]
# # Going further: translation
#
# The same code handles the original's German-to-English task (its Part 3) with a few changes:
#
# - Build **one vocabulary** covering both languages, since there is one `target_embed`.
# - `Batch` works unchanged on the original's padded batches: the German is `source`, the English (starting with `<s>`) is `target`, `make_std_mask` hides the padding, and only the English is scored.
# - The German is always padded to the same length, so the English always starts at the same position. When translating, pad the German the same way, and give `greedy_decode` the mask from `Batch.make_std_mask` instead of `subsequent_mask` so it ignores that padding too. Cut the output at `</s>`.
#
# The costs: sequences are about twice as long, and each German word only sees the German words before it, whereas the original's encoder reads the whole German sentence at once.
#
# ## What was dropped, and when you'd want it back
#
# - **Dropout and label smoothing** fight overfitting. The copy task's data is endless and random, so there is nothing to overfit. On real translation they help: in the paper's ablation (Table 3, English-German development set), removing dropout lowered BLEU from 25.8 to 24.6, and removing label smoothing lowered it to 25.3.
# - **Learning-rate warmup** (`rate`) steadies the start of training for large models. This one doesn't need it.
# - **Xavier initialisation was kept**, because without it this model doesn't learn the copy task in 20 epochs: the eval loss stays around 1.6 and no sequence is copied exactly. The culprit is the embedding. `nn.Embedding` starts its weights at N(0, 1) and `Embeddings` multiplies by √512, so each token's vector starts about 32 times longer than the positional encoding added to it, and the positions are drowned out. Xavier starts it only about twice as long. Applying xavier to the embedding alone fixes training; applying it to everything except the embedding doesn't.
# - **The encoder** reads the whole source at once, in both directions. A decoder-only model only reads left to right, which costs a little on tasks like translation but makes one model do everything: this is the design GPT-style models use.
