# The Annotated Transformer, decoder-only

The core of a Transformer in one notebook: a decoder-only (GPT-style) model, written with the code from Harvard NLP's [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) and trained on its copy task. It trains on a laptop CPU in about a minute, with no GPU.

![The paper's Transformer diagram next to the decoder-only model, labelled with the code that builds each part](images/decoder-only-architecture.svg)

## What's here

- `DecoderOnlyTransformer.ipynb`: the notebook, with its outputs.
- `DecoderOnlyTransformer.py`: the same notebook as a plain Python file, kept in sync by [jupytext](https://jupytext.readthedocs.io). It's easier to read in a diff.
- `images/`: the notebook's five diagrams.
- `scripts/draw_figures.py`: the script that draws them.

## Run it

```bash
git clone https://github.com/Voxoff/annotated-transformer-decoder-only.git
cd annotated-transformer-decoder-only
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab DecoderOnlyTransformer.ipynb
```

Then choose **Run → Run All Cells**. Training takes about a minute.

Tested with Python 3.12, PyTorch 2.3, pandas 3.0 and Altair 6.3.

## Edit it

- With jupytext installed (it's in `requirements.txt`), saving in JupyterLab updates both the `.ipynb` and the `.py`.
- If you edit the `.py` in another editor, run `jupytext --sync DecoderOnlyTransformer.py` to update the notebook to match.
- To change a diagram, edit `scripts/draw_figures.py`, then run `python scripts/draw_figures.py images`. It uses only the standard library.

## Credits

Built on [The Annotated Transformer](https://github.com/harvardnlp/annotated-transformer) by Sasha Rush, and its 2022 update by Austin Huang, Suraj Subramanian, Jonathan Sum, Khalid Almubarak and Stella Biderman. Both implement [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017).

MIT licence, as for the original: see [LICENSE](LICENSE).
