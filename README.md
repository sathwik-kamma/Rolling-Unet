# Rolling U-Net for Medical Image Segmentation

Two applications of the **Rolling U-Net** — the same lightweight
segmentation architecture, applied to two different medical imaging tasks by
only changing the input/output channels:

| Folder | Task | Input | Output |
|---|---|---|---|
| [`covid19/`](covid19/) | COVID-19 lung CT anomaly segmentation | 1-channel CT slice | 3-class mask (background / normal lung / abnormal) |
| [`brats2020/`](brats2020/) | Brain tumor segmentation (BraTS 2020) | 4-channel multi-modal MRI | 3-channel multi-label logits (WT / TC / ET) |

Both notebooks implement the rolling convolution filter idea from:

> N. Paluru, M. Arora, and P. K. Yalavarthy, "Rolling convolution filters for
> lightweight neural networks in medical image analysis," *Journal of Medical
> Imaging*, 13(2), 024501 (2026). DOI:
> [10.1117/1.JMI.13.2.024501](https://doi.org/10.1117/1.JMI.13.2.024501)

Rolling convolution filters generate a full filter bank from a single base
kernel via channel-wise cyclic shifting, drastically cutting the number of
learnable parameters while preserving representational capacity — the paper
reports ~68× fewer parameters than existing lightweight designs for COVID-19
segmentation, at comparable accuracy.

The authors' own reference implementation is at
[github.com/NaveenPaluru/Rolling-Filters](https://github.com/NaveenPaluru/Rolling-Filters).

Each subfolder is self-contained — see its own README for setup, dataset
source, and pipeline details:

- [`covid19/README.md`](covid19/README.md)
- [`brats2020/README.md`](brats2020/README.md)

## Setup

```bash
pip install -r requirements.txt
```

Both notebooks were written for a Kaggle GPU environment (paths default to
`/kaggle/working/` and `/kaggle/input/`) but the modeling code is plain
PyTorch and can be adapted to run locally or elsewhere.

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{paluru2026rolling,
  title   = {Rolling convolution filters for lightweight neural networks in medical image analysis},
  author  = {Paluru, Naveen and Arora, Mehak and Yalavarthy, Phaneendra K.},
  journal = {Journal of Medical Imaging},
  volume  = {13},
  number  = {2},
  pages   = {024501},
  year    = {2026},
  doi     = {10.1117/1.JMI.13.2.024501}
}
```

## License

Add a license of your choice (MIT, Apache-2.0, etc.) if you'd like others to
reuse this code.
