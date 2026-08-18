# COVID-19 Rolling U-Net — Lung CT Segmentation

A PyTorch pipeline that segments COVID-19 lung CT scans into three classes
(background, normal lung, abnormal/infected tissue) using the Rolling U-Net
architecture. Built and tested on Kaggle with GPU acceleration.

See the [repo root README](../README.md) for the shared paper citation and
background on rolling convolution filters.

## Pipeline overview

The notebook (`covid-19-rolling-filters.ipynb`) walks through the full
workflow end to end:

1. **Environment setup** — installs dependencies and downloads the dataset
   (lung-extracted CT volumes + three-class masks) from Google Drive.
2. **2D slice extraction** — extracts 2D slices from the 3D NIfTI volumes,
   crops to the lung bounding box, and resizes to 512×512.
3. **Patient-level data split** — splits 20 patients into 4 folds (5 patients
   each); one fold is held out exclusively for testing.
4. **Dataset / DataLoader** — a custom PyTorch `Dataset` for the
   lung-extracted CT slices and their 3-class masks.
5. **Model** — the Rolling U-Net segmentation architecture.
6. **Training** — 3-fold cross-validation across the remaining folds.
7. **Evaluation** — aggregates test metrics across the 3 CV folds.
8. **Inference & visualization** — visual comparison of predictions vs.
   ground truth.
9. **Export** — reassembles per-slice predictions into 3D NIfTI volumes per
   patient, and packages all outputs (checkpoints, metrics, figures,
   predictions) into a single downloadable ZIP.

## Dataset

The dataset itself is not included in this repo. Per the paper, the
underlying COVID-19 CT lung and infection segmentation dataset (20 patients,
3410 axial slices) is publicly available at
[zenodo.org/records/3757476](https://zenodo.org/records/3757476).

This notebook expects that data pre-processed into two folders
(`Lung_Extracted_CT` and `Three_Class_Mask`, one NIfTI volume per patient)
and pulls them from Google Drive at run time. If you're starting from the raw
Zenodo dataset, you'll need to run the lung-extraction preprocessing first
(see the Anam-Net paper, ref. 55 in the root README's citation, for the
method used) and upload the results to your own Drive.

Open `covid-19-rolling-filters.ipynb` and fill in your own folder IDs in the
first cell:

```python
LUNG_CT_FOLDER_ID     = "YOUR_LUNG_CT_FOLDER_ID_HERE"
THREE_CLASS_FOLDER_ID = "YOUR_THREE_CLASS_FOLDER_ID_HERE"
```

(Folder IDs are the `XXXXX` in `https://drive.google.com/drive/folders/XXXXX`.)

## Outputs

Running the full notebook produces, per fold/run:

- Trained model checkpoints (`.pth`)
- Aggregated test metrics
- Preprocessing and results visualizations (`.png`)
- Predicted segmentation masks as NIfTI volumes (`.nii.gz`)

These are written to the working directory and are not tracked in git (see
the root `.gitignore`) since they're large and regenerable.
