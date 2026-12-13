# PCB Defect Classifier

Classifies printed circuit board (PCB) defects into 6 types using a fine-tuned **MobileNetV3-Small** in **PyTorch**, served through an interactive **Streamlit** demo with **Grad-CAM** explanations.

**Live demo:** https://pcb-defect-classifier.streamlit.app

![Demo](assets/demo.png)

## Results (held-out test set)

| Metric | Value |
|---|---|
| Accuracy | **99.78%** |
| Macro F1 | **0.9979** |
| Test crops | 460 |
| Misclassified | 1 (spur predicted as spurious copper) |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Missing hole | 1.0000 | 1.0000 | 1.0000 | 74 |
| Mouse bite | 1.0000 | 1.0000 | 1.0000 | 77 |
| Open circuit | 1.0000 | 1.0000 | 1.0000 | 72 |
| Short | 1.0000 | 1.0000 | 1.0000 | 78 |
| Spur | 1.0000 | 0.9870 | 0.9935 | 77 |
| Spurious copper | 0.9880 | 1.0000 | 0.9939 | 82 |

<p align="center">
  <img src="assets/confusion_matrix.png" width="480" alt="Confusion matrix">
</p>

### Grad-CAM: where the model looks

The heatmaps focus on the defect itself rather than the surrounding traces, which indicates the model learned defect features and not background shortcuts.

![Grad-CAM samples](assets/gradcam_samples.png)

## Dataset

[PCB Defects](https://www.kaggle.com/datasets/akhatova/pcb-defects) (Kaggle): 693 high-resolution board images with Pascal VOC bounding boxes across 6 defect classes.

Defects are tiny relative to the full board, so whole-image classification performs poorly. Instead, each annotated defect is cropped (square, 20% padding) and resized to 224×224, giving **2,953 crops**.

| Split | Crops |
|---|---|
| Train | 2,051 |
| Val | 442 |
| Test | 460 |

The split (70/15/15) is done **by source image** and stratified by class, so crops from the same board image never appear in more than one split. This prevents data leakage and keeps the test score honest.

## Method

- **Model:** MobileNetV3-Small pretrained on ImageNet, classifier head replaced with a 6-class layer (~1.5M parameters, 6 MB checkpoint)
- **Training:** 3 epochs head-only warm-up (LR 1e-3), then full fine-tuning for 12 epochs (LR 3e-4)
- **Optimizer:** AdamW with cosine LR schedule, cross-entropy with label smoothing 0.1
- **Augmentation:** horizontal/vertical flips, 90° rotations, color jitter
- **Model selection:** best validation accuracy (99.77%)
- **Hardware:** trained on CPU, about 33 s per epoch

Note: label smoothing caps predicted confidence at around 90%, so a 90% score in the demo is a confident prediction.

## Project structure

```
pcb-defect-classifier/
├── app.py                 Streamlit demo
├── src/
│   ├── prepare_data.py    XML parsing, defect cropping, leakage-free split
│   ├── train.py           MobileNetV3 fine-tuning
│   ├── evaluate.py        Test metrics, confusion matrix, Grad-CAM grid
│   └── gradcam.py         Grad-CAM helper
├── models/
│   ├── best.pt            Trained weights
│   └── history.json       Per-epoch loss and accuracy
├── assets/                Metrics, plots, demo samples
├── requirements.txt
└── packages.txt           System libraries for Streamlit Cloud
```

## Run locally

```bash
git clone https://github.com/Huzaifah-Arshad/pcb-defect-classifier.git
cd pcb-defect-classifier
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt

streamlit run app.py
```

### Reproduce training

```bash
pip install kaggle
kaggle datasets download -d akhatova/pcb-defects -p data/raw --unzip

python src/prepare_data.py
python src/train.py
python src/evaluate.py
```

## Limitations and next steps

- Works on cropped defect regions, not full boards. A detector (e.g. YOLO) could locate defects first, then this classifier labels them.
- The dataset contains synthetic defects on a small number of board designs, so real-world performance would need validation on new boards.
- Possible extensions: ONNX export for edge deployment, quantization, testing on real factory images.

## License

MIT
