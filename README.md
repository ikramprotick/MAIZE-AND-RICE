# LeafBiGate-Net

**Rice and maize leaf disease recognition with MobileNetV3-Large, MaxViT-Tiny and adaptive feature fusion**

[Open the rice notebook](./rice-compact.ipynb) · [Open the maize notebook](./maize-compact.ipynb) · [Run on Kaggle](#run-on-kaggle) · [Results](#results) · [Reproducibility notes](#reproducibility-notes)

LeafBiGate-Net classifies a leaf photograph using two views of the same image. A convolutional branch extracts local patterns such as lesions and discoloration. A transformer branch captures relationships across the leaf. The branches exchange information through cross-attention, then a learned gate weights their features before classification.

The notebooks train **two separate models**, one for each crop. The saved runs correctly classified **193 of 196 rice images** and **405 of 417 maize images**. The main challenge in the maize test set was gray leaf spot, which accounted for 8 of the 12 errors.

| Notebook | Model class in code | Classes | Test accuracy | Macro F1 |
|---|---|---:|---:|---:|
| [rice-compact.ipynb](./rice-compact.ipynb) | `RiceMobileMaxViT` | 6 | 98.47% | 0.98592 |
| [maize-compact.ipynb](./maize-compact.ipynb) | `MaizeMobileMaxViT` | 4 | 97.12% | 0.96205 |

The compact notebooks include code, saved metrics and figures. You can inspect the results without training. Large embedded figures use JPEG compression. The model checkpoints and exported tables are generated when the notebooks run.

## Run on Kaggle

> [!IMPORTANT]
> Use a fresh Kaggle session for each crop. Both notebooks recreate shared folders under `/kaggle/working`, including `train2`, `ptrain` and `train_augmented1`. Save the first run's outputs before starting the other crop.

1. Download the notebook for your crop and import it into Kaggle. Select a GPU accelerator. The recorded runs used a **Tesla T4**.
2. Enable Internet access for KaggleHub and the pretrained torchvision weights unless the data and weights are already available. The exported notebook metadata has GPU and Internet disabled.
3. Run the first cell. Compare the returned dataset path with the paths below. If the mount differs, update the input paths in the preparation cells. Those cells use explicit paths.
4. Run the cells in order through the main experiment. Check the class names and split counts before training. For the analysis sections, keep the same Python session so the trained model and data loaders remain available.
5. Save the Kaggle version with outputs. Download the results folder, checkpoints and CSVs before ending the session.

### Data sources

| Crop | Kaggle dataset | Expected directories below the dataset root |
|---|---|---|
| Rice | [Rice Leafs Disease Dataset](https://www.kaggle.com/datasets/dedeikhsandwisaputra/rice-leafs-disease-dataset) | `RiceLeafsDisease/train` and `RiceLeafsDisease/validation` |
| Maize | [Corn or Maize Leaf Disease Dataset](https://www.kaggle.com/datasets/sahityamamillapalli/corn-or-maize-leaf-disease-dataset) | `data` |

The expected root is `/kaggle/input/datasets/<owner>/<dataset-slug>/`. Rice preparation merges the source training and validation folders before deduplication and creates a new split. Comparisons with studies using the original split need to account for this difference.

### Environment

Use a compatible PyTorch and torchvision pair with `maxvit_t` and `mobilenet_v3_large`. To check the two model imports in a notebook cell, run

```python
import torch
import torchvision
from torchvision.models import mobilenet_v3_large, maxvit_t

print(torch.__version__, torchvision.__version__)
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
```

Kaggle typically provides the numerical and imaging packages. For a fresh Jupyter environment with PyTorch and torchvision already installed, install the remaining dependencies as needed.

```python
%pip install kagglehub numpy pandas scipy scikit-learn matplotlib Pillow opencv-python-headless psutil umap-learn
```

UMAP is optional. Outside Kaggle, replace both the input and working paths throughout the notebook. The notebooks do not pin exact package versions.

### Cell guide

Positions count from 1 and include Markdown cells. Use the main experiment row as the stopping point for a single training and evaluation run.

| Stage | Rice | Maize |
|---|---:|---:|
| Download, inspect and prepare source folders | 1–3 | 1–2 |
| Audit duplicates and verify retained images | 4–5 | 3–4 |
| Split, preprocess and augment training images | 6–8 | 5–7 |
| **Train, select checkpoint and evaluate** | **9** | **8** |
| Inspect errors, embeddings, fusion gates and uncertainty | 10–11 | 9–10 |
| Explain predictions with Integrated Gradients and RISE | 12 | 11 |
| Evaluate simulated image corruptions | 13 | 12 |
| Repeat training with three seeds | 15 | 13 |
| Run stratified three-fold cross-validation | 16 | 14 |

The last two stages each train three additional models. A complete run therefore trains seven models per crop. Rice cell 14 is a Markdown heading.

## Data preparation

| Crop | Original | Removed | Retained | Train | Validation | Test | Training loader after augmentation |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rice | 2,628 | 668 | 1,960 | 1,568 | 196 | 196 | 4,704 |
| Maize | 4,188 | 15 | 4,173 | 3,338 | 418 | 417 | 10,012 |

1. **Duplicate audit.** The notebooks record SHA-256 hashes and compare perceptual hashes against group representatives using a Hamming distance threshold of 4. They retain one representative from each single-label group and exclude every image in groups with conflicting labels. This excluded 142 rice and 6 maize images for label conflicts.
2. **Stratified split.** Retained images are split approximately 80% / 10% / 10% for training, validation and testing with seed 42.
3. **Preprocessing.** Images are resized to 224 × 224, denoised with non-local means and enhanced with CLAHE on the lightness channel in LAB color space.
4. **Training augmentation.** The augmentation cell writes the original and two transformed versions. Operations include flips, rotations up to 20° in either direction, and brightness, contrast and color adjustments. Validation and test images do not receive this augmentation.

<details>
<summary>Class labels and test counts</summary>

| ID | Rice class | Test images | Maize class | Test images |
|---:|---|---:|---|---:|
| 0 | `bacterial_leaf_blight` | 35 | `Blight` | 114 |
| 1 | `brown_spot` | 35 | `Common_Rust` | 130 |
| 2 | `healthy` | 36 | `Gray_Leaf_Spot` | 57 |
| 3 | `leaf_blast` | 36 | `Healthy` | 116 |
| 4 | `leaf_scald` | 23 | — | — |
| 5 | `narrow_brown_spot` | 31 | — | — |

The same integer can mean different classes across crops. Use the matching crop's class mapping when interpreting predictions.

</details>

## Model architecture

```mermaid
flowchart TD
    I["RGB leaf image"] --> C["MobileNetV3-Large"]
    I --> T["MaxViT-Tiny"]
    C --> P["CNN tokens"]
    T --> Q["Transformer tokens"]
    P --> A["Update CNN tokens"]
    Q --> A
    A --> B["Update transformer tokens"]
    Q --> B
    A --> U["Mean pool CNN tokens"]
    B --> V["Mean pool transformer tokens"]
    U --> G["Adaptive gated fusion"]
    V --> G
    G --> H["Layer normalization and classifier"]
    H --> O["6 rice or 4 maize logits"]
```

Both encoders start from pretrained torchvision weights. Their features are projected into 256-dimensional tokens with learned positional embeddings. The order of the two attention operations matters. CNN queries attend to transformer tokens first. Transformer queries then attend to the **updated** CNN tokens.

After token pooling, the fusion network takes the concatenated branch vectors and predicts a sigmoid gate for each feature dimension.

```python
gate = self.fusion_gate(torch.cat([cnn_vector, maxvit_vector], dim=1))
fused = gate * cnn_vector + (1.0 - gate) * maxvit_vector
```

A gate value close to one gives more weight to the CNN feature at that dimension. Gate values describe how the model mixes features and do not establish which branch caused a prediction.

### Main training configuration

| Setting | Value |
|---|---|
| Seed, batch size, maximum epochs | 42, 8, 25 |
| Attention | 8 heads, 256-dimensional embeddings |
| Optimizer | AdamW with weight decay 0.0001 |
| Initial learning rates | 0.00001 for pretrained layers, 0.0001 for new layers |
| Loss | Class-weighted cross-entropy with 0.05 label smoothing |
| Schedule and stopping | ReduceLROnPlateau, early stopping after 5 epochs without sufficient validation-loss improvement |
| Checkpoint selection | Lowest qualifying validation loss, epoch 10 in both saved main runs |
| Uncertainty | 40 Monte Carlo dropout passes |
| Confidence intervals | 1,000 stratified bootstrap resamples |

## Results

All values below come from the notebooks' saved outputs. The primary test results use the checkpoint selected on validation loss. ROC-AUC and average precision are macro one-vs-rest scores.

| Test metric | Rice | Maize |
|---|---:|---:|
| Accuracy | 98.47% | 97.12% |
| Balanced accuracy | 98.60% | 95.64% |
| Macro precision | 0.98598 | 0.96933 |
| Macro recall | 0.98598 | 0.95641 |
| Macro F1 | 0.98592 | 0.96205 |
| Macro ROC-AUC | 0.99982 | 0.98448 |
| Macro average precision | 0.99924 | 0.97803 |
| Matthews correlation coefficient | 0.98159 | 0.96082 |
| Cohen's kappa | 0.98156 | 0.96058 |
| Expected calibration error | 0.05184 | 0.02627 |
| Accuracy, bootstrap 95% interval | 96.43–100.00% | 95.68–98.56% |

**Where the models made mistakes.** Rice errors involved two leaf blast images and one brown spot image. The maize model recognized 49 of 57 gray leaf spot images, giving 85.96% recall. It recognized all 116 healthy maize images. The class breakdown helps explain why maize balanced accuracy was lower than overall accuracy.

### Repeated training and cross-validation

| Protocol | Rice accuracy | Maize accuracy | Rice macro F1 | Maize macro F1 |
|---|---:|---:|---:|---:|
| Three training seeds | 98.47% ± 0.51 pp | 97.20% ± 0.37 pp | 0.9858 ± 0.0047 | 0.9651 ± 0.0066 |
| Three stratified folds | 94.39% ± 0.89 pp | 94.64% ± 0.52 pp | 0.9465 ± 0.0079 | 0.9324 ± 0.0056 |

Values are means ± standard deviations. Accuracy deviations are in percentage points (pp).

- **Seed trials** use seeds 42, 123 and 2026 on the same split. They measure variation across training runs on the same test images.
- **Cross-validation** uses only the non-augmented training pool in `ptrain`. Within each fold, 10% of the development subset is reserved for early stopping. The held-out fold is used for evaluation. Training size and augmentation differ from the main experiment, so the two rows answer different questions.

### Robustness under simulated image corruption

Each notebook evaluates four perturbations at three severity levels. The table shows accuracy at the highest tested severity.

| Condition | Rice | Maize |
|---|---:|---:|
| Clean images | 98.47% | 97.12% |
| Low illumination | 97.96% | 96.64% |
| Gaussian blur | 90.31% | 90.65% |
| Gaussian noise | 62.76% | 59.23% |
| Partial occlusion | 90.31% | 94.72% |

**Gaussian noise produced the largest drop** in both experiments, reducing accuracy by 35.71 percentage points for rice and 37.89 for maize. These controlled perturbations do not establish performance on new farms, camera systems or growing seasons.

### Explanations and uncertainty

- **Integrated Gradients** examines the two branches and their combined attribution using 64 integration steps. Review the saved completeness warnings before interpreting individual maps.
- **Contrastive RISE** uses 1,024 masks to explain the predicted class. The notebooks visualize three examples per class, covering 18 rice and 12 maize images. These examples support qualitative inspection rather than a dataset-wide localization score.
- **Feature separation** compares 256-dimensional representations with cosine silhouette, Davies–Bouldin, Calinski–Harabasz and the inter/intra-class distance ratio. The saved runs use a reinitialized baseline. t-SNE and UMAP provide visual context.
- **Uncertainty** includes predictive entropy, mutual information, calibration plots and risk–coverage curves. Inspect high-confidence errors alongside correct predictions.

### Computational profile

| Saved measurement | Rice | Maize |
|---|---:|---:|
| Trainable parameters | 34,870,910 | 34,870,652 |
| Estimated GFLOPs per image | 16.14 | 16.14 |
| Mean inference time per image | 8.52 ms | 8.59 ms |

The saved measurements reflect the notebook workload on a Tesla T4. They are not single-request latency guarantees for an application.

## Finding the outputs

The main runs write to `/kaggle/working/RiceMobileMaxViT_Results/` and `/kaggle/working/MaizeMobileMaxViT_Results/`.

| To inspect | Open |
|---|---|
| Selected checkpoint and exported weights | `*_best.pth`, `*_final_weights.pth` |
| Learning curves and run settings | `training_history.csv`, `final_experiment_summary.csv` |
| Held-out predictions | `test_predictions.csv`, `test_metrics.csv`, `per_class_metrics.csv` |
| Error patterns | `confusion_matrix.png`, `normalized_confusion_matrix.png` |
| Intervals and uncertainty | `bootstrap_95CI.csv`, `calibration_bins.csv`, `mc_sample_uncertainty.csv` |
| Compute estimates | `computational_efficiency.csv`, `parameter_summary.csv` |

Additional analyses write to folders ending in `_PostHoc`, `_Feature_Separation`, `_Advanced_XAI`, `_Robustness`, `_Repeated_Trials` and `_3Fold_CV`.

## Reproducibility notes

- **Maize training count.** The augmentation log reports 10,014 images, while the main and repeated-training loaders report 10,012. The difference is in the Blight class. The table uses the loader count. Check the files written to `train_augmented1/Blight` before comparing a new run.
- **Rice augmentation.** The saved rice augmentation cell has no recorded execution count. Run it before the main experiment and verify that the loader finds 4,704 training images.
- **Normalization.** Preprocessing writes training-set RGB statistics to `Rice_normalization.json` or `maize_normalization.json`. The printed `papaya_normalization.json` path is stale. The main model transform uses ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
- **Names in the notebooks.** The rice heading `5SEED` precedes a three-seed experiment. Both notebooks write post-hoc plots to `RiceMobileMaxViT_PostHoc`, including the maize notebook. Keep the two runs in separate workspaces.
- **Scope.** The notebooks evaluate image-level splits within each dataset. Perceptual matching may miss related images. Independent plant-, location- or season-level generalization requires separate evidence.
