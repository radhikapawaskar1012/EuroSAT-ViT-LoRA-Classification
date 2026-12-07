# EuroSAT: Label-Efficient Land-Use Classification Using ViT and LoRA

**Author:** Radhika Gajanan Pawaskar | **Group:** 6 | **Course:** CSCE 5218 – Deep Learning

## Overview
This project compares four pretrained image classification approaches on EuroSAT under different labeled-data budgets: ResNet-18 (frozen backbone, trainable head), ViT head-only, ViT with LoRA rank 4, and ViT with LoRA rank 8. The transformer checkpoint is `facebook/deit-tiny-patch16-224`, loaded using `ViTForImageClassification`.

## Dataset and preprocessing
EuroSAT RGB contains 27,000 satellite images in 10 classes. The notebook automatically downloads it using `torchvision.datasets.EuroSAT(root="./data", download=True)`. No manual download is required. Dataset information: https://github.com/phelber/EuroSAT.
A stratified subset of 10,000 images is selected with seed 42, then split into 7,000 training, 1,500 validation and 1,500 test images. Images are resized to 224 × 224 and normalized using ImageNet statistics. Training additionally uses random horizontal flipping and rotation by up to 10 degrees.

## How to run
1. Open `EuroSat_deep_Learning.ipynb` in this repository and click Open in Colab.
2. Select Runtime > Change runtime type > GPU (T4 if available).
3. Run the installation cells first, including the torchao removal used in the original environment. The notebook installs its dependencies and prints core package versions. See `requirements.txt` for the dependency list and recorded versions.
4. Run the remaining cells in order. Internet access is required to download the dataset and pretrained weights. Restart the runtime if package installation requires it.
5. The experiment loop trains and evaluates all 16 model/fraction combinations. Results and plots are saved in `./eurosat_results/`. Download this folder's outputs before the Colab session ends if needed.

## Experiment configuration
| Setting | Value |
|---|---|
| Seed | 42 |
| Batch size | 8 |
| Epochs | 5 |
| Learning rate | 0.0001 |
| Optimizer | AdamW |
| Loss | CrossEntropyLoss |
| Training fractions | 10%, 25%, 50%, 100% (700, 1750, 3500, 7000 images) |
| LoRA ranks | 4, 8 |
| LoRA alpha | 2 × rank |
| LoRA dropout | 0.1 |
| LoRA targets | q_proj, v_proj; classifier trainable |
| Original GPU | NVIDIA Tesla T4 |

The configuration and model builders are defined directly in the notebook. The best validation-accuracy weights are restored before test evaluation.

## Evaluation and inference
The `evaluate_model` function performs batch inference on held-out test images using `model.eval()`, `torch.no_grad()` and argmax predictions. It computes accuracy, macro precision, macro recall, macro F1, confusion matrices and misclassified examples. Training time and trainable/total parameter counts are recorded. Models are deleted after each experiment; trained checkpoints are not saved, so inference with trained weights requires training again.

## Results
The recorded notebook outputs show 96.8% test accuracy for LoRA rank 4 with the full training subset, the highest accuracy among the 16 runs. LoRA rank 8 reaches 96.2% at the full fraction and 88.0% at the 10% fraction.

Outputs include `experiment_results.csv`, `final_results.csv`, full-fraction confusion matrices, accuracy and macro-F1 plots, training-time and trainable-parameter comparisons, and a misclassified-image visualization for the final experiment.

## Limitations
The random stratified split does not guarantee geographic separation. Results may be influenced by geographic overlap. Future work should use geographically disjoint splits and multiple random seeds. Exact reproducibility can also depend on hardware and package versions.

Large datasets and model checkpoints are not included in this repository.
