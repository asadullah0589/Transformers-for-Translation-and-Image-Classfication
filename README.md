# English–Urdu Translation and CIFAR-10 Classification

This project contains two machine-learning experiments and interactive Streamlit demos.

### English-to-Urdu translation

The translation system learns from aligned English and Urdu text in the Quran and Bible datasets. The notebook cleans the parallel sentence pairs, tokenizes both languages with a shared SentencePiece BPE tokenizer, and trains an encoder-decoder Transformer. The configured Transformer uses a 128-dimensional representation, 3 encoder/decoder layers, 4 attention heads, and a 6,000-piece vocabulary. An attention-based LSTM is also trained as a baseline for comparison.

### CIFAR-10 image classification

The image-classification experiment trains a Vision Transformer (ViT) from scratch to classify CIFAR-10 images. It divides each 32×32 image into 4×4-pixel patches, forming an 8×8 patch grid, and processes them with Transformer encoder blocks. Its results are compared with a patch-based CNN/MLP and a ResNet-18 transfer-learning model. The Streamlit demo can display predictions and compare accuracy and inference time across all three models.

The experiments and training pipelines are in [`Trans_Complete.ipynb`](Trans_Complete.ipynb). The Streamlit apps load saved model artifacts for interactive inference; they do not train models.

## Project layout

```text
.
├── Trans_Complete.ipynb       # Training, evaluation, plots, and comparisons
├── streamlit_app.py           # Streamlit entry point and English→Urdu UI
├── streamlit_cifar.py         # CIFAR-10 classification UI
├── requirements.txt           # Python package dependencies
├── .streamlit/                # Streamlit configuration
├── bible/                     # Bible source text and parallel split files
├── quran/                     # Quran source text and parallel split files
├── tokenizer/                 # Shared SentencePiece tokenizer artifacts
├── checkpoints/               # Transformer training checkpoints
├── results/plots/             # Translation training and attention plots
├── results_lstm/              # LSTM baseline checkpoint and outputs
├── results_compare/           # Transformer/LSTM comparison results
├── data_cifar10/              # Downloaded CIFAR-10 archive and extracted data
└── q2_outputs/                # CIFAR model weights, metrics, histories, and plots
```

Paths in the notebook and apps are relative to the project root. Run commands from this directory.

### What the folders contain

| Folder | Contents and purpose |
|---|---|
| `.streamlit/` | `config.toml` for Streamlit settings. |
| `bible/` | Bible English/Urdu source files and aligned `train`, `dev`, and `test` split files. The notebook loader reads the split files. |
| `quran/` | Quran English/Urdu source files and aligned `train`, `dev`, and `test` split files. The notebook loader reads the split files. |
| `tokenizer/` | The combined text corpus used to train the tokenizer, plus `joint_spm.model` and `joint_spm.vocab`. The model is shared by the translation Transformer and LSTM. |
| `checkpoints/` | Transformer training state: the best model, the latest resumable checkpoint, and periodic epoch checkpoints. |
| `results/plots/` | Translation training/loss curves and saved attention visualizations. |
| `results_lstm/` | The trained LSTM checkpoint; the notebook can also write loss, metrics, and prediction outputs here. |
| `results_compare/` | Transformer-versus-LSTM metric summaries, predictions, sample translations, and charts. |
| `data_cifar10/` | The CIFAR-10 download and extracted batch files used by the notebook. |
| `q2_outputs/` | CIFAR-10 results. Its `vit/`, `hybrid_cnn_mlp/`, and `resnet_transfer/` subfolders contain each model's best weights, metrics JSON, training history, and confusion-matrix plot; comparison charts and tables are saved at the top level. |

## Requirements and setup

Use a Python 3 version supported by the installed PyTorch and torchvision releases. Create and activate a virtual environment in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`torch` and `torchvision` must be compatible with each other. If you need CUDA acceleration, install the PyTorch build that matches your CUDA setup using the official PyTorch installation instructions.

To open and run the notebook, use VS Code's Jupyter support or install Jupyter separately:

```powershell
python -m pip install jupyter
jupyter notebook
```

## Run the Streamlit app

Start the app from the project root:

```powershell
streamlit run streamlit_app.py
```

The navigation buttons switch between the translation and classification interfaces. The translation entry point invokes `streamlit_cifar.py` directly for the classification view; a separate `pages/` wrapper is not required.

### Translation interface

The English-to-Urdu app:

- Loads `tokenizer/joint_spm.model`.
- Loads the Transformer weights from `checkpoints/best_model.pt`.
- Selects CUDA when available and otherwise uses CPU.
- Cleans and tokenizes the entered English sentence, then generates Urdu using beam search.
- Keeps chat history in Streamlit session state; it is not saved as a persistent chat-history file.

### Classification interface

The CIFAR-10 app loads these trained weights:

```text
q2_outputs/vit/vit_best.pt
q2_outputs/hybrid_cnn_mlp/hybridcnnmlp_best.pt
q2_outputs/resnet_transfer/resnettl_best.pt
```

It provides single-image predictions from all three models, visualizations of correct and incorrect predictions on a sample, and a model accuracy/inference-time comparison. If CIFAR-10 is not already present, `torchvision` downloads it under `data_cifar10/` when needed. The trained model-weight files must already exist; the app does not train or download them.

## Notebook workflow

Run notebook cells in order. The notebook reuses names such as `Config` and `evaluate_model` in later sections, so running cells out of order may replace earlier definitions.

### English-to-Urdu translation

The translation section:

1. Reads aligned `train`, `dev`, and `test` English/Urdu files from both `bible/` and `quran/`.
2. Cleans the sentence pairs and builds a shared SentencePiece tokenizer.
3. Encodes sentences and creates PyTorch datasets and data loaders.
4. Defines and trains a Transformer encoder-decoder, with cross-validation code and checkpoint/resume support.
5. Evaluates translations and creates training, attention, and comparison outputs.
6. Trains an LSTM encoder-decoder baseline and compares it with the Transformer.

Expected input files:

```text
bible/train.en     bible/train.ur
bible/dev.en       bible/dev.ur
bible/test.en      bible/test.ur
quran/train.en     quran/train.ur
quran/dev.en       quran/dev.ur
quran/test.en      quran/test.ur
```

Main translation outputs:

| Location | Contents |
|---|---|
| `tokenizer/` | `corpus.txt`, `joint_spm.model`, and `joint_spm.vocab` |
| `checkpoints/` | `best_model.pt`, `latest.pt`, and periodic epoch checkpoints |
| `results/plots/` | Training/loss plots and attention visualizations |
| `results_lstm/` | LSTM weights, loss history, metrics, and test predictions |
| `results_compare/` | Transformer/LSTM metrics, predictions, sample comparisons, and plots |

### CIFAR-10 classification

The CIFAR-10 section downloads/loads the dataset with `torchvision`, applies augmentation and normalization, and trains:

- A Vision Transformer (ViT)
- A patch-based hybrid CNN/MLP
- A ResNet-18 transfer-learning model

Model weights, metrics, histories, confusion matrices, and comparison plots are written under `q2_outputs/`, with model-specific subfolders:

```text
q2_outputs/vit/
q2_outputs/hybrid_cnn_mlp/
q2_outputs/resnet_transfer/
```

## Important notes

- The Streamlit apps require the tokenizer and trained model files listed above. If those artifacts are not included in a checkout, generate or obtain them before launching the app.
- The notebook can download CIFAR-10, but the Quran/Bible split files must be available locally at the paths shown above.
- The `.gitignore` excludes local caches, downloaded CIFAR-10 data, the generated tokenizer corpus, and local secret files. Check its current contents before deciding which generated artifacts or datasets to commit.
