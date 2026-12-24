# 🎹 NEUROSONIC AI
### Engineering Original Music Through Deep Learning

**NEUROSONIC AI** is a deep learning-powered music generation system designed to compose original piano music using neural networks. Built with **PyTorch** and the **MAESTRO v3.0.0 dataset**, the project explores sequence modeling, symbolic music representation, model training, and generative AI to transform musical patterns into expressive compositions.

Rather than relying on predefined musical templates, NEUROSONIC AI learns patterns from real piano performances and uses them to generate new musical continuations.

---

## ✨ Project Highlights

- **Deep Learning Music Generation** — Neural networks trained to learn musical structures and generate original piano compositions.
- **Custom LSTM Architecture** — A 3-layer, 23.8M-parameter model trained on symbolic piano sequences.
- **Custom Transformer Architecture** — An 8-layer, 25.4M-parameter decoder with rotary position embeddings and KV-cached generation, trained on the same data for a like-for-like comparison.
- **REMI Tokenization** — Musical events represented using a structured vocabulary of 347 tokens.
- **Rigorous Data Engineering** — Composition-disjoint dataset splitting with zero train/validation/test leakage.
- **Music Evaluation Framework** — Quantitative evaluation of musical patterns, diversity, repetition, and training-data similarity.
- **MIDI & WAV Generation** — Generate, process, and render AI-composed music.
- **Full-Stack AI Application** — FastAPI backend integrated with a React and TypeScript studio interface.
- **Model Training Infrastructure** — Mixed-precision training, checkpoint recovery, learning-rate scheduling, and early stopping.

## 🧠 Model & Training Results

**Models: LSTM and Transformer | Dataset: MAESTRO v3.0.0**

Both models are trained on the same data, split, tokenizer and token budget, and evaluated on the same 48 validation prompts, so the results compare like for like.

| Evaluation Metric | LSTM | Transformer | Real Music |
|---|---:|---:|---:|
| Model Parameters | 23.8 Million | 25.4 Million | — |
| Validation Loss | 2.289 | **2.173** | — |
| Validation Perplexity | 9.87 | **8.79** | — |
| Next-Token Accuracy | 31.5% | **34.8%** | — |
| Musical Note Statistics Overlap | 0.88–0.94 | 0.80–0.94 | — |
| 4-Note Pattern Repetition | 0.028 | **0.092** | 0.086 |
| Median Note Duration | **0.45 s** | 0.33 s | 0.43 s |
| Training-Set Copying | 1.2% | 1.7% | 1.0% |
| Training Time | ~29 min | ~40 min | — |

**What changed with the Transformer:** it predicts the music better, and its repetition of musical patterns now matches real playing, where the LSTM repeated itself about 3× less. Its rhythm is less faithful, with shorter, denser notes, and it copies slightly more from the training set. It also overfits sooner, so the best checkpoint came at epoch 7.

*These metrics evaluate statistical and generative behavior, not subjective musical quality. Listening-based evaluation remains important.*

For detailed experimental results, methodology, and limitations, see [`docs/PROGRESS.md`](docs/PROGRESS.md).

## 🏗️ System Architecture

NEUROSONIC AI follows an end-to-end generative AI pipeline:

**Dataset → Preprocessing → Tokenization → Model Training → Evaluation → Music Generation → Audio Rendering**

### Core Components

| Component | Technology | Purpose |
|---|---|---|
| Deep Learning | PyTorch | Neural network development and training |
| Dataset | MAESTRO v3.0.0 | Professional piano performance data |
| Representation | REMI | Symbolic music tokenization |
| Models | LSTM, Transformer | Sequential music generation |
| Backend | FastAPI | Model and generation API |
| Frontend | React + TypeScript | Interactive music studio |
| Audio | MIDI / WAV / FluidSynth | Music export and rendering |
| Evaluation | Custom metrics | Generative performance analysis |

## 🎼 Interactive Music Studio

The project includes a dedicated web-based interface for interacting with the music generation system.

- **Dashboard:** Overview of models, generation activity, and training metrics.
- **Generation Studio:** Generate compositions with configurable sampling parameters.
- **Piano Roll:** Visualize generated MIDI sequences.
- **Audio Player:** Listen to generated compositions and inspect waveforms.
- **Generation History:** Access previously generated compositions.
- **Model Management:** Monitor and manage available models.

## 🚀 Getting Started

### Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Node.js and npm
- NVIDIA CUDA-compatible PyTorch environment
- MAESTRO v3.0.0 dataset

### 1. Clone the Repository

```bash
git clone https://github.com/maple-rider-dev/CodeAlpha_LSTMelody-Neurosonic-AI.git
cd CodeAlpha_LSTMelody-Neurosonic-AI
```

### 2. Set Up the Python Environment

```powershell
uv python install 3.12
uv venv --python 3.12 .venv

uv pip install --python .venv\Scripts\python.exe -e ".[data,track,api,dev]"
```

### 3. Verify the Environment

```powershell
.venv\Scripts\python.exe scripts\gpu_smoke_test.py
.venv\Scripts\python.exe -m pytest
```

### 4. Prepare the Dataset

Place the MAESTRO v3.0.0 dataset inside the project root as `maestro-v3.0.0/`.

Run the dataset inventory:

```powershell
.venv\Scripts\python.exe scripts\inventory_maestro.py
```

Preprocess and tokenize the dataset:

```powershell
.venv\Scripts\python.exe scripts\preprocess_maestro.py
```

### 5. Train a Model

```powershell
# LSTM baseline
.venv\Scripts\python.exe scripts\train.py --config configs\lstm_baseline.yaml

# Transformer
.venv\Scripts\python.exe scripts\train.py --config configs\transformer_baseline.yaml
```

### 6. Evaluate the Model

```powershell
.venv\Scripts\python.exe scripts\evaluate.py --run runs\<run-id>
```

### 7. Launch the Application

Start the backend:

```powershell
.venv\Scripts\python.exe scripts\serve.py
```

Launch the frontend in a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the application at:

`http://localhost:5173`

For complete setup instructions, refer to [`docs/SETUP.md`](docs/SETUP.md).

## 📈 Development Roadmap

| Milestone | Description | Status |
|---|---|---|
| M0 | Project Foundation | ✅ Completed |
| M1 | Dataset Engineering & Preprocessing | ✅ Completed |
| M2 | LSTM Architecture & Training Pipeline | ✅ Completed |
| M3 | Evaluation & Music Generation | ✅ Completed |
| M4 | FastAPI Backend | ✅ Completed |
| M5 | React Music Studio | ✅ Completed |
| M6 | Transformer Architecture | ✅ Completed |
| M7 | Additional Datasets & Conditional Generation | 🔄 Next |
| M8 | Multitrack Generation, CI & Documentation | 📌 Planned |

**Next Research Direction:** The Transformer brought musical repetition in line with real playing, but it overfits after 7 epochs and its rhythm is less faithful than the LSTM's. The next steps are regularisation and data, such as transposition augmentation and additional datasets, rather than a larger model.

## 🔬 Research & Engineering Focus

NEUROSONIC AI explores several important areas of modern AI engineering:

- Sequential deep learning and generative modeling.
- Symbolic music representation and tokenization.
- Dataset quality, leakage prevention, and reproducibility.
- Model optimization and mixed-precision training.
- Quantitative evaluation of generative systems.
- End-to-end deployment of machine learning models.
- Integration of AI models into interactive software products.

## 📂 Project Documentation

- [`docs/PROGRESS.md`](docs/PROGRESS.md) — Development milestones, experimental results, and evaluation details.
- [`docs/SETUP.md`](docs/SETUP.md) — Environment configuration and installation instructions.
- [`configs/`](configs/) — Model training configurations.
- [`manifests/`](manifests/) — Dataset split manifests.

## ⚖️ Dataset & Licensing

**Source Dataset:** [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro)

The MAESTRO dataset is distributed under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** license.

Dataset files are not included in this repository. Trained model checkpoints are also not published.

The source code is licensed under the **MIT License**. Dataset and model artifacts remain subject to their respective licensing terms.

## 👨‍💻 Author

**maple-rider-dev**

Building at the intersection of Deep Learning, Generative AI, and Software Engineering.

[GitHub Profile](https://github.com/maple-rider-dev)

---

<p align="center">

**NEUROSONIC AI**

*Where Neural Networks Meet Musical Creativity.*

</p>
