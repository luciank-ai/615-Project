# Interactive Hidden Markov Models for NLP (POS & NER)

An interactive, high-performance web application built with **Streamlit**, **NumPy**, and **Plotly** demonstrating the mathematical foundations of **Hidden Markov Models (HMMs)** in Natural Language Processing.

---

## 🌟 Key Features

1. **Dual Sequence Tagging Modalities**:
   - **Part-of-Speech (POS) Tagging**: 12-tag Universal POS tagset (`NOUN`, `VERB`, `ADJ`, `ADV`, `PRON`, `DET`, `ADP`, `NUM`, `CONJ`, `PRT`, `.`, `X`).
   - **Named Entity Recognition (NER)**: 9-state CoNLL BIO scheme (`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`, `B-MISC`, `I-MISC`).

2. **Rigorous Dynamic Programming Exposure**:
   - **Viterbi Trellis**: Interactive Plotly heatmap displaying the optimal state sequence path $Q^*$ that maximizes $\max_Q P(O, Q \mid \lambda)$, complete with hover tooltips displaying cell calculations and backpointers.
   - **Forward & Backward Trellises**: Computes observation log-likelihood $\log P(O \mid \lambda) = \text{logsumexp}_s(\alpha_T(s))$.
   - **Posterior State Confidence ($\gamma_t(s)$)**: Visualizes per-token posterior probability distributions $P(q_t = s \mid O, \lambda)$.
   - **Viterbi vs. Marginal Comparison**: Direct comparison showing where the global Viterbi trajectory matches or diverges from local posterior argmax decoding.
   - **Step-by-Step Scrubber**: Interactive slider allowing users to step through time $t$, displaying candidate state scores and backpointer decisions.

3. **Curated Ambiguity Benchmarks**:
   - Syntactic Context Disambiguation (`flies`): *"Time flies swiftly ; the flies love a banana ."*
   - Verb vs. Preposition Polysemy (`like`): *"I like to watch the flies fly like an arrow ."*
   - Triple Polysemy (`watch`): *"We watch the guards watch the old watch ."*
   - Contractions & OOV Morphology: *"She doesn't want to buy shiny headphones quickly ."*
   - Model Limitation (Garden-Path Syntax): *"The old man the boat ."*
   - NER Polysemy & Case Sensitivity: *"The Washington Post reported that Satya Nadella spoke in Washington ."* and *"Barack Obama visited London and ate an apple in New York yesterday ."*

4. **Dynamic Model Training & Adaptation**:
   - **Unsupervised Baum-Welch (EM)**: Re-estimates transition and emission parameters from unannotated text using Forward-Backward expectations, displaying log-likelihood convergence.
   - **Supervised Tag Correction**: Allows users to edit predicted tags in the UI and immediately fold the feedback into the model's empirical counts.
   - **Safe State Preservation**: Models adapt in-memory with one-click factory reset and JSON export.

5. **Numerical Stability & OOV Robustness**:
   - Computations performed in log-space with numerically stable `logsumexp` to eliminate arithmetic underflow.
   - Morphologically conditioned smoothing for unseen words (`<UNK>`) using capitalization, punctuation, digits, and grammatical suffixes.

---

## 📁 Project Structure

```
615-Project/
├── app.py                # Streamlit interactive application & Plotly visualizations
├── hmm_engine.py         # Pure mathematical engine (Viterbi, Forward, Backward, Gamma, Baum-Welch)
├── data_manager.py       # Tokenizer, morphological OOV heuristics, and model I/O
├── train_models.py       # Standalone training script using NLTK Penn Treebank
├── models/
│   ├── pos_model.json    # Pre-trained Universal POS HMM parameters
│   └── ner_model.json    # Pre-trained CoNLL BIO NER HMM parameters
├── tests/
│   └── test_hmm.py       # Mathematical invariant test suite (pytest)
├── docs/
│   ├── DESIGN_DOCUMENT.md                  # Comprehensive technical specification
│   ├── HMM design doc.pdf                  # Formatted design document PDF
│   ├── hmm_nlp_app_design_document.pdf     # Exported PDF design documentation
│   └── hmm_nlp_app_design_document.html    # HTML design specification
├── run_app.bat           # Windows batch launcher (uses project .venv)
├── run_app.ps1           # PowerShell launcher (uses project .venv)
├── requirements.txt      # Dependency specification
├── .gitignore            # Git ignore specification
└── README.md             # Documentation
```

---

## 🚀 Quick Start

### 1. Launch via Quick Launchers (Windows)
Double-click `run_app.bat` or run in PowerShell:
```powershell
.\run_app.ps1
```

### 2. Manual Launch
```bash
python -m streamlit run app.py
```
The application will launch in your browser at `http://localhost:8501`.

### 3. Run the Verification Tests
```bash
python -m pytest tests -v
```
