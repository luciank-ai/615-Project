# Comprehensive Design Document: Interactive HMM for NLP (POS & NER)

## 1. Executive Summary
This document specifies the architecture, mathematical formulations, user interface design, and testing methodology for an interactive educational and analytical web application demonstrating **Hidden Markov Models (HMMs)** in Natural Language Processing. The application highlights two foundational sequence tagging tasks:
1. **Part-of-Speech (POS) Tagging** (using the 12-tag Universal POS tagset).
2. **Named Entity Recognition (NER)** (using the 9-state CoNLL BIO entity scheme).

The system exposes the internal dynamic programming mechanics of the **Viterbi Algorithm** (global joint decoding), the **Forward-Backward Algorithms** (marginal likelihood and posterior state confidence), and **Baum-Welch Expectation-Maximization (EM)** parameter re-estimation on user text.

---

## 2. System Architecture & Modularity

The project is structured into four decoupled Python modules with zero circular dependencies:

```
├── app.py                   # Streamlit interactive UI, tabs, Plotly charts, and session state
├── hmm_engine.py             # Pure mathematical HMM engine (Viterbi, Forward, Backward, Baum-Welch)
├── data_manager.py           # Tokenization, OOV morphological rules, JSON serialization
├── train_models.py           # Standalone corpus training pipeline (NLTK Treebank / CoNLL)
├── models/
│   ├── pos_model.json        # Pre-computed baseline Universal POS parameters
│   └── ner_model.json        # Pre-computed baseline CoNLL BIO parameters
├── tests/
│   └── test_hmm.py           # Pytest suite verifying HMM mathematical invariants
└── requirements.txt          # Dependencies (streamlit, plotly, numpy, pytest, nltk)
```

```mermaid
graph TD
    User([User / Web Browser]) <--> App[app.py - Streamlit Interface]
    App <--> Engine[hmm_engine.py - Math Core]
    App <--> DataMgr[data_manager.py - Tokenizer & OOV]
    DataMgr <--> Models[models/*.json - Pre-bundled Parameters]
    Train[train_models.py - Corpus Training] --> Models
    Tests[tests/test_hmm.py] --> Engine
```

---

## 3. Mathematical Engine Specification (`hmm_engine.py`)

All computations are executed in log-space to guarantee unconditional numerical stability against floating-point underflow.

### 3.1 Model Representation
An HMM $\lambda = (\pi, A, B)$ consists of:
- Hidden State Space: $S = \{s_1, \dots, s_N\}$ (where $N=12$ for POS, $N=9$ for NER).
- Observation Vocabulary: $V = \{w_1, \dots, w_M\}$.
- Initial Distribution: $\log \pi_i = \log P(q_1 = s_i)$.
- Transition Matrix: $\log A_{i, j} = \log P(q_{t+1} = s_j \mid q_t = s_i)$.
- Emission Matrix: $\log B_{i, k} = \log P(o_t = w_k \mid q_t = s_i)$.

### 3.2 Viterbi Algorithm (Global Joint Decoding)
- **Initialization ($t = 1$):**
  $$V[1, i] = \log \pi_i + \log B_{i, o_1}, \quad \text{bp}[1, i] = 0$$
- **Induction ($t = 2 \dots T$):**
  $$V[t, j] = \max_{1 \le i \le N} \Big( V[t-1, i] + \log A_{i, j} \Big) + \log B_{j, o_t}$$
  $$\text{bp}[t, j] = \arg\max_{1 \le i \le N} \Big( V[t-1, i] + \log A_{i, j} \Big)$$
- **Termination & Backtracking:**
  $$q_T^* = \arg\max_{1 \le i \le N} V[T, i], \quad q_t^* = \text{bp}[t+1, q_{t+1}^*]$$

### 3.3 Forward-Backward Algorithms (Inference & Posterior Marginals)
- **Forward Variables ($\log \alpha_t(i)$):**
  $$\log \alpha_1(i) = \log \pi_i + \log B_{i, o_1}$$
  $$\log \alpha_t(j) = \text{logsumexp}_{1 \le i \le N} \Big( \log \alpha_{t-1}(i) + \log A_{i, j} \Big) + \log B_{j, o_t}$$
  Total Sequence Likelihood:
  $$\log P(O \mid \lambda) = \text{logsumexp}_{1 \le i \le N} \Big( \log \alpha_T(i) \Big)$$

- **Backward Variables ($\log \beta_t(i)$):**
  $$\log \beta_T(i) = 0 \quad (\text{i.e. } \beta_T(i) = 1)$$
  $$\log \beta_t(i) = \text{logsumexp}_{1 \le j \le N} \Big( \log A_{i, j} + \log B_{j, o_{t+1}} + \log \beta_{t+1}(j) \Big)$$

- **Posterior State Marginals ($\gamma_t(i)$):**
  $$\gamma_t(i) = P(q_t = s_i \mid O, \lambda) = \frac{\exp\big( \log \alpha_t(i) + \log \beta_t(i) - \log P(O \mid \lambda) \big)}{\sum_{j=1}^N \exp\big( \log \alpha_t(j) + \log \beta_t(j) - \log P(O \mid \lambda) \big)}$$
  Normalized such that $\sum_{i=1}^N \gamma_t(i) = 1.0$ at every step $t$.

### 3.4 Dynamic Training Mechanics
1. **Unsupervised Baum-Welch EM:**
   - Computes expected transition counts $\xi_t(i, j) = P(q_t = s_i, q_{t+1} = s_j \mid O, \lambda)$ and state counts $\gamma_t(i)$.
   - Re-estimates $\hat{\pi}_i$, $\hat{A}_{i, j}$, and $\hat{B}_{i, k}$.
   - Plots the monotonic increase in sequence log-likelihood across user-selected iterations.
2. **Supervised Correction Updating:**
   - Increments MLE count matrices directly based on user tag edits:
     $$A_{i, j} \leftarrow A_{i, j} + \Delta, \quad B_{i, w} \leftarrow B_{i, w} + \Delta$$

---

## 4. User Interface & Feature Specifications (`app.py`)

### 4.1 Tab Layout
- **Tab 1: POS Tagger**:
  - Input section (Dropdown with ambiguity benchmark sentences + custom text input).
  - Visual output: Color-coded token pills showing predicted tags.
  - Viterbi View: Interactive Plotly heatmap of $V[t, s]$ with the optimal path outlined and hover tooltips showing arithmetic.
  - Forward-Backward View: Trellis tables of $\alpha$ and $\beta$, observation log-likelihood $\log P(O|\lambda)$, and a per-token posterior confidence bar chart ($\gamma_t(s)$).
  - Viterbi vs. Marginal Comparison: Contrasts the global joint path with local argmax posteriors.
  - Step-by-Step Inspector: Slider scrub through time $t$, displaying incoming candidate scores and backpointer decision.
- **Tab 2: Named Entity Recognition (NER)**:
  - Identical algorithmic depth applied to the 9-state BIO entity scheme (O, B/I-PER, B/I-ORG, B/I-LOC, B/I-MISC).
- **Tab 3: Model Explorer & Transition Heatmaps**:
  - Full $N \times N$ transition heatmaps for $A$, initial vector $\pi$, and top emitted words per tag for $B$.
- **Tab 4: Dynamic Model Training & Adaptation**:
  - Mode 1: Baum-Welch EM runner on raw user text with convergence tracking.
  - Mode 2: Interactive tag correction table with "Update Model Counts" button.
  - State Management: In-memory `st.session_state` storage, "Reset to Factory Defaults" button, and "Export Model to JSON" button.

### 4.2 Pre-Loaded Ambiguity Benchmark Suite
- **POS Ambiguity 1**: *"Time flies like an arrow; fruit flies like a banana"* (Syntactic disambiguation of *flies* and *like*).
- **POS Ambiguity 2**: *"They can fish in a can"* (Modal auxiliary vs. noun for *can*; verb vs. noun for *fish*).
- **POS Ambiguity 3**: *"The old man the boat"* (Garden-path structure where *man* is a verb).
- **NER Ambiguity 1**: *"Apple announced that Paris Jackson visited Paris yesterday"* (Disambiguating *Apple* as ORG vs. common noun, and *Paris* as PER vs. LOC).
- **NER Ambiguity 2**: *"The Washington Post reported that George Washington crossed the Delaware River in Washington"* (Identical token disambiguation across ORG, PER, and LOC).

---

## 5. Verification & Testing Suite (`tests/test_hmm.py`)
Automated `pytest` checks to ensure 100% mathematical validity:
1. **Likelihood Consistency Invariant**: Verifies $\text{logsumexp}(\alpha_T) \approx \text{logsumexp}(\beta_1 + \log \pi + \log B_{\cdot, o_1})$ within $10^{-6}$.
2. **Posterior Normalization Invariant**: Verifies $\sum_s \gamma_t(s) = 1.0$ for all $t$.
3. **Viterbi Optimality**: Verifies that the Viterbi path yields equal or higher joint probability than any randomly sampled valid state sequence.
4. **Baum-Welch Monotonicity**: Verifies $\log P(O \mid \lambda^{(k+1)}) \ge \log P(O \mid \lambda^{(k)})$ for every EM step.
5. **Deterministic Coin Baseline**: Matches expected values against the classic standard Fair/Biased coin toss model.
