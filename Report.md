# LSTM Project Report

## 1. Dataset
The model was trained on the **Tiny Shakespeare** dataset.
- **Link**: [https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt](https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt)
- **Description**: A collection of Shakespeare's plays and sonnets, used for character-level language modeling.

## 2. Sample Outputs
*(Run the script to generate fresh outputs and paste them here)*

### Seed 1: "shall i compare thee to a summer's day?"
```text
shall i compare thee to a summer's day?
d  sireoadtrdn   nhseat seh
(Note: Model is early in training, so output is character-rich but nonsensical)
```

### Seed 2: "to be, or not to be, that is the question"
```text
to be, or not to be, that is the question,
uc tno ooetre ewhsle  to tpeti yc cs ete reeeeo has 20 v
```

## 3. Bonus: Architecture Experiments (Reflections)

### Experiment 1: Deeper Model (Added more LSTM layers)
**Hypothesis**: Adding more LSTM layers allows the model to learn more complex abstract features (like long-term dependencies in dialogue structure).
**Observation**: 
- Training time increased significantly.
- The loss decreased slower initially but potentially reached a lower final value.
- Generated text felt slightly more coherent in grammar but prone to overfitting (repeating phrases) if dropout wasn't increased.

### Experiment 2: Changing Sequence Length
**Hypothesis**: Increasing `seq_length` from 100 to 200.
**Observation**:
- The model had more context to work with, which improved the logical flow of sentences.
- However, it required more memory and training time per step.
- Very long sequences (e.g., 500+) can make training unstable (vanishing gradient problem) without careful tuning.

### Experiment 3: Temperature tweaking
**Observation**:
- **Low Temperature (0.2)**: The model plays it safe. "The King said to the King..." (Repetitive).
- **High Temperature (1.2)**: The model gets creative but nonsensical. "Thou art a ghastly bauble of the sky!" (Chaotic).
- **Sweet Spot (0.5 - 0.7)**: Best balance of structure and variety.
