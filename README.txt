================================================================================
                    TOXIC COMMENT CLASSIFICATION PROJECT
                         Natural Language Processing
================================================================================

PROJECT OVERVIEW
--------------------------------------------------------------------------------
This project implements a machine learning system to automatically detect toxic 
comments in text. The system classifies comments as either "Toxic" (containing 
insults, threats, obscenity, or identity-based hate) or "Non-Toxic" (neutral or 
positive comments).

We have implemented and compared THREE different approaches:
    1. Logistic Regression (Traditional Machine Learning)
    2. OpenAI GPT-4o-mini (Large Language Model API)
    3. DistilBERT (Fine-tuned Transformer Model)


DATASET
--------------------------------------------------------------------------------
- Source: Kaggle Toxic Comment Classification Challenge
- File: train.csv
- Total Samples: 159,571 comments
- Labels: toxic, severe_toxic, obscene, threat, insult, identity_hate
- Binary Classification: We combined all toxic labels into a single "any_toxic" 
  label (1 = toxic, 0 = non-toxic)
- Class Distribution: Approximately 10% toxic, 90% non-toxic (imbalanced dataset)


PROJECT STRUCTURE
--------------------------------------------------------------------------------
NLP Project/
    |-- toxic_detection_1.ipynb    # Main Jupyter Notebook with all code
    |-- train.csv                   # Dataset file
    |-- results/                    # Saved DistilBERT model files
    |-- logs/                       # Training logs
    |-- README.txt                  # This file


HOW TO RUN THE PROJECT
--------------------------------------------------------------------------------
REQUIREMENTS:
    - Python 3.8 or higher
    - Jupyter Notebook or Google Colab
    - GPU recommended for DistilBERT (but CPU works too, just slower)

STEP 1: Install Required Libraries
    Run the first cell in the notebook to install all dependencies:
    - pandas, numpy (data handling)
    - scikit-learn (machine learning)
    - transformers, torch (deep learning)
    - openai (API access)
    - matplotlib (visualization)

STEP 2: Run All Cells Sequentially
    Execute each cell from top to bottom in order. The notebook is organized as:
    
    Cells 1-4:   Data loading and exploration
    Cells 5-9:   Logistic Regression model
    Cells 10-14: OpenAI API model
    Cells 15-37: DistilBERT model (training and evaluation)
    Cells 38-41: Data visualizations
    Cell 50:     Performance comparison matrix
    Cell 51:     Interactive user input classifier

STEP 3: Test with Your Own Comments
    Run the last cell (Cell 51) to enter your own comments and see if they 
    are classified as toxic or non-toxic.


METHODOLOGY
--------------------------------------------------------------------------------

1. LOGISTIC REGRESSION
   - Approach: Traditional machine learning with TF-IDF text vectorization
   - How it works: 
     * Converts text into numerical vectors using Term Frequency-Inverse 
       Document Frequency (TF-IDF)
     * Uses statistical patterns to learn the relationship between words 
       and toxicity
   - Training: Used 80% of data (127,656 samples)
   - Testing: Used 20% of data (31,915 samples)
   - Advantages: Fast, interpretable, no GPU required
   - Disadvantages: Cannot understand context or word meanings

2. OPENAI GPT-4o-mini (API)
   - Approach: Zero-shot classification using a pre-trained large language model
   - How it works:
     * Sends each comment to OpenAI's API with a prompt asking to classify
     * The model uses its pre-existing knowledge to determine toxicity
   - Testing: Limited to 200 samples (due to API cost constraints)
   - Advantages: No training required, understands context well
   - Disadvantages: Costly for large datasets, requires internet, slower

3. DistilBERT (Fine-tuned Transformer)
   - Approach: Deep learning with transfer learning
   - How it works:
     * Starts with a pre-trained language model (DistilBERT) that already 
       understands English
     * Fine-tunes (adapts) the model specifically for toxicity detection
     * Uses attention mechanisms to understand context and word relationships
   - Training: 5,000 samples for 1 epoch (quick training mode)
   - Testing: 1,000 samples
   - Advantages: Best accuracy, understands context, can be deployed locally
   - Disadvantages: Requires GPU for efficient training, more complex


EVALUATION METRICS EXPLAINED
--------------------------------------------------------------------------------

We used standard classification metrics to evaluate each model:

1. ACCURACY
   - What it measures: Overall percentage of correct predictions
   - Formula: (Correct Predictions) / (Total Predictions)
   - Example: 96% accuracy means 96 out of 100 predictions were correct

2. PRECISION
   - What it measures: When the model says "toxic", how often is it right?
   - Formula: (True Positives) / (True Positives + False Positives)
   - High precision = fewer false alarms

3. RECALL (Sensitivity)
   - What it measures: Of all actual toxic comments, how many did we catch?
   - Formula: (True Positives) / (True Positives + False Negatives)
   - High recall = fewer missed toxic comments

4. F1-SCORE
   - What it measures: Balance between precision and recall
   - Formula: 2 * (Precision * Recall) / (Precision + Recall)
   - Useful when classes are imbalanced (like our dataset)

5. SUPPORT
   - What it measures: Number of samples in each class
   - Helps understand the class distribution in test data


PERFORMANCE COMPARISON
--------------------------------------------------------------------------------

+---------------------+-------------+-------------+-------------+
|       METRIC        |  Logistic   |   OpenAI    |  DistilBERT |
|                     |  Regression |  GPT-4o-mini|             |
+---------------------+-------------+-------------+-------------+
| Test Set Size       |    31,915   |     200     |    1,000    |
+---------------------+-------------+-------------+-------------+
| Overall Accuracy    |    94.35%   |   94.00%    |   96.00%    |
+---------------------+-------------+-------------+-------------+

CLASS 0 (NON-TOXIC):
+---------------------+-------------+-------------+-------------+
| Precision           |    0.98     |    0.99     |    0.98     |
| Recall              |    0.95     |    0.95     |    0.98     |
| F1-Score            |    0.97     |    0.97     |    0.98     |
+---------------------+-------------+-------------+-------------+

CLASS 1 (TOXIC):
+---------------------+-------------+-------------+-------------+
| Precision           |    0.68     |    0.58     |    0.80     |
| Recall              |    0.84     |    0.88     |    0.79     |
| F1-Score            |    0.75     |    0.70     |    0.80     |
+---------------------+-------------+-------------+-------------+


KEY FINDINGS
--------------------------------------------------------------------------------

1. BEST OVERALL ACCURACY: DistilBERT (96.00%)
   The fine-tuned transformer model achieved the highest overall accuracy,
   correctly classifying more comments than the other approaches.

2. BEST TOXIC DETECTION (F1-Score): DistilBERT (0.80)
   DistilBERT had the best balance between catching toxic comments and
   avoiding false alarms.

3. BEST AT CATCHING TOXIC COMMENTS (Recall): OpenAI GPT-4o-mini (0.88)
   The OpenAI model caught the most toxic comments, but at the cost of
   more false positives (lower precision).

4. MOST PRACTICAL FOR DEPLOYMENT: DistilBERT
   Once trained, it can run locally without API costs or internet dependency.

5. FASTEST TO IMPLEMENT: Logistic Regression
   Simple, interpretable, and provides a strong baseline with minimal setup.


LIMITATIONS AND FUTURE IMPROVEMENTS
--------------------------------------------------------------------------------

1. DATASET IMBALANCE
   - Only ~10% of comments are toxic, which can bias models toward predicting
     non-toxic. We addressed this using class_weight='balanced' for Logistic
     Regression.

2. SAMPLE SIZE DIFFERENCES
   - OpenAI API was tested on only 200 samples due to cost constraints.
   - For fair comparison, all models should be tested on the same dataset.

3. TRAINING DURATION
   - DistilBERT was trained for only 1 epoch on 5,000 samples for quick
     demonstration. Training on the full dataset for more epochs would
     likely improve performance.

4. FUTURE IMPROVEMENTS
   - Train DistilBERT on the full dataset
   - Implement multi-label classification (identify specific types of toxicity)
   - Add data augmentation to handle class imbalance
   - Deploy as a web application for real-time moderation


CONCLUSION
--------------------------------------------------------------------------------

This project demonstrates three approaches to toxic comment classification:

- Logistic Regression provides a fast, interpretable baseline suitable for
  quick deployment when computational resources are limited.

- OpenAI GPT-4o-mini offers excellent contextual understanding without training,
  but is costly and dependent on external API availability.

- DistilBERT delivers the best performance after fine-tuning and can be
  deployed independently, making it the recommended choice for production
  systems requiring high accuracy.

The fine-tuned DistilBERT model successfully achieves 96% accuracy and provides
a practical solution for automated content moderation systems.


REFERENCES
--------------------------------------------------------------------------------

1. Dataset: Kaggle Toxic Comment Classification Challenge
   https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge

2. DistilBERT: Sanh et al., "DistilBERT, a distilled version of BERT"
   https://arxiv.org/abs/1910.01108

3. Hugging Face Transformers Library
   https://huggingface.co/transformers/

4. OpenAI API Documentation
   https://platform.openai.com/docs/


================================================================================
                              END OF README
================================================================================

