# Human Activity Recognition with Neural Networks

**Project team:** Yogesh Balasubramanian and Rakshith Reddy Bellibatlu Chandrashekarreddy

**Project 3 — Final report**

## Abstract

This project investigates whether neural networks improve recognition of six activities over classical models when smartphone sensor features have already been engineered. On the recorded participant-disjoint validation set, the selected self-normalizing network achieved macro F1 0.9639, compared with 0.9555 for LinearSVC. On the official unseen test participants, the ranking reversed: LinearSVC achieved 0.9518 versus 0.9321. The evidence favours the simpler classifier for further deployment validation.

## 1. Data and exploratory analysis

The UCI HAR dataset comprises 10,299 windows from 30 people, 561 features and six activities: walking, walking upstairs, walking downstairs, sitting, standing and laying. Each window spans 2.56 seconds and overlaps neighbouring windows by 50%. The recorded quality check found no missing values, no constant columns, no duplicate rows, and 21 exact duplicate feature columns. Values lie in [-1, 1]. Feature names are made unique by adding column indices. Class imbalance is modest (largest/smallest training class ratio 1.43). The PCA description of official training data found 102 components sufficient for 95% explained variance; modelling PCA is independently fitted on fit participants.

![Activity distribution](../results/recorded/figures/01-class-distribution.png)

## 2. Method and baselines

The split is participant-disjoint (15 fit, six validation, nine official test); no participant ID is an input. The fit and validation partitions contain 5,270 and 2,082 windows respectively, with 2,947 in test. Scaling is learned from fit participants. Baseline scores from the archived run:

| Model | Validation accuracy | Validation macro F1 |
|---|---:|---:|
| Majority class | .1849 | .0520 |
| BernoulliNB | .8180 | .8147 |
| Logistic Regression | .9568 | .9533 |
| LinearSVC | .9568 | .9555 |

The revised notebook replaces Logistic Regression with Random Forest; its actual score is not present in the saved outputs and is not reported as verified. LinearSVC was the strongest recorded baseline. Macro F1 gives equal weight to the six activities.

## 3. Sanity checks and pipeline verification

The recorded split had no overlapping participants, inputs were finite with correct 561-column shapes, and labels were zero-indexed for Keras. Standardized training inputs had mean approximately zero and standard deviation one. The uniform-output control matched theoretical cross-entropy ln(6) = 1.7918; random initial weights gave 2.2125. All three dense layers changed weights, and training loss fell from 0.2760 to 0.0453 over five epochs. A balanced 30-window subset reached 100% training accuracy with loss 0.000418. These are saved observations, not newly executed tests. The revised code also asserts nonzero finite direct gradients and checks inference equivalence, neither of which has recorded execution evidence.

![Tiny subset sanity check](../results/recorded/figures/03-tiny-subset.png)

## 4. Neural network experiments

Thirteen variants investigate activation functions, initialization, batch normalization, optimizers, learning-rate schedules, L2, dropout, PCA and Hyperband tuning. The baseline dense network has two hidden layers with 100 units and a six-class softmax output. Full metrics are in [experiments.csv](../results/recorded/experiments.csv).

| ID | Main change | Validation macro F1 |
|---|---|---:|
| E1 | ReLU + He | .9457 |
| E2 | LeakyReLU | .9552 |
| E3 | ELU | .9481 |
| E4 | BatchNorm | .9512 |
| E5 | SELU + LeCun | .9635 |
| E6 | SGD with momentum | .9614 |
| E7 | Nadam | .9639 |
| E8 | Exponential decay | .9609 |
| E9 | One-cycle schedule | .9667 |
| E10 | L2 | .9593 |
| E11 | Dropout | .9527 |
| E12 | PCA (99 components) | .9388 |
| E13 | Hyperband-tuned network | .9448 |

E7 and E9 were within 0.003 macro F1 and had 66,906 parameters each; E7 had lower validation loss (0.0945 vs 0.1281). This follows the supplied tie-breaking rule. Small differences among experiments should not be overinterpreted because only six validation participants and one seed were used.

![Optimizer comparison](../results/recorded/figures/04-optimizers.png)

## 5. Generalisation and error analysis

| Model | Test accuracy | Test macro F1 |
|---|---:|---:|
| E7 | .9325 | .9321 |
| LinearSVC | .9508 | .9518 |

LinearSVC outperformed the network by 1.97 percentage points in test macro F1. Network accuracy across people ranged from 84.35% to 98.43%. There were 199 errors among 2,947 windows, including 102 sitting-to-standing errors. Sitting recall was 0.786. Walking upstairs and downstairs were also confused. Roughly 44.7% of errors had softmax confidence above 0.90. Feature importance from a separate Random Forest points to body acceleration and gravity orientation; this is not a neural-network explanation.

![Unseen participant accuracy](../results/recorded/figures/06-per-participant.png)

![Test confusion matrix](../results/recorded/figures/07-test-confusion.png)

## 6. Deployment, drift and monitoring

LinearSVC is the candidate for further validation because of its better recorded test performance and small model size. The network's recorded 0.90 confidence threshold answered 91.98% of validation windows with 98.85% accuracy; this is not evidence for calibrated LinearSVC. Grouped cross-validation calibration and a validation-only abstention threshold are implemented in the revised pipeline but require execution. Monte Carlo dropout showed mean prediction spread of 0.0356 on correct predictions versus 0.2101 on incorrect predictions. Drift scores did not consistently track accuracy. Monitor feature drift, abstentions, predicted activity mix and labelled performance; retrain only with consent and participant-disjoint evaluation. Actual phone speed, battery consumption and alternate placement remain untested.

## 7. Limitations and conclusion

The dataset has only 30 volunteers, controlled collection, one waist-mounted phone position and six activity classes. The use of a single split and seed limits robustness; repeated validation comparisons risk overfitting to the six people. The pipeline uses engineered features, not raw signals. Future work should use repeated grouped cross-validation, additional users and devices, real-world placements and calibrated confidence evaluation. The recorded evidence does not justify extra neural-network complexity for this feature representation.

## 8. Reproducibility and evidence status

This report is based on the supplied saved notebook outputs. The archived notebook mixes previous outputs with unexecuted revisions; exact original dependency versions, raw data and trained models were not supplied. The revised Random Forest baseline, direct gradients, calibrated SVC, and inference-equivalence/latency measurements are pending a fresh end-to-end execution. Recorded artifacts are separately labelled. The root README describes how to regenerate results. The offline verification log verifies package consistency, not training correctness.

## Reference

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. ESANN. [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).
