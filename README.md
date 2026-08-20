# ₿ Deep Learning for Cryptocurrency Price Prediction

A research-oriented deep learning project for forecasting short-term Bitcoin price movements using historical market data and sequential neural networks.

The project explores and compares **LSTM, GRU, and 1D CNN architectures** for time-series forecasting and evaluates them against simpler approaches such as **lag-based forecasting and Linear Regression**.

> **Note:** This repository is an experimental/research implementation built around an older Python 2.7 + TensorFlow 1.x + Keras stack. The original code should be considered a historical research codebase rather than a modern production-ready cryptocurrency forecasting application.

---

## 📌 Table of Contents

* [Project Overview](#-project-overview)
* [Objectives](#-objectives)
* [How the System Works](#-how-the-system-works)
* [End-to-End Pipeline](#-end-to-end-pipeline)
* [Dataset](#-dataset)
* [Data Collection](#-data-collection)
* [Data Preprocessing](#-data-preprocessing)
* [Creating Training Samples](#-creating-training-samples)
* [Input and Output Design](#-input-and-output-design)
* [Deep Learning Models](#-deep-learning-models)

  * [LSTM](#1-lstm)
  * [GRU](#2-gru)
  * [1D CNN](#3-1d-cnn)
* [Baseline Models](#-baseline-models)
* [Training Strategy](#-training-strategy)
* [Loss Function and Optimization](#-loss-function-and-optimization)
* [Regularization](#-regularization)
* [Prediction Pipeline](#-prediction-pipeline)
* [Model Evaluation](#-model-evaluation)
* [Results](#-results)
* [Repository Structure](#-repository-structure)
* [Technology Stack](#-technology-stack)
* [Why These Technologies Were Used](#-why-these-technologies-were-used)
* [Installation](#-installation)
* [Running the Project](#-running-the-project)
* [Running the Notebooks](#-running-the-notebooks)
* [GPU Support](#-gpu-support)
* [Important Compatibility Notes](#-important-compatibility-notes)
* [Limitations](#-limitations)
* [Future Improvements](#-future-improvements)
* [Disclaimer](#-disclaimer)
* [License](#-license)

---

# 🔎 Project Overview

Cryptocurrency markets generate highly sequential and volatile data. Traditional statistical approaches can struggle to capture complex temporal relationships between observations.

This project investigates whether **deep learning models designed for sequential and temporal data** can learn patterns from historical Bitcoin prices and use those patterns to forecast future prices.

The project primarily focuses on:

* Bitcoin historical price data
* Time-series sequence generation
* Data normalization
* Multi-step forecasting
* Recurrent Neural Networks
* Convolutional Neural Networks
* Baseline comparison
* Validation-loss analysis
* Regularization experiments
* Visualization of predicted vs. actual prices

The repository implements three major neural-network approaches:

1. **LSTM — Long Short-Term Memory**
2. **GRU — Gated Recurrent Unit**
3. **1D CNN — One-Dimensional Convolutional Neural Network**

The models are implemented using **Keras running on top of TensorFlow**.

---

# 🎯 Objectives

The main objectives of this project are:

### 1. Forecast future cryptocurrency prices

Use historical Bitcoin price sequences to predict a sequence of future prices.

### 2. Compare different deep learning architectures

Evaluate how LSTM, GRU, and CNN models perform on cryptocurrency time-series data.

### 3. Compare deep learning against simpler approaches

The project includes:

* Lag-based baseline
* Linear Regression
* LSTM
* GRU
* CNN

This makes it possible to determine whether the additional complexity of deep learning actually provides a meaningful improvement.

### 4. Study temporal dependencies

Different neural architectures capture different types of temporal patterns:

* LSTM → long-term sequential dependencies
* GRU → sequential dependencies with fewer parameters
* CNN → local temporal patterns

### 5. Investigate regularization

The project also experiments with L1 and L2 regularization to study their effect on model generalization.

---

# ⚙️ How the System Works

At a high level, the project follows this workflow:

```text
Historical Cryptocurrency Data
            │
            ▼
      Data Collection
            │
            ▼
     Data Cleaning
            │
            ▼
    Time-Series Formatting
            │
            ▼
   Input/Output Sampling
            │
            ▼
      Data Normalization
            │
            ▼
   HDF5 Training Dataset
            │
            ▼
 ┌──────────┼───────────┐
 ▼          ▼           ▼
LSTM       GRU         CNN
 │          │           │
 └──────────┼───────────┘
            ▼
      Model Validation
            │
            ▼
   Prediction / Inverse
       Transformation
            │
            ▼
Actual vs Predicted Price
```

The important idea is that the models do **not** receive individual prices independently.

Instead, they receive a **sequence of previous observations**.

For example:

```text
Past prices
P1 → P2 → P3 → ... → P256
                    │
                    ▼
             Neural Network
                    │
                    ▼
Future prices
P257 → P258 → ... → P272
```

This allows the model to learn temporal relationships.

---

# 🔄 End-to-End Pipeline

The complete pipeline can be divided into six stages.

## Stage 1 — Data Collection

Historical cryptocurrency data is collected from the Poloniex public market-data API in the original data-collection notebook.

The repository's notebook requests OHLC-style data at a **5-minute interval (`period=300`)** and demonstrates collection for multiple cryptocurrencies including BTC, LTC, ETH and XMR.

---

## Stage 2 — Data Preparation

The raw market data is converted into a structured format containing fields such as:

* Open
* High
* Low
* Close
* Timestamp

The timestamps are converted into usable datetime representations where required.

The project's later preprocessing scripts primarily focus on the **Close** price for the forecasting experiments.

---

## Stage 3 — Sequence Generation

The continuous price series is converted into supervised-learning examples.

Instead of:

```text
P1
P2
P3
P4
P5
...
```

the data is transformed into:

```text
Input sequence                Target sequence

[P1 P2 ... PN]       →       [PN+1 ... PN+K]
```

The repository provides a reusable `PastSampler` class for this operation. It supports both:

* Sliding-window sampling
* Non-overlapping sampling

The implementation constructs sequences containing `N` historical observations followed by `K` future observations.

---

## Stage 4 — Normalization

Neural networks generally perform better when numerical inputs are placed within a controlled range.

The project uses:

```python
MinMaxScaler
```

from `scikit-learn`.

The price values are scaled before being provided to the neural networks.

After prediction, the values can be transformed back to their original price scale using inverse transformation. The prediction pipeline explicitly uses `MinMaxScaler` to restore predictions to the original scale.

---

## Stage 5 — Model Training

The prepared sequences are stored in HDF5 files.

The training scripts load:

```text
inputs
outputs
```

from these datasets and divide the examples into training and validation sets.

Most of the primary models use an **80/20 chronological split**:

```text
80% → Training
20% → Validation
```

For example, the LSTM, GRU and CNN implementations all construct their training and validation partitions from the ordered dataset.

---

## Stage 6 — Evaluation and Visualization

After training:

1. The model predicts future prices.
2. Predictions are transformed back to the original scale.
3. Predicted values are compared with actual values.
4. The results are plotted.
5. Validation loss is used to compare models.

The repository contains dedicated notebooks for plotting the results of:

* LSTM
* GRU
* CNN

and additional notebooks for baseline and regularization experiments.

---

# 📊 Dataset

The original project uses historical cryptocurrency market data collected from **Poloniex**.

The data-collection notebook queries Poloniex's chart-data endpoint with a five-minute period and demonstrates retrieving OHLC data for cryptocurrencies including BTC, LTC, ETH and XMR.

The repository also contains processed HDF5 datasets referenced by the training scripts.

Examples include:

```text
bitcoin2015to2017_close.h5
bitcoin2012_2017_256_16.h5
bitcoin2015to2017_wf.h5
allcoin2015to2017_wf.h5
```

These files contain combinations of:

```text
inputs
outputs
input_times
output_times
original_inputs
original_outputs
original_datas
```

depending on the experiment.

---

# 📥 Data Collection

The main data collection workflow is implemented in:

```text
DataCollection.ipynb
```

The notebook uses Python's HTTP functionality to request historical market data.

A simplified version of the process is:

```python
url = 'https://poloniex.com/public?...'
response = urllib2.urlopen(url)
data = json.loads(response.read())
```

The resulting JSON response is converted into a Pandas DataFrame.

The original API fields are mapped into standardized names:

```text
close     → Close
date      → Timestamp
high      → High
low       → Low
open      → Open
```

The processed data can then be saved as CSV or HDF5 for downstream processing.

---

# 🧹 Data Preprocessing

The repository contains multiple preprocessing approaches because it was developed as an experimental research project.

One preprocessing implementation is available in:

```text
DataProcessor.py
```

The script:

1. Loads historical Bitcoin data.
2. Removes missing rows.
3. Converts timestamps into datetime values.
4. Extracts the Close-price series.
5. Creates input/output sequences.
6. Stores the generated sequences in HDF5.

For example:

```python
df = pd.read_csv(...).dropna()
```

The close-price series is then extracted:

```python
prices = df.loc[:, 'Close'].values
```

and converted into training sequences.

---

# 🧩 Creating Training Samples

The `PastSampler` class provides a generic implementation for converting a time series into supervised learning samples.

```python
PastSampler(N, K)
```

where:

* `N` = number of previous observations
* `K` = number of future observations to predict

For example:

```text
N = 256
K = 16
```

produces:

```text
256 historical observations
          ↓
       MODEL
          ↓
16 future observations
```

The sampler supports two modes.

### Sliding Window

Each new training example shifts forward by one observation.

```text
Example 1:
[1 ... 256] → [257 ... 272]

Example 2:
[2 ... 257] → [258 ... 273]

Example 3:
[3 ... 258] → [259 ... 274]
```

### Non-Sliding Window

The sequence advances by the complete input/output block.

```text
[1 ... 256] → [257 ... 272]

[273 ... 528] → [529 ... 544]
```

This functionality is implemented in `PastSampler.py`.

---

# ⏱️ Input and Output Design

The original README describes one of the primary experiments as:

```text
Input:
256 observations

Output:
16 future observations
```

Because the original data is sampled every five minutes:

```text
256 × 5 minutes
= 1280 minutes
= approximately 21.3 hours
```

and:

```text
16 × 5 minutes
= 80 minutes
```

Therefore, the model uses approximately the previous **21 hours of data to predict the next 80 minutes**.

The repository also contains other experimental configurations. For example, `DataProcessor.py` currently contains:

```python
input_step_size = 50
output_size = 30
```

which represents a different experiment. Therefore, the exact forecasting horizon depends on which preprocessing/model pipeline is being executed.

---

# 🧠 Deep Learning Models

The project implements three primary neural-network architectures.

---

# 1. LSTM

**Long Short-Term Memory (LSTM)** networks are a type of Recurrent Neural Network specifically designed for sequential data.

They are useful for cryptocurrency forecasting because historical prices are not independent observations.

The current LSTM implementation uses approximately:

```text
LSTM units      : 50
Dropout         : 20%
Dense output    : 16
Optimizer       : Adam
Loss            : MSE
Activation      : tanh + LeakyReLU
```

The implementation uses a `CuDNNLSTM` layer when GPU acceleration is available.

### Architecture

Conceptually:

```text
Input Sequence
      │
      ▼
   LSTM Layer
   50 units
      │
      ▼
   tanh
      │
      ▼
  Dropout 20%
      │
      ▼
 Dense Layer
      │
      ▼
 LeakyReLU
      │
      ▼
Future Price Sequence
```

### Why LSTM?

LSTM networks contain internal memory mechanisms that allow them to retain useful information from earlier observations.

This is particularly relevant for time-series forecasting where patterns may span many observations.

---

# 2. GRU

**Gated Recurrent Unit (GRU)** is another recurrent neural-network architecture.

GRUs provide sequence modeling capabilities similar to LSTMs while using a simpler gating mechanism.

The repository's GRU implementation uses:

```text
GRU units       : 50
Dropout         : 20%
Batch size      : 8
Output size     : 16
Optimizer       : Adam
Loss            : MSE
Activation      : tanh + ReLU
```

The implementation also contains a `CuDNNGRU`-based workflow for GPU acceleration.

### Architecture

```text
Input Sequence
      │
      ▼
    GRU
  50 units
      │
      ▼
    tanh
      │
      ▼
  Dropout
      │
      ▼
 Dense Layer
      │
      ▼
    ReLU
      │
      ▼
Future Predictions
```

### Why GRU?

GRUs are generally simpler than LSTMs and can provide competitive performance with fewer parameters.

Including GRU allows the project to determine whether the additional complexity of an LSTM is justified.

---

# 3. 1D CNN

The project also uses a **One-Dimensional Convolutional Neural Network**.

Unlike recurrent networks, CNNs do not process the sequence through explicit recurrent memory.

Instead, convolutional filters scan across the time dimension and learn local temporal patterns.

The CNN implementation uses layers such as:

```python
Conv1D(...)
Dropout(...)
Conv1D(...)
```

with different experimental configurations involving two, three and four convolutional layers.

### Conceptual Architecture

```text
Input Time Series
       │
       ▼
   Conv1D
       │
       ▼
    Dropout
       │
       ▼
   Conv1D
       │
       ▼
    Output
```

### Why CNN?

A CNN can detect local patterns such as:

```text
short-term rise
short-term fall
local volatility
price momentum
repeated local structures
```

The original experiments suggest that CNNs train significantly faster than recurrent models while still producing competitive results.

---

# 📉 Baseline Models

Deep learning models are only meaningful if they are compared against simpler approaches.

The project therefore includes baseline experiments.

## Lag-Based Baseline

The lag model essentially assumes that a recent value or historical pattern provides a reasonable estimate of the future.

This is important because financial time-series models can sometimes appear impressive while merely reproducing persistence in the underlying series.

## Linear Regression

Linear Regression is used as a classical machine-learning baseline.

It provides a useful reference point for determining whether nonlinear deep-learning architectures actually improve the forecasting task.

The Linear Regression notebook loads the same HDF5 dataset and uses the same chronological training/validation methodology.

---

# 🏋️ Training Strategy

The main models use a chronological split:

```text
80% → Training
20% → Validation
```

This is more appropriate for time-series data than randomly shuffling observations because randomly mixing future observations into the training set can introduce temporal leakage.

For example:

```text
Historical Data
─────────────────────────────────────► Time

|----------- Training -----------|---- Validation ----|
             80%                         20%
```

The LSTM implementation explicitly performs this split before training.

The GRU and CNN implementations follow the same general approach.

---

# 📐 Loss Function and Optimization

The project uses **Mean Squared Error (MSE)** as its primary training loss.

Mathematically:

```text
MSE = 1/n Σ(yᵢ - ŷᵢ)²
```

where:

* `yᵢ` = actual value
* `ŷᵢ` = predicted value
* `n` = number of observations

MSE heavily penalizes large prediction errors.

The models use the **Adam optimizer**:

```python
model.compile(
    loss='mse',
    optimizer='adam'
)
```

This configuration appears across the primary neural-network implementations.

---

# 🛡️ Regularization

Cryptocurrency data is noisy and highly volatile, making overfitting an important concern.

The repository therefore experiments with:

* L1 regularization
* L2 regularization
* Kernel regularization
* Bias regularization
* Activity regularization
* Recurrent regularization
* Dropout

The regularization experiments are implemented in:

```text
PlotRegularization.ipynb
PlotRegularization.py
```

The experiments repeatedly train LSTM models using different regularization strengths and evaluate their prediction errors.

The tested regularization strengths include values such as:

```text
0
0.1
0.01
0.001
0.0001
```

for both L1 and L2 regularization.

---

# 🔮 Prediction Pipeline

The prediction workflow is implemented primarily in:

```text
Prediction.py
```

The script:

1. Loads a prepared HDF5 dataset.
2. Loads the input and target sequences.
3. Separates training and validation data.
4. Builds the CNN architecture.
5. Loads previously trained model weights.
6. Generates predictions.
7. Converts predictions back to the original price scale.
8. Plots actual and predicted values.

The model loads pretrained weights using:

```python
model.load_weights(...)
```

and generates predictions using:

```python
predicted = model.predict(validation_datas)
```

The predictions are then inverse-transformed before visualization.

---

# 📊 Model Evaluation

The repository evaluates models using two important concepts:

### Validation Loss

This is the error calculated on the validation dataset during training.

Lower validation loss generally indicates better performance on unseen validation data.

### Inverted Test Error

The project also reports an error after transforming predictions back to the original price scale.

This is important because:

```text
Scaled MSE
```

is not directly interpretable as a currency-price error.

---

# 🏆 Results

The original experiments produced the following results:

| Model             | Layers | Activation       | Validation Loss | Test Loss |
| ----------------- | -----: | ---------------- | --------------: | --------: |
| CNN               |      2 | ReLU             |         0.00029 |    114308 |
| CNN               |      2 | LeakyReLU        |         0.00029 |    115525 |
| CNN               |      3 | ReLU             |         0.00029 |    201718 |
| CNN               |      3 | LeakyReLU        |     **0.00028** |    108700 |
| CNN               |      4 | ReLU             |         0.00030 |    117947 |
| CNN               |      4 | LeakyReLU        |         0.03217 |  12356304 |
| LSTM              |      1 | tanh + ReLU      |         0.00007 |     26649 |
| LSTM              |      1 | tanh + LeakyReLU |     **0.00004** | **15364** |
| GRU               |      1 | tanh + ReLU      |         0.00004 |     17667 |
| GRU               |      1 | tanh + LeakyReLU |         0.00004 |     15474 |
| Lag Baseline      |      — | —                |               — |     19122 |
| Linear Regression |      — | —                |               — |     19789 |

These values are the historical experimental results documented by the repository.

### Main observations

#### LSTM performed best

The LSTM using:

```text
tanh + LeakyReLU
```

achieved the lowest reported test loss:

```text
15364
```

and a validation loss of:

```text
0.00004
```

#### GRU was competitive

The GRU models achieved similar validation losses and test errors to the LSTM models.

#### CNN trained faster

CNN models were substantially faster to train on GPU according to the original experiments, although their prediction performance was generally weaker than the best recurrent models.

#### LeakyReLU was generally useful

The experiments suggest that LeakyReLU frequently performed better than standard ReLU.

However, the four-layer CNN with LeakyReLU produced an unusually large validation loss, indicating that increasing network depth does not automatically improve performance.

---

# 📁 Repository Structure

```text
Cryptocurrency_Prediction/
│
├── CNN.py
│   └── CNN-based cryptocurrency forecasting model
│
├── GRU.py
│   └── GRU-based forecasting model
│
├── GRU_WF.py
│   └── GRU workflow for multi-partition/all-coin experiments
│
├── LSTM.py
│   └── LSTM-based forecasting model
│
├── Prediction.py
│   └── Loads trained weights and generates predictions
│
├── DataProcessor.py
│   └── Converts raw price data into training sequences
│
├── PastSampler.py
│   └── Generic historical-window/future-target sampler
│
├── DataCollection.ipynb
│   └── Historical cryptocurrency data collection
│
├── PastSampler.ipynb
│   └── Experimental data-sampling workflow
│
├── DataProcessor.ipynb
│   └── Data-processing experiments
│
├── Baseline.ipynb
│   └── Baseline forecasting experiment
│
├── LinearRegression.ipynb
│   └── Linear Regression baseline
│
├── Plot_LSTM.ipynb
│   └── LSTM result visualization
│
├── Plot_GRU.ipynb
│   └── GRU result visualization
│
├── Plot_CNN.ipynb
│   └── CNN result visualization
│
├── PlotTest.ipynb
│   └── Prediction/test visualization
│
├── PlotRegularization.ipynb
│   └── Regularization experiments
│
├── PlotRegularization.py
│   └── Script version of regularization experiments
│
├── GAN.ipynb
│   └── Experimental GAN-related notebook
│
├── BoxPlot.ipynb
│   └── Experimental statistical visualization
│
├── LICENSE
│   └── MIT License
│
└── README.md
    └── Project documentation
```

The current GitHub repository contains these scripts and notebooks directly in the root directory.

---

# 🧰 Technology Stack

| Technology           | Purpose                               |
| -------------------- | ------------------------------------- |
| **Python 2.7**       | Primary programming language          |
| **TensorFlow 1.2.0** | Deep-learning computation backend     |
| **Keras 2.1.1**      | High-level neural-network API         |
| **NumPy**            | Numerical array processing            |
| **Pandas**           | Data manipulation and preprocessing   |
| **h5py**             | HDF5 dataset storage                  |
| **scikit-learn**     | Scaling and classical ML              |
| **Matplotlib**       | Visualization                         |
| **Jupyter Notebook** | Interactive experimentation           |
| **CUDA/cuDNN**       | GPU acceleration for recurrent models |

The versions above correspond to the environment documented by the original project.

---

# 🤔 Why These Technologies Were Used

## Python

Python provides a strong ecosystem for:

* Machine learning
* Data science
* Numerical computing
* Deep learning
* Visualization

It also integrates naturally with NumPy, Pandas, Keras and scikit-learn.

---

## TensorFlow

TensorFlow acts as the computational backend for Keras.

It handles:

* Tensor operations
* Neural-network computation
* GPU execution
* Gradient calculation
* Model optimization

The project uses the TensorFlow 1.x backend because the repository was developed around that ecosystem.

---

## Keras

Keras provides a simpler interface for building neural networks.

For example, the models can be constructed using:

```python
model = Sequential()
model.add(...)
model.add(...)
model.compile(...)
model.fit(...)
```

This makes experimentation with CNN, GRU and LSTM architectures considerably easier.

---

## NumPy

NumPy is used for:

* Array manipulation
* Sequence generation
* Index construction
* Reshaping
* Numerical operations

The `PastSampler` implementation relies heavily on NumPy to construct training windows efficiently.

---

## Pandas

Pandas is used for:

* Reading CSV files
* Cleaning data
* Manipulating timestamps
* Selecting columns
* Converting API responses into DataFrames

---

## HDF5 / h5py

Large numerical datasets can be inefficient to repeatedly load from CSV.

The project therefore stores prepared datasets in HDF5 files.

For example:

```python
with h5py.File('bitcoin2015to2017_close.h5', 'r') as hf:
    datas = hf['inputs'].value
    labels = hf['outputs'].value
```

This provides a convenient format for storing the model-ready arrays.

---

## scikit-learn

The project uses:

```python
MinMaxScaler
```

to normalize numerical data.

It is also used for classical machine-learning experiments and evaluation utilities.

---

## Matplotlib

Matplotlib is used to visualize:

```text
Actual Price
      vs.
Predicted Price
```

This provides an intuitive way to inspect how closely a model follows the historical price trajectory.

---

## Jupyter Notebook

Jupyter is heavily used for experimentation.

Instead of putting every experiment inside a single Python script, the repository separates:

* Data exploration
* Data collection
* Baselines
* Visualization
* Regularization experiments
* Model analysis

This makes the repository more suitable for research and experimentation.

---

# 💻 Installation

## ⚠️ Compatibility Warning

The original repository was written for an older machine-learning ecosystem:

```text
Python      2.7
TensorFlow  1.2.0
Keras       2.1.1
Pandas      0.20.3
NumPy       1.13.3
h5py        2.7.0
scikit-learn 0.19.1
```

These versions are obsolete and may not install directly on a modern operating system.

The original notebook metadata also confirms that the notebooks were created using Python 2.7.14.

For faithful reproduction, an isolated legacy environment is recommended.

---

# 🐍 Step 1 — Create a Python 2 Environment

Using Conda:

```bash
conda create -n crypto_prediction python=2.7
conda activate crypto_prediction
```

---

# 📦 Step 2 — Install Dependencies

Install the original dependency versions:

```bash
pip install tensorflow==1.2.0
pip install keras==2.1.1
pip install pandas==0.20.3
pip install numpy==1.13.3
pip install h5py==2.7.0
pip install scikit-learn==0.19.1
pip install matplotlib
pip install jupyter
```

> Depending on your operating system and Python version, some of these historical packages may require older binary distributions or a legacy Conda environment.

---

# 📂 Step 3 — Clone the Repository

```bash
git clone https://github.com/developer-halloweel/Cryptocurrency_Prediction.git
cd Cryptocurrency_Prediction
```

---

# 📓 Step 4 — Start Jupyter

```bash
jupyter notebook
```

A browser window should open with the repository's notebooks.

---

# ▶️ Running the Project

The repository is not a single command-line application. It is an **experimental pipeline consisting of data-processing scripts, notebooks and model-training scripts**.

The recommended workflow is:

```text
1. Collect data
       ↓
2. Process data
       ↓
3. Generate samples
       ↓
4. Store HDF5 dataset
       ↓
5. Train model
       ↓
6. Save weights/logs
       ↓
7. Run prediction
       ↓
8. Visualize results
```

---

# 1️⃣ Collect Data

Open:

```text
DataCollection.ipynb
```

Run the notebook to retrieve historical market data.

The notebook demonstrates querying the Poloniex market-data endpoint and converting the response into Pandas DataFrames.

---

# 2️⃣ Prepare the Dataset

Use:

```text
DataProcessor.ipynb
```

or:

```text
DataProcessor.py
```

The preprocessing stage generates historical input sequences and future target sequences.

The processed dataset is stored in HDF5 format.

---

# 3️⃣ Generate Historical Samples

The reusable sampler is:

```text
PastSampler.py
```

It creates:

```text
Past observations → Future observations
```

using either sliding or non-sliding windows.

---

# 4️⃣ Train LSTM

Run:

```bash
python LSTM.py
```

The LSTM script loads the prepared HDF5 dataset, constructs the recurrent neural network, and trains it using Adam + MSE.

Training logs are written using Keras's `CSVLogger`.

---

# 5️⃣ Train GRU

Run:

```bash
python GRU.py
```

The GRU script loads the prepared dataset and trains a GRU model using the same general training/validation methodology.

---

# 6️⃣ Train CNN

Run:

```bash
python CNN.py
```

The CNN script constructs a 1D convolutional network and trains it against the prepared time-series dataset.

---

# 7️⃣ Generate Predictions

Once appropriate model weights have been generated, the prediction workflow can be run through:

```bash
python Prediction.py
```

The prediction script loads trained weights and generates predictions for the validation dataset.

---

# 📈 Running the Visualization Notebooks

The repository includes dedicated visualization notebooks:

```text
Plot_LSTM.ipynb
Plot_GRU.ipynb
Plot_CNN.ipynb
```

These notebooks are intended to visualize the performance of the respective models.

Additional analysis is available through:

```text
Baseline.ipynb
LinearRegression.ipynb
PlotTest.ipynb
PlotRegularization.ipynb
BoxPlot.ipynb
```

---

# 🖥️ GPU Support

The original models contain explicit TensorFlow GPU configuration.

For example:

```python
config = tf.ConfigProto()
config.gpu_options.allow_growth = True
set_session(tf.Session(config=config))
```

The recurrent implementations also use:

```python
CuDNNLSTM
CuDNNGRU
```

when appropriate.

The original experiments reported that CNN training could be performed at approximately **2 seconds per epoch on GPU**, making CNN substantially faster to train than the recurrent alternatives in that experimental setup.

---

# ⚠️ Important Compatibility Notes

## 1. This is legacy deep-learning code

The repository uses:

```text
Python 2.7
TensorFlow 1.x
Keras 2.x
```

Modern versions of:

```text
Python
TensorFlow
Keras
NumPy
Pandas
h5py
```

will not necessarily be compatible with the code without modifications.

---

## 2. Keras/TensorFlow APIs have changed

The code uses APIs such as:

```python
keras.backend.tensorflow_backend
tf.ConfigProto()
tf.Session()
CuDNNLSTM
```

These APIs are associated with the TensorFlow 1.x/Keras 2.x ecosystem.

A modernized implementation would need significant changes.

---

## 3. Dataset configurations differ

The repository contains multiple experiments.

For example:

```text
Primary documented experiment:
256 input → 16 output
```

while `DataProcessor.py` contains:

```text
50 input → 30 output
```

Therefore, always verify that the dataset loaded by a model matches the architecture and expected output dimensions.

---

## 4. Data files are required

The training scripts expect HDF5 files such as:

```text
bitcoin2015to2017_close.h5
```

or other experiment-specific datasets.

These files must exist at the paths expected by the corresponding scripts.

---

## 5. Pretrained weights are experiment-specific

`Prediction.py` loads a specific checkpoint from the `weights/` directory.

The architecture used during prediction must match the architecture used to generate that checkpoint.

---

# 🧪 Research Experiments

The repository contains more than just the three primary models.

It also explores:

### Baseline forecasting

Used to establish a minimum performance benchmark.

### Linear Regression

Used to compare deep learning against a traditional regression model.

### Regularization

Experiments with:

```text
L1
L2
Kernel regularization
Bias regularization
Activity regularization
Recurrent regularization
```

### Multiple CNN depths

The CNN experiments investigate:

```text
2-layer CNN
3-layer CNN
4-layer CNN
```

and compare ReLU and LeakyReLU activations.

### Multi-coin GRU experiments

`GRU_WF.py` contains an experimental workflow operating on:

```text
allcoin2015to2017_wf.h5
```

and iterates over partitions of the dataset while using early stopping and model checkpoints.

---

# 🧠 Understanding the Model Comparison

The three neural architectures approach the problem differently.

| Model                 | Main Strength               | Main Idea                               |
| --------------------- | --------------------------- | --------------------------------------- |
| **LSTM**              | Long-term dependencies      | Maintains recurrent memory              |
| **GRU**               | Efficient sequence modeling | Simplified recurrent architecture       |
| **CNN**               | Local temporal patterns     | Convolutional filters scan the sequence |
| **Linear Regression** | Simplicity                  | Learns linear relationships             |
| **Lag Baseline**      | Minimal complexity          | Uses historical persistence             |

This comparison is one of the main research contributions of the project.

---

# 🔬 Why LSTM Performs Well Here

Cryptocurrency prices form a time series.

A price at time `t` is related to previous observations:

```text
Price(t)
   ↑
Price(t-1)
   ↑
Price(t-2)
   ↑
Price(t-3)
   ...
```

An LSTM can maintain an internal state that carries information through the sequence.

Conceptually:

```text
Historical Sequence
        │
        ▼
 ┌───────────────┐
 │     LSTM      │
 │               │
 │ Memory State  │
 │      ↓        │
 │ Hidden State  │
 └───────┬───────┘
         │
         ▼
 Future Prices
```

This makes LSTM particularly suitable for experiments involving temporal dependencies.

---

# 🔬 Why CNN Is Still Useful

CNNs approach the problem differently.

Instead of remembering the entire sequence through recurrence, convolution filters search for local patterns.

For example:

```text
↑ ↑ ↓ ↑ ↑
```

might represent a short-term price pattern.

A convolutional filter can learn that such a pattern is associated with a particular future movement.

This explains why the project notes that the CNN architecture may be effective at capturing **local temporal dependencies**, despite the recurrent models achieving better overall results in the reported experiment.

---

# 📌 Limitations

This project should be interpreted as a **research/educational forecasting experiment**, not as a production trading system.

## 1. Historical data

The models are trained on historical data.

Past relationships do not guarantee future performance.

---

## 2. Cryptocurrency volatility

Cryptocurrency markets can undergo sudden movements caused by:

* News
* Regulation
* Market sentiment
* Large trades
* Macroeconomic events
* Exchange events
* Liquidity changes

A model trained purely on historical prices cannot directly understand many of these external factors.

---

## 3. Limited feature set

The primary forecasting experiments focus heavily on historical price sequences.

A production system could incorporate:

```text
Volume
Order-book information
Market capitalization
Technical indicators
Social sentiment
News sentiment
On-chain metrics
Macroeconomic indicators
Other cryptocurrency prices
```

---

## 4. Historical dataset age

The original dataset and experiments are based on historical cryptocurrency data from the project's development period.

The model should therefore not be interpreted as a current Bitcoin forecasting model without retraining on updated data.

---

## 5. Legacy software dependencies

The original implementation depends on outdated Python and deep-learning libraries.

Reproducing the exact environment may require a dedicated legacy environment.

---

## 6. Prediction ≠ Trading Strategy

Predicting a future price does not automatically produce a profitable trading strategy.

A real trading system would additionally need to consider:

```text
Transaction fees
Slippage
Liquidity
Position sizing
Risk management
Execution latency
Drawdown
Stop-loss rules
Portfolio allocation
```

---

# 🚀 Future Improvements

A modern version of this project could significantly extend the original research.

## 1. Upgrade the software stack

Move from:

```text
Python 2
TensorFlow 1.x
Keras 2.x
```

to:

```text
Python 3
TensorFlow 2.x / modern Keras
```

---

## 2. Add modern architectures

Potential models include:

* Bidirectional LSTM
* Stacked LSTM
* Bidirectional GRU
* Temporal Convolutional Networks
* Transformer models
* Temporal Fusion Transformer
* Time-series foundation models

---

## 3. Add more market features

Instead of using only historical price information:

```text
OHLC
Volume
Volatility
Technical indicators
Order-book depth
Funding rates
Open interest
On-chain metrics
```

could be incorporated.

---

## 4. Add sentiment analysis

Cryptocurrency prices can react strongly to public sentiment.

A future system could combine:

```text
Market Data
     +
News
     +
Social Media
     +
Sentiment
     ↓
Forecasting Model
```

---

## 5. Use walk-forward validation

Instead of a single 80/20 split:

```text
Train → Validate
       ↓
Move window
       ↓
Train → Validate
       ↓
Move window
       ↓
...
```

Walk-forward validation would provide a more realistic evaluation of time-series forecasting performance.

---

## 6. Add stronger evaluation metrics

Future versions could report:

```text
MAE
RMSE
MAPE
R²
Directional Accuracy
Maximum Drawdown
Sharpe Ratio
```

rather than relying primarily on MSE.

---

## 7. Build a modern inference application

The trained model could eventually be exposed through:

```text
FastAPI
       │
       ▼
Prediction Service
       │
       ▼
Web Dashboard
```

using technologies such as:

```text
React
Streamlit
Plotly
FastAPI
Docker
```

---

# 🏗️ Suggested Modern Architecture

A production-oriented successor to this project could look like:

```text
                 ┌─────────────────────┐
                 │ Cryptocurrency APIs │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ Data Ingestion      │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ Feature Engineering │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ Data Validation      │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ Time-Series Dataset │
                 └──────────┬──────────┘
                            │
             ┌──────────────┼──────────────┐
             ▼              ▼              ▼
          LSTM             GRU        Transformer
             │              │              │
             └──────────────┼──────────────┘
                            ▼
                 ┌─────────────────────┐
                 │ Model Evaluation    │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ Prediction API      │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ Web Dashboard       │
                 └─────────────────────┘
```

---

# 📚 Key Files at a Glance

| File                       | Purpose                                         |
| -------------------------- | ----------------------------------------------- |
| `DataCollection.ipynb`     | Collect historical cryptocurrency data          |
| `DataProcessor.py`         | Convert raw price data into sequences           |
| `DataProcessor.ipynb`      | Interactive preprocessing experiments           |
| `PastSampler.py`           | Generate historical input/future target samples |
| `PastSampler.ipynb`        | Sampling experiments                            |
| `LSTM.py`                  | Train LSTM model                                |
| `GRU.py`                   | Train GRU model                                 |
| `GRU_WF.py`                | Experimental multi-partition GRU workflow       |
| `CNN.py`                   | Train 1D CNN model                              |
| `Prediction.py`            | Load weights and generate predictions           |
| `Baseline.ipynb`           | Baseline experiment                             |
| `LinearRegression.ipynb`   | Linear Regression benchmark                     |
| `Plot_LSTM.ipynb`          | Visualize LSTM results                          |
| `Plot_GRU.ipynb`           | Visualize GRU results                           |
| `Plot_CNN.ipynb`           | Visualize CNN results                           |
| `PlotTest.ipynb`           | Test/prediction visualization                   |
| `PlotRegularization.py`    | Regularization experiments                      |
| `PlotRegularization.ipynb` | Interactive regularization analysis             |
| `BoxPlot.ipynb`            | Statistical result visualization                |
| `GAN.ipynb`                | Experimental GAN work                           |

The files above correspond to the current repository structure.

---

# 🧭 Quick Start

For someone who wants to understand the project quickly:

```bash
# Clone repository
git clone https://github.com/developer-halloweel/Cryptocurrency_Prediction.git

cd Cryptocurrency_Prediction

# Create legacy environment
conda create -n crypto_prediction python=2.7
conda activate crypto_prediction

# Install dependencies
pip install tensorflow==1.2.0
pip install keras==2.1.1
pip install pandas==0.20.3
pip install numpy==1.13.3
pip install h5py==2.7.0
pip install scikit-learn==0.19.1
pip install matplotlib
pip install jupyter

# Launch notebooks
jupyter notebook
```

Then follow:

```text
DataCollection.ipynb
        ↓
DataProcessor.ipynb
        ↓
PastSampler.ipynb
        ↓
LSTM.py / GRU.py / CNN.py
        ↓
Plot_LSTM.ipynb /
Plot_GRU.ipynb /
Plot_CNN.ipynb
```

---

# 📖 Research Context

The project is based on the idea that deep learning models can automatically learn temporal patterns from sequential cryptocurrency data without requiring every relationship to be explicitly programmed.

The three main architectures provide complementary approaches:

```text
                 Cryptocurrency Time Series
                            │
             ┌──────────────┼──────────────┐
             │              │              │
             ▼              ▼              ▼
           LSTM            GRU            CNN
             │              │              │
       Long-term        Efficient       Local temporal
       dependency       recurrence       patterns
             │              │              │
             └──────────────┼──────────────┘
                            ▼
                    Future Forecast
```

The experiments demonstrate that model selection matters: increasing model depth does not necessarily improve performance, and a relatively compact recurrent architecture can outperform deeper CNN configurations on the reported dataset.

---

# ⚠️ Disclaimer

This project is intended for **educational and research purposes**.

Cryptocurrency prices are highly volatile and difficult to predict reliably. The predictions generated by this project should **not be interpreted as financial advice, investment recommendations, or guaranteed trading signals**.

Historical model performance does not guarantee future performance.

Always perform independent research and appropriate risk assessment before making financial decisions.

---

# 📄 License

This project is released under the **MIT License**.

See [`LICENSE`](LICENSE) for the complete license text.

---

# ⭐ Conclusion

This repository demonstrates an end-to-end experimental pipeline for cryptocurrency time-series forecasting.

It covers:

```text
Data Collection
      ↓
Data Processing
      ↓
Sequence Generation
      ↓
Normalization
      ↓
HDF5 Dataset Creation
      ↓
Deep Learning
 ┌────┼────┐
LSTM GRU CNN
 └────┼────┘
      ↓
Validation
      ↓
Prediction
      ↓
Inverse Scaling
      ↓
Visualization
      ↓
Model Comparison
```

The project provides a useful foundation for understanding how **deep learning can be applied to sequential cryptocurrency data**, while also demonstrating an important machine-learning principle:

> A more complicated model is not necessarily a better model.

The experiments show that LSTM and GRU models can outperform the tested CNN and traditional baselines on the reported dataset, while CNNs offer considerably faster training and can capture local temporal structures effectively.

For anyone extending this project today, the most valuable next step would be to modernize the software stack, refresh the dataset, introduce walk-forward validation, add richer market features, and evaluate the models using both forecasting and realistic trading-oriented metrics.
