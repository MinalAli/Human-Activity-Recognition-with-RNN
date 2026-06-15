# Human-Activity-Recognition-with-RNN
A GRU-based neural network that classifies six human activities (walking, sitting, standing, etc.) from smartphone accelerometer and gyroscope data using the UCI HAR dataset. Built in PyTorch. 
# Human Activity Recognition with an RNN

A GRU-based recurrent neural network that classifies six human activities (walking, sitting, standing, and more) from raw smartphone accelerometer and gyroscope signals, using the UCI HAR dataset. Built end-to-end in PyTorch to demonstrate a hands-on introduction to sequence modeling with RNNs.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1UKZ32c2vjW82DlkFCMIhzlns-DfdIoyz?usp=sharing)

**Tech stack:** Google Colab · Python · PyTorch · NumPy · scikit-learn


## What is an RNN?

**RNN (Recurrent Neural Network):** a network for sequential data. It reads a sequence one step at a time and keeps a *hidden state* (memory) that carries information forward, reusing the same weights at each step. After the last step, that memory summarizes the whole sequence. LSTM and GRU are improved versions that remember longer.

**Why use them:** because order matters. They model dependencies over time, handle variable-length inputs, stay compact (shared weights), and can run on streaming data as it arrives.

**Examples:** speech recognition, text/translation, time-series forecasting, ECG/EEG signals, predictive maintenance, and activity recognition (this project).

**Benefits:** capture temporal context, flexible input/output shapes, memory-efficient, work incrementally on live data.

**For autonomous systems:**
- Sensor streams (IMU, LiDAR, GPS) are sequences — exactly what RNNs handle.
- Trajectory prediction for planning and collision avoidance.
- Sensor fusion / state estimation from noisy time series.
- Anomaly & fault detection (e.g. an LSTM autoencoder spotting sensor spoofing or adversarial attacks).
- Real-time onboard inference at constant memory cost — fits embedded robot/drone compute.

<img width="2720" height="1280" alt="rnn_unrolled_hidden_state_flow" src="https://github.com/user-attachments/assets/51ebd641-ab1e-429d-a6ee-8efb3373e704" />

> Horizontal arrows carry the hidden state  the same cell is reused at every step.

In this HAR project, each `xₜ` is the 9 sensor readings at one timestep, and there are 128 of them per window. The GRU is just a smarter version of a basic RNN cell — its "gates" let it hold onto useful information across all 128 steps instead of forgetting early readings.


## 1. Project Overview

**Goal:** Learn how recurrent neural networks work by building one end-to-end on real, publicly available sensor data.

**What it does:** Given 2.56 seconds of motion-sensor readings from a smartphone worn at the waist, the model predicts which of six activities the person was doing:

`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`.

**Final result:** **89.55%** accuracy on test data the model never saw during training in line with published RNN baselines on this dataset.

**Run it:** [Open the notebook in Google Colab](https://colab.research.google.com/drive/1UKZ32c2vjW82DlkFCMIhzlns-DfdIoyz?usp=sharing)


## 2. Why This Project and This Dataset

A good RNN project needs three things, and this one hits all of them:

1. **A genuine sequence to learn from.** RNNs exist to process data that unfolds over time. The dataset gives us exactly that: each example is 128 sensor readings in a row.
2. **A publicly available, clean dataset.** The UCI Human Activity Recognition (HAR) dataset is free, well-documented, and already split into train/test sets, so almost no time is spent on data wrangling.
3. **A small enough scale to train in seconds.** Roughly 10,000 short windows and a tiny model mean training finishes in well under a minute on a GPU.

It is also relevant to **autonomous and cyber-physical systems**: the accelerometer and gyroscope used here are the same inertial measurement unit (IMU) sensors found on robots, drones, and vehicles, and "classify a state from a stream of sensor readings" is a core pattern in that domain.

### Why raw signals instead of the feature table

The dataset ships in two forms, and the choice between them matters for this project:

- **Feature table (`X_train.txt`):** 561 hand-engineered numbers per window (means, maxes, frequency-domain energies, etc.). The time dimension has already been collapsed into static summary statistics.
- **Raw inertial signals (`Inertial Signals/` folder):** the full `128 timesteps × 9 channels` per window, with the sequence intact.

We deliberately use the **raw signals**. An RNN's entire purpose is to read a sequence step by step and build up an internal memory of it. The feature table has no sequence left to read, so an RNN learns nothing special from it. The raw signals are what let us actually see the RNN concept in action. The giveaway that you loaded the right data is the array shape: `(7352, 128, 9)` — three dimensions, with the `128` time axis in the middle. The feature table would be `(7352, 561)` — two dimensions, no time.



## 3. Background Concepts

**Recurrent Neural Network (RNN):** A model that processes a sequence one element at a time while carrying forward a "hidden state" a small block of numbers acting as memory. At each timestep it updates that memory using the current input plus what it remembered from before. After the last step, the final memory is a compressed summary of the whole sequence.

**GRU (Gated Recurrent Unit):** A specific, well-behaved type of RNN. Plain RNNs struggle to remember information across many timesteps (the "vanishing gradient" problem). A GRU adds small internal "gates" that decide what to keep and what to forget, so it handles longer sequences much better. It is simpler than the related LSTM but performs similarly on tasks like this one.

**Hidden state:** The RNN's running memory. Here it is 64 numbers wide (`hidden_size=64`). After reading all 128 timesteps, this 64-number vector summarizes the motion window.

**Classification head:** A single fully-connected (`Linear`) layer that turns the final 64-number summary into 6 scores — one per activity. The highest score is the prediction.

**Why this shape  `(batch, time, features)`:** PyTorch RNNs expect data as `(batch_size, sequence_length, num_features)`. Our windows are `(64, 128, 9)` per batch: 64 windows at a time, 128 timesteps each, 9 sensor channels per timestep.



## 4. The Dataset in Detail

The UCI HAR dataset was collected from 30 volunteers (aged 19–48) who wore a Samsung Galaxy S II on the waist while performing the six activities. Key facts:

- **Sensors:** 3-axis accelerometer + 3-axis gyroscope, sampled at **50 Hz**.
- **Windowing:** signals were cut into **2.56-second windows = 128 readings**, with 50% overlap between consecutive windows.
- **9 channels per window:** body acceleration (x, y, z), gyroscope (x, y, z), and total acceleration (x, y, z). "Total" = body motion + gravity; "body" has gravity filtered out.
- **Total examples:** 10,299 windows.
- **Train/test split:** done by person (70% / 30%), so the test subjects are different people from the training subjects — a fair test of generalization.
  - Train: **7,352** windows
  - Test: **2,947** windows
- **Labels:** 1–6 in the files (we shift them to 0–5 for PyTorch).

**Training-set class balance** (roughly even, which is what we want):

| Label | Activity            | Windows |
|------:|---------------------|--------:|
| 0     | WALKING             | 1226    |
| 1     | WALKING_UPSTAIRS    | 1073    |
| 2     | WALKING_DOWNSTAIRS  | 986     |
| 3     | SITTING             | 1286    |
| 4     | STANDING            | 1374    |
| 5     | LAYING              | 1407    |



## 5. Environment Setup

- **Platform:** Google Colab (no local install needed; PyTorch and scikit-learn come pre-installed).
- **Optional GPU:** `Runtime → Change runtime type → T4 GPU`. The model is tiny, so CPU also works — GPU just makes training near-instant.



## 6. Step-by-Step Code Explanation

The full, cell-by-cell code walkthrough

➡️ [Open the notebook in Google Colab](https://colab.research.google.com/drive/1UKZ32c2vjW82DlkFCMIhzlns-DfdIoyz?usp=sharing)



## 7. Results and Interpretation

- **Headline metric:** **89.55%** test accuracy, matching known RNN baselines on this dataset.
- **The expected error pattern:** the largest confusion is between **SITTING** and **STANDING**. This makes physical sense — to a sensor at the waist, both are nearly motionless postures, so their signals look almost identical. The walking variants (level / upstairs / downstairs) occasionally mix with each other for similar reasons.
- **Takeaway:** the model learned to separate *dynamic* activities (the three walking types) from *static* ones (sitting, standing, laying) very reliably, and most remaining errors are between activities that are genuinely hard to tell apart from waist motion alone.

<img width="1909" height="111" alt="Screenshot from 2026-06-15 10-40-44" src="https://github.com/user-attachments/assets/e3ee9fa6-081c-4276-9dd7-045dc50d3e18" />



## 8. Next Steps and Extensions

Quick experiments to deepen understanding, each only a few minutes:

- **Swap GRU → LSTM:** change `nn.GRU` to `nn.LSTM` in Cell 8 and retrain. Compare accuracy and training behavior. (Note: an LSTM returns `(h, c)` as its state, so adjust the `forward` unpacking accordingly.)
- **Widen the memory:** set `hidden_size=128` and see whether accuracy improves.
- **Stack layers:** add `num_layers=2` to the GRU for a deeper model.
- **Add a validation split:** carve a slice off the training set to monitor overfitting, rather than only checking the test set at the end.
- **Plot the learning curve:** store losses per epoch and visualize them.


## 9. Mini Glossary

- **Epoch:** one full pass over all training data.
- **Batch:** a small group of examples processed together (here, 64).
- **Hidden state:** the RNN's running memory vector.
- **Gradient:** a signal indicating how to change each weight to reduce error.
- **Overfitting:** when a model memorizes training data instead of learning general patterns; caught by comparing train vs. test performance.
- **Data leakage:** accidentally letting test information influence training (e.g., using test statistics for normalization), which produces misleadingly high scores.
