# Phase 8.14 — LSTM/GRU-based signal intelligence

Train two sequence-based automatic modulation recognition (AMR)
models without regenerating IQ or changing the Phase 7 receiver.
Read a completed Phase 8.13 CNN run, verify SHA-256 of its numeric
IQ dataset and CNN model, validate domain/class/array alignment and
independent group partitions, and preserve acquisition failures.
Input source commit, dataset/model/report hashes are recorded.

Separate models cover the ten integrated OFDM modulations (480
receiver-acquired, equalized data symbols) and the 27 single-carrier
waveform presets (1,024 raw IQ samples). OFDM symbols are not raw
time-domain IQ. The preset waveform limitations from Phase 8.7
and 8.13 remain. Neither model is an ACM controller.

## Model and training

Normalize each window to unit complex RMS, preserve chronological
order, and partition it into disjoint, eight-sample blocks (eight I
then eight Q values). This gives 60 OFDM or 128 single-carrier
sequence steps with 16 input features each. Each model uses one
unidirectional recurrent layer with 48 hidden units:
* LSTM with input, forget, candidate and output gates.
* GRU with reset, update and candidate gates (PyTorch reset-after
  convention).

Start each observation from zero recurrent state. Concatenate mean
and max pooling of hidden states across the sequence, map to class
logits and apply softmax. No labels, SNR, channel metadata, group
IDs, or decoded frame headers are supplied as model features.
Scores are uncalibrated.

Train using group-weighted cross-entropy (each acquired training
group has total weight one), AdamW, 40 epochs, learning rate 0.001,
seed 42, eight independent groups per batch. Only training groups
influence weights; no validation/test tuning or selection. Train
both models in asdr-ai with PyTorch CPU or CUDA; explicit CUDA
fails if unavailable. Native/NumPy logit parity is checked after
training. CUDA convolution/RNN TF32 is disabled to facilitate parity.
Exact cross-device reproducibility is not guaranteed.

The JSON exports contain numeric gate weights, biases, output
layer, normalization, class order and architecture. The NumPy
inference code exactly follows PyTorch gate ordering (ifgo and rzn),
without Torch or unsafe pickle. It validates shapes/finite values
and rejects mismatched domains or invalid windows. It processes
a fixed observation at a time; state is not carried between RF
frames. Streaming latency and accuracy on USRP remain unverified.

## Evaluation

Re-evaluate the existing CNN model from the input run (not retrained)
and refit the Phase 8.7 Extra Trees feature baseline on the same
training records with the original generator seed. Compare all four
algorithms on exactly the same held-out observations. Report
coverage, conditional accuracy, end-to-end correctness including
acquisition rejection, confusion matrices, macro F1, balanced
accuracy, per-class metrics and test SNR performance. No test
result is used to train or choose a production model.

Example (replace paths with actual completed Phase 8.13 runs):

    python -m adaptive_sdr.intelligence.recurrent_iq --input results/runs/cnn_ofdm_<stamp> --output results/runs/recurrent_ofdm_<stamp> --domain ofdm --device cuda
    python -m adaptive_sdr.intelligence.recurrent_iq --input results/runs/cnn_single_carrier_<stamp> --output results/runs/recurrent_single_carrier_<stamp> --domain single_carrier --device cuda

Outputs: lstm_model.json, gru_model.json, report.json, decisions.csv
(with CNN, LSTM and GRU predictions). The existing CNN run remains
unchanged. All generated results stay under the ignored results/runs
folder. No new dependencies on the user's laptop. A successful
experiment establishes executable training/export/inference and
comparison, not model superiority, live SDR recognition, or real
hardware performance.

## Local CPU smoke benchmark

Same 96 independent groups as the short Phase 8.13 benchmark, 8
epochs for each neural model, four channel scenarios, 10/25/40 dB,
8 repetitions, seed 42. Both domains had 100% test acquisition
coverage. CPU PyTorch 2.6.0.

| Domain | IQ rows | Test rows | LSTM accuracy | GRU accuracy | CNN accuracy | Extra Trees accuracy |
|---|---:|---:|---:|---:|---:|---:|
| OFDM | 960 | 180 | 22.2% | 23.9% | 27.8% | 71.1% |
| Single carrier | 2592 | 486 | 10.3% | 17.3% | 29.8% | 65.6% |

The shortened recurrent experiments underperformed both CNN and
Extra Trees. They validate the research workflow, not an improved
AMR model. The full 40-epoch user CUDA runs, calibration and further
generalization studies will determine whether the recurrent models
warrant deployment.
