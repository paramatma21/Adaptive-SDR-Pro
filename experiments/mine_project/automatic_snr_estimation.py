
import numpy as np

# Number of known pilot symbols
NUM_PILOTS = 10000

# Simulation-only channel conditions
SIMULATED_NOISE_STD = 0.2

# Generate reproducible pilot symbols
rng = np.random.default_rng(42)

# BPSK pilots: either -1 or +1
pilots = rng.choice([-1.0, 1.0], size=NUM_PILOTS)
tx = pilots.astype(np.complex128)

# Simulate complex Gaussian channel noise
noise = (
    rng.normal(0, SIMULATED_NOISE_STD, NUM_PILOTS)
    + 1j * rng.normal(0, SIMULATED_NOISE_STD, NUM_PILOTS)
)

# Received symbols
rx = tx + noise

# Receiver: estimate channel gain using pilots
channel_gain = np.vdot(tx, rx) / np.vdot(tx, tx)

# Estimate signal and residual noise power
estimated_signal = channel_gain * tx
residual = rx - estimated_signal

signal_power = np.mean(np.abs(estimated_signal) ** 2)
noise_power = np.mean(np.abs(residual) ** 2)

# Estimate SNR
snr_linear = signal_power / noise_power
snr_db = 10 * np.log10(snr_linear)

print("===== AUTOMATIC SNR ESTIMATION =====")
print(f"Number of pilots: {NUM_PILOTS}")
print(f"Estimated channel gain: {channel_gain:.4f}")
print(f"Estimated signal power: {signal_power:.6f}")
print(f"Estimated noise power: {noise_power:.6f}")
print(f"Automatically estimated SNR: {snr_db:.2f} dB")
