import numpy as np
import matplotlib.pyplot as plt


sample_rate=1000
duration=0.08  #1-->0.08
time=np.arange(0,duration,1/sample_rate)
frequency_1=50
frequency_2=120
signal_1=np.sin(2*np.pi*frequency_1*time)
signal_2=np.sin(2*np.pi*frequency_2*time)
signal=signal_1+signal_2
num_samples=len(signal)
fft_result=np.fft.rfft(signal)
frequencies=np.fft.rfftfreq(num_samples,d=1/sample_rate)
magnitude = np.abs(fft_result) * 2 / num_samples
magnitude[0] /= 2

# Frequency Resolution
# when we apply FFT we didn't get every possiple frequencies continuously but we get points frequencies independent it's calle frequencies bins
# the space between every frequency bin is called Frequency Resolution 
# Spectral Leakage

for i in range(len(frequencies)):
    if magnitude[i] > 0.01:
        print(f"Frequency: {frequencies[i]:.1f} Hz, Magnitude: {magnitude[i]:.4f}")

plt.figure(figsize=(12, 8))
plt.subplot(2, 1, 1)
plt.plot(time, signal)
plt.title("Combined Signal - Time Domain")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()
plt.subplot(2, 1, 2)
plt.plot(frequencies, magnitude)
plt.title("Frequency Spectrum")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.grid()
plt.tight_layout()
plt.show()
