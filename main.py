from src.audio_loader import loadAudio
from src.signal_operations import delay_signal,advance_signal,convolve_signals
from src.filtering import fir_filter
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt


audio,sample_rate=loadAudio("audio/original/sample.wav")
num_samples = len(audio)
duration = num_samples / sample_rate
time = np.arange(num_samples)/sample_rate

maximum=np.max(audio)
minimum=np.min(audio)
mean=np.mean(audio)
rms=np.sqrt(np.mean(audio**2))

frame_length=1024    # number of samples in each frame
hop_length=512       # number of samples which we move before next frame
frame_rms = []

for start in range(0,len(audio)-frame_length+1,hop_length):

    frame=audio[start:start+frame_length]
    current_rms=np.sqrt(np.mean(frame**2))
    frame_rms.append(current_rms)

frame_rms=np.array(frame_rms)
frame_times=(np.arange(len(frame_rms))*hop_length+frame_length/2)/sample_rate 

# Voice Activity Detection (VAD)
# what is threshold? it's a limit we choose to compare it with rms value
# if RMS > Threshold --> classify the frame as an Active frame else classify as a Low energy frame
# Threshold Trade-off,False Positive,False Negative----> the real VAD don't depend on Threshold constant and simple like that


threshold = 0.3 * np.max(frame_rms)
active_frames = frame_rms>threshold
active_count = np.sum(active_frames)
low_energy_count=len(frame_rms)-active_count
active_percentage = np.mean(active_frames)*100




delay_seconds=0.1
delay_samples=int(delay_seconds*sample_rate)
delayed_audio = delay_signal(audio, delay_samples)
original_time = np.arange(len(audio)) / sample_rate
delayed_time = np.arange(len(delayed_audio)) / sample_rate

advance_seconds = 0.1
advance_samples = int(advance_seconds * sample_rate)
advanced_audio = advance_signal(audio, advance_samples)



impulse_response = np.array([0.5, 0.5])
convolved_audio = convolve_signals(audio, impulse_response)




coefficients = np.array([0.5, 0.5])
filtered_audio = fir_filter(audio, coefficients)



# print("Original samples:", len(audio))
# print("Filtered samples:", len(filtered_audio))

# print("Sample Rate:", sample_rate)
# print("Audio Shape:", audio.shape)       # one dimention if audio mono(one voice channel) two direction if audio stereo(two voice channel)
# print("Number of Samples:", len(audio))
# print("Duration:",duration,"seconds")



# plt.figure(figsize=(12, 4))
# plt.plot(time, audio)

# plt.title("Audio Waveform")
# plt.xlabel("Time (seconds)")
# plt.ylabel("Amplitude")

# plt.grid()
# plt.tight_layout()
# plt.show()



# print("Maximum Amplitude:", maximum)
# print("Minimum Amplitude:", minimum)
# print("Mean:", mean)
# print("RMS:", rms)



# print("Number of Frames:", len(frame_rms))
# print("Frame RMS:", frame_rms)



# plt.figure(figsize=(12,4))
# plt.plot(frame_times,frame_rms)
# plt.title("Short-Time RMS")
# plt.xlabel("Time (seconds)")
# plt.ylabel("RMS Energy")
# plt.grid()
# plt.tight_layout()
# plt.show()



# print("Threshold:", threshold)
# print("Active Frames:", active_count)
# print("Low-Energy Frames:", low_energy_count)
# print("Active Percentage:", active_percentage)



# plt.figure(figsize=(12, 4))

# plt.plot(frame_times, frame_rms, label="Short-Time RMS")

# plt.axhline(
#     y=threshold,
#     color="red",
#     linestyle="--",
#     label="Threshold"
# )

# plt.scatter(
#     frame_times[active_frames],
#     frame_rms[active_frames],
#     label="Active Frames",
#     s=12
# )

# plt.title("Energy-Based Voice Activity Detection")
# plt.xlabel("Time (seconds)")
# plt.ylabel("RMS Energy")

# plt.legend()
# plt.grid()
# plt.tight_layout()
# plt.show()



# print("Original samples:", len(audio))
# print("Delayed samples:", len(delayed_audio))
# print("Delay samples:", delay_samples)

# plt.figure(figsize=(12, 6))
# plt.subplot(2, 1, 1)
# plt.plot(original_time, audio)
# plt.title("Original Audio")
# plt.xlabel("Time (seconds)")
# plt.ylabel("Amplitude")
# plt.subplot(2, 1, 2)
# plt.plot(delayed_time, delayed_audio)
# plt.title("Delayed Audio")
# plt.xlabel("Time (seconds)")
# plt.ylabel("Amplitude")
# plt.tight_layout()
# plt.show()



# print("Original samples:", len(audio))
# print("Advanced samples:", len(advanced_audio))
# print("Advance samples:", advance_samples)




# print("Original samples:", len(audio))
# print("Convolved samples:", len(convolved_audio))
# plt.figure(figsize=(12, 6))

# plt.subplot(2, 1, 1)
# plt.plot(audio[:500])
# plt.title("Original Audio")
# plt.ylabel("Amplitude")

# plt.subplot(2, 1, 2)
# plt.plot(convolved_audio[:500])
# plt.title("Convolved Audio")
# plt.ylabel("Amplitude")

# plt.tight_layout()
# plt.show()

# plt.figure(figsize=(12, 6))

# plt.subplot(2, 1, 1)
# plt.plot(audio[:500])
# plt.title("Original Audio")

# plt.subplot(2, 1, 2)
# plt.plot(filtered_audio[:500])
# plt.title("FIR Filtered Audio")

# plt.tight_layout()
# plt.show()

# Noise Reduction Experiment

# test_sample_rate = 1000
# test_duration = 1

# test_time = np.arange(
#     0,
#     test_duration,
#     1 / test_sample_rate
# )

# # Original clean signal
# clean_signal = np.sin(2 * np.pi * 10 * test_time)

# # Generate random noise
# noise = np.random.normal(
#     0,
#     0.3,
#     len(clean_signal)
# )

# # Add noise
# noisy_signal = clean_signal + noise

# # Moving Average Filter
# coefficients = np.ones(5) / 5

# filtered_signal = fir_filter(
#     noisy_signal,
#     coefficients
# )

# # Plot results
# plt.figure(figsize=(12, 8))

# plt.subplot(3, 1, 1)
# plt.plot(test_time, clean_signal)
# plt.title("Clean Signal")

# plt.subplot(3, 1, 2)
# plt.plot(test_time, noisy_signal)
# plt.title("Noisy Signal")

# plt.subplot(3, 1, 3)
# plt.plot(test_time, filtered_signal[:len(clean_signal)])
# plt.title("Filtered Signal")

# plt.tight_layout()
# plt.show()

# Noise Reduction

coefficients = np.ones(5) / 5

filtered_audio = fir_filter(audio, coefficients)

filtered_audio = filtered_audio[:len(audio)]

# Save filtered audio
sf.write(
    "audio/processed/filtered_sample.wav",
    filtered_audio,
    sample_rate
)

print("Original samples:", len(audio))
print("Filtered samples:", len(filtered_audio))
print("Audio saved successfully!")

