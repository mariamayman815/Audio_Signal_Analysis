from src.audio_loader import loadAudio
import numpy as np
# import matplotlib as plt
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

threshold = 0.3 * np.max(frame_rms)
active_frames = frame_rms>threshold
active_count = np.sum(active_frames)
low_energy_count=len(frame_rms)-active_count
active_percentage = np.mean(active_frames)*100


print("Sample Rate:", sample_rate)
print("Audio Shape:", audio.shape)       # one dimention if audio mono(one voice channel) two direction if audio stereo(two voice channel)
print("Number of Samples:", len(audio))
print("Duration:",duration,"seconds")



plt.figure(figsize=(12, 4))
plt.plot(time, audio)

plt.title("Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.grid()
plt.tight_layout()
plt.show()



print("Maximum Amplitude:", maximum)
print("Minimum Amplitude:", minimum)
print("Mean:", mean)
print("RMS:", rms)



print("Number of Frames:", len(frame_rms))
print("Frame RMS:", frame_rms)



plt.figure(figsize=(12,4))
plt.plot(frame_times,frame_rms)
plt.title("Short-Time RMS")
plt.xlabel("Time (seconds)")
plt.ylabel("RMS Energy")
plt.grid()
plt.tight_layout()
plt.show()



print("Threshold:", threshold)
print("Active Frames:", active_count)
print("Low-Energy Frames:", low_energy_count)
print("Active Percentage:", active_percentage)



plt.figure(figsize=(12, 4))

plt.plot(frame_times, frame_rms, label="Short-Time RMS")

plt.axhline(
    y=threshold,
    color="red",
    linestyle="--",
    label="Threshold"
)

plt.scatter(
    frame_times[active_frames],
    frame_rms[active_frames],
    label="Active Frames",
    s=12
)

plt.title("Energy-Based Voice Activity Detection")
plt.xlabel("Time (seconds)")
plt.ylabel("RMS Energy")

plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
