# Beat tracking example
import librosa
import matplotlib.pyplot as plt
import soundfile as sf

# 1. Get the file path to an included audio example
filename = 'src/assets/audio/sample.mp3'

# 2. Load the audio as a waveform `y`
#    Store the sampling rate as `sr`
y, sr = librosa.load(filename)

# 3. Run the default beat tracker
tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)

print('Estimated tempo: {:.2f} beats per minute'.format(tempo[0]))

# 4. Convert the frame indices of beat events into timestamps
beat_times = librosa.frames_to_time(beat_frames, sr=sr)

# print('Beat times: {}'.format(beat_times))

audio_data, sampling_rate = librosa.load(filename, sr=22050)

print(f"Audio data shape: {audio_data.shape}")
print(f"Sampling rate: {sampling_rate}")


duration = librosa.get_duration(y=audio_data, sr=sampling_rate)
print(f"Duration of the audio: {duration:.2f} seconds")


# # Plot the waveform and beat times
# max_amplitude = max(abs(audio_data))
# print(f"Maximum amplitude: {max_amplitude}")
# plt.figure(figsize=(14, 5))
# librosa.display.waveshow(audio_data, sr=sampling_rate, alpha=0.5)
# plt.vlines(beat_times, -max_amplitude, max_amplitude, color='r', alpha=0.9, linestyle='--', label='Beats')
# plt.title('Waveform with Beat Times')
# plt.xlabel('Time (s)')
# plt.ylabel('Amplitude')
# plt.legend()
# plt.savefig('src/assets/image/beat_times.png')
# print("Plot saved as 'src/assets/image/beat_times2.png'")



# Featrue extraction example

# # MFCCs
# mfccs = librosa.feature.mfcc(y=audio_data, sr=sampling_rate, n_mfcc=2)
# print(f"MFCCs shape: {mfccs.shape}")

# plt.figure(figsize=(10, 4))
# librosa.display.specshow(mfccs, x_axis='time')
# plt.colorbar()
# plt.title('MFCC')
# plt.tight_layout()
# plt.savefig('src/assets/image/mfcc/mfcc2.png')
# print("Plot saved as 'src/assets/image/mfcc/mfcc.png'")


# #Chroma features

# plt.figure(figsize=(10, 4))
# chroma = librosa.feature.chroma_stft(y=audio_data, sr=sampling_rate)
# librosa.display.specshow(chroma, x_axis='time', y_axis='chroma')
# plt.colorbar()
# plt.title('Chroma STFT')
# plt.tight_layout()
# plt.savefig('src/assets/image/chroma/chroma_stft2.png')
# print("Plot saved as 'src/assets/image/chroma/chroma_stft2.png'")


# # Contrast
# t = librosa.feature.spectral_contrast(y=audio_data, sr=sampling_rate)
# plt.figure(figsize=(10, 4))
# librosa.display.specshow(t, x_axis='time')
# plt.colorbar()
# plt.title('Spectral Contrast')
# plt.tight_layout()
# plt.savefig('src/assets/image/contrast/contrast2.png')
# print("Plot saved as 'src/assets/image/contrast/contrast2.png'")

# RMS energy
rms = librosa.feature.rms(y=audio_data)[0]
times = librosa.times_like(rms, sr=sampling_rate)
plt.figure(figsize=(10, 4))
# librosa.display.specshow(rms, x_axis='time')
plt.plot(times, rms, label='RMS Energy', color='blue')
plt.ylabel('Amplitude (Energy)')
plt.xlabel('Time (s)')
plt.legend()
# plt.colorbar()
plt.title('RMS Energy')
# plt.tight_layout()
plt.savefig('src/assets/image/rms/rms.png')
print("Plot saved as 'src/assets/image/rms/rms.png'")


# # Tonnetz
# tonnetz = librosa.feature.tonnetz(y=audio_data, sr=sampling_rate)
# plt.figure(figsize=(10, 4))
# librosa.display.specshow(tonnetz, x_axis='time')
# plt.colorbar()
# plt.title('Tonnetz')
# plt.tight_layout()
# plt.savefig('src/assets/image/tonnetz/tonnetz2.png')
# print("Plot saved as 'src/assets/image/tonnetz/tonnetz2.png'")


# # Spectral centroid
# spectral_centroid = librosa.feature.spectral_centroid(y=audio_data, sr=sampling_rate)
# plt.figure(figsize=(10, 4))
# librosa.display.specshow(spectral_centroid, x_axis='time')
# plt.colorbar()
# plt.title('Spectral Centroid')
# plt.tight_layout()
# plt.savefig('src/assets/image/spectral_centroid/spectral_centroid.png')
# print("Plot saved as 'src/assets/image/spectral_centroid/spectral_centroid2.png'")


# # Manipulate audio data
# # Time-stretching
y_stretched = librosa.effects.time_stretch(audio_data, rate=1.5)
print(f"Time-stretched audio shape: {y_stretched.shape}")

# # resampling
new_sr = 16000 
new_audio = librosa.resample(y=audio_data, orig_sr=sampling_rate, target_sr=new_sr)
output_path = 'src/assets/audio/resample/resampled_audio2.wav'
sf.write(output_path, new_audio, new_sr)
print(f"Original shape: {audio_data.shape}")
print(f"New shape: {new_audio.shape}")