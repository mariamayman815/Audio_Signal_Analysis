import soundfile as sf


def loadAudio(file_path):
              
              audio,sample_rate=sf.read(file_path)

              return audio,sample_rate

