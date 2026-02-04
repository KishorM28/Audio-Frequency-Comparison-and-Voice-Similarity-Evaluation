import numpy as np
import soundfile as sf
import os

def generate_tone(file_path, frequency=440, duration=3.0, sr=22050):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Generate a sine wave
    audio = 0.5 * np.sin(2 * np.pi * frequency * t)
    
    # Add some noise to make it realistic
    noise = 0.05 * np.random.normal(size=len(audio))
    audio = audio + noise
    
    sf.write(file_path, audio, sr)
    print(f"Generated {file_path} with {frequency}Hz tone.")

def main():
    if not os.path.exists('data'):
        os.makedirs('data')
        
    # Generate two similar audios (diff freq)
    generate_tone('data/sample1.wav', frequency=440) # A4
    generate_tone('data/sample2.wav', frequency=445) # Slightly off A4
    
    # Generate a different audio
    generate_tone('data/sample3.wav', frequency=880) # A5 (Octave up)

if __name__ == "__main__":
    main()
