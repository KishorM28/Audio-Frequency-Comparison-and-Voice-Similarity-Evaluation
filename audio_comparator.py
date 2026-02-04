import librosa
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

def load_and_preprocess(file_path, sr=22050):
    """Loads audio, converts to mono, and normalizes."""
    try:
        y, sr = librosa.load(file_path, sr=sr, mono=True)
        # Normalize audio to -1 to 1 range
        y = librosa.util.normalize(y)
        return y, sr
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None

def plot_frequency_domain(y1, sr1, name1, y2, sr2, name2, output_file='frequency_comparison.png'):
    """Plots the Frequency Spectrum (FFT) of both audio signals."""
    plt.figure(figsize=(12, 6))
    
    # Compute FFT for Audio 1
    fft1 = np.fft.fft(y1)
    magnitude1 = np.abs(fft1)
    frequency1 = np.linspace(0, sr1, len(magnitude1))
    
    # Compute FFT for Audio 2
    fft2 = np.fft.fft(y2)
    magnitude2 = np.abs(fft2)
    frequency2 = np.linspace(0, sr2, len(magnitude2))
    
    # Plot only the first half (positive frequencies)
    half_n1 = len(frequency1) // 2
    half_n2 = len(frequency2) // 2
    
    plt.plot(frequency1[:half_n1], magnitude1[:half_n1], label=name1, alpha=0.7)
    plt.plot(frequency2[:half_n2], magnitude2[:half_n2], label=name2, alpha=0.7)
    
    plt.title("Frequency Domain Comparison")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.legend()
    plt.grid(True)
    
    plt.savefig(output_file)
    print(f"Graph saved to {output_file}")
    plt.close()

def calculate_similarity_score(y1, sr1, y2, sr2):
    """
    Calculates similarity based on MFCC correlation.
    Returns a score between 0 (dissimilar) and 1 (identical).
    """
    # Extract MFCCs
    mfcc1 = librosa.feature.mfcc(y=y1, sr=sr1, n_mfcc=20)
    mfcc2 = librosa.feature.mfcc(y=y2, sr=sr2, n_mfcc=20)
    
    # Normalize MFCCs (cmvn) - OPTIONAL, usually done for speech recognition but can kill stationary tone features if done per-file over time
    # For global similarity, we want to compare the *average* spectral envelope.
    # So we should NOT subtract the mean before calculating the mean.
    
    # Average MFCCs over time to get a single feature vector per audio
    mfcc1_mean = np.mean(mfcc1, axis=1)
    mfcc2_mean = np.mean(mfcc2, axis=1)
    
    # Cosine Similarity
    if np.linalg.norm(mfcc1_mean) == 0 or np.linalg.norm(mfcc2_mean) == 0:
        return 0.0
        
    dot_product = np.dot(mfcc1_mean, mfcc2_mean)
    norm1 = np.linalg.norm(mfcc1_mean)
    norm2 = np.linalg.norm(mfcc2_mean)
    
    similarity = dot_product / (norm1 * norm2)
    
    # Map from [-1, 1] to [0, 1] (though usually MFCCs for similar sounds are positive correlated)
    # We'll just clip negative correlations to 0 for a "similarity score"
    similarity = max(0, similarity)
    
    return similarity

def main():
    parser = argparse.ArgumentParser(description="Audio Frequency Comparison")
    parser.add_argument("file1", help="Path to first audio file")
    parser.add_argument("file2", help="Path to second audio file")
    parser.add_argument("--output", default="frequency_comparison.png", help="Output path for the graph")
    
    args = parser.parse_args()
    
    print(f"Analyzing {args.file1} and {args.file2}...")
    
    y1, sr1 = load_and_preprocess(args.file1)
    y2, sr2 = load_and_preprocess(args.file2)
    
    if y1 is None or y2 is None:
        print("Failed to load audio files.")
        return

    # Visualization
    plot_frequency_domain(y1, sr1, os.path.basename(args.file1), y2, sr2, os.path.basename(args.file2), args.output)
    
    # Similarity
    score = calculate_similarity_score(y1, sr1, y2, sr2)
    print(f"\nSimilarity Score: {score:.4f}")
    
    # Interpretation
    if score > 0.9:
        print("Interpretation: High Similarity (Likely the same source/content)")
    elif score > 0.6:
        print("Interpretation: Moderate Similarity")
    else:
        print("Interpretation: Low Similarity (Different source/content)")

if __name__ == "__main__":
    main()
