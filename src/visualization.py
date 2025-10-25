import matplotlib.pyplot as plt
import pandas as pd

def plot_vibration(df, save_path):
    plt.figure(figsize=(8,5))
    plt.scatter(df['vibration_frequency'], df['vibration_amplitude'], c=df['failure'], cmap='viridis', alpha=0.7)
    plt.title('Vibration Frequency vs Amplitude (color=Failure)')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude')
    plt.colorbar(label='Failure')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
