from pydub import AudioSegment
import os

def split_audio(audio_path, split_seconds, output_dir="output_splits"):
    # Load audio file
    audio = AudioSegment.from_file(audio_path)
    duration_ms = len(audio)  # Duration in milliseconds
    split_ms = split_seconds * 1000  # Convert seconds to milliseconds
    
    # Create output directory if not exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Split and export
    for i in range(0, duration_ms, split_ms):
        split_audio = audio[i:i+split_ms]
        split_filename = os.path.join(output_dir, f"split_{i//1000}_{(i+split_ms)//1000}.wav")
        split_audio.export(split_filename, format="wav")
        print(f"Exported {split_filename}")

# Example usage:
if __name__ == "__main__":
    audio_path = "Speak_ INDIAN Accent.mp3"  # Replace with your audio file path
    split_seconds = 5  # Split every 10 seconds
    split_audio(audio_path, split_seconds)
