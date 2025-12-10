# Step 2: Load and preprocess the audio file
import torch
import librosa
from transformers import AutoModelForAudioClassification, AutoFeatureExtractor


def predict_audio(audio_path):
    # Load audio with librosa, resample to 16kHz
    speech, sr = librosa.load(audio_path, sr=16000)
    
    # Extract features using the loaded feature extractor
    inputs = feature_extractor(speech, sampling_rate=16000, return_tensors="pt")
    
    # Move input tensors to device (GPU/CPU)
    input_values = inputs.input_values.to(device)
    
    # Forward pass through model (disable grad for inference)
    with torch.no_grad():
        outputs = model(input_values)
    
    logits = outputs.logits
    predicted_class_id = torch.argmax(logits, dim=-1).item()
    
    return predicted_class_id

# Step 1: Load saved model and feature extractor from local directory
model_path = "./MyAccentModel"
model = AutoModelForAudioClassification.from_pretrained(model_path)
feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)

# Put model in evaluation mode and on GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()

# Example usage
audio_file_path = "C:/Users/vijay/OneDrive\Desktop/Chaitanya_Anna_Projects/batch1_Projects/MyAccentModel/sample-000007.mp3"
predicted_label = predict_audio(audio_file_path)
print(f"Predicted label: {predicted_label} (0=Not Indian, 1=Indian)")
