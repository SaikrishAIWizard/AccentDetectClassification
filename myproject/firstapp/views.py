from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from .forms import SignUpForm
from django.contrib.auth.forms import AuthenticationForm

import os
import torch
import librosa
from django.conf import settings
from django.shortcuts import render
from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
from .forms import AudioUploadForm
import torch.nn.functional as F


# Load saved model and feature extractor once (on server startup)
model_path = "firstapp\models\MyAccentModel"
model = AutoModelForAudioClassification.from_pretrained(model_path)
feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
#model.eval()

import torch.nn.functional as F

def predict_audio(audio_path):
    speech, sr = librosa.load(audio_path, sr=16000)
    inputs = feature_extractor(speech, sampling_rate=16000, return_tensors="pt")
    input_values = inputs.input_values.to(device)
    
    with torch.no_grad():
        outputs = model(input_values)
    
    logits = outputs.logits
    probs = F.softmax(logits, dim=-1).squeeze()  # softmax probabilities
    
    # probs[0] = confidence for class 0 (Not Indian)
    # probs[1] = confidence for class 1 (Indian)
    predicted_class_id = torch.argmax(probs).item()
    confidence_class0 = probs[0].item()
    confidence_class1 = probs[1].item()
    
    return predicted_class_id, confidence_class0, confidence_class1

def forecast(request):
    prediction_text = None
    confidence0 = None
    confidence1 = None
    audio_url = None

    if request.method == 'POST':
        form = AudioUploadForm(request.POST, request.FILES)
        if form.is_valid():
            audio_instance = form.save()
            audio_url = settings.MEDIA_URL + audio_instance.audio_file.name

            predicted_label, confidence_class0, confidence_class1 = predict_audio(
                os.path.join(audio_instance.audio_file.name)
            )

            if predicted_label == 1:
                prediction_text = "Indian accent"
            elif predicted_label == 0:
                prediction_text = "Not Indian accent"
            else:
                prediction_text = "Unknown accent"

            confidence0 = round(confidence_class0 * 100, 2)
            confidence1 = round(confidence_class1 * 100, 2)

    else:
        form = AudioUploadForm()

    return render(request, 'firstapp/forecast.html', {
        'form': form,
        'prediction': prediction_text,
        'confidence0': confidence0,
        'confidence1': confidence1,
        'audio_url': audio_url,
    })


def home(request):
    return render(request, 'home.html')

# def forecast(request):
#     return render(request, 'firstapp/forecast.html')

import pandas as pd
import json
# from django.shortcuts import render
# from django.conf import settings
# import os

def model_graphs(request):
    # Paths to your CSV files — adjust if needed
    #accuracy_csv = os.path.join(settings.BASE_DIR, 'firstapp\models\eval_accuracy.csv', 'eval_accuracy.csv')
    #loss_csv = os.path.join(settings.BASE_DIR, 'firstapp\models\eval_loss.csv', 'eval_loss.csv')

    # Load CSVs into DataFrames
    df_acc = pd.read_csv('firstapp\models\eval_accuracy.csv')
    df_loss = pd.read_csv('firstapp\models\eval_loss.csv')

    results_json_path = "firstapp\models\eval_results.json"
    with open(results_json_path) as f:
        eval_results = json.load(f)

    # Prepare accuracy data dict
    accuracy_data = {
        'steps': df_acc['train/global_step'].tolist(),
        'values': df_acc['clear-galaxy-1 - eval/accuracy'].tolist(),
        'min_values': df_acc['clear-galaxy-1 - eval/accuracy__MIN'].tolist(),
        'max_values': df_acc['clear-galaxy-1 - eval/accuracy__MAX'].tolist()
    }

    # Prepare loss data dict
    loss_data = {
        'steps': df_loss['train/global_step'].tolist(),
        'values': df_loss['clear-galaxy-1 - eval/loss'].tolist(),
        'min_values': df_loss['clear-galaxy-1 - eval/loss__MIN'].tolist(),
        'max_values': df_loss['clear-galaxy-1 - eval/loss__MAX'].tolist()
    }

    summary_data = {
    'metrics': ['F1 Score', 'Precision', 'Recall'],
    'values': [
        eval_results.get('eval_f1'),
        eval_results.get('eval_precision'),
        eval_results.get('eval_recall')
    ]
}

    context = {
        'accuracy_data': json.dumps(accuracy_data),
        'loss_data': json.dumps(loss_data),
        'summary_data': json.dumps(summary_data)
    }

    return render(request, 'firstapp/model_graphs.html', context)


def train_model(request):
    return render(request, 'firstapp/train_model.html')


def signup_view(request):
    if request.method == 'POST':
        form = SignUpForm(request.POST)
        if form.is_valid():
            form.save()
            return redirect('login')
    else:
        form = SignUpForm()
    return render(request, 'firstapp/signup.html', {'form': form})

def login_view(request):
    if request.method == 'POST':
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect('home')  # Change "home" to your home page's URL name
    else:
        form = AuthenticationForm()
    return render(request, 'firstapp/login.html', {'form': form})


def logout_view(request):
    logout(request)
    return redirect('login')
