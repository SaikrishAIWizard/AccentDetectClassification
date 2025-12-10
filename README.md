# Accent Detection Classification

A Django-based web application that classifies audio accents as either **Indian** or **Non-Indian** using a fine-tuned transformer model.

## Features

- **Audio Classification**: Upload audio files and get accent classification predictions
- **Confidence Scores**: View probability scores for each accent class
- **Model Visualization**: Analyze model training metrics (accuracy, loss)
- **User Authentication**: Sign up and login functionality
- **Audio Processing**: Split long audio files into manageable chunks for processing

## Project Structure

```
AccentDetectClassification/
├── myproject/                    # Django project root
│   ├── firstapp/                 # Main Django app
│   │   ├── models/              # Pre-trained transformer model
│   │   ├── templates/           # HTML templates
│   │   ├── static/              # CSS and images
│   │   ├── views.py             # Request handlers
│   │   └── forms.py             # Django forms
│   ├── settings.py              # Django configuration
│   └── manage.py                # Django management tool
├── splitAudiofile.py            # Audio file splitter utility
├── test.py                      # Testing script
└── requirements.txt             # Dependencies
```

## Installation

1. **Clone or extract the project**
   ```bash
   cd AccentDetectClassification
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run migrations**
   ```bash
   cd myproject
   python manage.py migrate
   ```

4. **Start the development server**
   ```bash
   python manage.py runserver
   ```

5. **Access the application**
   Open your browser and go to `http://localhost:8000`

## Usage

### Audio Classification
1. Create an account or login
2. Navigate to the forecast page
3. Upload an audio file (WAV, MP3, etc.)
4. View predictions:
   - **Indian**: Predicted accent classification
   - **Non-Indian (Other)**: Alternative classification
   - Confidence scores for each class

### Audio File Splitting
Use `splitAudiofile.py` to split long audio files:
```bash
python splitAudiofile.py
```

## Technologies Used

- **Backend**: Django 5.2.4
- **ML Framework**: Hugging Face Transformers
- **Audio Processing**: Librosa, PyDub
- **Deep Learning**: PyTorch
- **Database**: SQLite

## Model Details

- **Model Type**: AutoModelForAudioClassification (Transformer-based)
- **Input**: 16kHz audio samples
- **Output**: Binary classification (Indian / Non-Indian)
- **Training Metrics**: Stored in `myproject/firstapp/models/`

## Requirements

See `requirements.txt` for complete dependencies. Key packages:
- Django 5.2.4
- transformers (Hugging Face)
- torch
- librosa
- matplotlib

## Author

Created By Saikrish - Batch 1

Python 3.10.0
