# Multi-Model Speech-to-Text (ASR) Comparison
This project evaluates and compares several state-of-the-art Automatic Speech Recognition (ASR) models on both English and Turkish audio samples. It analyzes performance based on Word Error Rate (WER) and Inference Time.

File Name: ASR.ipynb

# Project Architecture
The pipeline follows a standard speech processing workflow:

Loading & Resampling: Converting audio to 16kHz mono format to match model requirements.

Feature Extraction: Generating spectrograms and visual representations of raw waveforms.

Normalization: Scaling audio arrays for neural network stability (Mean=0, Std=1).

Inference & Decoding: Utilizing different architectures including CNN, Transformer, and CTC-based decoding.

# Implemented Models
The following models and techniques were implemented and benchmarked:

# English ASR Models
Wav2Vec 2.0 (Base): A self-supervised framework for speech recognition using a CNN-based feature extractor.

Manual CTC Decoding: A rule-based implementation of Connectionist Temporal Classification (CTC) to demonstrate the logic behind token collapsing and blank symbol handling.

Whisper (Small): OpenAI’s robust Transformer-based encoder-decoder model trained on 680,000 hours of multilingual data.

HuBERT (Large): Hidden-unit BERT, which learns acoustic units through a cluster-based prediction task.

Jasper (10x5dr): NVIDIA’s high-performance CNN architecture designed for fast inference, implemented via the NeMo toolkit.

MMS (Massively Multilingual Speech): Facebook’s 1-billion parameter model capable of recognizing over 1,100 languages.

# Turkish ASR Models (Bonus)
Special evaluation for the Turkish language to test multilingual robustness:

Whisper (Small)

MMS (1B)

# Key Performance Metrics
The project generates automated reports and visualizations comparing models across two primary dimensions:

WER (Word Error Rate): Calculates the accuracy of the transcription compared to the ground truth.

Inference Time: Tracks the duration in seconds required for a complete forward pass and decoding.

# Performance Visualizations
The script automatically generates:

Bar Charts: For direct WER and Time comparisons.

Scatter Plots: To visualize the Performance vs. Speed Trade-off, helping to identify the most efficient models for production environments.

# Installation & Setup
Ensure you have a GPU-enabled environment and install the following dependencies:

pip install torch torchaudio transformers librosa soundfile jiwer nemo_toolkit[asr] evaluate

# Usage
Set your audio file paths for en_audio_path and tr_audio_path.

Run the Data Preprocessing section to generate visualizations of your audio data.

Execute model-specific cells to obtain transcriptions and performance logs.

Review the Final Comparison section for the generated summary tables and plots.

# Hardware Management
The project includes a clean_memory() utility using gc.collect() and torch.cuda.empty_cache(). This ensures that heavy models (like MMS 1B or HuBERT Large) do not cause Out-of-Memory (OOM) errors on consumer-grade GPUs.
