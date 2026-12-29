# Real-Time Speech Recognition using Whisper

An Automatic Speech Recognition (ASR) project that explores audio signal processing, Whisper's encoder-decoder architecture and live microphone-based speech transcription.

## Project Overview

The objective of this project is to understand how raw audio signals are processed and converted into text using pretrained Whisper models.

The project follows a step-by-step approach, starting with audio fundamentals, exploring the internal working of Whisper and implementing live speech recognition.

## Project Workflow

```mermaid
flowchart TD
    A[Microphone Input] --> B[Audio Recording]
    B --> C[Audio Preprocessing]
    C --> D[Resampling to 16 kHz]
    D --> E[Log-Mel Spectrogram]
    E --> F[Whisper Encoder]
    F --> G[Audio Embeddings]
    G --> H[Whisper Decoder]
    H --> I[Text Transcription]
```

## Project Structure

| File | Description |
|------|-------------|
| 01_Audio_Fundamentals.ipynb | Audio recording, sampling and frequency analysis |
| 02_Whisper_Encoder.ipynb | Log-Mel spectrogram generation and encoder exploration |
| 03_Whisper_Decoder.ipynb | Decoder exploration and text token generation |
| 04_Real_Time_ASR.ipynb | Microphone-based speech transcription experiments |
| 05_Live_ASR.py | Initial live speech recognition implementation |
| 06_Live_ASR_Improved.py | Improved live transcription implementation |
| requirements.txt | Python dependencies |

## Implementation

### 1. Audio Fundamentals

- Generated synthetic sinusoidal signals.
- Recorded audio using a microphone.
- Explored sampling rate, amplitude and frequency.
- Visualised audio waveforms.
- Performed Fast Fourier Transform (FFT).
- Analysed frequency components using spectrograms.

### 2. Audio Preprocessing

- Processed recorded audio signals using NumPy.
- Resampled audio to 16 kHz.
- Generated Mel filter banks and Log-Mel spectrograms.
- Prepared audio features for Whisper.

### 3. Whisper Encoder

- Explored the input requirements of the Whisper encoder.
- Passed Log-Mel spectrograms through the pretrained encoder.
- Examined encoder output dimensions and audio representations.

### 4. Whisper Decoder

- Explored the decoding process.
- Examined text tokens and their representations.
- Studied how encoded audio features are converted into text.

### 5. Live Speech Recognition

- Captured speech using microphone input.
- Implemented microphone-based transcription.
- Tested speech recognition using different spoken sentences.
- Examined transcription output and processing behaviour.

## Technologies Used

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Speech Recognition | OpenAI Whisper |
| Audio Processing | NumPy, SciPy, SoundDevice, SoundFile |
| Visualisation | Matplotlib |
| Development Tools | VS Code, Jupyter Notebook |

## Installation

### Clone the repository

```bash
git clone https://github.com/Susmita-Rani/Real-Time-Speech-Recognition-using-Whisper.git
```

### Navigate to the project directory

```bash
cd Real-Time-Speech-Recognition-using-Whisper
```

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Running the Application

For the initial live speech recognition implementation:

```bash
python 05_Live_ASR.py
```

For the improved implementation:

```bash
python 06_Live_ASR_Improved.py
```

The Jupyter notebooks can be explored sequentially, starting with
`01_Audio_Fundamentals.ipynb`.

## Learning Outcomes

- Understanding digital representation of audio signals.
- Analysing audio in time and frequency domains.
- Understanding Log-Mel spectrograms.
- Exploring Transformer-based speech recognition.
- Understanding Whisper's encoder-decoder architecture.
- Implementing live microphone-based speech transcription.

## Project Status

Under active development.

## Author

**Susmita Rani**

B.S. in Statistics and Data Science  
Indian Institute of Technology Kanpur

- [LinkedIn](https://www.linkedin.com/in/susmita-rani-72596928b/)
- [GitHub](https://github.com/Susmita-Rani)

## Reference

- [OpenAI Whisper](https://github.com/openai/whisper)
