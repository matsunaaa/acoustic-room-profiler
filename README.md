# Acoustic Room Profiler

A digital signal processing tool that extracts room acoustics from recordings and applies them to dry audio using convolution — the same mathematical operation used in professional reverb plugins.

## What It Does

1. **Extracts Impulse Responses**: Upload a recording of a balloon pop or clap in any room, and the tool extracts the room's acoustic fingerprint.

2. **Analyzes Room Acoustics**: Calculates RT60 (reverberation time), frequency response, clarity index, and early decay time.

3. **Applies Convolution**: Convolve any dry audio with the extracted IR to make it sound like it was recorded in that space.

## The DSP

### Convolution Theorem

The core of this tool is the **Convolution Theorem**, which states:
```
Convolution in time domain = Multiplication in frequency domain
```
This allows us to compute convolution in O(N log N) time using FFT, rather than O(N²) with direct computation.

### Implementation

```python
def convolve_fft(signal, ir):
    output_length = len(signal) + len(ir) - 1
    fft_size = next_fast_len(output_length)
    
    signal_fft = np.fft.fft(signal, fft_size)
    ir_fft = np.fft.fft(ir, fft_size)
    
    convolved_fft = signal_fft * ir_fft
    
    return np.real(np.fft.ifft(convolved_fft)[:output_length])
```
### Acoustic Measurements

- **RT60**: Time for sound to decay 60 dB, calculated via Schroeder backward integration
- **EDT**: Early Decay Time, based on first 10 dB of decay
- **C80**: Clarity index, ratio of early (< 80ms) to late energy

## Installation

```bash
git clone https://github.com/matsunaaa/acoustic-room-profiler.git
cd acoustic-room-profiler
pip install -r requirements.txt
streamlit run app.py
```

## Usage

1. **Extract IR**: Upload a room recording containing an impulsive sound
2. **Analyze**: View RT60, frequency response, and decay curves
3. **Apply**: Upload dry audio and convolve it with the extracted IR
4. **Export**: Download the processed audio

## Project Structure

```
acoustic-room-profiler/
├── app.py                 # Streamlit web interface
├── dsp/
│   ├── convolution.py     # FFT convolution, overlap-add
│   ├── ir_extraction.py   # Impulse response processing
│   └── analysis.py        # RT60, frequency analysis
├── visualization/
│   └── plots.py           # Plotly visualizations
├── utils/
│   └── audio_io.py        # Audio loading/saving
└── requirements.txt
```

## Technical References

- Schroeder, M.R. (1965). "New Method of Measuring Reverberation Time"
- Smith, J.O. "Mathematics of the Discrete Fourier Transform"
- ISO 3382-1:2009 "Measurement of room acoustic parameters"

## Sample irs & vocals sources:
- https://www.openairlib.net/
- https://www.echothief.com/
- https://freesound.org/