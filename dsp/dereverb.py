import numpy as np
import librosa


def estimate_reverb_time(audio, sr, frame_size=2048):
    """
    Estimate the reverb decay time from the audio itself.
    Uses the envelope decay rate after transients.
    """
    envelope = np.abs(librosa.onset.onset_strength(y=audio, sr=sr))
    
    # Find decay segments (after peaks)
    peaks = librosa.util.peak_pick(envelope, pre_max=3, post_max=3, 
                                    pre_avg=3, post_avg=5, delta=0.1, wait=10)
    
    decay_rates = []
    for peak_idx in peaks:
        if peak_idx + 20 < len(envelope):
            segment = envelope[peak_idx:peak_idx + 20]
            if segment[0] > 0:
                decay_rate = -np.polyfit(range(len(segment)), 
                                         np.log(segment + 1e-10), 1)[0]
                decay_rates.append(decay_rate)
    
    if decay_rates:
        avg_decay = np.median(decay_rates)
        estimated_rt60 = 6.9 / (avg_decay + 1e-10)  # ln(1000) ≈ 6.9
        return np.clip(estimated_rt60, 0.1, 5.0)
    
    return 1.0


def spectral_gate_dereverb(audio, sr, 
                           strength=0.5,
                           frame_size=2048, 
                           hop_length=512):
    """
    Apply frequency-dependent gating to reduce reverb.
    
    Concept: Reverb tends to be diffuse across frequencies.
    Direct sound has clear transients and spectral peaks.
    By gating based on local spectral contrast, we preserve
    direct sound and attenuate the reverberant wash.
    """
    stft = librosa.stft(audio, n_fft=frame_size, hop_length=hop_length)
    magnitude = np.abs(stft)
    phase = np.angle(stft)
    
    # Compute spectral contrast per frame
    contrast = np.zeros_like(magnitude)
    for i in range(magnitude.shape[1]):
        frame = magnitude[:, i]
        # High contrast = clear spectral peaks = direct sound
        # Low contrast = flat spectrum = reverb
        contrast[:, i] = frame / (np.median(frame) + 1e-10)
    
    # Create mask: preserve high-contrast (direct), attenuate low-contrast (reverb)
    mask = np.tanh(contrast * strength)
    mask = np.clip(mask, 0.1, 1.0)  # Never fully zero
    
    # Smooth mask temporally to avoid artifacts
    from scipy.ndimage import uniform_filter1d
    for i in range(mask.shape[0]):
        mask[i, :] = uniform_filter1d(mask[i, :], size=3)
    
    magnitude_clean = magnitude * mask
    
    stft_clean = magnitude_clean * np.exp(1j * phase)
    return librosa.istft(stft_clean, hop_length=hop_length)


def transient_enhance_dereverb(audio, sr, 
                                transient_boost=2.0,
                                sustain_reduction=0.5):
    """
    Enhance transients and reduce sustain to minimize reverb perception.
    
    Uses harmonic-percussive separation to identify transients.
    """
    # Separate harmonic (tonal) and percussive (transient) components
    harmonic, percussive = librosa.effects.hpss(audio)
    
    # Transients are in percussive component
    # Reverb tail is mostly in harmonic component's sustain
    
    # Enhance transients, reduce sustained portions
    envelope = np.abs(librosa.onset.onset_strength(y=audio, sr=sr, hop_length=512))
    envelope_full = np.interp(
        np.linspace(0, len(envelope), len(audio)),
        np.arange(len(envelope)),
        envelope
    )
    
    # Normalize envelope
    envelope_norm = envelope_full / (np.max(envelope_full) + 1e-10)
    
    # Create gain curve: boost transients, reduce sustain
    gain = sustain_reduction + (transient_boost - sustain_reduction) * envelope_norm
    
    output = audio * gain
    
    return output / (np.max(np.abs(output)) + 1e-10)


def multi_stage_dereverb(audio, sr, 
                         spectral_strength=0.5,
                         transient_boost=1.5,
                         sustain_reduction=0.7):
    """
    Combined dereverb pipeline using multiple classical DSP techniques.
    
    Stage 1: Spectral contrast gating
    Stage 2: Transient enhancement
    """
    # Stage 1: Spectral gating
    stage1 = spectral_gate_dereverb(audio, sr, strength=spectral_strength)
    
    # Stage 2: Transient enhancement
    stage2 = transient_enhance_dereverb(stage1, sr, 
                                         transient_boost=transient_boost,
                                         sustain_reduction=sustain_reduction)
    
    return stage2