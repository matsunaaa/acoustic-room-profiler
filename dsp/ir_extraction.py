import numpy as np


def extract_impulse_response(recording, sr,
                              onset_threshold_db=-20,
                              trim_length_sec=None,
                              normalize=True,
                              fade_out_ms=50):
    """
    Extract a clean impulse response from a room recording.
    
    Takes a recording of an impulsive sound (balloon pop, clap, starter pistol)
    in a room and extracts the room's acoustic fingerprint by:
    1. Detecting the onset of the impulse
    2. Trimming silence before the impulse
    3. Optionally limiting the decay tail length
    4. Applying a fade-out to prevent clicks
    5. Normalizing the amplitude
    
    Parameters
    ----------
    recording : np.array
        Raw recording containing the impulse
    sr : int
        Sample rate in Hz
    onset_threshold_db : float
        Detection threshold relative to peak (dB)
    trim_length_sec : float or None
        Maximum IR length in seconds, None for no limit
    normalize : bool
        Whether to normalize output to peak = 1.0
    fade_out_ms : float
        Fade out duration at tail end (milliseconds)
        
    Returns
    -------
    np.array : Extracted impulse response
    """
    threshold_linear = 10 ** (onset_threshold_db / 20) * np.max(np.abs(recording))
    
    onset_idx = 0
    for i, sample in enumerate(recording):
        if np.abs(sample) > threshold_linear:
            pre_samples = int(0.002 * sr)
            onset_idx = max(0, i - pre_samples)
            break
    
    ir = recording[onset_idx:].copy()
    
    if trim_length_sec is not None:
        max_samples = int(trim_length_sec * sr)
        if len(ir) > max_samples:
            ir = ir[:max_samples]
    
    fade_samples = int(fade_out_ms / 1000 * sr)
    if fade_samples > 0 and fade_samples < len(ir):
        fade_curve = np.linspace(1.0, 0.0, fade_samples) ** 2
        ir[-fade_samples:] *= fade_curve
    
    if normalize and np.max(np.abs(ir)) > 0:
        ir = ir / np.max(np.abs(ir))
    
    return ir


def apply_wet_dry_mix(dry_signal, wet_signal, mix_ratio):
    """
    Blend original dry signal with processed wet signal.
    
    Parameters
    ----------
    dry_signal : np.array
        Original unprocessed signal
    wet_signal : np.array
        Convolved/processed signal
    mix_ratio : float
        Blend ratio: 0.0 = fully dry, 1.0 = fully wet
        
    Returns
    -------
    np.array : Blended output signal
    """
    mix_ratio = np.clip(mix_ratio, 0.0, 1.0)
    
    len_diff = len(wet_signal) - len(dry_signal)
    
    if len_diff > 0:
        dry_padded = np.pad(dry_signal, (0, len_diff))
    elif len_diff < 0:
        dry_padded = dry_signal[:len(wet_signal)]
    else:
        dry_padded = dry_signal
    
    mixed = (1 - mix_ratio) * dry_padded + mix_ratio * wet_signal
    
    peak = np.max(np.abs(mixed))
    if peak > 1.0:
        mixed = mixed / peak
    
    return mixed


def add_predelay(ir, sr, predelay_ms):
    """
    Add pre-delay to impulse response by prepending silence.
    
    Pre-delay separates the dry signal from the reverb onset,
    improving clarity in the mix.
    
    Parameters
    ----------
    ir : np.array
        Impulse response
    sr : int
        Sample rate
    predelay_ms : float
        Pre-delay time in milliseconds
        
    Returns
    -------
    np.array : IR with pre-delay applied
    """
    if predelay_ms <= 0:
        return ir
    
    predelay_samples = int(predelay_ms / 1000 * sr)
    return np.pad(ir, (predelay_samples, 0))