import numpy as np


def calculate_edc(ir):
    """
    Calculate Energy Decay Curve using Schroeder backward integration.
    
    The EDC represents the expected decay of sound energy over time,
    computed by integrating the squared impulse response from the end
    backward to each point.
    
    Parameters
    ----------
    ir : np.array
        Impulse response
        
    Returns
    -------
    np.array : Energy decay curve in dB
    """
    energy = ir ** 2
    edc = np.cumsum(energy[::-1])[::-1]
    edc_db = 10 * np.log10(edc / (edc[0] + 1e-10) + 1e-10)
    return edc_db


def calculate_rt60(ir, sr):
    """
    Calculate RT60 reverberation time.
    
    RT60 is the time for sound to decay by 60 dB. Since measuring
    a full 60 dB decay is often impossible due to noise floor,
    we measure the T20 (decay from -5 dB to -25 dB) and extrapolate.
    
    Parameters
    ----------
    ir : np.array
        Impulse response
    sr : int
        Sample rate
        
    Returns
    -------
    dict : Contains 'rt60' (seconds), 'edc_db' (decay curve), 
           'time_axis' (seconds), and 'valid' (bool)
    """
    edc_db = calculate_edc(ir)
    time_axis = np.arange(len(ir)) / sr
    
    result = {
        'rt60': None,
        'edc_db': edc_db,
        'time_axis': time_axis,
        'valid': False
    }
    
    try:
        idx_5db = np.where(edc_db <= -5)[0]
        idx_25db = np.where(edc_db <= -25)[0]
        
        if len(idx_5db) == 0 or len(idx_25db) == 0:
            return result
        
        idx_5db = idx_5db[0]
        idx_25db = idx_25db[0]
        
        t_20 = (idx_25db - idx_5db) / sr
        rt60 = 3 * t_20
        
        result['rt60'] = rt60
        result['valid'] = True
        
    except (IndexError, ValueError):
        pass
    
    return result


def analyze_frequency_response(ir, sr):
    """
    Analyze the frequency response of the impulse response.
    
    Shows how the room affects different frequencies - some rooms
    absorb high frequencies (carpeted), others are bright (tile).
    
    Parameters
    ----------
    ir : np.array
        Impulse response
    sr : int
        Sample rate
        
    Returns
    -------
    dict : Contains 'frequencies' (Hz), 'magnitude_db', and 'band_analysis'
    """
    n_fft = len(ir)
    freqs = np.fft.rfftfreq(n_fft, 1/sr)
    magnitude = np.abs(np.fft.rfft(ir))
    magnitude_db = 20 * np.log10(magnitude + 1e-10)
    
    band_centers = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
    band_analysis = {}
    
    for center in band_centers:
        low = center / np.sqrt(2)
        high = center * np.sqrt(2)
        
        mask = (freqs >= low) & (freqs < high)
        if np.any(mask):
            band_level = np.mean(magnitude_db[mask])
            band_analysis[center] = band_level
    
    if band_analysis:
        ref_level = band_analysis.get(1000, np.mean(list(band_analysis.values())))
        band_analysis = {k: v - ref_level for k, v in band_analysis.items()}
    
    return {
        'frequencies': freqs,
        'magnitude_db': magnitude_db,
        'band_analysis': band_analysis
    }


def calculate_clarity(ir, sr, early_ms=80):
    """
    Calculate C80 clarity index.
    
    C80 measures the ratio of early energy (first 80ms) to late energy.
    Higher values indicate better clarity for music.
    Typical values: -5 to +5 dB for concert halls.
    
    Parameters
    ----------
    ir : np.array
        Impulse response
    sr : int
        Sample rate
    early_ms : float
        Early time limit in milliseconds
        
    Returns
    -------
    float : C80 clarity index in dB, or None if calculation fails
    """
    early_samples = int(early_ms / 1000 * sr)
    
    if early_samples >= len(ir):
        return None
    
    early_energy = np.sum(ir[:early_samples] ** 2)
    late_energy = np.sum(ir[early_samples:] ** 2)
    
    if late_energy < 1e-10:
        return None
    
    c80 = 10 * np.log10(early_energy / late_energy)
    return c80


def calculate_early_decay_time(ir, sr):
    """
    Calculate Early Decay Time (EDT).
    
    EDT measures the initial 10 dB of decay, extrapolated to 60 dB.
    More perceptually relevant than RT60 for how we hear reverb.
    
    Parameters
    ----------
    ir : np.array
        Impulse response
    sr : int
        Sample rate
        
    Returns
    -------
    float : EDT in seconds, or None if calculation fails
    """
    edc_db = calculate_edc(ir)
    
    try:
        idx_0db = 0
        idx_10db = np.where(edc_db <= -10)[0][0]
        
        t_10 = idx_10db / sr
        edt = 6 * t_10
        
        return edt
    except (IndexError, ValueError):
        return None