import numpy as np
from scipy.fftpack import next_fast_len


def convolve_fft(signal, ir):
    """
    FFT-based fast convolution using the Convolution Theorem.
    
    The Convolution Theorem states that convolution in the time domain
    equals multiplication in the frequency domain:
        x(t) * h(t) <-> X(f) · H(f)
    
    This reduces complexity from O(N·M) to O(N log N).
    
    Parameters
    ----------
    signal : np.array
        Input signal (e.g., dry vocals)
    ir : np.array
        Impulse response (room fingerprint)
        
    Returns
    -------
    np.array : Convolved output signal
    """
    output_length = len(signal) + len(ir) - 1
    fft_size = next_fast_len(output_length)
    
    signal_fft = np.fft.fft(signal, fft_size)
    ir_fft = np.fft.fft(ir, fft_size)
    
    convolved_fft = signal_fft * ir_fft
    
    output = np.fft.ifft(convolved_fft)
    
    return np.real(output[:output_length])


def convolve_overlap_add(signal, ir, block_size=8192):
    """
    Overlap-add convolution for processing long signals efficiently.
    
    Splits the input into blocks, convolves each with the IR,
    then overlaps and sums the results. This manages memory
    for very long audio files.
    
    Parameters
    ----------
    signal : np.array
        Input signal
    ir : np.array
        Impulse response
    block_size : int
        Processing block size in samples
        
    Returns
    -------
    np.array : Convolved output signal
    """
    ir_len = len(ir)
    output_length = len(signal) + ir_len - 1
    output = np.zeros(output_length)
    
    fft_size = next_fast_len(block_size + ir_len - 1)
    ir_fft = np.fft.fft(ir, fft_size)
    
    for i in range(0, len(signal), block_size):
        block = signal[i:i + block_size]
        
        if len(block) < block_size:
            block = np.pad(block, (0, block_size - len(block)))
        
        block_fft = np.fft.fft(block, fft_size)
        convolved_block = np.real(np.fft.ifft(block_fft * ir_fft))
        
        end_idx = min(i + len(convolved_block), output_length)
        valid_len = end_idx - i
        output[i:end_idx] += convolved_block[:valid_len]
    
    return output


def convolve_stereo(signal, ir):
    """
    Handle stereo convolution by processing each channel separately.
    
    Parameters
    ----------
    signal : np.array
        Input signal, shape (N,) for mono or (N, 2) for stereo
    ir : np.array
        Impulse response, shape (M,) for mono or (M, 2) for stereo
        
    Returns
    -------
    np.array : Convolved signal matching input channel configuration
    """
    signal_is_stereo = signal.ndim == 2 and signal.shape[1] == 2
    ir_is_stereo = ir.ndim == 2 and ir.shape[1] == 2
    
    if not signal_is_stereo and not ir_is_stereo:
        return convolve_fft(signal, ir)
    
    if signal_is_stereo and ir_is_stereo:
        left = convolve_fft(signal[:, 0], ir[:, 0])
        right = convolve_fft(signal[:, 1], ir[:, 1])
    elif signal_is_stereo:
        left = convolve_fft(signal[:, 0], ir)
        right = convolve_fft(signal[:, 1], ir)
    else:
        left = convolve_fft(signal, ir[:, 0])
        right = convolve_fft(signal, ir[:, 1])
    
    return np.column_stack([left, right])