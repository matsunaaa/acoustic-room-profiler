import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_ir_waveform(ir, sr, title="Impulse Response"):
    """
    Create interactive waveform plot of the impulse response.
    
    Parameters
    ----------
    ir : np.array
        Impulse response
    sr : int
        Sample rate
    title : str
        Plot title
        
    Returns
    -------
    plotly.graph_objects.Figure
    """
    time = np.arange(len(ir)) / sr
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=time,
        y=ir,
        mode='lines',
        line=dict(color='#1f77b4', width=0.5),
        name='IR'
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Time (seconds)',
        yaxis_title='Amplitude',
        template='plotly_white',
        height=300,
        margin=dict(l=60, r=40, t=60, b=60),
        showlegend=False
    )
    
    return fig


def plot_frequency_response(freqs, magnitude_db, title="Frequency Response"):
    """
    Create frequency response plot with logarithmic frequency axis.
    
    Parameters
    ----------
    freqs : np.array
        Frequency bins in Hz
    magnitude_db : np.array
        Magnitude in dB
    title : str
        Plot title
        
    Returns
    -------
    plotly.graph_objects.Figure
    """
    mask = freqs > 0
    freqs_positive = freqs[mask]
    mag_positive = magnitude_db[mask]
    
    audio_range = (freqs_positive >= 20) & (freqs_positive <= 20000)
    freqs_audio = freqs_positive[audio_range]
    mag_audio = mag_positive[audio_range]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=freqs_audio,
        y=mag_audio,
        mode='lines',
        line=dict(color='#2ca02c', width=1),
        name='Magnitude'
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Frequency (Hz)',
        yaxis_title='Magnitude (dB)',
        xaxis_type='log',
        xaxis=dict(
            tickvals=[20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000],
            ticktext=['20', '50', '100', '200', '500', '1k', '2k', '5k', '10k', '20k'],
            range=[np.log10(20), np.log10(20000)]
        ),
        template='plotly_white',
        height=300,
        margin=dict(l=60, r=40, t=60, b=60),
        showlegend=False
    )
    
    return fig


def plot_edc(time_axis, edc_db, rt60_result, title="Energy Decay Curve"):
    """
    Plot energy decay curve with RT60 annotation.
    
    Parameters
    ----------
    time_axis : np.array
        Time in seconds
    edc_db : np.array
        Energy decay curve in dB
    rt60_result : dict
        Result from calculate_rt60()
    title : str
        Plot title
        
    Returns
    -------
    plotly.graph_objects.Figure
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=time_axis,
        y=edc_db,
        mode='lines',
        line=dict(color='#d62728', width=1.5),
        name='EDC'
    ))
    
    fig.add_hline(y=-5, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_hline(y=-25, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_hline(y=-60, line_dash="dash", line_color="gray", opacity=0.5)
    
    annotations = []
    annotations.append(dict(x=time_axis[-1]*0.95, y=-5, text="-5 dB", showarrow=False, font=dict(size=10, color="gray")))
    annotations.append(dict(x=time_axis[-1]*0.95, y=-25, text="-25 dB", showarrow=False, font=dict(size=10, color="gray")))
    annotations.append(dict(x=time_axis[-1]*0.95, y=-60, text="-60 dB", showarrow=False, font=dict(size=10, color="gray")))
    
    if rt60_result['valid']:
        annotations.append(dict(
            x=0.02,
            y=0.98,
            xref="paper",
            yref="paper",
            text=f"RT60: {rt60_result['rt60']:.2f}s",
            showarrow=False,
            font=dict(size=14, color="#d62728"),
            bgcolor="white",
            borderpad=4
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Time (seconds)',
        yaxis_title='Energy (dB)',
        yaxis=dict(range=[-70, 5]),
        template='plotly_white',
        height=300,
        margin=dict(l=60, r=40, t=60, b=60),
        showlegend=False,
        annotations=annotations
    )
    
    return fig


def plot_spectrogram_comparison(dry_signal, wet_signal, sr, title_dry="Dry Signal", title_wet="Convolved Signal"):
    """
    Create side-by-side spectrogram comparison.
    
    Parameters
    ----------
    dry_signal : np.array
        Original dry audio
    wet_signal : np.array
        Convolved audio
    sr : int
        Sample rate
    title_dry : str
        Title for dry spectrogram
    title_wet : str
        Title for wet spectrogram
        
    Returns
    -------
    plotly.graph_objects.Figure
    """
    from scipy import signal
    
    nperseg = 2048
    noverlap = 1536
    
    f_dry, t_dry, Sxx_dry = signal.spectrogram(dry_signal, sr, nperseg=nperseg, noverlap=noverlap)
    f_wet, t_wet, Sxx_wet = signal.spectrogram(wet_signal, sr, nperseg=nperseg, noverlap=noverlap)
    
    Sxx_dry_db = 10 * np.log10(Sxx_dry + 1e-10)
    Sxx_wet_db = 10 * np.log10(Sxx_wet + 1e-10)
    
    vmin = min(Sxx_dry_db.max() - 80, Sxx_wet_db.max() - 80)
    vmax = max(Sxx_dry_db.max(), Sxx_wet_db.max())
    
    fig = make_subplots(rows=2, cols=1, subplot_titles=(title_dry, title_wet), vertical_spacing=0.12)
    
    fig.add_trace(
        go.Heatmap(
            z=Sxx_dry_db,
            x=t_dry,
            y=f_dry,
            colorscale='Viridis',
            zmin=vmin,
            zmax=vmax,
            showscale=False
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Heatmap(
            z=Sxx_wet_db,
            x=t_wet,
            y=f_wet,
            colorscale='Viridis',
            zmin=vmin,
            zmax=vmax,
            colorbar=dict(title='dB')
        ),
        row=2, col=1
    )
    
    fig.update_yaxes(title_text='Frequency (Hz)', type='log', range=[np.log10(50), np.log10(sr/2)], row=1, col=1)
    fig.update_yaxes(title_text='Frequency (Hz)', type='log', range=[np.log10(50), np.log10(sr/2)], row=2, col=1)
    fig.update_xaxes(title_text='Time (s)', row=2, col=1)
    
    fig.update_layout(
        height=500,
        template='plotly_white',
        margin=dict(l=60, r=40, t=60, b=60)
    )
    
    return fig


def plot_band_analysis(band_analysis, title="Octave Band Analysis"):
    """
    Create bar chart showing relative levels in octave bands.
    
    Parameters
    ----------
    band_analysis : dict
        Frequency band centers mapped to relative dB levels
    title : str
        Plot title
        
    Returns
    -------
    plotly.graph_objects.Figure
    """
    if not band_analysis:
        fig = go.Figure()
        fig.add_annotation(text="Insufficient data for band analysis", showarrow=False)
        return fig
    
    bands = list(band_analysis.keys())
    levels = list(band_analysis.values())
    
    band_labels = []
    for b in bands:
        if b >= 1000:
            band_labels.append(f"{b//1000}k")
        else:
            band_labels.append(str(b))
    
    colors = ['#d62728' if l < -3 else '#2ca02c' if l > 3 else '#1f77b4' for l in levels]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=band_labels,
        y=levels,
        marker_color=colors
    ))
    
    fig.add_hline(y=0, line_dash="solid", line_color="black", opacity=0.3)
    
    fig.update_layout(
        title=title,
        xaxis_title='Frequency (Hz)',
        yaxis_title='Relative Level (dB)',
        template='plotly_white',
        height=300,
        margin=dict(l=60, r=40, t=60, b=60),
        yaxis=dict(range=[-15, 15])
    )
    
    return fig


def create_ir_analysis_figure(ir, sr, rt60_result, freq_analysis):
    """
    Create comprehensive multi-panel IR analysis figure.
    
    Parameters
    ----------
    ir : np.array
        Impulse response
    sr : int
        Sample rate
    rt60_result : dict
        Result from calculate_rt60()
    freq_analysis : dict
        Result from analyze_frequency_response()
        
    Returns
    -------
    plotly.graph_objects.Figure
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Impulse Response Waveform',
            'Energy Decay Curve',
            'Frequency Response',
            'Octave Band Analysis'
        ),
        vertical_spacing=0.15,
        horizontal_spacing=0.1
    )
    
    time = np.arange(len(ir)) / sr
    fig.add_trace(
        go.Scatter(x=time, y=ir, mode='lines', line=dict(color='#1f77b4', width=0.5)),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=rt60_result['time_axis'],
            y=rt60_result['edc_db'],
            mode='lines',
            line=dict(color='#d62728', width=1.5)
        ),
        row=1, col=2
    )
    
    freqs = freq_analysis['frequencies']
    mag_db = freq_analysis['magnitude_db']
    mask = (freqs >= 20) & (freqs <= 20000)
    
    fig.add_trace(
        go.Scatter(
            x=freqs[mask],
            y=mag_db[mask],
            mode='lines',
            line=dict(color='#2ca02c', width=1)
        ),
        row=2, col=1
    )
    
    bands = list(freq_analysis['band_analysis'].keys())
    levels = list(freq_analysis['band_analysis'].values())
    band_labels = [f"{b//1000}k" if b >= 1000 else str(b) for b in bands]
    
    fig.add_trace(
        go.Bar(x=band_labels, y=levels, marker_color='#9467bd'),
        row=2, col=2
    )
    
    fig.update_xaxes(title_text='Time (s)', row=1, col=1)
    fig.update_yaxes(title_text='Amplitude', row=1, col=1)
    
    fig.update_xaxes(title_text='Time (s)', row=1, col=2)
    fig.update_yaxes(title_text='Energy (dB)', range=[-70, 5], row=1, col=2)
    
    fig.update_xaxes(title_text='Frequency (Hz)', type='log', row=2, col=1)
    fig.update_yaxes(title_text='Magnitude (dB)', row=2, col=1)
    
    fig.update_xaxes(title_text='Frequency (Hz)', row=2, col=2)
    fig.update_yaxes(title_text='Relative Level (dB)', range=[-15, 15], row=2, col=2)
    
    fig.update_layout(
        height=700,
        template='plotly_white',
        showlegend=False,
        margin=dict(l=60, r=40, t=80, b=60)
    )
    
    return fig