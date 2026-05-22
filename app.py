import streamlit as st
import numpy as np
import io
import os

from utils.audio_io import load_audio, save_audio
from dsp.convolution import convolve_fft, convolve_overlap_add
from dsp.ir_extraction import extract_impulse_response, apply_wet_dry_mix, add_predelay
from dsp.analysis import calculate_rt60, analyze_frequency_response, calculate_clarity, calculate_early_decay_time
from visualization.plots import (
    plot_ir_waveform,
    plot_frequency_response,
    plot_edc,
    plot_spectrogram_comparison,
    plot_band_analysis,
    create_ir_analysis_figure
)
from presets import SAMPLE_IRS, SAMPLE_VOCALS, IR_RESOURCES


st.set_page_config(
    page_title="Acoustic Room Profiler",
    page_icon="🎵",
    layout="wide"
)

st.title("Acoustic Room Profiler")
st.markdown("""
Extract a room's acoustic fingerprint from a recording and apply it to any dry audio using convolution — 
the same mathematical operation used in professional reverb plugins.
""")


def audio_to_bytes(audio_array, sr):
    """Convert numpy array to WAV bytes for Streamlit audio player."""
    import soundfile as sf
    
    audio_normalized = audio_array / (np.max(np.abs(audio_array)) + 1e-10)
    
    buffer = io.BytesIO()
    sf.write(buffer, audio_normalized, sr, format='WAV')
    buffer.seek(0)
    return buffer.read()


def load_preset_ir(preset_key):
    """Load a preset IR from the bundled library."""
    preset = SAMPLE_IRS[preset_key]
    file_path = preset["file"]
    
    if os.path.exists(file_path):
        audio, sr = load_audio(file_path, target_sr=44100)
        return audio, sr
    return None, None


def load_preset_vocal(preset_key):
    """Load a preset vocal from the bundled library."""
    preset = SAMPLE_VOCALS[preset_key]
    file_path = preset["file"]
    
    if os.path.exists(file_path):
        audio, sr = load_audio(file_path, target_sr=44100)
        return audio, sr
    return None, None


def check_presets_exist():
    """Check which preset files actually exist."""
    ir_status = {k: os.path.exists(v["file"]) for k, v in SAMPLE_IRS.items()}
    vocal_status = {k: os.path.exists(v["file"]) for k, v in SAMPLE_VOCALS.items()}
    return ir_status, vocal_status


st.sidebar.header("Settings")

SAMPLE_RATE = st.sidebar.selectbox(
    "Sample Rate",
    options=[44100, 48000],
    index=0,
    help="Processing sample rate in Hz"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### IR Extraction")

onset_threshold = st.sidebar.slider(
    "Onset Detection Threshold (dB)",
    min_value=-40,
    max_value=-5,
    value=-20,
    help="Threshold for detecting the start of the impulse"
)

ir_trim_length = st.sidebar.slider(
    "IR Length (seconds)",
    min_value=0.5,
    max_value=10.0,
    value=3.0,
    step=0.5,
    help="Maximum length of extracted impulse response"
)

fade_out_ms = st.sidebar.slider(
    "Fade Out (ms)",
    min_value=0,
    max_value=500,
    value=50,
    step=10,
    help="Fade out duration at the end of the IR"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Convolution")

predelay_ms = st.sidebar.slider(
    "Pre-delay (ms)",
    min_value=0,
    max_value=200,
    value=0,
    step=5,
    help="Delay before reverb onset"
)

wet_dry_mix = st.sidebar.slider(
    "Wet/Dry Mix",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05,
    help="0 = fully dry, 1 = fully wet"
)

tab1, tab2, tab3 = st.tabs(["Upload & Extract IR", "Apply Convolution", "How It Works"])

with tab1:
    st.header("Step 1: Get an Impulse Response")
    
    ir_source = st.radio(
        "Choose IR source:",
        ["Upload File", "Preset Library"],
        horizontal=True,
        label_visibility="collapsed"
    )
    
    if ir_source == "Upload File":
        st.markdown("""
        Upload a recording of an impulsive sound (balloon pop, clap, starter pistol) 
        in the room you want to capture.
        """)
        
        room_file = st.file_uploader(
            "Upload Room Recording",
            type=['wav', 'mp3', 'flac', 'ogg', 'm4a'],
            key="room_upload"
        )
        
        if room_file is not None:
            with st.spinner("Loading audio..."):
                room_audio, sr = load_audio(room_file, target_sr=SAMPLE_RATE)
            
            st.success(f"Loaded: {len(room_audio)/sr:.2f} seconds at {sr} Hz")
            st.audio(room_file)
            
            if st.button("Extract Impulse Response", type="primary"):
                with st.spinner("Extracting IR..."):
                    ir = extract_impulse_response(
                        room_audio,
                        sr,
                        onset_threshold_db=onset_threshold,
                        trim_length_sec=ir_trim_length,
                        normalize=True,
                        fade_out_ms=fade_out_ms
                    )
                    
                    rt60_result = calculate_rt60(ir, sr)
                    freq_analysis = analyze_frequency_response(ir, sr)
                    clarity = calculate_clarity(ir, sr)
                    edt = calculate_early_decay_time(ir, sr)
                    
                    st.session_state['ir'] = ir
                    st.session_state['ir_sr'] = sr
                    st.session_state['ir_name'] = "Custom IR"
                    st.session_state['rt60_result'] = rt60_result
                    st.session_state['freq_analysis'] = freq_analysis
                
                st.success(f"Extracted IR: {len(ir)/sr:.2f} seconds ({len(ir)} samples)")
                
                st.subheader("Room Acoustic Measurements")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if rt60_result['valid']:
                        st.metric("RT60", f"{rt60_result['rt60']:.2f} s")
                    else:
                        st.metric("RT60", "N/A")
                
                with col2:
                    if edt is not None:
                        st.metric("Early Decay Time", f"{edt:.2f} s")
                    else:
                        st.metric("Early Decay Time", "N/A")
                
                with col3:
                    if clarity is not None:
                        st.metric("Clarity (C80)", f"{clarity:.1f} dB")
                    else:
                        st.metric("Clarity (C80)", "N/A")
                
                st.subheader("IR Analysis")
                analysis_fig = create_ir_analysis_figure(ir, sr, rt60_result, freq_analysis)
                st.plotly_chart(analysis_fig, use_container_width=True)
                
                st.subheader("Listen to Extracted IR")
                ir_bytes = audio_to_bytes(ir, sr)
                st.audio(ir_bytes, format='audio/wav')
                
                st.download_button(
                    label="Download IR (.wav)",
                    data=ir_bytes,
                    file_name="extracted_ir.wav",
                    mime="audio/wav"
                )
    
    else:
        st.markdown("Select from the preset impulse response library:")
        
        ir_status, _ = check_presets_exist()
        available_irs = {k: v for k, v in SAMPLE_IRS.items() if ir_status.get(k, False)}
        
        if not available_irs:
            st.warning("""
            Sample IR files not found. Download IRs and place them in `assets/sample_irs/`.
            See the resources below for free IR downloads.
            """)
        else:
            preset_options = {f"{v['name']} ({v['rt60_approx']})": k for k, v in available_irs.items()}
            
            selected_display = st.selectbox(
                "Select a space:",
                options=list(preset_options.keys())
            )
            selected_key = preset_options[selected_display]
            preset_info = SAMPLE_IRS[selected_key]
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("Preview IR"):
                    ir_audio, ir_sr = load_preset_ir(selected_key)
                    if ir_audio is not None:
                        preview_bytes = audio_to_bytes(ir_audio, ir_sr)
                        st.audio(preview_bytes, format='audio/wav')
            
            with col2:
                if st.button("Use This IR", type="primary"):
                    with st.spinner("Loading IR..."):
                        ir, sr = load_preset_ir(selected_key)
                        
                        if ir is not None:
                            rt60_result = calculate_rt60(ir, sr)
                            freq_analysis = analyze_frequency_response(ir, sr)
                            clarity = calculate_clarity(ir, sr)
                            edt = calculate_early_decay_time(ir, sr)
                            
                            st.session_state['ir'] = ir
                            st.session_state['ir_sr'] = sr
                            st.session_state['ir_name'] = preset_info['name']
                            st.session_state['rt60_result'] = rt60_result
                            st.session_state['freq_analysis'] = freq_analysis
                            
                            st.success(f"Loaded: {preset_info['name']}")
                            
                            st.subheader("IR Analysis")
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                if rt60_result['valid']:
                                    st.metric("RT60", f"{rt60_result['rt60']:.2f} s")
                                else:
                                    st.metric("RT60", "N/A")
                            
                            with col2:
                                if edt is not None:
                                    st.metric("Early Decay Time", f"{edt:.2f} s")
                                else:
                                    st.metric("Early Decay Time", "N/A")
                            
                            with col3:
                                if clarity is not None:
                                    st.metric("Clarity (C80)", f"{clarity:.1f} dB")
                                else:
                                    st.metric("Clarity (C80)", "N/A")
                            
                            analysis_fig = create_ir_analysis_figure(ir, sr, rt60_result, freq_analysis)
                            st.plotly_chart(analysis_fig, use_container_width=True)
                        else:
                            st.error("Failed to load IR file.")
        
        st.markdown("---")
        st.markdown("### Find More Impulse Responses")
        
        for resource in IR_RESOURCES:
            st.markdown(f"- [{resource['name']}]({resource['url']}) — {resource['description']}")

with tab2:
    st.header("Step 2: Apply Convolution")
    
    if 'ir' not in st.session_state:
        st.warning("Please select or extract an impulse response first (Tab 1)")
    else:
        ir = st.session_state['ir']
        ir_sr = st.session_state['ir_sr']
        ir_name = st.session_state.get('ir_name', 'Custom IR')
        
        st.success(f"Using IR: **{ir_name}** ({len(ir)/ir_sr:.2f}s)")
        
        st.markdown("---")
        
        audio_source = st.radio(
            "Choose audio source:",
            ["Upload File", "Record", "Sample Audio"],
            horizontal=True,
            label_visibility="collapsed"
        )
        
        dry_audio = None
        dry_sr = None
        source_name = None
        
        if audio_source == "Upload File":
            dry_file = st.file_uploader(
                "Upload Dry Audio",
                type=['wav', 'mp3', 'flac', 'ogg', 'm4a'],
                key="dry_upload",
                help="Supported formats: WAV, MP3, FLAC, OGG, M4A"
            )
            
            if dry_file is not None:
                with st.spinner("Loading audio..."):
                    dry_audio, dry_sr = load_audio(dry_file, target_sr=ir_sr)
                source_name = dry_file.name
                st.success(f"Loaded: {len(dry_audio)/dry_sr:.2f} seconds")
        
        elif audio_source == "Record":
            st.caption("For best results, record in a quiet environment close to your microphone.")
            
            recorded_audio = st.audio_input("Click to record")
            
            if recorded_audio is not None:
                with st.spinner("Processing recording..."):
                    dry_audio, dry_sr = load_audio(recorded_audio, target_sr=ir_sr)
                source_name = "Recording"
                st.success(f"Recorded: {len(dry_audio)/dry_sr:.2f} seconds")
        
        else:
            _, vocal_status = check_presets_exist()
            available_vocals = {k: v for k, v in SAMPLE_VOCALS.items() if vocal_status.get(k, False)}
            
            if not available_vocals:
                st.warning("Sample vocal file not found. Add audio to `assets/sample_vocals/`.")
            else:
                vocal_info = SAMPLE_VOCALS["sung_note"]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if st.button("Preview Sample"):
                        preview_audio, preview_sr = load_preset_vocal("sung_note")
                        if preview_audio is not None:
                            preview_bytes = audio_to_bytes(preview_audio, preview_sr)
                            st.audio(preview_bytes, format='audio/wav')
                
                with col2:
                    if st.button("Use Sample", type="primary"):
                        dry_audio, dry_sr = load_preset_vocal("sung_note")
                        if dry_audio is not None:
                            source_name = vocal_info['name']
                            st.session_state['use_sample_vocal'] = True
                            st.success(f"Selected: {vocal_info['name']}")
                
                if st.session_state.get('use_sample_vocal') and dry_audio is None:
                    dry_audio, dry_sr = load_preset_vocal("sung_note")
                    source_name = SAMPLE_VOCALS["sung_note"]['name']
        
        st.markdown("---")
        
        if dry_audio is not None and dry_sr is not None:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"**Original (Dry)** — {source_name}")
                dry_bytes = audio_to_bytes(dry_audio, dry_sr)
                st.audio(dry_bytes, format='audio/wav')
            
            if st.button("Apply Convolution", type="primary", use_container_width=True):
                with st.spinner("Convolving..."):
                    ir_with_predelay = add_predelay(ir, ir_sr, predelay_ms)
                    
                    if len(dry_audio) > 500000:
                        convolved = convolve_overlap_add(dry_audio, ir_with_predelay)
                    else:
                        convolved = convolve_fft(dry_audio, ir_with_predelay)
                    
                    convolved = convolved / (np.max(np.abs(convolved)) + 1e-10)
                    output = apply_wet_dry_mix(dry_audio, convolved, wet_dry_mix)
                    
                    st.session_state['convolved'] = output
                    st.session_state['dry_audio'] = dry_audio
                    st.session_state['output_sr'] = ir_sr
                
                st.success("Convolution complete!")
            
            if 'convolved' in st.session_state:
                output = st.session_state['convolved']
                output_sr = st.session_state['output_sr']
                
                with col2:
                    st.markdown(f"**Processed (Wet)** — with {ir_name}")
                    output_bytes = audio_to_bytes(output, output_sr)
                    st.audio(output_bytes, format='audio/wav')
                    
                    st.download_button(
                        label="Download Processed Audio",
                        data=output_bytes,
                        file_name="convolved_output.wav",
                        mime="audio/wav"
                    )
                
                st.subheader("Spectrogram Comparison")
                
                dry_for_plot = st.session_state['dry_audio']
                max_len = min(len(dry_for_plot), len(output), output_sr * 10)
                spec_fig = plot_spectrogram_comparison(
                    dry_for_plot[:max_len],
                    output[:max_len],
                    output_sr
                )
                st.plotly_chart(spec_fig, use_container_width=True)

with tab3:
    st.header("How Convolution Reverb Works")
    
    st.markdown("""
    ### The Concept
    
    Every room has a unique acoustic "fingerprint" called an **Impulse Response (IR)**. 
    When you clap in a cathedral, the sound bounces off walls, ceiling, and floor, 
    each reflection arriving at your ear at different times with different intensities.
    
    Recording a short, sharp sound (an "impulse") in a room captures all of these 
    reflections. This recording is the room's acoustic signature.
    
    ### The Math
    
    **Convolution** "smears" one signal across another:
    """)
    
    st.latex(r"(f * g)(t) = \int_{-\infty}^{\infty} f(\tau) \cdot g(t - \tau) \, d\tau")
    
    st.markdown("In discrete form:")
    
    st.latex(r"y[n] = \sum_{k=0}^{M-1} x[k] \cdot h[n-k]")
    
    st.markdown("""
    Where:
    - **x[n]** = dry input signal
    - **h[n]** = impulse response  
    - **y[n]** = output with room acoustics applied
    
    ### The Convolution Theorem
    
    Direct convolution is O(N×M) — slow for long signals.
    
    The **Convolution Theorem** provides a shortcut:
    
    > Convolution in time domain = Multiplication in frequency domain
    """)
    
    st.latex(r"x(t) * h(t) \longleftrightarrow X(f) \cdot H(f)")
    
    st.markdown("""
    Using FFT:
    
    1. Transform both signals to frequency domain — O(N log N)
    2. Multiply — O(N)
    3. Inverse transform — O(N log N)
    
    This is how professional reverb plugins (Space Designer, Altiverb, etc.) work.
    
    ---
    
    ### Measurements
    
    | Measurement | Meaning | Typical Values |
    |-------------|---------|----------------|
    | **RT60** | Time for 60 dB decay | 0.3s (bedroom) to 5s+ (cathedral) |
    | **EDT** | Early decay time | Usually shorter than RT60 |
    | **C80** | Clarity (early/late energy ratio) | -5 to +5 dB |
    
    ---
    
    ### Recording Tips
    
    - Use a sharp impulse (balloon pop works well)
    - Minimize background noise
    - Capture the full decay
    - Avoid clipping the initial transient
    
    ---
    
    ### Why Removing Reverb is Hard
    
    Adding reverb is multiplication in frequency domain. Removing it would require division:
    """)
    
    st.latex(r"X(f) = \frac{Y(f)}{H(f)}")
    
    st.markdown("""
    When H(f) is small (absorbed frequencies), dividing amplifies noise catastrophically. 
    This is why dereverberation requires machine learning rather than simple math.
    """)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### About

DSP fundamentals:
- FFT-based fast convolution
- Schroeder backward integration
- RT60 acoustic analysis
""")