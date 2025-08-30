# app.py  —  Storybook Listen (Prototype)
# ---------------------------------------
# ✔ Web recording (audiorec + fallback)
# ✔ Correct audio MIME (wav/mp3) + download button
# ✔ gTTS synthetic fallback (normalized to WAV)
# ✔ ffmpeg auto-config (system or imageio-ffmpeg)
# ✔ XTTS v2 voice cloning with PyTorch 2.6+ safe loading

import os, json, tempfile, asyncio, random
from io import BytesIO
import shutil
from datetime import datetime
from typing import Tuple

import streamlit as st
from pydub import AudioSegment

# ---- ffmpeg: prefer system ffmpeg, fallback to imageio-ffmpeg ----
try:
    _ffmpeg_path = shutil.which("ffmpeg")
    if not _ffmpeg_path:
        import imageio_ffmpeg
        _ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    AudioSegment.converter = _ffmpeg_path
except Exception:
    _ffmpeg_path = None

# ---- extras & warning filters ----
import wave, struct, math
import warnings
warnings.filterwarnings("ignore", message="Torchaudio's I/O functions", category=UserWarning)

# ---- Optional gTTS fallback (real synthetic speech) ----
try:
    from gtts import gTTS
    HAS_GTTS = True
except Exception:
    HAS_GTTS = False

# ---------- optional mic recording (web recorder) ----------
# Prefer streamlit-audiorec; fall back to streamlit-mic-recorder
try:
    from streamlit_audiorec import st_audiorec  # pip install streamlit-audiorec
    HAS_AUDIOREC = True
except Exception:
    HAS_AUDIOREC = False

try:
    from streamlit_mic_recorder import mic_recorder  # pip install streamlit-mic-recorder
    HAS_MICREC = True
except Exception:
    HAS_MICREC = False

# ---------- local zero-shot voice cloning (XTTS v2) ----------
try:
    from TTS.api import TTS as COQUI_TTS
    HAS_XTTS = True
except Exception:
    HAS_XTTS = False

# --- Torch 2.6+ weights_only safeguard: basic allowlist (non-fatal if missing) ---
try:
    if HAS_XTTS:
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        import torch.serialization as _ts
        _ts.add_safe_globals([XttsConfig])  # class allowlist for Coqui checkpoints
except Exception:
    pass

# Additional imports for torch.safe_globals context manager in loader
try:
    import torch.serialization as _ts
    from TTS.tts.configs.xtts_config import XttsConfig as _XttsConfig
except Exception:
    _ts = None
    _XttsConfig = None

# ---- Build allowlist of XTTS classes for Torch>=2.6 safe loading (configs + models) ----
try:
    import inspect
    _XTTS_SAFE_GLOBALS = []
    # Config classes
    from TTS.tts.configs import xtts_config as _xtts_cfg_mod
    for _name, _obj in inspect.getmembers(_xtts_cfg_mod):
        if inspect.isclass(_obj):
            _XTTS_SAFE_GLOBALS.append(_obj)
    # Model classes (e.g., XttsAudioConfig)
    from TTS.tts.models import xtts as _xtts_models_mod
    for _name, _obj in inspect.getmembers(_xtts_models_mod):
        if inspect.isclass(_obj):
            _XTTS_SAFE_GLOBALS.append(_obj)
    # Ensure XttsConfig is present if resolved above
    if _XttsConfig is not None and _XttsConfig not in _XTTS_SAFE_GLOBALS:
        _XTTS_SAFE_GLOBALS.append(_XttsConfig)
except Exception:
    _XTTS_SAFE_GLOBALS = []

APP_TITLE = "📖 Storybook – Listen (Prototype)"
VOICE_DIR = "voices"                 # where we save uploaded/recorded reference clips
REG_PATH = os.path.join(VOICE_DIR, "registry.json")

# --------------- basic setup ---------------
st.set_page_config(page_title="Storybook Listen", page_icon="🗣️", layout="centered")
st.title(APP_TITLE)
st.caption("Demo: personalize the story to the child’s name + narrate in a chosen (cloned) voice.")

# Health
with st.sidebar:
    st.header("🩺 Health")
    import sys
    st.write({"python": sys.version.split(" ")[0], "streamlit": st.__version__})
    st.write({"HAS_XTTS": HAS_XTTS, "HAS_AUDIOREC": HAS_AUDIOREC})
    st.write({"HAS_MICREC": HAS_MICREC})
    st.write({"ffmpeg_path": _ffmpeg_path})
    st.write({"pydub_converter": getattr(AudioSegment, "converter", None)})
    st.divider()
    st.subheader("XTTS Model")
    if HAS_XTTS:
        if st.button("🔽 Preload / Test XTTS (~1 GB)"):
            with st.spinner("Downloading/loading XTTS v2 model… (first time is large)"):
                try:
                    # Force-load the XTTS model into cache
                    model = _load_xtts()
                    if model is None:
                        st.error("XTTS not available. Install in your venv: pip install TTS torch soundfile")
                    else:
                        st.success("XTTS ready ✅")
                        try:
                            st.caption(f"Allowlisted XTTS classes: {len(_XTTS_SAFE_GLOBALS)}")
                        except Exception:
                            pass
                except Exception as e:
                    st.error(f"XTTS load failed: {e}")
    else:
        st.info("XTTS not installed. In your venv run: `pip install TTS torch soundfile` then restart.")

# --------- util: ensure dirs / registry ----------
def _ensure_dirs():
    os.makedirs(VOICE_DIR, exist_ok=True)
    if not os.path.exists(REG_PATH):
        with open(REG_PATH, "w") as f:
            json.dump({"voices": []}, f)

def _load_registry() -> dict:
    _ensure_dirs()
    with open(REG_PATH, "r") as f:
        return json.load(f)

def _save_registry(reg: dict):
    with open(REG_PATH, "w") as f:
        json.dump(reg, f, indent=2)

def list_custom_voices() -> list[dict]:
    reg = _load_registry()
    # Clean out missing files
    valid = []
    for v in reg.get("voices", []):
        if os.path.exists(v.get("path", "")):
            valid.append(v)
    if len(valid) != len(reg.get("voices", [])):
        _save_registry({"voices": valid})
    return valid

def register_voice(display_name: str, wav_bytes: bytes, ext_hint: str | None = None) -> dict:
    """Save normalized 16k mono wav; add to registry; return entry.
    Tries to decode with an explicit hint, then auto-sniff, then common formats.
    """
    audio = None
    attempts = []
    # Build an ordered list of formats to try
    try_order = []
    if ext_hint:
        try_order.append(ext_hint.lower())
    try_order += [None, "wav", "webm", "ogg", "mp3", "m4a", "aac"]

    for fmt in try_order:
        try:
            bio = BytesIO(wav_bytes)
            audio = AudioSegment.from_file(bio) if fmt is None else AudioSegment.from_file(bio, format=fmt)
            break
        except Exception as e:
            attempts.append(f"{fmt or 'auto'}: {e}")
            audio = None
    if audio is None:
        raise RuntimeError("Could not decode uploaded/recorded audio. Please upload WAV/MP3 or try the other recorder.\n" + " | ".join(attempts[-3:]))

    # Standardize
    audio = audio.set_channels(1).set_frame_rate(16000)
    safe_name = "".join(c for c in display_name if c.isalnum() or c in ("_", "-", " ")).strip().replace(" ", "_")
    out_path = os.path.join(VOICE_DIR, f"{safe_name}_{int(datetime.now().timestamp())}.wav")
    audio.export(out_path, format="wav")
    entry = {"name": display_name, "path": out_path, "created_at": datetime.now().isoformat()}
    reg = _load_registry()
    reg["voices"].append(entry)
    _save_registry(reg)
    return entry

# Normalize audio helper: to mono 16k WAV with loudness normalization
def _normalize_to_wav_16k(path_in: str, target_dbfs: float = -18.0) -> str:
    seg = AudioSegment.from_file(path_in)
    seg = seg.set_channels(1).set_frame_rate(16000)
    gain = target_dbfs - seg.dBFS
    if abs(gain) < 20:  # avoid insane boosts
        seg = seg.apply_gain(gain)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        out = tmp.name
    seg.export(out, format="wav")
    return out

import numpy as np

def _make_test_tone_wav(duration_sec: float = 1.0, freq: float = 440.0, volume: float = 0.5) -> str:
    """Create a 16-bit PCM WAV tone and return its file path (no ffmpeg required)."""
    sample_rate = 16000
    n_samples = int(duration_sec * sample_rate)
    amp = int(32767 * max(0.0, min(1.0, volume)))
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        path = tmp.name
    with wave.open(path, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        for i in range(n_samples):
            val = int(amp * math.sin(2 * math.pi * freq * (i / sample_rate)))
            wf.writeframes(struct.pack('<h', val))
    return path

def get_audio_bytes_and_format(path: str) -> Tuple[bytes, str]:
    """Return (bytes, mime) based on file extension, without forcing re-encode."""
    ext = os.path.splitext(path)[1].lower()
    mime = "audio/mpeg" if ext == ".mp3" else "audio/wav"
    try:
        with open(path, "rb") as f:
            data = f.read()
        return data, mime
    except Exception:
        try:
            seg = AudioSegment.from_file(path)
            buf = seg.export(format="wav").read()
            return buf, "audio/wav"
        except Exception:
            return b"", mime

def _wav_bytes_from_ndarray(arr: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Pack a numpy array (float32 or int16) into 16-bit PCM WAV bytes."""
    if arr is None:
        return b""
    if arr.dtype != np.int16:
        arr = np.clip(arr, -1.0, 1.0)
        arr = (arr * 32767.0).astype(np.int16)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        path = tmp.name
    with wave.open(path, 'w') as wf:
        wf.setnchannels(1 if arr.ndim == 1 else arr.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(arr.tobytes())
    with open(path, 'rb') as f:
        data = f.read()
    os.unlink(path)
    return data

def get_recorded_bytes_ui() -> bytes | None:
    """Render a recorder widget and return WAV bytes or None. Tries audiorec first, then mic_recorder."""
    rec_bytes = None
    if HAS_AUDIOREC:
        st.caption("Record here (streamlit-audiorec)")
        try:
            out = st_audiorec()
            if out is not None:
                if isinstance(out, (bytes, bytearray)):
                    rec_bytes = bytes(out)
                elif isinstance(out, np.ndarray):
                    rec_bytes = _wav_bytes_from_ndarray(out, sample_rate=16000)
        except Exception as e:
            st.warning(f"Recorder (audiorec) error: {e}")
    elif HAS_MICREC:
        st.caption("Record here (streamlit-mic-recorder)")
        try:
            result = mic_recorder(key="mic1")
            if result is not None:
                if isinstance(result, dict) and "bytes" in result:
                    rec_bytes = result["bytes"]
                elif isinstance(result, tuple) and len(result) == 2:
                    arr, sr = result
                    if isinstance(arr, np.ndarray):
                        rec_bytes = _wav_bytes_from_ndarray(arr, sample_rate=int(sr))
        except Exception as e:
            st.warning(f"Recorder (mic_recorder) error: {e}")
    else:
        st.info("No web recorder installed. Install one of: `pip install streamlit-audiorec` or `pip install streamlit-mic-recorder`.")
    return rec_bytes

# --------------- tiny story generator ---------------
PROMPTS = [
    "a bedtime adventure with a friendly dragon",
    "a mystery in a candy forest",
    "a space journey to a tiny blue moon",
    "a treasure hunt across the playground",
    "a gentle story about being brave at school",
]

def make_story(hero: str, genre_or_prompt: str) -> str:
    hero = (hero or "Friend").strip()
    base = genre_or_prompt.strip() or random.choice(PROMPTS)
    settings = ["sunlit meadow", "quiet library", "moonlit beach", "hidden canyon", "misty rainforest"]
    companions = ["curious cat", "wise turtle", "sparkly robot", "kind wizard", "tiny dragon"]
    twist = random.choice([
        "they find a note that says 'Be kind, be brave, be you'",
        "a rainbow appears and points to a secret path",
        "they help a lost puppy find its way home",
        "they discover a glowing pebble that sings at dusk",
        "they learn the bravest thing is to ask for help",
    ])
    place = random.choice(settings)
    buddy = random.choice(companions)
    return (
        f"Once upon a time, {hero} visited the {place}. "
        f"There, {hero} met a {buddy} who loved {base}. "
        f"Together they explored, laughed, and listened to the wind. "
        f"By sunset, {twist}. And {hero} went to sleep smiling."
    )

# --------------- TTS backends ---------------
@st.cache_resource(show_spinner=False)
def _load_xtts():
    if not HAS_XTTS:
        return None
    import torch
    # Temporarily default weights_only=False ONLY during this load
    _orig_load = torch.load
    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)
    torch.load = _patched_load
    try:
        if _ts is not None and _XTTS_SAFE_GLOBALS:
            with _ts.safe_globals(list(_XTTS_SAFE_GLOBALS)):
                return COQUI_TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        else:
            return COQUI_TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    finally:
        torch.load = _orig_load

async def tts_xtts_to_file(text: str, ref_wav_path: str) -> str:
    model = _load_xtts()
    if model is None:
        raise RuntimeError("XTTS not available. Install with: pip install TTS torch soundfile")
    if not (ref_wav_path and os.path.exists(ref_wav_path)):
        raise RuntimeError("No valid reference voice file.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_wav:
        out_wav = tmp_wav.name
    await asyncio.to_thread(
        model.tts_to_file,
        text=text,
        file_path=out_wav,
        speaker_wav=ref_wav_path,
        language="en",
    )
    try:
        seg = AudioSegment.from_file(out_wav)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp2:
            seg.export(tmp2.name, format="wav")
            return tmp2.name
    except Exception:
        return out_wav

def _normalize_to_wav_16k_filelike(mp3_path: str) -> str:
    """Convert any file to normalized 16k mono WAV."""
    seg = AudioSegment.from_file(mp3_path)
    seg = seg.set_channels(1).set_frame_rate(16000)
    gain = -18.0 - seg.dBFS
    if abs(gain) < 20:
        seg = seg.apply_gain(gain)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        out = tmp.name
    seg.export(out, format="wav")
    return out

def tts_synthetic_fallback_to_file(text: str) -> str:
    """Synthetic speech via gTTS if available; otherwise a test beep WAV so playback always works."""
    if HAS_GTTS:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            mp3_path = tmp.name
        try:
            tts = gTTS(text=text, lang="en")
            tts.save(mp3_path)
            if os.path.getsize(mp3_path) > 0:
                try:
                    return _normalize_to_wav_16k_filelike(mp3_path)
                except Exception:
                    return mp3_path
        except Exception:
            pass
    return _make_test_tone_wav(duration_sec=1.0, freq=880.0)

# --------------- UI: Step 1 — collect inputs ---------------
st.subheader("1) Personalize the story")
colA, colB = st.columns(2)
child_name = colA.text_input("Child's name", value="Aditya")
genre_or_prompt = colB.text_input("Story genre or prompt", value="a bedtime adventure with a friendly dragon")

story_source = st.radio("Story source", ["Generate from prompt", "Paste full story"], horizontal=True)
full_story = ""
if story_source == "Paste full story":
    full_story = st.text_area("Paste the story text here", height=140, placeholder="Paste your full story here...")
else:
    st.caption("Tip: Leave genre blank and I’ll surprise you with a gentle, kid-friendly story.")

# --------------- UI: Step 2 — choose voice or add new ---------------
st.subheader("2) Choose a voice")
voices = list_custom_voices()
voice_names = [f"👤 {v['name']} (custom)" for v in voices]
voice_choice = st.selectbox(
    "Pick a voice",
    ["🧪 Add a new voice…", "🎛️ Synthetic demo voice"] + voice_names,
    index=1 if voices else 0
)

if voice_choice == "🧪 Add a new voice…":
    st.markdown("**Add a new custom voice (upload *or* record):**")
    colU, colR = st.columns(2)

    with colU:
        up = st.file_uploader("Upload WAV/MP3 (10–60s)", type=["wav", "mp3"], accept_multiple_files=False)
        voice_label = st.text_input("Display name (e.g., Grandma Meera)", value="Grandma Meera")
        add_from_upload = st.button("➕ Save uploaded voice")

    with colR:
        rec_bytes = get_recorded_bytes_ui()
        voice_label_rec = st.text_input("Display name for recording", value="Grandpa Ramesh")
        add_from_record = st.button("➕ Save recorded voice")

    if add_from_upload and up is not None:
        ext = up.name.split(".")[-1].lower()
        entry = register_voice(voice_label.strip() or "Custom Voice", up.read(), ext_hint=ext)
        st.success(f"Saved voice: {entry['name']}")
        st.rerun()

    if add_from_record and rec_bytes:
        entry = register_voice(voice_label_rec.strip() or "Custom Voice", rec_bytes, ext_hint=None)
        st.success(f"Saved voice: {entry['name']}")
        st.rerun()

# --------------- UI: Step 3 — Narrate ---------------
st.subheader("3) Listen")

if st.button("🔊 Test Sound (beep)"):
    test_path = _make_test_tone_wav()
    data, mime = get_audio_bytes_and_format(test_path)
    st.audio(data, format=mime)

go = st.button("🎧 Generate & Play")

if go:
    story = full_story.strip() if story_source == "Paste full story" and full_story.strip() else make_story(child_name, genre_or_prompt)
    st.write("**Story text:**")
    st.write(story)

    audio_path = None
    backend = "Unknown"
    custom_ref = None

    if voice_choice.startswith("👤 "):
        chosen_name = voice_choice.split("👤 ", 1)[-1].split(" (custom)")[0]
        for v in voices:
            if v["name"] == chosen_name:
                custom_ref = v["path"]
                break

        if not custom_ref:
            st.warning("No audio file found for this custom voice. Please re-add the voice in Step 2.")
            audio_path = tts_synthetic_fallback_to_file(story); backend = "Synthetic (fallback)"
        elif not HAS_XTTS:
            st.warning("XTTS not installed. In your venv run: `pip install TTS torch soundfile` then restart.")
            audio_path = tts_synthetic_fallback_to_file(story); backend = "Synthetic (fallback)"
        else:
            with st.spinner("Cloning & narrating (first run may download ~1GB)…"):
                try:
                    audio_path = asyncio.run(tts_xtts_to_file(story, custom_ref)); backend = "XTTS v2 (cloned)"
                except Exception as e:
                    st.error(f"Voice cloning failed: {e}")
                    audio_path = tts_synthetic_fallback_to_file(story); backend = "Synthetic (fallback after XTTS error)"

    elif voice_choice == "🎛️ Synthetic demo voice":
        audio_path = tts_synthetic_fallback_to_file(story); backend = "Synthetic (fallback)"
    else:
        st.info("Please add a custom voice, or pick 'Synthetic demo voice'.")

    if audio_path:
        st.success(f"Ready. Backend: {backend}")
        audio_bytes, mime = get_audio_bytes_and_format(audio_path)
        if not audio_bytes:
            st.error("Audio file is empty or unreadable. Try the Test Sound button above to verify playback.")
        else:
            st.audio(audio_bytes, format=mime)
            st.caption(f"File: {os.path.basename(audio_path)} · Size: {len(audio_bytes)} bytes · MIME: {mime}")
            st.download_button(label="⬇️ Download audio", data=audio_bytes, file_name=os.path.basename(audio_path), mime=mime)