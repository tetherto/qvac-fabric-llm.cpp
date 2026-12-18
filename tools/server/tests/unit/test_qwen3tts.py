import base64
import io
import os
from pathlib import Path
import wave

import pytest
import requests

from utils import DEFAULT_REQUEST_TIMEOUT, ServerProcess


@pytest.fixture
def qwen_server(request, monkeypatch):
    root = os.environ.get("QWEN3_TTS_VARIANT_TEST_DIR")
    if not root:
        pytest.skip(reason="Set QWEN3_TTS_VARIANT_TEST_DIR to the directory with converted Qwen3-TTS variants")  # ty: ignore[unknown-argument]

    variant = request.param
    model = Path(root) / f"{variant}.gguf"
    mmproj = Path(root) / f"{variant}-mmproj.gguf"
    if not model.is_file() or not mmproj.is_file():
        pytest.skip(reason=f"Missing Qwen3-TTS test weights for {variant}")  # ty: ignore[unknown-argument]

    monkeypatch.setenv("LLAMA_ARG_MMPROJ", str(mmproj))
    server = ServerProcess()
    server.model_file = str(model)
    server.model_hf_repo = None
    server.model_hf_file = None
    server.n_ctx = 256
    server.n_slots = 1
    server.n_threads = 4
    server.n_gpu_layer = 0
    try:
        server.start()
        yield server
    finally:
        server.stop()


def request_audio(server, path="/tts", **params):
    body = {"input": "Please verify the speech.", "seed": 42, "n_predict": 10, **params}
    return requests.post(server.make_url(path), json=body, timeout=DEFAULT_REQUEST_TIMEOUT)


def read_audio(response):
    assert response.status_code == 200, response.text
    with wave.open(io.BytesIO(response.content), "rb") as audio:
        assert audio.getframerate() == 24000
        assert audio.getnchannels() == 1 and audio.getsampwidth() == 2
        pcm = audio.readframes(audio.getnframes())
        assert pcm and any(pcm)
        return pcm


@pytest.mark.parametrize("qwen_server", ["0.6B-CustomVoice"], indirect=True)
def test_qwen3tts_custom_voices_and_dialects(qwen_server):
    props = qwen_server.make_request("GET", "/props")
    assert props.status_code == 200
    assert set(props.body["voices"]) == {
        "aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian",
    }
    no_such_voice = request_audio(qwen_server, voice="unknown")
    assert no_such_voice.status_code == 400

    chinese = "\u8fd9\u662f\u4e00\u6bb5\u8bed\u97f3\u6d4b\u8bd5\u3002"
    dialect = read_audio(request_audio(qwen_server, input=chinese, voice="Dylan", lang="AUTO"))
    assert dialect == read_audio(request_audio(qwen_server, input=chinese, voice="dylan", lang="zh"))
    assert dialect != read_audio(request_audio(qwen_server, input=chinese, voice="vivian", lang="zh"))


@pytest.mark.parametrize("qwen_server", ["1.7B-CustomVoice"], indirect=True)
def test_qwen3tts_custom_voice_with_instructions(qwen_server):
    args = {"voice": "ryan", "instructions": "Speak softly and slowly."}
    first = read_audio(request_audio(qwen_server, **args))
    assert first == read_audio(request_audio(qwen_server, "/v1/audio/speech", **args))
    assert first != read_audio(request_audio(qwen_server, voice="ryan"))


@pytest.mark.parametrize("qwen_server", ["1.7B-VoiceDesign"], indirect=True)
def test_qwen3tts_voice_design_and_interleaved_text(qwen_server):
    missing = request_audio(qwen_server)
    assert missing.status_code == 400
    assert "instructions" in missing.json()["error"]["message"]

    args = {"instructions": "A warm, expressive alto voice.", "lang": "auto"}
    prefilled = read_audio(request_audio(qwen_server, **args))
    interleaved = read_audio(request_audio(qwen_server, interleave_text=True, **args))
    assert prefilled != interleaved


@pytest.mark.parametrize("qwen_server", ["0.6B-CustomVoice"], indirect=True)
def test_qwen3tts_boolean_fields(qwen_server):
    for route in ("/tts", "/v1/audio/speech"):
        for field in ("stream", "interleave_text"):
            for invalid in ("tru", "", 1, None):
                response = request_audio(qwen_server, route, **{field: invalid})
                assert response.status_code == 400, response.text
                assert f"{field} must be true or false" in response.json()["error"]["message"]
            response = requests.post(
                qwen_server.make_url(route),
                files={"input": (None, "Hello."), field: (None, "tru")},
                timeout=DEFAULT_REQUEST_TIMEOUT,
            )
            assert response.status_code == 400, response.text
            assert f"{field} must be true or false" in response.json()["error"]["message"]
        assert read_audio(request_audio(qwen_server, route, stream="false", interleave_text="true"))


@pytest.mark.parametrize("qwen_server", ["0.6B-Base-ICL"], indirect=True)
def test_qwen3tts_transcript_reference_duration_limit(qwen_server):
    sample_rate = 24000
    limit_seconds = 30
    n_samples = sample_rate * limit_seconds + 1
    wav = io.BytesIO()
    with wave.open(wav, "wb") as audio:
        audio.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x00" * n_samples)

    response = request_audio(
        qwen_server,
        speaker_ref_text="Reference transcript.",
        speaker_ref_b64=base64.b64encode(wav.getvalue()).decode("ascii"),
    )
    assert response.status_code == 400, response.text
    assert f"{limit_seconds} seconds" in response.json()["error"]["message"]


@pytest.mark.parametrize("qwen_server", ["0.6B-Base-ICL"], indirect=True)
def test_qwen3tts_voice_clone_with_transcript(qwen_server):
    ref_path = os.environ.get("QWEN3_TTS_TEST_REFERENCE_WAV")
    transcript = os.environ.get("QWEN3_TTS_TEST_REFERENCE_TEXT")
    if not ref_path or not transcript:
        pytest.skip(reason="Set QWEN3_TTS_TEST_REFERENCE_WAV and QWEN3_TTS_TEST_REFERENCE_TEXT for ICL")  # ty: ignore[unknown-argument]
    reference = base64.b64encode(Path(ref_path).read_bytes()).decode("ascii")

    missing = request_audio(qwen_server, speaker_ref_text=transcript)
    assert missing.status_code == 400
    assert "speaker_ref_text" in missing.json()["error"]["message"]

    empty = requests.post(
        qwen_server.make_url("/tts"),
        data={"input": "Please verify the speech.", "speaker_ref_text": transcript},
        files={"speaker_ref": ("empty.wav", b"", "audio/wav")},
        timeout=DEFAULT_REQUEST_TIMEOUT,
    )
    assert empty.status_code == 400
    assert "reference audio" in empty.json()["error"]["message"]

    ppm = b"P6\n1 1\n255\n\x00\x00\x00"
    wrong_kind = request_audio(qwen_server, speaker_ref_text=transcript,
                               speaker_ref_b64=base64.b64encode(ppm).decode("ascii"))
    assert wrong_kind.status_code == 400
    assert "reference audio" in wrong_kind.json()["error"]["message"]

    n_frames = 10
    args = {"speaker_ref_b64": reference, "n_predict": n_frames}
    wrong_type = request_audio(qwen_server, speaker_ref_text=123, **args)
    assert wrong_type.status_code == 400
    assert "speaker_ref_text must be a string" in wrong_type.json()["error"]["message"]

    speaker_only = read_audio(request_audio(qwen_server, **args))
    icl = read_audio(request_audio(qwen_server, speaker_ref_text=transcript, **args))
    assert icl == read_audio(request_audio(qwen_server, "/v1/audio/speech", speaker_ref_text=transcript, **args))
    assert icl == read_audio(request_audio(qwen_server, speaker_text=transcript, **args))
    assert icl == read_audio(request_audio(qwen_server, speaker_ref_text=transcript, speaker_text="Ignored.", **args))
    assert speaker_only != icl
    assert len(icl) <= n_frames * 1920 * 2
