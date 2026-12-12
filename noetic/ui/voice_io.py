"""
Offline Windows Built-in Speech I/O (System.Speech).

100% pure offline Windows SpeechSynthesizer (speaker) and SpeechRecognitionEngine
(microphone) — zero LLMs, zero cloud APIs, zero extra pip dependencies.
"""

import re
import subprocess
import threading
from typing import Optional, Tuple

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
_TTS_LOCK = threading.Lock()
_ACTIVE_TTS_PROC: Optional[subprocess.Popen] = None


def clean_for_speech(text: str) -> str:
    """Strip markdown/code formatting so spoken replies sound natural."""
    if not text:
        return ""
    cleaned = re.sub(r"```[\s\S]*?```", " Code block generated. ", text)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"[⚡🧩💻🌐📋🧠🎤🔊•→↔]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:1500]


def stop_speaking() -> None:
    """Terminate any currently speaking Windows SpeechSynthesizer process."""
    global _ACTIVE_TTS_PROC
    with _TTS_LOCK:
        if _ACTIVE_TTS_PROC is not None and _ACTIVE_TTS_PROC.poll() is None:
            try:
                _ACTIVE_TTS_PROC.terminate()
            except Exception:
                pass
        _ACTIVE_TTS_PROC = None


def speak_async(text: str) -> None:
    """Speak text asynchronously via Windows System.Speech.Synthesis.SpeechSynthesizer."""
    spoken = clean_for_speech(text)
    if not spoken:
        return
    stop_speaking()

    def _run() -> None:
        global _ACTIVE_TTS_PROC
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = 1; "
            "$t = [Console]::In.ReadToEnd(); "
            "if ($t) { $s.Speak($t) }; "
            "$s.Dispose()"
        )
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_CREATE_NO_WINDOW,
            )
            with _TTS_LOCK:
                _ACTIVE_TTS_PROC = proc
            proc.communicate(input=spoken.encode("utf-8"), timeout=45)
        except Exception:
            pass
        finally:
            with _TTS_LOCK:
                if _ACTIVE_TTS_PROC is not None and _ACTIVE_TTS_PROC.poll() is not None:
                    _ACTIVE_TTS_PROC = None

    threading.Thread(target=_run, daemon=True).start()


def listen_once(timeout_sec: int = 8) -> Tuple[str, Optional[str]]:
    """
    Listen once from the default Windows microphone via System.Speech.Recognition.
    Returns (recognized_text, error_message_or_none).
    """
    stop_speaking()
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "try { "
        "$rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine; "
        "$rec.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); "
        "$rec.SetInputToDefaultAudioDevice(); "
        f"$res = $rec.Recognize([TimeSpan]::FromSeconds({int(timeout_sec)})); "
        "if ($res -and $res.Text) { Write-Output $res.Text }; "
        "$rec.Dispose() "
        "} catch { Write-Error $_.Exception.Message; exit 1 }"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=timeout_sec + 6,
            creationflags=_CREATE_NO_WINDOW,
        )
        if res.returncode != 0:
            err = (res.stderr or "").strip() or "Microphone/Speech Recognition unavailable."
            return "", err
        return (res.stdout or "").strip(), None
    except subprocess.TimeoutExpired:
        return "", "Listening timed out — try speaking closer to the mic."
    except Exception as exc:
        return "", str(exc)
