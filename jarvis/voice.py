"""Optional voice: text-to-speech with pyttsx3 (offline) and speech-to-text with
SpeechRecognition. Both are optional installs; JARVIS works fine without them."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys


_WINDOWS_TTS = (
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = 1; "
    "$s.Speak([Console]::In.ReadToEnd())"
)


class Voice:
    """Speaks answers and (optionally) listens. On Windows, speech goes through the built-in
    System.Speech engine in a short-lived PowerShell process: pyttsx3's Windows driver tends to go
    silent, then hang, after the first sentence, which froze the whole assistant."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._tts = None  # "windows" | "pyttsx3" | None
        if not enabled:
            return
        if sys.platform == "win32" and shutil.which("powershell"):
            self._tts = "windows"
            return
        try:
            import pyttsx3  # noqa: F401

            self._tts = "pyttsx3"
        except Exception as exc:  # missing package or no audio device
            print(f"[voice] text-to-speech unavailable ({exc}); continuing in text mode.")

    def say(self, text: str) -> None:
        if not self._tts:
            return
        plain = re.sub(r"https?://\S+", "link", text)
        for latex, word in ((r"\times", " times "), (r"\cdot", " times "), (r"\div", " divided by ")):
            plain = plain.replace(latex, word)
        plain = re.sub(r"\\[a-zA-Z]+", " ", plain)              # other LaTeX commands
        plain = re.sub(r"(?m)^\s*[-*]\s+", "", plain)            # bullet markers
        plain = re.sub(r"[$#*_`>\[\]{}()|~\\]+", " ", plain)   # don't read Markdown/LaTeX symbols aloud
        plain = re.sub(r"\s+", " ", plain).strip()[:900]
        if not plain:
            return
        try:
            if self._tts == "windows":
                subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_TTS],
                               input=plain, text=True, encoding="utf-8", timeout=120,
                               capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            else:
                import pyttsx3

                engine = pyttsx3.init()  # a fresh engine per answer avoids the "speaks once" bug
                engine.setProperty("rate", 175)
                engine.say(plain)
                engine.runAndWait()
                engine.stop()
        except Exception as exc:  # speech must never crash or block the assistant
            print(f"[voice] could not speak ({type(exc).__name__}); continuing.")

    def listen(self) -> str | None:
        """Return recognised speech, or None if voice input is unavailable."""
        if not self.enabled:
            return None
        try:
            import speech_recognition as sr
        except ImportError:
            return None
        rec = sr.Recognizer()
        # Wait this long in silence before deciding you've finished (default 2 s; JARVIS_PAUSE_SECONDS).
        rec.pause_threshold = float(os.getenv("JARVIS_PAUSE_SECONDS", "2.0"))
        rec.non_speaking_duration = min(1.0, rec.pause_threshold)
        mic_index = os.getenv("JARVIS_MIC_INDEX")
        try:
            with sr.Microphone(device_index=int(mic_index) if mic_index else None) as mic:
                rec.adjust_for_ambient_noise(mic, duration=1.0)
                # Never let a noisy room push the threshold so high that normal speech is ignored.
                rec.energy_threshold = min(rec.energy_threshold, 1500)
                # Keep the threshold fixed while you talk: a "dynamic" one creeps up mid-sentence
                # and makes normal speech look like silence, which cut commands off early.
                rec.dynamic_energy_threshold = False
                print("🎙  Listening... speak now (pause for 2 seconds when you're done)")
                audio = rec.listen(mic, timeout=15, phrase_time_limit=60)
            return rec.recognize_google(audio, language=os.getenv("JARVIS_VOICE_LANG", "en-IN"))
        except sr.WaitTimeoutError:
            print("[voice] I didn't hear anything. Check the microphone (or set JARVIS_MIC_INDEX, see "
                  "`python -m jarvis.voice`), or type instead.")
        except sr.UnknownValueError:
            print("[voice] I heard you but couldn't make out the words; please try again or type.")
        except Exception as exc:
            print(f"[voice] voice input failed ({type(exc).__name__}: {exc}); please type instead.")
        return None


def list_microphones() -> None:
    """Diagnostic: `python -m jarvis.voice` lists microphones and shows the live input level."""
    import speech_recognition as sr

    for i, name in enumerate(sr.Microphone.list_microphone_names()):
        print(f"{i:3d}  {name}")
    print("\nSet JARVIS_MIC_INDEX=<number> in .env to choose one. Testing the default mic for 5 seconds; speak now...")
    rec = sr.Recognizer()
    mic_index = os.getenv("JARVIS_MIC_INDEX")
    with sr.Microphone(device_index=int(mic_index) if mic_index else None) as mic:
        rec.adjust_for_ambient_noise(mic, duration=1.0)
        print(f"background noise level: {rec.energy_threshold:.0f}")
        try:
            audio = rec.listen(mic, timeout=5, phrase_time_limit=6)
            print("heard:", rec.recognize_google(audio, language=os.getenv("JARVIS_VOICE_LANG", "en-IN")))
        except Exception as exc:
            print(f"nothing recognised ({type(exc).__name__}): this microphone isn't picking you up.")


if __name__ == "__main__":
    from . import config  # noqa: F401  (loads .env so JARVIS_MIC_INDEX applies)

    list_microphones()
