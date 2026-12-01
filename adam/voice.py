"""Optional voice: text-to-speech with pyttsx3 (offline) and speech-to-text with
SpeechRecognition. Both are optional installs; ADAM works fine without them."""

from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time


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
        self._queue: queue.Queue[str] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._recognizer = None   # created and calibrated once, then reused for every question
        self._mic_index: int | None = None
        self._interrupted = threading.Event()  # set when you press a key while ADAM is talking
        self._proc: subprocess.Popen | None = None
        self._hinted = False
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

    def status(self) -> str:
        """One line for the start-up banner, so it is obvious whether ADAM will talk."""
        if not self.enabled:
            return "OFF (answers are text only; start with `python -m adam --voice` or set ADAM_VOICE=1 to hear them)"
        if not self._tts:
            return "ON, but no speech engine is available (see the [voice] message above)"
        engine = "Windows System.Speech" if self._tts == "windows" else "pyttsx3"
        return f"ON, speaking with {engine}; press a key to interrupt"

    def say_async(self, text: str) -> None:
        """Queue text to be spoken in the background, so ADAM can start talking while it is still writing.
        While one chunk is being spoken, later chunks pile up and are spoken together (no gaps between sentences)."""
        if not self._tts or self._interrupted.is_set():
            return
        if self._worker is None:
            self._worker = threading.Thread(target=self._speak_queue, daemon=True)
            self._worker.start()
        self._queue.put(text)

    def wait(self) -> None:
        """Block until everything queued has been spoken (so the microphone does not hear ADAM's own voice)."""
        if self._worker is not None:
            self._queue.join()
        self._interrupted.clear()  # the next reply may be spoken again

    def stop(self) -> None:
        """Cut ADAM off mid-sentence: drop everything still queued and kill the speech in progress."""
        self._interrupted.set()
        try:
            while True:
                self._queue.get_nowait()
                self._queue.task_done()
        except queue.Empty:
            pass
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.kill()

    @staticmethod
    def _key_pressed() -> bool:
        """True if you pressed a key (Windows) or Enter (elsewhere) since the last check."""
        try:
            if sys.platform == "win32":
                import msvcrt

                pressed = False
                while msvcrt.kbhit():
                    msvcrt.getwch()
                    pressed = True
                return pressed
            import select

            if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
                return True
        except Exception:
            pass
        return False

    def _speak_queue(self) -> None:
        while True:
            chunk = self._queue.get()
            taken = 1
            try:
                while True:  # take whatever else has arrived meanwhile and say it in one go
                    chunk += " " + self._queue.get_nowait()
                    taken += 1
            except queue.Empty:
                pass
            try:
                if not self._interrupted.is_set():
                    self._say_now(chunk)
            finally:
                for _ in range(taken):
                    self._queue.task_done()

    def say(self, text: str) -> None:
        """Speak and wait until done (after anything already queued)."""
        self.wait()
        self._say_now(text)

    def deliver(self, answer: str, already_spoken: bool) -> None:
        """Finish a reply: if it was spoken live while streaming just wait for the voice, otherwise speak it now."""
        if already_spoken:
            self.wait()
        else:
            self.say(answer)

    def _say_now(self, text: str) -> None:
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
            self._key_pressed()  # throw away keys typed earlier (such as the Enter that sent the question)
            if not self._hinted:
                self._hinted = True
                print("(press a key, or Ctrl+C, while I'm speaking to interrupt me)")
            if self._tts == "windows":
                proc = self._proc = subprocess.Popen(
                    ["powershell", "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_TTS],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                proc.stdin.write(plain.encode("utf-8"))
                proc.stdin.close()
                deadline = time.monotonic() + 120
                try:
                    while proc.poll() is None and time.monotonic() < deadline:
                        if self._key_pressed():
                            self.stop()
                            print("(interrupted)")
                            break
                        time.sleep(0.05)
                except KeyboardInterrupt:  # Ctrl+C also works, e.g. in terminals where single key presses can't be read
                    self.stop()
                    print("(interrupted)")
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            else:
                import pyttsx3

                engine = pyttsx3.init()  # a fresh engine per answer avoids the "speaks once" bug
                engine.setProperty("rate", 175)
                engine.say(plain)

                def check_key(*_):
                    if self._key_pressed():
                        self.stop()
                        print("(interrupted)")
                        engine.stop()

                engine.connect("started-word", check_key)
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
        # Silence this long means you have finished (ADAM_PAUSE_SECONDS). It is also dead time added to every
        # question, so keep it as short as your speaking rhythm allows.
        pause = float(os.getenv("ADAM_PAUSE_SECONDS", "1.2"))
        mic_index = os.getenv("ADAM_MIC_INDEX")
        try:
            rec = self._recognizer
            first_time = rec is None
            if first_time:
                rec = self._recognizer = sr.Recognizer()
            rec.pause_threshold = pause
            rec.non_speaking_duration = min(0.5, pause)
            with sr.Microphone(device_index=int(mic_index) if mic_index else None) as mic:
                if first_time:  # measure the room's noise once, not before every question (it cost about a second each time)
                    rec.adjust_for_ambient_noise(mic, duration=0.7)
                    # Never let a noisy room push the threshold so high that normal speech is ignored.
                    rec.energy_threshold = min(rec.energy_threshold, 1500)
                    # Keep the threshold fixed while you talk: a "dynamic" one creeps up mid-sentence
                    # and makes normal speech look like silence, which cut commands off early.
                    rec.dynamic_energy_threshold = False
                print(f"🎙  Listening... speak now (pause for {pause:g} s when you're done)")
                audio = rec.listen(mic, timeout=15, phrase_time_limit=60)
            return rec.recognize_google(audio, language=os.getenv("ADAM_VOICE_LANG", "en-IN"))
        except sr.WaitTimeoutError:
            print("[voice] I didn't hear anything. Check the microphone (or set ADAM_MIC_INDEX, see "
                  "`python -m adam.voice`), or type instead.")
        except sr.UnknownValueError:
            print("[voice] I heard you but couldn't make out the words; please try again or type.")
        except Exception as exc:
            print(f"[voice] voice input failed ({type(exc).__name__}: {exc}); please type instead.")
        return None


def list_microphones() -> None:
    """Diagnostic: `python -m adam.voice` lists microphones and shows the live input level."""
    import speech_recognition as sr

    for i, name in enumerate(sr.Microphone.list_microphone_names()):
        print(f"{i:3d}  {name}")
    print("\nSet ADAM_MIC_INDEX=<number> in .env to choose one. Testing the default mic for 5 seconds; speak now...")
    rec = sr.Recognizer()
    mic_index = os.getenv("ADAM_MIC_INDEX")
    with sr.Microphone(device_index=int(mic_index) if mic_index else None) as mic:
        rec.adjust_for_ambient_noise(mic, duration=1.0)
        print(f"background noise level: {rec.energy_threshold:.0f}")
        try:
            audio = rec.listen(mic, timeout=5, phrase_time_limit=6)
            print("heard:", rec.recognize_google(audio, language=os.getenv("ADAM_VOICE_LANG", "en-IN")))
        except Exception as exc:
            print(f"nothing recognised ({type(exc).__name__}): this microphone isn't picking you up.")


if __name__ == "__main__":
    from . import config  # noqa: F401  (loads .env so ADAM_MIC_INDEX applies)

    if sys.argv[1:2] == ["say"]:  # `python -m adam.voice say [text]`: does speech output work on this computer?
        speaker = Voice(True)
        print(speaker.status())
        speaker.say(" ".join(sys.argv[2:]) or "Hello, this is ADAM. If you can hear me, speech output works.")
    else:
        list_microphones()
