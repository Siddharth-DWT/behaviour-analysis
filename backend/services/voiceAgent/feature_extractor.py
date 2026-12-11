# services/voiceAgent/feature_extractor.py
"""
NEXUS Voice Agent - Feature Extractor
Extracts acoustic/prosodic features from audio using librosa.

Produces per-speaker, per-window feature vectors containing:
  - F0 (pitch): mean, std, variance, max, min, range
  - Energy: RMS mean, dynamic range
  - Speech rate: syllables/sec proxy, words/min from transcript
  - Voice quality: jitter (local), shimmer, HNR
  - Temporal: pause count, pause duration, filler count
"""
import numpy as np
import librosa
import soundfile as sf
from typing import Optional
from concurrent.futures import ThreadPoolExecutor
import logging

logger = logging.getLogger("nexus.voice.features")

# Analysis window size in seconds
WINDOW_SIZE_SEC = 5.0
HOP_SIZE_SEC = 2.5  # 50% overlap

# Pitch-tracker search range for speech. Speaking F0 sits roughly 65-500 Hz;
# the old C7 ceiling (2093 Hz) let pYIN lock onto harmonics — on a low male
# voice 15% of frames read as >1.6x the median (95th pct 1595 Hz vs 137 Hz
# with a speech-range ceiling).
F0_MIN_HZ = 65.0
F0_MAX_HZ = 500.0

# Speech rate is words over the speaker's speech in a RATE_SPAN_SEC span
# centred on the window, and is not measured (0) with less than
# MIN_RATE_SPEECH_SEC of speech in that span. A few words over a short stretch
# give impossible rates (real call: a 0.86 s segment read 350 wpm, < 4 s up to
# 467 wpm), and a single 5 s window holds ~14 words, so chance alone moves it
# by ±25% and one in-turn pause reads as 36 wpm.
RATE_SPAN_SEC = 10.0
MIN_RATE_SPEECH_SEC = 4.0


class VoiceFeatureExtractor:
    """Extract acoustic features from audio per speaker per time window."""
    
    def __init__(self, sr: int = 16000):
        self.sr = sr  # Target sample rate
    
    def extract_all(
        self,
        audio_path: str,
        segments: list[dict],
        audio_data: tuple = None,
    ) -> dict[str, list[dict]]:
        """
        Extract features for all speakers across the full audio.

        Args:
            audio_path: Path to audio file
            segments: List of diarised transcript segments
                      [{speaker, start_ms, end_ms, text, words}, ...]
            audio_data: Optional pre-loaded (y, sr) tuple to avoid redundant disk I/O.

        Returns:
            Dict of {speaker_id: [feature_vector, feature_vector, ...]}
            Each feature_vector covers a WINDOW_SIZE_SEC window.
        """
        # Use pre-loaded audio if available, otherwise load from disk
        if audio_data is not None:
            y, sr = audio_data
        else:
            y, sr = self._load_audio(audio_path)
        duration_sec = len(y) / sr
        
        # Group segments by speaker
        speakers = set(seg["speaker"] for seg in segments)

        # Parallelise across speakers — each speaker's features are independent
        with ThreadPoolExecutor(max_workers=min(len(speakers), 4)) as executor:
            futures = {}
            for speaker_id in speakers:
                speaker_segments = [s for s in segments if s["speaker"] == speaker_id]
                futures[speaker_id] = executor.submit(
                    self._extract_speaker_features, y, sr, speaker_id, speaker_segments
                )

            features_by_speaker = {}
            for speaker_id, future in futures.items():
                result = future.result()
                if result:
                    features_by_speaker[speaker_id] = result

        return features_by_speaker

    def _extract_speaker_features(
        self,
        y: np.ndarray,
        sr: int,
        speaker_id: str,
        speaker_segments: list[dict],
    ) -> list[dict]:
        """Extract all windows for one speaker. Thread-safe — no shared mutable state."""
        speaker_features = []
        window_samples = int(WINDOW_SIZE_SEC * sr)
        hop_samples = int(HOP_SIZE_SEC * sr)

        last_grid_start = max(0, (len(y) - window_samples) // hop_samples * hop_samples)
        for win_start_sample in range(0, len(y) - window_samples + 1, hop_samples):
            win_end_sample = win_start_sample + window_samples
            win_start_ms = int(win_start_sample / sr * 1000)
            win_end_ms = int(win_end_sample / sr * 1000)

            # Find segments from THIS speaker in THIS window
            win_segments = [
                s for s in speaker_segments
                if s["end_ms"] > win_start_ms and s["start_ms"] < win_end_ms
            ]

            if not win_segments:
                continue  # Speaker not talking in this window

            # Extract audio for this speaker's segments in this window
            speaker_audio = self._extract_speaker_audio(
                y, sr, win_segments, win_start_ms, win_end_ms
            )

            if len(speaker_audio) < sr * 0.3:  # Less than 300ms of speech
                continue

            # Extract features
            features = self._extract_features(
                speaker_audio, sr, win_segments, win_start_ms, win_end_ms,
                rate_segments=speaker_segments,
            )

            if features:
                features["speaker_id"] = speaker_id
                # Store the speaker's actual speaking span within this analysis window,
                # not the full grid boundary. Grid windows can start up to WINDOW_SIZE_SEC
                # before the speaker's first word, causing badges to appear long before speech.
                features["window_start_ms"] = max(
                    min(s["start_ms"] for s in win_segments), win_start_ms
                )
                features["window_end_ms"] = min(
                    max(s["end_ms"] for s in win_segments), win_end_ms
                )
                # Event slot: windows overlap by 50%, so an instantaneous event
                # (an interruption start) lies in 2-3 windows. Each window owns
                # only [grid_start, grid_start + hop); the final grid window owns
                # the tail up to its end. Every instant belongs to exactly one slot.
                features["event_slot_start_ms"] = win_start_ms
                features["event_slot_end_ms"] = (
                    win_end_ms if win_start_sample >= last_grid_start
                    else int((win_start_sample + hop_samples) / sr * 1000)
                )
                speaker_features.append(features)

        return speaker_features
    
    def _load_audio(self, audio_path: str) -> tuple[np.ndarray, int]:
        """
        Load audio file to float32 numpy array at self.sr.
        Delegates to shared loader (librosa first, pyav fallback).
        """
        try:
            from shared.utils.audio_loader import load_audio
            return load_audio(audio_path, sr=self.sr)
        except ImportError:
            pass

        # Inline fallback if shared module unavailable
        y, sr = librosa.load(audio_path, sr=self.sr, mono=True)
        return y, sr

    def _extract_speaker_audio(
        self, y: np.ndarray, sr: int, 
        segments: list[dict], 
        win_start_ms: int, win_end_ms: int
    ) -> np.ndarray:
        """Concatenate audio samples from speaker's segments within window."""
        chunks = []
        for seg in segments:
            # Clamp segment to window boundaries
            seg_start_ms = max(seg["start_ms"], win_start_ms)
            seg_end_ms = min(seg["end_ms"], win_end_ms)
            
            start_sample = int(seg_start_ms / 1000 * sr)
            end_sample = int(seg_end_ms / 1000 * sr)
            
            start_sample = max(0, min(start_sample, len(y)))
            end_sample = max(0, min(end_sample, len(y)))
            
            if end_sample > start_sample:
                chunks.append(y[start_sample:end_sample])
        
        if chunks:
            return np.concatenate(chunks)
        return np.array([], dtype=np.float32)

    @staticmethod
    def _concat_offset_to_abs_ms(
        offset_ms: float, segments: list[dict], win_start_ms: int, win_end_ms: int
    ) -> Optional[int]:
        """
        Map a time offset inside the audio _extract_speaker_audio concatenated
        back to absolute media time (the concatenation drops the gaps between
        this speaker's segments). O(segments in window).
        """
        consumed = 0.0
        for seg in segments:
            s0 = max(seg["start_ms"], win_start_ms)
            s1 = min(seg["end_ms"], win_end_ms)
            if s1 <= s0:
                continue
            if offset_ms < consumed + (s1 - s0):
                return int(s0 + (offset_ms - consumed))
            consumed += s1 - s0
        return None

    def _extract_features(
        self, audio: np.ndarray, sr: int,
        segments: list[dict],
        win_start_ms: int, win_end_ms: int,
        rate_segments: Optional[list[dict]] = None,
    ) -> Optional[dict]:
        """
        Extract all acoustic features from an audio chunk. `segments` are the
        speaker's segments in the window; `rate_segments` (all the speaker's
        segments) let the speech rate use the span around the window.
        """
        if len(audio) < 512:
            return None
        
        features = {}
        
        # ── Pitch (F0) — computed once, reused by jitter/shimmer ──
        f0_voiced = np.array([], dtype=np.float64)
        try:
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio,
                fmin=F0_MIN_HZ,
                fmax=F0_MAX_HZ,
                sr=sr,
                frame_length=2048,
                hop_length=512
            )

            # Filter to voiced frames only (use VAD mask, not just NaN check)
            f0_voiced = f0[voiced_flag] if voiced_flag is not None else f0[~np.isnan(f0)]

            if len(f0_voiced) > 0:
                features["f0_mean"] = float(np.mean(f0_voiced))
                features["f0_std"] = float(np.std(f0_voiced))
                features["f0_variance"] = float(np.var(f0_voiced))
                features["f0_max"] = float(np.max(f0_voiced))
                features["f0_min"] = float(np.min(f0_voiced))
                features["f0_range"] = float(np.max(f0_voiced) - np.min(f0_voiced))
                features["voiced_fraction"] = float(len(f0_voiced) / len(f0))
                # When the pitch peaked (absolute ms) — pitch-spike signals are
                # stamped there instead of across the whole 5 s window.
                voiced_f0 = np.where(voiced_flag, f0, np.nan) if voiced_flag is not None else f0
                peak_frame = int(np.nanargmax(voiced_f0))
                features["f0_peak_ms"] = self._concat_offset_to_abs_ms(
                    peak_frame * 512 / sr * 1000, segments, win_start_ms, win_end_ms,
                )
            else:
                features["f0_mean"] = 0.0
                features["f0_std"] = 0.0
                features["f0_variance"] = 0.0
                features["f0_max"] = 0.0
                features["f0_min"] = 0.0
                features["f0_range"] = 0.0
                features["voiced_fraction"] = 0.0
        except Exception as e:
            logger.warning(f"Pitch extraction failed: {e}")
            features.update({k: 0.0 for k in [
                "f0_mean", "f0_std", "f0_variance", "f0_max", "f0_min", "f0_range", "voiced_fraction"
            ]})
        
        # ── Energy (RMS) ──
        try:
            rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
            rms_db = librosa.amplitude_to_db(rms + 1e-10)
            
            features["energy_rms_db"] = float(np.mean(rms_db))
            features["energy_std_db"] = float(np.std(rms_db))
            features["energy_max_db"] = float(np.max(rms_db))
            features["energy_min_db"] = float(np.min(rms_db))
            features["energy_dynamic_range_db"] = float(np.max(rms_db) - np.min(rms_db))
        except Exception as e:
            logger.warning(f"Energy extraction failed: {e}")
            features.update({k: 0.0 for k in [
                "energy_rms_db", "energy_std_db", "energy_max_db", "energy_min_db", "energy_dynamic_range_db"
            ]})
        
        # ── Speech Rate (proxy) ──
        try:
            window_words, speaker_time_sec = self._spoken_words(segments, win_start_ms, win_end_ms)
            centre_ms = (win_start_ms + win_end_ms) // 2
            half_ms = int(RATE_SPAN_SEC * 500)
            span_words, span_sec = self._spoken_words(
                rate_segments or segments, centre_ms - half_ms, centre_ms + half_ms,
            )
            features["speech_rate_wpm"] = (
                float(span_words / (span_sec / 60.0)) if span_sec >= MIN_RATE_SPEECH_SEC else 0.0
            )

            features["word_count"] = int(round(window_words))
            features["speaking_time_sec"] = float(speaker_time_sec)
        except Exception as e:
            logger.warning(f"Rate extraction failed: {e}")
            features.update({"speech_rate_wpm": 0.0, "word_count": 0, "speaking_time_sec": 0.0})

        # Spectral flux as syllable rate proxy — separate, so an audio-analysis
        # failure cannot wipe the transcript-based rate above.
        try:
            onset_env = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=512)
            features["onset_rate"] = float(
                len(librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=512))
                / (len(audio) / sr)
            )
        except Exception as e:
            logger.warning(f"Onset-rate extraction failed: {e}")
            features["onset_rate"] = 0.0
        
        # ── Voice Quality: Jitter & Shimmer ──
        try:
            jitter, shimmer = self._compute_jitter_shimmer(audio, sr, f0_voiced)
            features["jitter_local_pct"] = jitter
            features["shimmer_local_pct"] = shimmer
        except Exception as e:
            logger.warning(f"Jitter/shimmer extraction failed: {e}")
            features["jitter_local_pct"] = 0.0
            features["shimmer_local_pct"] = 0.0
        
        # ── HNR (Harmonics-to-Noise Ratio) ──
        try:
            features["hnr_db"] = self._compute_hnr(audio, sr)
        except Exception as e:
            logger.warning(f"HNR extraction failed: {e}")
            features["hnr_db"] = 0.0
        
        # ── Spectral Centroid (brightness/tension indicator) ──
        try:
            centroid = librosa.feature.spectral_centroid(y=audio, sr=sr, hop_length=512)[0]
            features["spectral_centroid_hz"] = float(np.mean(centroid))
        except Exception:
            features["spectral_centroid_hz"] = 0.0
        
        # ── Pause Detection ──
        try:
            pause_info = self._detect_pauses(audio, sr, segments, win_start_ms, win_end_ms)
            features.update(pause_info)
        except Exception:
            features.update({
                "pause_count": 0, "total_pause_ms": 0, 
                "avg_pause_ms": 0, "max_pause_ms": 0, "pause_ratio": 0.0
            })
        
        # ── Filler Words (from transcript) ──
        try:
            filler_info = self._count_fillers(segments, win_start_ms, win_end_ms)
            features.update(filler_info)
        except Exception:
            features.update({
                "filler_count": 0, "filler_rate_pct": 0.0,
                "um_count": 0, "uh_count": 0, "like_count": 0,
                "fillers_detected": []
            })
        
        return features
    
    def _compute_jitter_shimmer(self, audio: np.ndarray, sr: int, f0_voiced: np.ndarray = None) -> tuple[float, float]:
        """
        Compute local jitter (F0 perturbation) and shimmer (amplitude perturbation).
        Reuses f0_voiced from _extract_features to avoid a redundant pyin call.
        """
        if f0_voiced is None or len(f0_voiced) == 0:
            f0, voiced_flag, _ = librosa.pyin(
                audio, fmin=F0_MIN_HZ, fmax=F0_MAX_HZ, sr=sr,
                frame_length=2048, hop_length=512
            )
            f0_voiced = f0[voiced_flag] if voiced_flag is not None else f0[~np.isnan(f0)]

        if len(f0_voiced) < 3:
            return 0.0, 0.0
        
        # Jitter: mean absolute difference between consecutive periods
        period_diffs = np.abs(np.diff(1.0 / (f0_voiced + 1e-10)))
        mean_period = np.mean(1.0 / (f0_voiced + 1e-10))
        jitter_pct = float(np.mean(period_diffs) / (mean_period + 1e-10) * 100)
        
        # Shimmer: mean absolute difference between consecutive amplitudes
        rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
        if len(rms) < 3:
            return jitter_pct, 0.0
        
        amp_diffs = np.abs(np.diff(rms))
        mean_amp = np.mean(rms)
        shimmer_pct = float(np.mean(amp_diffs) / (mean_amp + 1e-10) * 100)
        
        return min(jitter_pct, 20.0), min(shimmer_pct, 30.0)  # Clamp outliers
    
    def _compute_hnr(self, audio: np.ndarray, sr: int) -> float:
        """
        Compute Harmonics-to-Noise Ratio proxy via spectral flatness.

        Spectral flatness (Wiener entropy) measures how tonal vs noise-like a
        signal is: 0 = perfectly tonal (harmonic), 1 = white noise.
        Converting to dB gives a value that correlates well with true HNR:
          - Clean speech   → ~15-25 dB
          - Breathy/tense  → ~8-14 dB
          - Background noise → ~2-6 dB

        This is more robust than autocorrelation on codec-compressed audio
        (MP4/MP3/M4A) where quantisation artefacts destroy periodicity cues.
        """
        hop_length = int(0.01 * sr)  # 10ms hop
        flatness = librosa.feature.spectral_flatness(y=audio, hop_length=hop_length)
        # flatness shape: (1, T) — values in [0, 1]
        mean_flatness = float(np.mean(flatness))
        hnr_db = -10.0 * np.log10(mean_flatness + 1e-10)
        return float(np.clip(hnr_db, 0.0, 40.0))
    
    def _detect_pauses(
        self, audio: np.ndarray, sr: int,
        segments: list[dict],
        win_start_ms: int, win_end_ms: int
    ) -> dict:
        """
        Detect hesitation pauses within this speaker's own speech.
        Goldman-Eisler (1968): pauses > 250ms are hesitation pauses.

        Pauses are gaps between consecutive WORDS inside the speaker's segments,
        clipped to this window (word times are seconds). Gaps between the
        speaker's consecutive segments are, with one segment per turn, the other
        speaker talking — not hesitation — so they are used only when no segment
        carries word timings (backends without word timestamps).
        """
        pauses = []
        sorted_segs = sorted(segments, key=lambda s: s["start_ms"])

        have_words = False
        for seg in sorted_segs:
            words = [w for w in (seg.get("words") or []) if w.get("start") is not None]
            if len(words) < 2:
                continue
            have_words = True
            words.sort(key=lambda w: w["start"])
            for a, b in zip(words, words[1:]):
                gap_start = int(float(a.get("end", a["start"])) * 1000)
                gap_end = int(float(b["start"]) * 1000)
                if gap_start < win_start_ms or gap_end > win_end_ms:
                    continue
                gap_ms = gap_end - gap_start
                if 250 < gap_ms < 10000:  # 250ms - 10s = meaningful pause
                    pauses.append(gap_ms)

        if not have_words:
            for i in range(len(sorted_segs) - 1):
                gap_ms = sorted_segs[i + 1]["start_ms"] - sorted_segs[i]["end_ms"]
                if 250 < gap_ms < 10000:
                    pauses.append(gap_ms)

        total_window_ms = win_end_ms - win_start_ms
        total_pause_ms = sum(pauses) if pauses else 0
        
        return {
            "pause_count": len(pauses),
            "total_pause_ms": total_pause_ms,
            "avg_pause_ms": int(np.mean(pauses)) if pauses else 0,
            "max_pause_ms": int(max(pauses)) if pauses else 0,
            "pause_ratio": float(total_pause_ms / total_window_ms) if total_window_ms > 0 else 0.0,
        }

    @classmethod
    def _spoken_words(cls, segments: list[dict], lo_ms: int, hi_ms: int) -> tuple[float, float]:
        """
        (words, seconds of segment time) inside [lo_ms, hi_ms). Words are counted
        by their timestamps when the segment has them, otherwise prorated by
        overlap (every stretch of an untimed turn gets the turn's average rate).
        """
        words, speech_ms = 0.0, 0
        for s in segments:
            seg_dur_ms = s["end_ms"] - s["start_ms"]
            overlap_ms = min(s["end_ms"], hi_ms) - max(s["start_ms"], lo_ms)
            if seg_dur_ms <= 0 or overlap_ms <= 0:
                continue
            speech_ms += overlap_ms
            if any(w.get("start") is not None for w in (s.get("words") or [])):
                words += len(cls._window_words(s, lo_ms, hi_ms)[0])
            else:
                words += len(s.get("text", "").split()) * (overlap_ms / seg_dur_ms)
        return words, speech_ms / 1000.0

    @staticmethod
    def _window_words(
        seg: dict, win_start_ms: Optional[int], win_end_ms: Optional[int]
    ) -> tuple[list[str], list[Optional[int]]]:
        """
        Lower-cased words of a segment with their start times (ms). With word
        timestamps and a window, only words starting inside the window are
        returned — a long utterance's fillers are then counted once, in the
        window they occur, instead of in every window the utterance overlaps.
        Without word timestamps the whole text is used, times unknown.
        """
        timed = [w for w in (seg.get("words") or []) if w.get("start") is not None]
        if timed and win_start_ms is not None and win_end_ms is not None:
            words, times = [], []
            for w in timed:
                t_ms = int(float(w["start"]) * 1000)          # word times are seconds
                if win_start_ms <= t_ms < win_end_ms:
                    words.append(str(w.get("word", "")).lower())
                    times.append(t_ms)
            return words, times
        words = seg.get("text", "").lower().split()
        return words, [None] * len(words)

    def _count_fillers(
        self, segments: list[dict],
        win_start_ms: Optional[int] = None, win_end_ms: Optional[int] = None,
    ) -> dict:
        """
        Count filler words from transcript segments.
        Clark & Fox Tree (2002): 'uh' = minor delay, 'um' = major delay.
        Each detected filler carries its own start_ms when word timings exist.
        """
        PRIMARY_FILLERS = {"um", "uh", "er", "ah", "uhm", "erm"}
        # Two-word discourse markers (only bigrams are matched here; standalone
        # "like" is handled below).
        SECONDARY_FILLERS = {"you know", "i mean", "sort of", "kind of", "okay so"}
        # "a kind of tool", "what sort of thing" — a noun phrase, not hedging.
        NOUN_PHRASE_DETERMINERS = {"a", "an", "the", "this", "that", "what", "which",
                                   "some", "any", "every", "one", "same", "different"}
        # "I like it", "we'd like", "looks like" — verb or comparison, not a filler
        # (unless commas set it off: "with you, like, um" is a filler).
        LIKE_NOT_FILLER_AFTER = {"would", "looks", "sounds", "feels", "seems", "is", "was",
                                 "i", "you", "we", "they", "he", "she", "i'd", "we'd",
                                 "you'd", "they'd", "really", "just", "don't", "didn't",
                                 "do", "does", "did", "look", "sound", "feel", "seem"}

        fillers_detected = []
        total_words = 0
        um_count = 0
        uh_count = 0
        like_count = 0

        for seg in segments:
            words, word_ms = self._window_words(seg, win_start_ms, win_end_ms)
            total_words += len(words)

            for i, word in enumerate(words):
                clean = word.strip(".,!?;:'\"")

                if clean in PRIMARY_FILLERS:
                    filler_type = "major_delay" if clean in {"um", "uhm"} else "minor_delay"
                    fillers_detected.append({
                        "word": clean,
                        "type": filler_type,
                        "segment_start_ms": seg.get("start_ms", 0),
                        "start_ms": word_ms[i],
                    })
                    if clean in {"um", "uhm"}:
                        um_count += 1
                    elif clean in {"uh", "er", "ah", "erm"}:
                        uh_count += 1
                
                # Check bigrams for secondary fillers
                prev_word = words[i - 1].strip(".,!?;:'\"") if i > 0 else ""
                if i < len(words) - 1:
                    bigram = f"{clean} {words[i+1].strip('.,!?;:')}"
                    if bigram in ("kind of", "sort of") and prev_word in NOUN_PHRASE_DETERMINERS:
                        bigram = ""
                    if bigram in SECONDARY_FILLERS:
                        fillers_detected.append({
                            "word": bigram,
                            "type": "discourse_marker",
                            "segment_start_ms": seg.get("start_ms", 0),
                            "start_ms": word_ms[i],
                        })

                # Standalone "like" as filler (not a verb or comparison)
                # ", like" opens an aside; "I really like, some of it…" is a verb at a clause end.
                comma_set_off = words[i - 1].endswith(",")
                if clean == "like" and 0 < i < len(words) - 1 and (
                    comma_set_off or prev_word not in LIKE_NOT_FILLER_AFTER
                ):
                    like_count += 1
                    fillers_detected.append({
                        "word": "like",
                        "type": "discourse_marker",
                        "segment_start_ms": seg.get("start_ms", 0),
                        "start_ms": word_ms[i],
                    })

        filler_count = len(fillers_detected)
        filler_rate_pct = (filler_count / total_words * 100) if total_words > 0 else 0.0
        filler_times = [f["start_ms"] for f in fillers_detected if f.get("start_ms") is not None]

        return {
            "filler_count": filler_count,
            "filler_rate_pct": round(filler_rate_pct, 3),
            "um_count": um_count,
            "uh_count": uh_count,
            "like_count": like_count,
            "fillers_detected": fillers_detected,
            # First/last filler word in the window — the filler signal's event span.
            "filler_event_start_ms": min(filler_times) if filler_times else None,
            "filler_event_end_ms": max(filler_times) if filler_times else None,
            "total_words_in_window": total_words,
        }
