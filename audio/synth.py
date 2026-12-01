from __future__ import annotations

import threading
from typing import Any

import numpy as np
import sounddevice as sd


PRESETS: dict[str, dict[str, Any]] = {
    # Яркий олдовый лид.
    # Две немного расстроенные пилы создают широкий звук,
    # square на октаву ниже добавляет тело.
    "retro_lead": {
        "oscillators": [
            {
                "wave": "saw",
                "gain": 0.45,
                "octave": 0,
                "detune_cents": -6,
            },
            {
                "wave": "saw",
                "gain": 0.45,
                "octave": 0,
                "detune_cents": 6,
            },
            {
                "wave": "square",
                "gain": 0.10,
                "octave": -1,
                "detune_cents": 0,
            },
        ],
        "attack": 0.01,
        "decay": 0.10,
        "sustain": 0.72,
        "release": 0.10,
        "cutoff": 7_000,
        "drive": 1.7,
        "volume": 0.16,
    },

    # Мягкий, медленно возникающий звук.
    "soft_pad": {
        "oscillators": [
            {
                "wave": "triangle",
                "gain": 0.50,
                "octave": 0,
                "detune_cents": -8,
            },
            {
                "wave": "triangle",
                "gain": 0.50,
                "octave": 0,
                "detune_cents": 8,
            },
            {
                "wave": "sine",
                "gain": 0.15,
                "octave": -1,
                "detune_cents": 0,
            },
        ],
        "attack": 0.35,
        "decay": 0.45,
        "sustain": 0.78,
        "release": 0.80,
        "cutoff": 2_800,
        "drive": 1.05,
        "volume": 0.18,
    },

    # Орган: основная частота и целочисленные гармоники.
    # Частоты 2f, 3f и 4f музыкально связаны с основной нотой.
    "organ": {
        "oscillators": [
            {
                "wave": "sine",
                "gain": 1.00,
                "octave": 0,
                "detune_cents": 0,
            },
            {
                "wave": "sine",
                "gain": 0.50,
                "frequency_ratio": 2.0,
                "detune_cents": 0,
            },
            {
                "wave": "sine",
                "gain": 0.25,
                "frequency_ratio": 3.0,
                "detune_cents": 0,
            },
            {
                "wave": "sine",
                "gain": 0.12,
                "frequency_ratio": 4.0,
                "detune_cents": 0,
            },
        ],
        "attack": 0.015,
        "decay": 0.05,
        "sustain": 0.95,
        "release": 0.15,
        "cutoff": 9_000,
        "drive": 1.15,
        "volume": 0.16,
    },

    # Ретро-игровой звук.
    "chiptune": {
        "oscillators": [
            {
                "wave": "square",
                "gain": 0.80,
                "octave": 0,
                "detune_cents": 0,
            },
            {
                "wave": "square",
                "gain": 0.20,
                "octave": 1,
                "detune_cents": 0,
            },
        ],
        "attack": 0.002,
        "decay": 0.04,
        "sustain": 0.65,
        "release": 0.04,
        "cutoff": 11_000,
        "drive": 1.3,
        "volume": 0.12,
    },

    # Низкий плотный бас.
    "bass": {
        "oscillators": [
            {
                "wave": "saw",
                "gain": 0.55,
                "octave": -1,
                "detune_cents": -3,
            },
            {
                "wave": "square",
                "gain": 0.30,
                "octave": -1,
                "detune_cents": 3,
            },
            {
                "wave": "sine",
                "gain": 0.30,
                "octave": -2,
                "detune_cents": 0,
            },
        ],
        "attack": 0.005,
        "decay": 0.12,
        "sustain": 0.68,
        "release": 0.10,
        "cutoff": 1_600,
        "drive": 2.2,
        "volume": 0.20,
    },

    # Колокольчик: гармоники слегка не совпадают с целыми кратными.
    # Поэтому звук получается металлическим.
    "bell": {
        "oscillators": [
            {
                "wave": "sine",
                "gain": 1.00,
                "frequency_ratio": 1.0,
                "detune_cents": 0,
            },
            {
                "wave": "sine",
                "gain": 0.40,
                "frequency_ratio": 2.01,
                "detune_cents": 0,
            },
            {
                "wave": "sine",
                "gain": 0.22,
                "frequency_ratio": 3.91,
                "detune_cents": 0,
            },
            {
                "wave": "sine",
                "gain": 0.12,
                "frequency_ratio": 5.43,
                "detune_cents": 0,
            },
        ],
        "attack": 0.001,
        "decay": 1.20,
        "sustain": 0.0,
        "release": 0.35,
        "cutoff": 12_000,
        "drive": 1.0,
        "volume": 0.16,
    },

    # Почти исходный мягкий треугольник.
    "simple_triangle": {
        "oscillators": [
            {
                "wave": "triangle",
                "gain": 1.0,
                "octave": 0,
                "detune_cents": 0,
            },
        ],
        "attack": 0.015,
        "decay": 0.05,
        "sustain": 1.0,
        "release": 0.06,
        "cutoff": 10_000,
        "drive": 1.0,
        "volume": 0.15,
    },
}


class BasicSynth:
    def __init__(
        self,
        preset: str = "retro_lead",
        sample_rate: int = 48_000,
        device: int | str | None = None,
    ) -> None:
        if preset not in PRESETS:
            raise ValueError(
                f"Неизвестный пресет: {preset}. "
                f"Доступны: {', '.join(PRESETS)}"
            )

        self.sample_rate = sample_rate
        self.device = device
        self.preset_name = preset
        self.preset = PRESETS[preset]

        self._lock = threading.Lock()

        # MIDI-нота -> состояние отдельного голоса.
        self._voices: dict[int, dict[str, Any]] = {}

        # Состояние простого low-pass фильтра.
        self._filter_state = 0.0

        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=2,
            dtype="float32",
            callback=self._audio_callback,
            latency="low",
            blocksize=0,
            device=self.device,
        )

        self._stream.start()

        print(f"Synth preset: {self.preset_name}")

    @staticmethod
    def midi_to_frequency(midi_note: int) -> float:
        """
        MIDI 69 = A4 = 440 Hz.

        Каждые 12 MIDI-нот увеличивают частоту в два раза.
        """
        return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))

    @staticmethod
    def _generate_wave(
        wave: str,
        phase: np.ndarray,
    ) -> np.ndarray:
        if wave == "sine":
            return np.sin(phase)

        if wave == "square":
            return np.where(
                np.sin(phase) >= 0.0,
                1.0,
                -1.0,
            )

        normalized_phase = phase / (2.0 * np.pi)

        saw = 2.0 * (
            normalized_phase
            - np.floor(normalized_phase + 0.5)
        )

        if wave == "saw":
            return saw

        if wave == "triangle":
            return 2.0 * np.abs(saw) - 1.0

        raise ValueError(f"Неизвестная форма волны: {wave}")

    @staticmethod
    def _frequency_multiplier(
        oscillator: dict[str, Any],
    ) -> float:
        """
        Рассчитывает изменение частоты осциллятора.

        octave=1  -> частота x2
        octave=-1 -> частота /2

        detune_cents=12 означает расстройку на 12 центов.
        100 центов = один полутон.
        """

        if "frequency_ratio" in oscillator:
            base_multiplier = float(
                oscillator["frequency_ratio"]
            )
        else:
            octave = float(oscillator.get("octave", 0))
            base_multiplier = 2.0 ** octave

        detune_cents = float(
            oscillator.get("detune_cents", 0)
        )

        detune_multiplier = 2.0 ** (
            detune_cents / 1_200.0
        )

        return base_multiplier * detune_multiplier

    def _create_voice(self) -> dict[str, Any]:
        oscillator_count = len(
            self.preset["oscillators"]
        )

        return {
            # У каждого осциллятора собственная фаза.
            "phases": [0.0] * oscillator_count,

            # Текущая громкость огибающей.
            "level": 0.0,

            # attack, decay, sustain или release.
            "stage": "attack",
        }

    def set_preset(self, preset: str) -> None:
        """
        Меняет тембр во время работы приложения.
        """

        if preset not in PRESETS:
            raise ValueError(
                f"Неизвестный пресет: {preset}"
            )

        with self._lock:
            self._voices.clear()
            self._filter_state = 0.0

            self.preset_name = preset
            self.preset = PRESETS[preset]

        print(f"Synth preset: {self.preset_name}")

    def set_notes(self, midi_notes: list[int]) -> None:
        """
        Задаёт текущий набор звучащих нот.

        Новые ноты входят в attack.
        Убранные ноты переходят в release.
        """

        requested_notes = {
            int(note)
            for note in midi_notes
            if note is not None
        }

        with self._lock:
            current_notes = set(self._voices)

            # Новые ноты.
            for note in requested_notes - current_notes:
                self._voices[note] = self._create_voice()

            # Если нота вернулась во время release,
            # снова переводим её в attack.
            for note in requested_notes & current_notes:
                voice = self._voices[note]

                if voice["stage"] == "release":
                    voice["stage"] = "attack"

            # Исчезнувшие ноты плавно выключаем.
            for note in current_notes - requested_notes:
                self._voices[note]["stage"] = "release"

    def stop_all(self) -> None:
        with self._lock:
            for voice in self._voices.values():
                voice["stage"] = "release"

    def _envelope_block(
        self,
        voice: dict[str, Any],
        frames: int,
    ) -> np.ndarray:
        """
        Генерирует ADSR-огибающую для одного блока аудио.

        A — Attack: подъём от 0 до 1.
        D — Decay: спад от 1 до sustain.
        S — Sustain: уровень удерживаемой ноты.
        R — Release: затухание после отпускания.
        """

        attack = max(
            float(self.preset["attack"]),
            0.0001,
        )
        decay = max(
            float(self.preset["decay"]),
            0.0001,
        )
        sustain = float(self.preset["sustain"])
        release = max(
            float(self.preset["release"]),
            0.0001,
        )

        envelope = np.empty(
            frames,
            dtype=np.float32,
        )

        level = float(voice["level"])
        stage = str(voice["stage"])

        attack_step = 1.0 / (
            attack * self.sample_rate
        )

        decay_step = (
            1.0 - sustain
        ) / (
            decay * self.sample_rate
        )

        release_step = 1.0 / (
            release * self.sample_rate
        )

        # Здесь цикл небольшой: обычно 64–512 сэмплов.
        # Он нужен, чтобы корректно переходить между ADSR-стадиями.
        for index in range(frames):
            if stage == "attack":
                level += attack_step

                if level >= 1.0:
                    level = 1.0
                    stage = "decay"

            elif stage == "decay":
                level -= decay_step

                if level <= sustain:
                    level = sustain
                    stage = "sustain"

            elif stage == "sustain":
                level = sustain

            elif stage == "release":
                level -= release_step

                if level <= 0.0:
                    level = 0.0

            envelope[index] = level

        voice["level"] = level
        voice["stage"] = stage

        return envelope

    def _generate_voice_signal(
        self,
        midi_note: int,
        voice: dict[str, Any],
        frames: int,
    ) -> np.ndarray:
        base_frequency = self.midi_to_frequency(
            midi_note
        )

        signal = np.zeros(
            frames,
            dtype=np.float32,
        )

        oscillators = self.preset["oscillators"]
        sample_indexes = np.arange(frames)

        total_gain = sum(
            float(oscillator.get("gain", 1.0))
            for oscillator in oscillators
        )

        total_gain = max(total_gain, 0.0001)

        for index, oscillator in enumerate(oscillators):
            multiplier = self._frequency_multiplier(
                oscillator
            )

            frequency = base_frequency * multiplier

            phase_step = (
                2.0
                * np.pi
                * frequency
                / self.sample_rate
            )

            phase_start = float(
                voice["phases"][index]
            )

            phase = (
                phase_start
                + phase_step * sample_indexes
            )

            wave = self._generate_wave(
                oscillator["wave"],
                phase,
            )

            gain = float(
                oscillator.get("gain", 1.0)
            )

            signal += wave * gain

            voice["phases"][index] = float(
                (phase[-1] + phase_step)
                % (2.0 * np.pi)
            )

        # Нормализация суммы осцилляторов.
        return signal / total_gain

    def _apply_low_pass(
        self,
        signal: np.ndarray,
    ) -> np.ndarray:
        """
        Простейший однополюсный low-pass фильтр.

        Маленький cutoff:
            тёмный, мягкий звук.

        Большой cutoff:
            яркий звук с большим количеством верхних гармоник.
        """

        cutoff = float(self.preset["cutoff"])

        cutoff = min(
            cutoff,
            self.sample_rate * 0.45,
        )

        coefficient = np.exp(
            -2.0 * np.pi * cutoff / self.sample_rate
        )

        filtered = np.empty_like(signal)
        previous = self._filter_state

        for index, value in enumerate(signal):
            previous = (
                coefficient * previous
                + (1.0 - coefficient) * value
            )

            filtered[index] = previous

        self._filter_state = float(previous)

        return filtered

    def _audio_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        time_info,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            print(status)

        output = np.zeros(
            frames,
            dtype=np.float32,
        )

        notes_to_remove: list[int] = []

        with self._lock:
            voice_count = max(
                1,
                len(self._voices),
            )

            for midi_note, voice in self._voices.items():
                signal = self._generate_voice_signal(
                    midi_note=midi_note,
                    voice=voice,
                    frames=frames,
                )

                envelope = self._envelope_block(
                    voice=voice,
                    frames=frames,
                )

                output += (
                    signal
                    * envelope
                    / np.sqrt(voice_count)
                )

                if (
                    voice["stage"] == "release"
                    and voice["level"] <= 0.0
                ):
                    notes_to_remove.append(midi_note)

            for midi_note in notes_to_remove:
                self._voices.pop(
                    midi_note,
                    None,
                )

            output = self._apply_low_pass(output)

            # tanh создаёт мягкое насыщение.
            # При drive > 1 появляются дополнительные гармоники.
            drive = float(self.preset["drive"])

            output = np.tanh(
                output * drive
            ) / max(
                np.tanh(drive),
                0.0001,
            )

            output *= float(
                self.preset["volume"]
            )

        output = np.clip(
            output,
            -1.0,
            1.0,
        )

        # Один и тот же сигнал в левый и правый каналы.
        outdata[:, 0] = output
        outdata[:, 1] = output

    def close(self) -> None:
        self.stop_all()

        release = float(
            self.preset["release"]
        )

        # Ограничиваем ожидание при закрытии,
        # чтобы длинный pad не задерживал программу.
        sleep_ms = min(
            int(release * 1_000) + 20,
            500,
        )

        sd.sleep(sleep_ms)

        self._stream.stop()
        self._stream.close()