DEGREE_NAMES = {
    0: "I",
    1: "II",
    2: "III",
    3: "IV",
    4: "V",
    5: "VI",
    6: "VII",
    7: "Octave",
}


# Номера нот внутри октавы
NOTE_TO_SEMITONE = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}


# Интервалы гаммы в полутонах от тоники
SCALE_PATTERNS = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
}


# Пока используем диезные названия.
# Позже при желании сделаем правильные Bb, Eb и т. д.
SEMITONE_TO_NOTE = {
    0: "C",
    1: "C#",
    2: "D",
    3: "D#",
    4: "E",
    5: "F",
    6: "F#",
    7: "G",
    8: "G#",
    9: "A",
    10: "A#",
    11: "B",
}

INTERVAL_NAMES = {
    0: "unison",
    1: "second",
    2: "third",
    3: "fourth",
    4: "fifth",
    5: "sixth",
    6: "seventh",
    7: "octave",
}

GESTURE_VALUES = {
    (False, False, False, False, False): None,  # пауза

    (False, True, False, False, False): 0,
    (False, True, True, False, False): 1,
    (False, True, True, True, False): 2,
    (False, True, True, True, True): 3,
    (True, True, True, True, True): 4,
    (False, True, False, False, True): 5,
    (True, False, False, False, True): 6,

    # Только большой палец — октава.
    (True, False, False, False, False): 7,
}


def get_gesture_value(
    fingers: dict[str, bool],
    max_value: int = 7,
) -> int | None:
    """
    Возвращает значение жеста.

    max_value=6 — разрешены значения 0–6.
    max_value=7 — разрешены значения 0–7.
    """

    pattern = (
        fingers["thumb"],
        fingers["index"],
        fingers["middle"],
        fingers["ring"],
        fingers["pinky"],
    )

    value = GESTURE_VALUES.get(pattern)

    if value is None:
        return None

    if value > max_value:
        return None

    return value

def build_scale(
    tonic: str,
    mode: str,
    octave: int = 4,
) -> list[dict]:
    """
    Строит гамму из семи ступеней.

    Например:
    build_scale("D", "minor", 4)
    """

    if tonic not in NOTE_TO_SEMITONE:
        raise ValueError(f"Неизвестная тоника: {tonic}")

    if mode not in SCALE_PATTERNS:
        raise ValueError(
            f"Неизвестный тип гаммы: {mode}. "
            f"Доступно: {list(SCALE_PATTERNS)}"
        )

    tonic_semitone = NOTE_TO_SEMITONE[tonic]

    # MIDI: C4 = 60
    tonic_midi = 12 * (octave + 1) + tonic_semitone

    scale = []

    for interval in SCALE_PATTERNS[mode]:
        midi_note = tonic_midi + interval
        note_semitone = midi_note % 12
        note_octave = midi_note // 12 - 1

        scale.append({
            "name": SEMITONE_TO_NOTE[note_semitone],
            "octave": note_octave,
            "full_name": (
                f"{SEMITONE_TO_NOTE[note_semitone]}"
                f"{note_octave}"
            ),
            "midi": midi_note,
        })

    return scale


def get_notes(
    scale: list[dict],
    degree: int | None,
    interval_steps: int | None,
) -> dict | None:
    if degree is None:
        return None

    first_note = scale[degree]

    result = {
        "first_midi": first_note["midi"],
        "first_name": first_note["full_name"],
        "second_midi": None,
        "second_name": None,
    }

    # Правая рука не видна или показывает кулак:
    # играем только основную ноту.
    if interval_steps is None or interval_steps == 0:
        return result

    # 1 палец = следующая ступень,
    # 2 пальца = терция и т. д.
    absolute_second_index = degree + interval_steps
    second_degree = absolute_second_index % len(scale)
    octave_shift = absolute_second_index // len(scale)

    base_second_note = scale[second_degree]
    second_midi = base_second_note["midi"] + octave_shift * 12
    second_octave = second_midi // 12 - 1

    result["second_midi"] = second_midi
    result["second_name"] = (
        f"{base_second_note['name']}{second_octave}"
    )

    return result