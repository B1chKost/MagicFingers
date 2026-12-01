import tkinter as tk
from tkinter import ttk


TONICS = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B",
]

MODES = [
    "major",
    "minor",
]

OCTAVES = [
    2,
    3,
    4,
    5,
]

SYNTH_PRESETS = [
    "retro_lead",
    "soft_pad",
    "organ",
    "chiptune",
    "bass",
    "bell",
    "simple_triangle",
]


def open_settings(
    current_tonic: str,
    current_mode: str,
    current_octave: int,
    current_preset: str,
) -> tuple[str, str, int, str] | None:
    """
    Возвращает:

    tonic, mode, octave, preset

    либо None, если окно закрыли без применения.
    """

    result = None

    root = tk.Tk()
    root.title("Hand Music Settings")
    root.geometry("340x360")
    root.resizable(False, False)

    tonic_var = tk.StringVar(value=current_tonic)
    mode_var = tk.StringVar(value=current_mode)
    octave_var = tk.IntVar(value=current_octave)
    preset_var = tk.StringVar(value=current_preset)

    ttk.Label(
        root,
        text="Hand Music",
        font=("Arial", 16, "bold"),
    ).pack(pady=(20, 15))

    ttk.Label(root, text="Тоника").pack()

    tonic_box = ttk.Combobox(
        root,
        values=TONICS,
        textvariable=tonic_var,
        state="readonly",
        width=20,
    )
    tonic_box.pack(pady=(5, 12))

    ttk.Label(root, text="Лад").pack()

    mode_box = ttk.Combobox(
        root,
        values=MODES,
        textvariable=mode_var,
        state="readonly",
        width=20,
    )
    mode_box.pack(pady=(5, 12))

    ttk.Label(root, text="Октава").pack()

    octave_box = ttk.Combobox(
        root,
        values=OCTAVES,
        textvariable=octave_var,
        state="readonly",
        width=20,
    )
    octave_box.pack(pady=(5, 12))

    ttk.Label(root, text="Тембр синтезатора").pack()

    preset_box = ttk.Combobox(
        root,
        values=SYNTH_PRESETS,
        textvariable=preset_var,
        state="readonly",
        width=20,
    )
    preset_box.pack(pady=(5, 20))

    def save_settings():
        nonlocal result

        result = (
            tonic_var.get(),
            mode_var.get(),
            int(octave_var.get()),
            preset_var.get(),
        )

        root.destroy()

    ttk.Button(
        root,
        text="Применить",
        command=save_settings,
    ).pack()

    root.bind(
        "<Return>",
        lambda event: save_settings(),
    )

    root.mainloop()

    return result