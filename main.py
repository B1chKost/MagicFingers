import cv2
import mediapipe as mp

import hand_detector as hd
from settings import open_settings
from music_theory import (
    DEGREE_NAMES,
    INTERVAL_NAMES,
    build_scale,
    get_gesture_value,
    get_notes,
)
from audio.synth import BasicSynth

def main():
    WINDOW_NAME = "Hand Music"

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL,
    )

    # MediaPipe
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.3,
    )

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть камеру")

    # Начальные настройки
    selected_tonic = "C"
    selected_mode = "major"
    selected_octave = 4
    selected_preset = "retro_lead"

    scale = build_scale(
        tonic=selected_tonic,
        mode=selected_mode,
        octave=selected_octave,
    )

    synth = BasicSynth(
        preset=selected_preset,
        sample_rate=48_000,
    )

    show_hud = True
    try:
        while True:
            success, frame = cap.read()

            if not success:
                continue

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            left_count = None
            right_count = None

            left_degree = None
            right_interval = None

            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(
                        results.multi_hand_landmarks,
                        results.multi_handedness,
                ):
                    hand_label = handedness.classification[0].label

                    finger_states = hd.get_finger_states(
                        hand_landmarks,
                        hand_label,
                    )

                    finger_count = hd.count_fingers(finger_states)

                    if hand_label == "Left":
                        left_count = finger_count

                        # Левая рука выбирает одну из семи ступеней: 0–6.
                        left_degree = get_gesture_value(
                            finger_states,
                            max_value=6,
                        )

                    else:
                        right_count = finger_count

                        # Правая рука выбирает интервал: 0–7,
                        # включая октаву.
                        right_interval = get_gesture_value(
                            finger_states,
                            max_value=7,
                        )

                    if show_hud:
                        mp_draw.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                        )
                    if show_hud:
                        height, width, _ = frame.shape
                        wrist = hand_landmarks.landmark[0]

                        text_x = int(wrist.x * width)
                        text_y = int(wrist.y * height)

                        cv2.putText(
                            frame,
                            f"{hand_label}: {finger_count}",
                            (text_x - 60, text_y + 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )

            # Получаем одну или две конкретные ноты.
            notes = get_notes(
                scale=scale,
                degree=left_degree,
                interval_steps=right_interval,
            )

            if notes is None:
                synth_notes = []

            elif notes["second_midi"] is None:
                synth_notes = [
                    notes["first_midi"],
                ]

            else:
                synth_notes = [
                    notes["first_midi"],
                    notes["second_midi"],
                ]

            synth.set_notes(synth_notes)

            if notes is None:
                notes_text = "Notes: pause"

            elif notes["second_midi"] is None:
                notes_text = (
                    f"Note: {notes['first_name']} "
                    f"| MIDI: {notes['first_midi']}"
                )

            else:
                notes_text = (
                    f"Notes: {notes['first_name']} + "
                    f"{notes['second_name']} "
                    f"| MIDI: {notes['first_midi']}, "
                    f"{notes['second_midi']}"
                )

            left_text = "-" if left_count is None else str(left_count)
            right_text = "-" if right_count is None else str(right_count)

            if left_count is None:
                degree_text = "Degree: no hand"
            elif left_degree is None:
                degree_text = "Degree: pause / unknown"
            else:
                degree_text = (
                    f"Degree: {DEGREE_NAMES[left_degree]}"
                )

            if right_count is None:
                interval_text = "Interval: no hand"
            elif right_interval is None:
                interval_text = "Interval: pause / unknown"
            else:
                interval_text = (
                    f"Interval: {INTERVAL_NAMES[right_interval]}"
                )

            settings_text = (
                f"Key: {selected_tonic} "
                f"{selected_mode} | "
                f"octave: {selected_octave} "
                f"Synth: {selected_preset}"
            )

            # Общая информация
            if show_hud:
                cv2.putText(
                    frame,
                    f"Left hand: {left_text}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    frame,
                    f"Right hand: {right_text}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    frame,
                    degree_text,
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    frame,
                    interval_text,
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    frame,
                    settings_text,
                    (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    frame,
                    notes_text,
                    (20, 215),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    frame,
                    "S / Enter - Settings | H - Show HUD | Q / Esc - Quit",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(10) & 0xFF

            # Выход: Q, q или Esc
            if key in (27, ord("q"), ord("Q")):
                break

            # HUD: H или h
            elif key in (ord("h"), ord("H")):
                show_hud = not show_hud

            # Настройки: S, s или Enter
            elif key in (ord("s"), ord("S"), 13):
                synth.set_notes([])

                new_settings = open_settings(
                    current_tonic=selected_tonic,
                    current_mode=selected_mode,
                    current_octave=selected_octave,
                    current_preset=selected_preset,
                )

                if new_settings is not None:
                    (
                        new_tonic,
                        new_mode,
                        new_octave,
                        new_preset,
                    ) = new_settings

                    scale_changed = (
                            new_tonic != selected_tonic
                            or new_mode != selected_mode
                            or new_octave != selected_octave
                    )

                    preset_changed = new_preset != selected_preset

                    selected_tonic = new_tonic
                    selected_mode = new_mode
                    selected_octave = new_octave
                    selected_preset = new_preset

                    if scale_changed:
                        scale = build_scale(
                            tonic=selected_tonic,
                            mode=selected_mode,
                            octave=selected_octave,
                        )

                    if preset_changed:
                        synth.set_preset(selected_preset)

    finally:
        cap.release()
        hands.close()
        synth.close()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()