def get_finger_states(hand_landmarks, hand_label: str) -> dict[str, bool]:
    """
    Считает количество поднятых пальцев.

    hand_label: "Left" или "Right" от MediaPipe.
    """

    landmarks = hand_landmarks.landmark

    if hand_label == "Right":
        thumb_is_open = landmarks[4].x < landmarks[3].x
    else:
        thumb_is_open = landmarks[4].x > landmarks[3].x

    return {
        "thumb": thumb_is_open,
        "index": landmarks[8].y < landmarks[6].y,
        "middle": landmarks[12].y < landmarks[10].y,
        "ring": landmarks[16].y < landmarks[14].y,
        "pinky": landmarks[20].y < landmarks[18].y,
    }

def count_fingers(finger_states: dict[str, bool]) -> int:
    return sum(finger_states.values())

