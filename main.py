import time
from pathlib import Path

import cv2
import mediapipe as mp
from pythonosc.udp_client import SimpleUDPClient

# Live-stream gesture recognition using the bundled task model.
def main() -> None:
    GESTURE_TO_ID = {
        "Closed_Fist": 0,
        "Open_Palm": 1,
        "Pointing_Up": 2,
        "Thumb_Down": 3,
        "Thumb_Up": 4,
        "Victory": 5,
        "ILoveYou": 6,
    }
    BaseOptions = mp.tasks.BaseOptions
    GestureRecognizer = mp.tasks.vision.GestureRecognizer
    GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
    GestureRecognizerResult = mp.tasks.vision.GestureRecognizerResult
    VisionRunningMode = mp.tasks.vision.RunningMode

    osc_clients = {
        "Left": SimpleUDPClient("127.0.0.1", 9000),
        "Right": SimpleUDPClient("127.0.0.1", 9001),
    }
    SEND_GESTURE_MESSAGES = False  # disable non-hit OSC for now
    DOWN_VEL_THRESHOLD = 0.6  # normalized y per second (downward is positive in image space)
    STOP_VEL_THRESHOLD = 0.08
    hand_state = {
        "Left": {"wrist_y_prev": None, "timestamp_prev": None, "striking": False, "peak_down_velocity": 0.0},
        "Right": {"wrist_y_prev": None, "timestamp_prev": None, "striking": False, "peak_down_velocity": 0.0},
    }

    def reset_state(label: str) -> None:
        if label not in hand_state:
            hand_state[label] = {"wrist_y_prev": None, "timestamp_prev": None, "striking": False, "peak_down_velocity": 0.0}
        else:
            hand_state[label]["wrist_y_prev"] = None
            hand_state[label]["timestamp_prev"] = None
            hand_state[label]["striking"] = False
            hand_state[label]["peak_down_velocity"] = 0.0

    def ensure_client(label: str) -> SimpleUDPClient:
        if label not in osc_clients:
            port = 9000 if label.lower().startswith("l") else 9001
            osc_clients[label] = SimpleUDPClient("127.0.0.1", port)
        return osc_clients[label]

    def process_hand(hand_label: str, wrist, timestamp_ms: int, gesture_id: int) -> None:
        ensure_client(hand_label)
        state = hand_state.setdefault(hand_label, {"wrist_y_prev": None, "timestamp_prev": None, "striking": False, "peak_down_velocity": 0.0})

        if state["timestamp_prev"] is None:
            state["wrist_y_prev"] = wrist.y
            state["timestamp_prev"] = timestamp_ms
            return

        dt = (timestamp_ms - state["timestamp_prev"]) / 1000.0
        if dt <= 0:
            return

        velocity = (wrist.y - state["wrist_y_prev"]) / dt  # + is downward in image coordinates
        print(f"[{timestamp_ms}] {hand_label} wrist_y={wrist.y:.3f} vel={velocity:.3f}")

        if not state["striking"] and velocity > DOWN_VEL_THRESHOLD:
            state["striking"] = True
            state["peak_down_velocity"] = velocity
        elif state["striking"]:
            state["peak_down_velocity"] = max(state["peak_down_velocity"], velocity)
            if abs(velocity) < STOP_VEL_THRESHOLD:
                osc_clients[hand_label].send_message("/hit", [gesture_id, state["peak_down_velocity"]])
                print(f"[{timestamp_ms}] {hand_label} hit sent gesture_id={gesture_id} peak velocity {state['peak_down_velocity']:.3f}")
                state["striking"] = False
                state["peak_down_velocity"] = 0.0

        # Upward motions alone should not trigger strikes.
        if not state["striking"] and velocity < -STOP_VEL_THRESHOLD:
            state["striking"] = False

        state["wrist_y_prev"] = wrist.y
        state["timestamp_prev"] = timestamp_ms

    def print_result(result: GestureRecognizerResult, output_image: mp.Image, timestamp_ms: int) -> None:
        # MediaPipe batches gesture alternatives; log the top prediction if present.
        if result.gestures:
            top_category = result.gestures[0][0]
            print(f"[{timestamp_ms}] gesture: {top_category.category_name} ({top_category.score:.2f})")
            if SEND_GESTURE_MESSAGES:
                for client in osc_clients.values():
                    client.send_message("/gesture", [top_category.category_name, float(f"{top_category.score:.4f}")])
        else:
            print(f"[{timestamp_ms}] gesture: none")

        gesture_ids = {}
        if result.gestures:
            for idx, gesture_list in enumerate(result.gestures):
                if not gesture_list:
                    continue
                gesture_ids[idx] = GESTURE_TO_ID.get(gesture_list[0].category_name, -1)

        if not result.hand_landmarks or not result.handedness:
            for label in list(hand_state.keys()):
                reset_state(label)
            return

        seen_labels = set()
        for idx, landmarks in enumerate(result.hand_landmarks):
            if idx >= len(result.handedness) or not result.handedness[idx]:
                continue
            hand_label = result.handedness[idx][0].category_name  # "Left" or "Right"
            seen_labels.add(hand_label)
            gesture_id = gesture_ids.get(idx, -1)
            if gesture_id == -1:
                continue
            process_hand(hand_label, landmarks[0], timestamp_ms, gesture_id)  # wrist index 0

        # Clear any hands not observed this frame to avoid stale strikes.
        for label in list(hand_state.keys()):
            if label not in seen_labels:
                reset_state(label)

    model_path = Path(__file__).parent / "gesture_recognizer.task"
    options = GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.LIVE_STREAM,
        result_callback=print_result,
        num_hands=2,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open default camera (index 0)")

    with GestureRecognizer.create_from_options(options) as recognizer:
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    print("Frame capture failed; stopping.")
                    break

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                timestamp_ms = int(time.time() * 1000)
                recognizer.recognize_async(mp_image, timestamp_ms)

                # Exit on ESC.
                if cv2.waitKey(1) & 0xFF == 27:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
