import cv2
from deepface import DeepFace

# -----------------------------------------
# Color for each emotion (in BGR for OpenCV)
# -----------------------------------------
EMOTION_COLORS = {
    "happy":    (86, 178, 29),
    "sad":      (221, 138, 55),
    "angry":    (48, 90, 216),
    "surprise": (23, 117, 186),
    "fear":     (221, 119, 127),
    "disgust":  (57, 153, 99),
    "neutral":  (180, 135, 136),
}

EMOTION_EMOJI = {
    "happy":    ":)",
    "sad":      ":(",
    "angry":    ">:(",
    "surprise": ":O",
    "fear":     "D:",
    "disgust":  ":/",
    "neutral":  ":|",
}

def get_color(emotion):
    return EMOTION_COLORS.get(emotion.lower(), (200, 200, 200))


# -----------------------------------------
# Start the webcam
# -----------------------------------------
cap = cv2.VideoCapture(0)  # 0 = your default webcam

if not cap.isOpened():
    print("ERROR: Could not open webcam. Try changing 0 to 1 or 2.")
    exit()

print("Camera started! Press Q to quit.")
print("NOTE: First run will download the AI model (~50MB). Please wait...")

frame_count = 0  # we'll only analyse every 5th frame to keep it smooth

last_results = []  # store last known results so screen doesn't flicker

while True:
    ret, frame = cap.read()

    if not ret:
        print("Could not read frame. Exiting.")
        break

    # Mirror the image so it feels like a selfie camera
    frame = cv2.flip(frame, 1)

    frame_count += 1

    # Only run AI analysis every 5 frames (saves CPU)
    if frame_count % 5 == 0:
        try:
            results = DeepFace.analyze(
                frame,
                actions=['emotion'],
                enforce_detection=False,
                silent=True
            )
            last_results = results  # save for next frames

        except Exception as e:
            last_results = []

    # -----------------------------------------
    # Draw results on screen
    # -----------------------------------------
    if last_results:
        for res in last_results:
            x = res['region']['x']
            y = res['region']['y']
            w = res['region']['w']
            h = res['region']['h']
            emotion = res['dominant_emotion']
            scores  = res['emotion']
            color   = get_color(emotion)

            # Draw green box around face
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Write emotion label above the box
            label = f"{emotion.upper()}"
            cv2.putText(
                frame, label,
                (x, y - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85, color, 2
            )

            # Draw confidence bars on left side of screen
            bar_x = 10
            bar_y = 30
            cv2.putText(frame, "Emotions:", (bar_x, bar_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            for emo, score in sorted(scores.items(), key=lambda i: -i[1]):
                bar_len = int(score * 1.5)
                c = get_color(emo)

                # Filled bar
                cv2.rectangle(frame,
                    (bar_x, bar_y),
                    (bar_x + bar_len, bar_y + 14),
                    c, -1)

                # Label next to bar
                cv2.putText(frame,
                    f"{emo}: {score:.1f}%",
                    (bar_x + bar_len + 6, bar_y + 11),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1)

                bar_y += 22

    else:
        # No face found message
        cv2.putText(frame, "No face detected — look at the camera!",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (100, 100, 255), 2)

    # Show FPS hint in corner
    cv2.putText(frame, "Press Q to quit",
        (frame.shape[1] - 160, frame.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    # Show the window
    cv2.imshow('Emotion Recognition', frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()
print("Done! Camera closed.")