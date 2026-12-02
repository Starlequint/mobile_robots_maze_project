import cv2

captures = {index: cv2.VideoCapture(index) for index in (0, 1)}
available = {
    index: cap for index, cap in captures.items() if cap.isOpened()
}

for index, cap in captures.items():
    if index not in available:
        print(f"Camera index {index}: unavailable")

if not available:
    raise RuntimeError("No camera found at index 0 or 1")

print("Compare the labeled previews. Press q in a preview window to close both.")

try:
    while True:
        for index, cap in available.items():
            ok, frame = cap.read()
            if not ok:
                continue

            cv2.putText(
                frame,
                f"Camera index {index}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.imshow(f"Camera index {index}", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    for cap in captures.values():
        cap.release()
    cv2.destroyAllWindows()