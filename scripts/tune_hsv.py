#!/usr/bin/env python3
"""Interactive HSV range tuner.

Usage:
    python scripts/tune_hsv.py                        # live webcam
    python scripts/tune_hsv.py --image /tmp/pet_frames/frame_0010.jpg  # saved frame

Drag the trackbars until only your pet's collar is highlighted in the mask
window. The final values are printed to stdout — paste them into config.json.
"""

import argparse
import sys

import cv2
import numpy as np


def nothing(_):
    pass


def main():
    parser = argparse.ArgumentParser(description="Tune HSV color range for pet tracking")
    parser.add_argument("--image", type=str, help="path to a single frame (default: live webcam)")
    args = parser.parse_args()

    if args.image:
        source_frame = cv2.imread(args.image)
        if source_frame is None:
            print(f"cannot read {args.image}")
            sys.exit(1)
        cap = None
    else:
        cap = cv2.VideoCapture(0)
        source_frame = None

    cv2.namedWindow("Tuner", cv2.WINDOW_NORMAL)
    cv2.createTrackbar("H lo", "Tuner", 0, 180, nothing)
    cv2.createTrackbar("H hi", "Tuner", 15, 180, nothing)
    cv2.createTrackbar("S lo", "Tuner", 100, 255, nothing)
    cv2.createTrackbar("S hi", "Tuner", 255, 255, nothing)
    cv2.createTrackbar("V lo", "Tuner", 100, 255, nothing)
    cv2.createTrackbar("V hi", "Tuner", 255, 255, nothing)

    print("adjust trackbars — press 'q' to quit and print values")

    while True:
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                break
        else:
            frame = source_frame.copy()

        h_lo = cv2.getTrackbarPos("H lo", "Tuner")
        h_hi = cv2.getTrackbarPos("H hi", "Tuner")
        s_lo = cv2.getTrackbarPos("S lo", "Tuner")
        s_hi = cv2.getTrackbarPos("S hi", "Tuner")
        v_lo = cv2.getTrackbarPos("V lo", "Tuner")
        v_hi = cv2.getTrackbarPos("V hi", "Tuner")

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([h_lo, s_lo, v_lo], dtype=np.uint8)
        upper = np.array([h_hi, s_hi, v_hi], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        result = cv2.bitwise_and(frame, frame, mask=mask)

        combined = np.hstack([frame, result])
        cv2.imshow("Tuner", combined)

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()

    print("\n=== Copy these into config.json ===")
    print(f'"tracker": {{')
    print(f'  "hsv_lower": [{h_lo}, {s_lo}, {v_lo}],')
    print(f'  "hsv_upper": [{h_hi}, {s_hi}, {v_hi}]')
    print(f"}}",)


if __name__ == "__main__":
    main()
