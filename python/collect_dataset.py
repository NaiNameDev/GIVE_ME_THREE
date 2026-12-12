import argparse, os, cv2, time
ap = argparse.ArgumentParser()
ap.add_argument("--class", dest="cls", required=True, choices=["mask","no_mask"])
ap.add_argument("--count", type=int, default=300)

args = ap.parse_args()
out_dir = os.path.join("dataset/raw", args.cls)
os.makedirs(out_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
saved = 0

print(f"[{args.cls}] SPACE=save ESC=exit")

while saved < args.count:
    ok, frame = cap.read()
    if not ok: break
    
	cv2.putText(frame, f"{args.cls}: {saved}/{args.count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.imshow("collect", frame)
    
	k = cv2.waitKey(1) & 0xFF
    
	if k == 27: break
    if k == 32:
        fn = os.path.join(out_dir, f"{args.cls}_{int(time.time()*1000)}.jpg")
        cv2.imwrite(fn, frame); saved += 1

cap.release(); cv2.destroyAllWindows()
