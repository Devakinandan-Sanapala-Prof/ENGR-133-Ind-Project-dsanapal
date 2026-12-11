# Import libraries
import os                          # file and path tools
from ultralytics import YOLO       # AI model that detects people
import supervision as sv           # converts and draws detections
import spot_tools as st            # my helper functions (separate file)
 
# Settings
TRAINED_MODEL = "survivor_best.pt"   # made by train_model.py
BACKUP_MODEL = "yolov8n.pt"          # used if no trained model
PERSON_CLASS = 0                     # class number for "person"
IMAGE_SIZE = 1024                    # same size used in training
 
 
def load_model():
    # Load the trained model, or the backup if it is missing.
    if os.path.isfile(TRAINED_MODEL):
        print(f"Loading trained survivor model: {TRAINED_MODEL}")
        return YOLO(TRAINED_MODEL)
    else:
        # Warn the user that the backup may be less accurate
        print(f"WARNING: {TRAINED_MODEL} not found. Using {BACKUP_MODEL} instead,")
        print("         which may miss small people seen from the air.")
        return YOLO(BACKUP_MODEL)
 
 
def detect_survivors(model, image, confidence):
    # Find people in the image.
    # Run YOLO on the image and take the first (only) result
    result = model(image, conf=confidence, imgsz=IMAGE_SIZE, verbose=False)[0]
    # Convert YOLO's output into a Supervision Detections object
    detections = sv.Detections.from_ultralytics(result)
    # Keep only the detections labeled as people
    detections = detections[detections.class_id == PERSON_CLASS]
    return detections
 
 
def print_summary(records):
    # Print the ranked list to the command window.
    # Stop early if nobody was found
    if len(records) == 0:
        print("\nNo survivors were detected in this image.")
        print("Try a lower confidence value or a clearer photo.")
        return
 
    # Print the table header
    print(f"\n{len(records)} possible survivor(s) found, in priority order:")
    print("-" * 66)
    print(f"{'Rank':<6}{'Priority':<10}{'Conf':<7}{'Group':<7}{'Location':<16}Pixel (x, y)")
    print("-" * 66)
 
    # Print one row per survivor and count the HIGH priority ones
    high_count = 0
    for r in records:
        if r["level"] == "HIGH":
            high_count += 1
        print(f"#{r['rank']:<5}{r['level']:<10}{r['conf']:<7.2f}{r['group']:<7}"
              f"{r['area']:<16}({r['x']}, {r['y']})")
    print("-" * 66)
 
    # Tell the user where to search first
    if high_count > 0:
        print(f"Search the {high_count} HIGH priority spot(s) first.")
    elif any(r["level"] == "MEDIUM" for r in records):
        print("No HIGH priority spots. Check MEDIUM spots first.")
    else:
        print("Only LOW priority spots found. Check them in rank order.")
 
 
def main():
    # Show the program title
    print("=" * 50)
    print("  SurvivorSpot - finding people in disaster photos")
    print("=" * 50)
 
    model = load_model()
    results_log = []          # stores (photo name, survivors found) for each photo
 
    # Keep analyzing photos until the user says no
    keep_going = True
    while keep_going:
        # Get inputs from the user (with error checking)
        image_path, image = st.get_image_path()
        confidence = st.get_confidence()
 
        # Detect, rank and print the survivors
        print("\nSearching for survivors...")
        detections = detect_survivors(model, image, confidence)
        records = st.rank_survivors(detections, image.shape)
        print_summary(records)
 
        # Use the photo's name (without extension) for the output files
        base = os.path.splitext(os.path.basename(image_path))[0]
 
        # Draw circles only if someone was found
        if len(records) > 0:
            marked = st.draw_circles(image, detections, records)
        else:
            marked = image.copy()
 
        # Save the marked image and the text report
        out_path = st.save_image(marked, f"{base}_survivors.jpg")
        report_path = st.write_report(records, image_path, f"{base}_report.txt")
        print(f"\nMarked image saved to: {out_path}")
        print(f"Priority list saved to: {report_path}")
 
        # Remember this photo's result for the final summary
        results_log.append((os.path.basename(image_path), len(records)))
 
        keep_going = st.ask_yes_no("\nAnalyze another photo?")
 
    # Print a summary of every photo checked this session
    print("\nSession summary")
    total = 0
    for name, count in results_log:
        print(f"  {name}: {count} survivor(s)")
        total += count
    print(f"Total survivors marked: {total}")
    print("Goodbye. Stay safe out there.")
 

if __name__ == "__main__":
    main()