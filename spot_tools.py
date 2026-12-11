"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    Helper functions for input error checking, ranking survivors, drawing the red circles, and saving results.

Assignment Information:
    Assignment:     Individual Project
    Team ID:        LC8 - 20
    Author:         Devakinandan Sanapala, dsanapal@purdue.edu
    Date:           12/10/2026

Contributors:
    Name, login@purdue [repeat for each]

    My contributor(s) helped me:
    [ ] understand the assignment expectations without
        telling me how they will approach it.
    [ ] understand different ways to think about a solution
        without helping me plan my solution.
    [ ] think through the meaning of a specific error or
        bug present in my code without looking at my code.
    Note that if you helped somebody else with their code, you
    have to list that person as a contributor here as well.

Academic Integrity Statement:
    I have not used source code obtained from any unauthorized
    source, either modified or unmodified; nor have I provided
    another student access to my code.  The project I am
    submitting is my own original work.
"""
# Import libraries
import os                    # file and path tools
import math                  # used to measure distance between people
import cv2                   # reads and saves images
import numpy as np           # arrays of numbers
import supervision as sv     # draws circles and labels
 
# Settings
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")   # allowed image types
GROUP_RADIUS_FRACTION = 0.08   # distance that counts as a group
MIN_CIRCLE_SIZE = 40           # smallest circle in pixels
 
 
def get_image_path():
    # Ask for an image path until a valid image is given (error check 1).
    while True:
        path = input("Enter the path to a disaster-area photo: ").strip()
        # Remove the "& " and quotes added when dragging a file into PowerShell
        if path.startswith("& "):
            path = path[2:].strip()
        path = path.strip('"').strip("'")
 
        # Check each possible problem and show an error if found
        if path == "":
            print("  ERROR: No path entered. Please try again.")
        elif not os.path.isfile(path):
            print(f"  ERROR: '{path}' was not found. Check the spelling and try again.")
        elif not path.lower().endswith(VALID_EXTENSIONS):
            print(f"  ERROR: File must be one of {', '.join(VALID_EXTENSIONS)}.")
        else:
            # Try to open the file as an image
            image = cv2.imread(path)
            if image is None:
                print("  ERROR: That file could not be read as an image. Try another one.")
            else:
                return path, image
 
 
def get_confidence(default=0.25):
    # Ask for a confidence value from 0.05 to 0.95 (error check 2).
    while True:
        text = input(f"Minimum confidence 0.05-0.95 (press Enter for {default}): ").strip()
        # Blank input uses the default value
        if text == "":
            return default
        # Make sure the input is a number
        try:
            value = float(text)
        except ValueError:
            print(f"  ERROR: '{text}' is not a number. Please enter something like 0.3.")
            continue
        # Make sure the number is in the allowed range
        if value < 0.05 or value > 0.95:
            print("  ERROR: Confidence must be between 0.05 and 0.95.")
        else:
            return value
 
 
def ask_yes_no(question):
    # Ask a yes/no question until the user types y or n.
    while True:
        answer = input(question + " (y/n): ").strip().lower()
        if answer in ("y", "yes"):
            return True
        elif answer in ("n", "no"):
            return False
        else:
            print("  ERROR: Please type y or n.")
 
 
def count_neighbors(centers, radius):
    # Count how many other people are near each person.
    counts = []
    # Compare every person (i) with every other person (j)
    for i in range(len(centers)):
        nearby = 0
        for j in range(len(centers)):
            if i != j:                                   # skip comparing a person with themselves
                dist = math.dist(centers[i], centers[j])
                if dist <= radius:                       # close enough to count as a group
                    nearby += 1
        counts.append(nearby)
    return counts
 
 
def priority_label(confidence, group_size):
    # Return a priority level and score.
    # Each extra person in the group adds 0.1 to the score
    score = confidence + 0.1 * (group_size - 1)
    if score >= 0.7:
        return "HIGH", score
    elif score >= 0.4:
        return "MEDIUM", score
    else:
        return "LOW", score
 
 
def rank_survivors(detections, image_shape):
    # Return survivors sorted by priority.
    height, width = image_shape[:2]
 
    # Find the center point of each detected person's box
    centers = []
    for box in detections.xyxy:
        centers.append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
 
    # Count nearby people for each person
    neighbors = count_neighbors(centers, GROUP_RADIUS_FRACTION * width)
 
    # Build a record (dictionary) of details for each person
    records = []
    for k in range(len(centers)):
        conf = float(detections.confidence[k])
        group_size = neighbors[k] + 1                    # include the person themselves
        level, score = priority_label(conf, group_size)
        cx, cy = centers[k]
        # Describe the location on a 3x3 grid, e.g. "top-left"
        row = ["top", "middle", "bottom"][min(int(3 * cy / height), 2)]
        col = ["left", "center", "right"][min(int(3 * cx / width), 2)]
        records.append({"index": k, "x": int(cx), "y": int(cy), "conf": conf,
                        "group": group_size, "level": level, "score": score,
                        "area": f"{row}-{col}"})
 
    # Sort from highest score to lowest and number them 1, 2, 3...
    records.sort(key=lambda r: r["score"], reverse=True)
    for rank, rec in enumerate(records, start=1):
        rec["rank"] = rank
    return records
 
 
def enlarge_boxes(detections, min_size=MIN_CIRCLE_SIZE):
    # Make small boxes bigger so circles are visible.
    boxes = detections.xyxy.copy()
    for b in boxes:
        # Keep the same center but make the box square and at least min_size wide
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        half = max(b[2] - b[0], b[3] - b[1], min_size) / 2
        b[:] = [cx - half, cy - half, cx + half, cy + half]
    return sv.Detections(xyxy=boxes, confidence=detections.confidence,
                         class_id=detections.class_id)
 
 
def draw_circles(image, detections, records):
    # Draw red circles and rank numbers.
    big = enlarge_boxes(detections)
 
    # Put the detections in the same order as the ranked records
    order = np.array([r["index"] for r in records], dtype=int)
    big = big[order]
    labels = [f"#{r['rank']}" for r in records]
 
    # Set up Supervision's circle and label drawing tools
    circle_annotator = sv.CircleAnnotator(color=sv.Color.RED, thickness=3)
    label_annotator = sv.LabelAnnotator(color=sv.Color.RED, text_color=sv.Color.WHITE,
                                        text_position=sv.Position.TOP_CENTER, text_scale=0.5)
 
    # Draw on a copy so the original image is not changed
    marked = circle_annotator.annotate(scene=image.copy(), detections=big)
    marked = label_annotator.annotate(scene=marked, detections=big, labels=labels)
    return marked
 
 
def save_image(image, suggested_path):
    # Save the image, asking for a new name if it fails (error check 3).
    path = suggested_path
    while True:
        folder = os.path.dirname(path) or "."
        # Check the folder and file type before saving
        if not os.path.isdir(folder):
            print(f"  ERROR: Folder '{folder}' does not exist.")
        elif not path.lower().endswith(VALID_EXTENSIONS):
            print(f"  ERROR: Output name must end in one of {', '.join(VALID_EXTENSIONS)}.")
        elif cv2.imwrite(path, image):                   # returns True if saved
            return path
        else:
            print(f"  ERROR: Could not write '{path}'.")
        # Ask for a new name and try again
        path = input("Enter a different output file name (e.g. result.jpg): ").strip()
 
 
def write_report(records, image_path, report_path):
    # Save the priority list to a text file.
    with open(report_path, "w") as f:
        # Write the report header
        f.write("SurvivorSpot report\n")
        f.write(f"Image: {image_path}\n")
        f.write(f"Survivors found: {len(records)}\n\n")
        f.write("Rank  Priority  Conf   Group  Location        Pixel (x, y)\n")
        # Write one line per survivor
        for r in records:
            f.write(f"#{r['rank']:<4} {r['level']:<9} {r['conf']:.2f}   {r['group']:<6} "
                    f"{r['area']:<15} ({r['x']}, {r['y']})\n")
    return report_path