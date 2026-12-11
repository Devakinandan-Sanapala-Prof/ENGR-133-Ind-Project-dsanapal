"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    Converts the dataset and trains the YOLO model, saving it as survivor_best.pt.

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
import json                        # reads the dataset's label file
import os                          # file and path tools
import shutil                      # copies files
import sys                         # reads command-line arguments
from ultralytics import YOLO       # AI model to train
 
PEOPLE_ID = 2                      # category number for "people" in the dataset
 
 
def convert_split(src, dst):
    # Convert one folder (train, valid or test) to YOLO format, keeping people only.
    # Load the COCO label file
    with open(os.path.join(src, "_annotations.coco.json")) as f:
        coco = json.load(f)
 
    # Make the output folders for images and labels
    os.makedirs(os.path.join(dst, "images"), exist_ok=True)
    os.makedirs(os.path.join(dst, "labels"), exist_ok=True)
 
    # Group the people boxes by which image they belong to
    boxes = {}
    for ann in coco["annotations"]:
        if ann["category_id"] == PEOPLE_ID:
            boxes.setdefault(ann["image_id"], []).append(ann["bbox"])
 
    # Copy each image and write its label file
    for img in coco["images"]:
        w, h = img["width"], img["height"]
        shutil.copy(os.path.join(src, img["file_name"]), os.path.join(dst, "images"))
        stem = os.path.splitext(img["file_name"])[0]
        with open(os.path.join(dst, "labels", stem + ".txt"), "w") as out:
            # YOLO wants: class, center x, center y, width, height (all from 0 to 1)
            for x, y, bw, bh in boxes.get(img["id"], []):
                out.write(f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}\n")
 
 
if __name__ == "__main__":
    # Dataset folder name (default is survivor_detection)
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "survivor_detection"
    out_dir = "yolo_people"
 
    # Convert all three dataset folders
    for split in ("train", "valid", "test"):
        convert_split(os.path.join(data_dir, split), os.path.join(out_dir, split))
 
    # Write the settings file that tells YOLO where the data is
    with open("people.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(out_dir)}\ntrain: train/images\nval: valid/images\n"
                "test: test/images\nnames:\n  0: person\n")
 
    # Start from a pre-trained YOLO model and train it on the survivor photos
    model = YOLO("yolov8s.pt")
    results = model.train(data="people.yaml", epochs=int(sys.argv[2]) if len(sys.argv) > 2 else 50,
                imgsz=1024, batch=8, workers=2, project="runs", name="survivor", exist_ok=True)
 
    # Copy the best model next to the program so survivorspot.py can find it
    shutil.copy(model.trainer.best, "survivor_best.pt")
    print("Saved trained model to survivor_best.pt")