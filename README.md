# SurvivorSpot

Finds people in drone photos of disaster areas, circles them in red, and lists them by search priority.

## How to run

1. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. Open a terminal in the project folder and run:
   ```
   python survivorspot.py
   ```
3. Enter the path to a photo, then a confidence from 0.05 to 0.95 (or press Enter for 0.25).
4. Type `y` to analyze another photo or `n` to quit.

The circled image (`<photo>_survivors.jpg`) and a report (`<photo>_report.txt`) are saved in the project folder.

## Training (optional)

`survivor_best.pt` is included. To retrain, put the dataset in a folder named `survivor_detection` and run:
```
python train_model.py survivor_detection 100
```

Dataset: [Survivor Detection, Roboflow Universe](https://universe.roboflow.com/final-year-project-deylr/survivor-detection) (CC BY 4.0)
