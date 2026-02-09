# Floor-Non-Floor Segmentation

This project implements and compares three SVM-based approaches for segmenting floor regions in images:
1.  **Pixel-based RGB**: Uses raw color features.
2.  **Pixel-based RGB + Spatial**: Uses color + normalized (x,y) coordinates.
3.  **Region-based**: Uses SLIC superpixels and clustering.

## Structure

*   `annotate.py`: Tool to manually annotate images and generate binary masks.
*   `dataset.py`: Handles data loading and feature extraction.
*   `segmentation.py`: Contains the SVM model implementations.
*   `evaluate.py`: Main script to train models and evaluate performance (IoU, Accuracy).
*   `report.md`: Detailed report on the experimental results and findings.

## Usage

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Annotate Data**:
    ```bash
    python annotate.py
    ```
    Draw polygons around the floor in your images (stored in `images/`).

3.  **Run Evaluation**:
    ```bash
    python evaluate.py
    ```

## Requirements
*   Python 3.x
*   OpenCV
*   Scikit-learn
*   Scikit-image
*   Numpy
