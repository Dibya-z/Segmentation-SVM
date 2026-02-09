import cv2
import numpy as np
import os
import glob

# State for annotation
drawing = False
points = []
img_copy = None

# Constants
IMAGE_DIR = 'images'
MASK_DIR = 'masks'

def mouse_callback(event, x, y, flags, param):
    global points, drawing, img_copy
    
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        points.append((x, y))

    elif event == cv2.EVENT_RBUTTONDOWN:
        # Close the polygon
        if len(points) > 2:
            drawing = False
            points.append(points[0]) # Connect back to start

def annotate_images():
    global points, img_copy, drawing
    
    # Create mask directory if not exists
    if not os.path.exists(MASK_DIR):
        os.makedirs(MASK_DIR)

    # Get all images
    image_paths = glob.glob(os.path.join(IMAGE_DIR, '*'))
    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = [p for p in image_paths if os.path.splitext(p)[1].lower() in valid_extensions]

    if not image_paths:
        print(f"No images found in {IMAGE_DIR}")
        return

    print("Controls:")
    print("  Left Click: Add polygon point")
    print("  Right Click: Close polygon (connect to first point)")
    print("  's': Save mask and next image")
    print("  'c': Clear current points")
    print("  'n': Skip/Next image")
    print("  'q': Quit")

    cv2.namedWindow('Annotator')
    cv2.setMouseCallback('Annotator', mouse_callback)

    for img_path in image_paths:
        filename = os.path.basename(img_path)
        mask_path = os.path.join(MASK_DIR, os.path.splitext(filename)[0] + '.png')
        
        if os.path.exists(mask_path):
            print(f"Skipping {filename}, mask already exists.")
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        points = []
        drawing = True
        
        while True:
            img_copy = img.copy()
            
            if len(points) > 0:
                pts = np.array(points, np.int32)
                pts = pts.reshape((-1, 1, 2))
                # Draw lines
                cv2.polylines(img_copy, [pts], False, (0, 255, 0), 2)
                # Draw points
                for pt in points:
                    cv2.circle(img_copy, pt, 4, (0, 0, 255), -1)
            
            cv2.imshow('Annotator', img_copy)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s'):
                if len(points) > 2:
                    mask = np.zeros(img.shape[:2], dtype=np.uint8)
                    pts = np.array(points, np.int32)
                    cv2.fillPoly(mask, [pts], 255)
                    cv2.imwrite(mask_path, mask)
                    print(f"Saved mask for {filename}")
                    break
                else:
                    print("Polygon not valid or not closed. Need at least 3 points.")

            elif key == ord('c'):
                points = []
            
            elif key == ord('n'):
                print(f"Skipped {filename}")
                break

            elif key == ord('q'):
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()
    print("Annotation complete!")

if __name__ == "__main__":
    annotate_images()
