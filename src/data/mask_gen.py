import numpy as np
import cv2
import random
import math

def generate_random_walk_mask(height, width, length=100, thickness=5):
    """
    Generates a binary mask using a random walk algorithm.
    """
    mask = np.zeros((height, width), dtype=np.float32)
    x = random.randint(0, width - 1)
    y = random.randint(0, height - 1)
    
    for _ in range(length):
        dx = random.randint(-2, 2)
        dy = random.randint(-2, 2)
        x = np.clip(x + dx, 0, width - 1)
        y = np.clip(y + dy, 0, height - 1)
        cv2.circle(mask, (x, y), thickness, 1, -1)
        
    return mask

def apply_morphological_dilation(mask, kernel_size=5):
    """
    Applies morphological dilation.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated_mask = cv2.dilate(mask, kernel, iterations=1)
    return dilated_mask

def draw_bezier_curve(mask, p0, p1, p2, thickness):
    """
    Draws a quadratic Bezier curve on the mask.
    """
    for t in np.linspace(0, 1, 100):
        x = (1-t)**2 * p0[0] + 2*(1-t)*t * p1[0] + t**2 * p2[0]
        y = (1-t)**2 * p0[1] + 2*(1-t)*t * p1[1] + t**2 * p2[1]
        cv2.circle(mask, (int(x), int(y)), thickness, 1, -1)

def generate_bezier_slits_mask(height, width, num_slits=10, thickness=3):
    """
    Generates narrow slits using Bezier curves to simulate scratches.
    """
    mask = np.zeros((height, width), dtype=np.float32)
    for _ in range(num_slits):
        p0 = (random.randint(0, width), random.randint(0, height))
        p1 = (random.randint(0, width), random.randint(0, height)) # Control point
        p2 = (random.randint(0, width), random.randint(0, height))
        draw_bezier_curve(mask, p0, p1, p2, thickness)
    return mask

def generate_grid_mask(height, width, grid_size=32, thickness=5):
    """
    Generates a periodic grid/fence mask.
    """
    mask = np.zeros((height, width), dtype=np.float32)
    # Vertical lines
    for x in range(0, width, grid_size):
        cv2.line(mask, (x, 0), (x, height), 1, thickness)
    # Horizontal lines
    for y in range(0, height, grid_size):
        cv2.line(mask, (0, y), (width, y), 1, thickness)
    return mask

def get_mask(height, width, mode='mixed'):
    """
    High-level function to generate a mask.
    mode: 'random_walk', 'slits', 'grid', or 'mixed'
    """
    if mode == 'mixed':
        mode = random.choice(['random_walk', 'slits', 'grid'])
    
    if mode == 'random_walk':
        mask = np.zeros((height, width), dtype=np.float32)
        num_strokes = random.randint(1, 5)
        for _ in range(num_strokes):
            length = random.randint(50, 200)
            thickness = random.randint(3, 10)
            stroke = generate_random_walk_mask(height, width, length, thickness)
            mask = np.maximum(mask, stroke)
        mask = apply_morphological_dilation(mask, kernel_size=random.randint(3, 7))
        
    elif mode == 'slits':
        mask = generate_bezier_slits_mask(height, width, num_slits=random.randint(5, 15), thickness=random.randint(2, 4))
        
    elif mode == 'grid':
        grid_size = random.randint(16, 64)
        thickness = random.randint(2, 8)
        mask = generate_grid_mask(height, width, grid_size, thickness)
        
    # Ensure binary
    mask = (mask > 0.5).astype(np.float32)
    return mask
