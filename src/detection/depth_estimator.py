"""
Depth Estimation Module for Obstacle Distance Calculation
Supports stereo cameras, RGB-D cameras, and monocular estimation
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import DEPTH
from src.detection.yolov8_detector import Detection

class DepthEstimator:
    """
    Estimate depth/distance to detected obstacles
    Supports multiple camera types: stereo, RGB-D, monocular
    """
    
    def __init__(self, camera_type: str = None, baseline: float = None, 
                 focal_length: float = None):
        """
        Initialize depth estimator
        
        Args:
            camera_type: 'stereo', 'rgbd', or 'mono'
            baseline: Stereo baseline in meters (for stereo)
            focal_length: Camera focal length in pixels
        """
        self.camera_type = camera_type or DEPTH['camera_type']
        self.baseline = baseline or DEPTH['baseline']
        self.focal_length = focal_length or DEPTH['focal_length']
        self.max_depth = DEPTH['max_depth']
        self.min_depth = DEPTH['min_depth']
        self.smoothing_factor = DEPTH['depth_smoothing']
        
        # Previous depth measurements for smoothing
        self.prev_depths = {}
        
        # Initialize stereo matcher if using stereo camera
        if self.camera_type == 'stereo':
            self.stereo_matcher = self._create_stereo_matcher()
        
        print(f"Depth Estimator initialized: {self.camera_type}")
    
    def _create_stereo_matcher(self):
        """Create stereo block matcher for disparity calculation"""
        # Create StereoSGBM (Semi-Global Block Matching)
        min_disparity = 0
        num_disparities = 16 * 10  # Must be divisible by 16
        block_size = 5
        
        stereo = cv2.StereoSGBM_create(
            minDisparity=min_disparity,
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=8 * 3 * block_size ** 2,
            P2=32 * 3 * block_size ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32
        )
        
        return stereo
    
    def estimate_depth_stereo(self, left_frame: np.ndarray, 
                             right_frame: np.ndarray) -> np.ndarray:
        """
        Estimate depth from stereo camera pair
        
        Args:
            left_frame: Left camera image (grayscale or BGR)
            right_frame: Right camera image (grayscale or BGR)
            
        Returns:
            depth_map: Depth map in meters
        """
        # Convert to grayscale if needed
        if len(left_frame.shape) == 3:
            left_gray = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_frame, cv2.COLOR_BGR2GRAY)
        else:
            left_gray = left_frame
            right_gray = right_frame
        
        # Compute disparity
        disparity = self.stereo_matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
        
        # Convert disparity to depth: depth = (baseline * focal_length) / disparity
        # Avoid division by zero
        depth_map = np.zeros_like(disparity)
        valid_mask = disparity > 0
        depth_map[valid_mask] = (self.baseline * self.focal_length) / disparity[valid_mask]
        
        # Clip to valid range
        depth_map = np.clip(depth_map, self.min_depth, self.max_depth)
        
        return depth_map
    
    def estimate_depth_rgbd(self, depth_frame: np.ndarray) -> np.ndarray:
        """
        Process depth from RGB-D camera (e.g., RealSense, Kinect)
        
        Args:
            depth_frame: Raw depth frame from RGB-D camera
            
        Returns:
            depth_map: Processed depth map in meters
        """
        # Convert raw depth to meters (depends on camera)
        # Assuming depth is in millimeters
        depth_map = depth_frame.astype(np.float32) / 1000.0
        
        # Clip to valid range
        depth_map = np.clip(depth_map, self.min_depth, self.max_depth)
        
        return depth_map
    
    def estimate_depth_mono(self, frame: np.ndarray) -> np.ndarray:
        """
        Estimate depth from monocular camera (placeholder for ML-based approach)
        
        Args:
            frame: RGB frame
            
        Returns:
            depth_map: Estimated depth map
        """
        # TODO: Implement monocular depth estimation using deep learning
        # For now, return placeholder (uniform depth)
        print("WARNING: Monocular depth estimation not fully implemented")
        height, width = frame.shape[:2]
        return np.full((height, width), 10.0, dtype=np.float32)  # Assume 10m depth
    
    def get_detection_depth(self, depth_map: np.ndarray, 
                           detection: Detection) -> float:
        """
        Get depth at detection center from depth map
        
        Args:
            depth_map: Depth map (HxW)
            detection: Detection object
            
        Returns:
            depth: Depth in meters at detection center
        """
        cx, cy = detection.center
        height, width = depth_map.shape[:2]
        
        # Ensure center is within bounds
        cx = np.clip(cx, 0, width - 1)
        cy = np.clip(cy, 0, height - 1)
        
        # Get depth at center
        depth = depth_map[cy, cx]
        
        # If depth is invalid, use median depth in bounding box
        if depth == 0 or depth < self.min_depth or depth > self.max_depth:
            x1, y1, x2, y2 = detection.bbox
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)
            
            bbox_depths = depth_map[y1:y2, x1:x2]
            valid_depths = bbox_depths[(bbox_depths >= self.min_depth) & 
                                      (bbox_depths <= self.max_depth)]
            
            if len(valid_depths) > 0:
                depth = np.median(valid_depths)
            else:
                depth = self.max_depth  # Assume far away
        
        # Apply exponential smoothing
        det_id = id(detection)
        if det_id in self.prev_depths:
            depth = (self.smoothing_factor * depth + 
                    (1 - self.smoothing_factor) * self.prev_depths[det_id])
        self.prev_depths[det_id] = depth
        
        return float(depth)
    
    def calculate_3d_distance(self, detection: Detection, depth_map: np.ndarray,
                             camera_matrix: Optional[np.ndarray] = None) -> Tuple[float, Tuple[float, float, float]]:
        """
        Calculate 3D distance and position of detected object
        
        Args:
            detection: Detection object
            depth_map: Depth map
            camera_matrix: Camera intrinsic matrix (optional)
            
        Returns:
            distance: 3D Euclidean distance from camera
            position_3d: (x, y, z) position in camera frame
        """
        # Get depth at detection
        depth = self.get_detection_depth(depth_map, detection)
        
        # Get pixel coordinates
        cx, cy = detection.center
        
        # If camera matrix is provided, compute 3D position
        if camera_matrix is not None:
            fx = camera_matrix[0, 0]
            fy = camera_matrix[1, 1]
            cx_cam = camera_matrix[0, 2]
            cy_cam = camera_matrix[1, 2]
            
            # Project to 3D
            x = (cx - cx_cam) * depth / fx
            y = (cy - cy_cam) * depth / fy
            z = depth
        else:
            # Simple approximation
            x = 0
            y = 0
            z = depth
        
        # Calculate 3D distance
        distance = np.sqrt(x**2 + y**2 + z**2)
        position_3d = (x, y, z)
        
        return distance, position_3d
    
    def process_detections(self, detections: List[Detection], 
                          depth_map: np.ndarray,
                          camera_matrix: Optional[np.ndarray] = None) -> List[Detection]:
        """
        Add depth information to all detections
        
        Args:
            detections: List of Detection objects
            depth_map: Depth map
            camera_matrix: Camera intrinsic matrix (optional)
            
        Returns:
            detections: Updated detections with depth info
        """
        for detection in detections:
            distance, position_3d = self.calculate_3d_distance(
                detection, depth_map, camera_matrix
            )
            detection.depth = self.get_detection_depth(depth_map, detection)
            detection.distance_3d = distance
            detection.position_3d = position_3d
        
        return detections
    
    def visualize_depth(self, depth_map: np.ndarray) -> np.ndarray:
        """
        Create visualization of depth map
        
        Args:
            depth_map: Depth map in meters
            
        Returns:
            viz: Colorized depth visualization
        """
        # Normalize depth to 0-255
        depth_normalized = ((depth_map - self.min_depth) / 
                          (self.max_depth - self.min_depth) * 255).astype(np.uint8)
        
        # Apply colormap
        depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
        
        return depth_colored

# Test function
def test_depth_estimator():
    """Test depth estimator"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test depth estimator')
    parser.add_argument('--type', type=str, default='stereo',
                       choices=['stereo', 'rgbd', 'mono'],
                       help='Camera type')
    args = parser.parse_args()
    
    estimator = DepthEstimator(camera_type=args.type)
    
    if args.type == 'stereo':
        print("Stereo depth estimation requires stereo camera pair")
        print("This is a placeholder test")
        
        # Create dummy stereo pair
        left = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        right = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        
        depth_map = estimator.estimate_depth_stereo(left, right)
        viz = estimator.visualize_depth(depth_map)
        
        cv2.imshow('Depth Map', viz)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    else:
        print(f"{args.type} camera type selected")
        print(f"Depth estimator ready")

if __name__ == "__main__":
    test_depth_estimator()
