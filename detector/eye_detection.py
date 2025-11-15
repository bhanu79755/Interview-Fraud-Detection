import numpy as np
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

# Indices for eye landmarks in MediaPipe FaceMesh
LEFTEYE = [33, 133, 159, 145]  # Outer corners and lids approx
RIGHTEYE = [362, 263, 386, 374]
MOUTH = [13, 14, 78, 308]      # Upper/lower inner lip centers + corners approx

# Initialize MediaPipe FaceMesh
# We initialize it here once to be faster in the live transformer
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def _compute_dist(p1, p2):
    return np.linalg.norm(p1 - p2)

def eye_aspect_ratio(landmarks, eye_idxs):
    """
    Simple EAR approximation using top/bottom and left/right distances.
    """
    try:
        pts = np.array([landmarks[i] for i in eye_idxs])
        # pts[0]=outer left, pts[1]=outer right, pts[2]=upper lid, pts[3]=lower lid — approx
        lr = _compute_dist(pts[0], pts[1])
        tb = _compute_dist(pts[2], pts[3])
        ear = tb / (lr + 1e-8)
        return ear
    except:
        return 0.0

def mouth_opening_ratio(landmarks, mouth_idxs=MOUTH):
    """
    Simple MOR approximation.
    """
    try:
        pts = np.array([landmarks[i] for i in mouth_idxs])
        vertical = _compute_dist(pts[0], pts[1])  # upper/lower inner lip
        horizontal = _compute_dist(pts[2], pts[3])  # mouth corners
        mor = vertical / (horizontal + 1e-8)
        return mor
    except:
        return 0.0

def extract_landmarks_from_frame(frame_rgb):
    """
    Returns np.array of shape (478, 2) with x,y normalized coords
    or None if no face is detected.
    
    Uses the pre-initialized face_mesh object.
    """
    # To improve performance, optionally mark the image as not writeable to
    # pass by reference.
    frame_rgb.flags.writeable = False
    results = face_mesh.process(frame_rgb)
    frame_rgb.flags.writeable = True

    if not results.multi_face_landmarks:
        return None
        
    lmk = results.multi_face_landmarks[0]
    pts = []
    for p in lmk.landmark:
        pts.append([p.x, p.y])
    return np.array(pts)