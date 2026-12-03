"""
original code from thohemp:
https://github.com/thohemp/6DRepNet/blob/master/sixdrepnet/utils.py
"""
import numpy as np
import torch
import cv2
import struct
import zlib
from math import cos, sin

try:
    import scipy.io as sio
except ImportError:
    sio = None

def plot_pose_cube(img, yaw, pitch, roll, tdx=None, tdy=None, size=150.):
    # Input is a cv2 image
    # pose_params: (pitch, yaw, roll, tdx, tdy)
    # Where (tdx, tdy) is the translation of the face.
    # For pose we have [pitch yaw roll tdx tdy tdz scale_factor]

    p = pitch * np.pi / 180
    y = -(yaw * np.pi / 180)
    r = roll * np.pi / 180
    if tdx != None and tdy != None:
        face_x = tdx - 0.50 * size 
        face_y = tdy - 0.50 * size

    else:
        height, width = img.shape[:2]
        face_x = width / 2 - 0.5 * size
        face_y = height / 2 - 0.5 * size

    x1 = size * (cos(y) * cos(r)) + face_x
    y1 = size * (cos(p) * sin(r) + cos(r) * sin(p) * sin(y)) + face_y 
    x2 = size * (-cos(y) * sin(r)) + face_x
    y2 = size * (cos(p) * cos(r) - sin(p) * sin(y) * sin(r)) + face_y
    x3 = size * (sin(y)) + face_x
    y3 = size * (-cos(y) * sin(p)) + face_y


    # Draw base in red
    cv2.line(img, (int(face_x), int(face_y)), (int(x1),int(y1)),(0,0,255),3)
    cv2.line(img, (int(face_x), int(face_y)), (int(x2),int(y2)),(0,0,255),3)
    cv2.line(img, (int(x2), int(y2)), (int(x2+x1-face_x),int(y2+y1-face_y)),(0,0,255),3)
    cv2.line(img, (int(x1), int(y1)), (int(x1+x2-face_x),int(y1+y2-face_y)),(0,0,255),3)
    # Draw pillars in blue
    cv2.line(img, (int(face_x), int(face_y)), (int(x3),int(y3)),(255,0,0),2)
    cv2.line(img, (int(x1), int(y1)), (int(x1+x3-face_x),int(y1+y3-face_y)),(255,0,0),2)
    cv2.line(img, (int(x2), int(y2)), (int(x2+x3-face_x),int(y2+y3-face_y)),(255,0,0),2)
    cv2.line(img, (int(x2+x1-face_x),int(y2+y1-face_y)), (int(x3+x1+x2-2*face_x),int(y3+y2+y1-2*face_y)),(255,0,0),2)
    # Draw top in green
    cv2.line(img, (int(x3+x1-face_x),int(y3+y1-face_y)), (int(x3+x1+x2-2*face_x),int(y3+y2+y1-2*face_y)),(0,255,0),2)
    cv2.line(img, (int(x2+x3-face_x),int(y2+y3-face_y)), (int(x3+x1+x2-2*face_x),int(y3+y2+y1-2*face_y)),(0,255,0),2)
    cv2.line(img, (int(x3), int(y3)), (int(x3+x1-face_x),int(y3+y1-face_y)),(0,255,0),2)
    cv2.line(img, (int(x3), int(y3)), (int(x3+x2-face_x),int(y3+y2-face_y)),(0,255,0),2)

    return img

def draw_axis(
    img,
    yaw,
    pitch,
    roll,
    tdx=None,
    tdy=None,
    size=100,
    thickness=4,
    colors=((0, 0, 255), (0, 255, 0), (255, 0, 0)),
    invert_yaw=True,
):

    pitch = pitch * np.pi / 180
    yaw = yaw * np.pi / 180
    if invert_yaw:
        yaw = -yaw
    roll = roll * np.pi / 180

    if tdx != None and tdy != None:
        tdx = tdx
        tdy = tdy
    else:
        height, width = img.shape[:2]
        tdx = width / 2
        tdy = height / 2

    # X-Axis pointing to right. drawn in red
    x1 = size * (cos(yaw) * cos(roll)) + tdx
    y1 = size * (cos(pitch) * sin(roll) + cos(roll) * sin(pitch) * sin(yaw)) + tdy

    # Y-Axis | drawn in green
    #        v
    x2 = size * (-cos(yaw) * sin(roll)) + tdx
    y2 = size * (cos(pitch) * cos(roll) - sin(pitch) * sin(yaw) * sin(roll)) + tdy

    # Z-Axis (out of the screen) drawn in blue
    x3 = size * (sin(yaw)) + tdx
    y3 = size * (-cos(yaw) * sin(pitch)) + tdy

    (color_x, color_y, color_z) = colors
    cv2.line(img, (int(tdx), int(tdy)), (int(x1), int(y1)), color_x, thickness)
    cv2.line(img, (int(tdx), int(tdy)), (int(x2), int(y2)), color_y, thickness)
    cv2.line(img, (int(tdx), int(tdy)), (int(x3), int(y3)), color_z, thickness)

    return img


_MAT_MI_MATRIX = 14
_MAT_MI_COMPRESSED = 15
_MAT_DTYPES = {
    1: 'b',
    2: 'B',
    3: 'h',
    4: 'H',
    5: 'i',
    6: 'I',
    7: 'f',
    9: 'd',
    12: 'q',
    13: 'Q',
}


def _read_mat_tag(buf, pos):
    word0, word1 = struct.unpack_from('<II', buf, pos)
    small_type = word0 & 0xFFFF
    small_size = (word0 >> 16) & 0xFFFF
    if small_type and small_size:
        return small_type, small_size, pos + 4, pos + 8
    return word0, word1, pos + 8, pos + 8 + ((word1 + 7) // 8) * 8


def _parse_mat_matrix(buf, pos):
    dtype, _, data_pos, next_pos = _read_mat_tag(buf, pos)
    if dtype != _MAT_MI_MATRIX:
        raise ValueError('Expected miMATRIX element')

    p = data_pos
    _, _, _, p = _read_mat_tag(buf, p)  # array flags
    _, dim_size, dim_pos, p = _read_mat_tag(buf, p)
    dims = struct.unpack_from('<' + 'i' * (dim_size // 4), buf, dim_pos)
    _, name_size, name_pos, p = _read_mat_tag(buf, p)
    name = buf[name_pos:name_pos + name_size].decode('ascii', errors='ignore')
    value_type, value_size, value_pos, _ = _read_mat_tag(buf, p)
    raw = buf[value_pos:value_pos + value_size]
    fmt = _MAT_DTYPES.get(value_type)
    if fmt is None:
        values = np.frombuffer(raw, dtype=np.uint8)
    else:
        count = value_size // struct.calcsize(fmt)
        values = struct.unpack_from('<' + fmt * count, raw)
    arr = np.asarray(values).reshape(dims, order='F')
    return name, arr, next_pos


def _load_mat_variables(mat_path):
    with open(mat_path, 'rb') as f:
        data = f.read()

    vars_by_name = {}
    pos = 128
    while pos + 8 <= len(data):
        dtype, size, data_pos, next_pos = _read_mat_tag(data, pos)
        if dtype == _MAT_MI_COMPRESSED:
            raw = zlib.decompress(data[data_pos:data_pos + size])
            inner = 0
            while inner + 8 <= len(raw):
                inner_dtype, _, _, inner_next = _read_mat_tag(raw, inner)
                if inner_dtype != _MAT_MI_MATRIX:
                    break
                name, arr, _ = _parse_mat_matrix(raw, inner)
                vars_by_name[name] = arr
                inner = inner_next
        elif dtype == _MAT_MI_MATRIX:
            name, arr, _ = _parse_mat_matrix(data, pos)
            vars_by_name[name] = arr
        pos = next_pos
    return vars_by_name


def get_pose_params_from_mat(mat_path):
    # This functions gets the pose parameters from the .mat
    # Annotations that come with the Pose_300W_LP dataset.
    mat = sio.loadmat(mat_path) if sio is not None else _load_mat_variables(mat_path)
    # [pitch yaw roll tdx tdy tdz scale_factor]
    pre_pose_params = mat['Pose_Para'][0]
    # Get [pitch, yaw, roll, tdx, tdy]
    pose_params = pre_pose_params[:5]
    return pose_params

def get_ypr_from_mat(mat_path):
    # Get yaw, pitch, roll from .mat annotation.
    # They are in radians
    mat = sio.loadmat(mat_path) if sio is not None else _load_mat_variables(mat_path)
    # [pitch yaw roll tdx tdy tdz scale_factor]
    pre_pose_params = mat['Pose_Para'][0]
    # Get [pitch, yaw, roll]
    pose_params = pre_pose_params[:3]
    return pose_params

def get_pt2d_from_mat(mat_path):
    # Get 2D landmarks
    mat = sio.loadmat(mat_path) if sio is not None else _load_mat_variables(mat_path)
    pt2d = mat['pt2d']
    return pt2d

# batch*n
def normalize_vector( v, use_gpu=True):
    batch=v.shape[0]
    v_mag = torch.sqrt(v.pow(2).sum(1))# batch
    eps = torch.tensor([1e-8], device=v.device, dtype=v.dtype)
    if use_gpu:
        v_mag = torch.max(v_mag, torch.autograd.Variable(eps))
    else:
        v_mag = torch.max(v_mag, torch.autograd.Variable(eps.cpu()))
    v_mag = v_mag.view(batch,1).expand(batch,v.shape[1])
    v = v/v_mag
    return v
    
# u, v batch*n
def cross_product( u, v):
    batch = u.shape[0]
    #print (u.shape)
    #print (v.shape)
    i = u[:,1]*v[:,2] - u[:,2]*v[:,1]
    j = u[:,2]*v[:,0] - u[:,0]*v[:,2]
    k = u[:,0]*v[:,1] - u[:,1]*v[:,0]
        
    out = torch.cat((i.view(batch,1), j.view(batch,1), k.view(batch,1)),1)#batch*3
        
    return out
        
    
#poses batch*6
#poses
def compute_rotation_matrix_from_ortho6d(poses, use_gpu=True):
    x_raw = poses[:,0:3]#batch*3
    y_raw = poses[:,3:6]#batch*3
        
    x = normalize_vector(x_raw, use_gpu) #batch*3
    z = cross_product(x,y_raw) #batch*3
    z = normalize_vector(z, use_gpu)#batch*3
    y = cross_product(z,x)#batch*3
        
    x = x.view(-1,3,1)
    y = y.view(-1,3,1)
    z = z.view(-1,3,1)
    matrix = torch.cat((x,y,z), 2) #batch*3*3
    return matrix


#input batch*4*4 or batch*3*3
#output torch batch*3 x, y, z in radiant
#the rotation is in the sequence of x,y,z
def compute_euler_angles_from_rotation_matrices(rotation_matrices, use_gpu=True):
    batch=rotation_matrices.shape[0]
    R=rotation_matrices
    sy = torch.sqrt(R[:,0,0]*R[:,0,0]+R[:,1,0]*R[:,1,0])
    singular= sy<1e-6
    singular=singular.float()
        
    x=torch.atan2(R[:,2,1], R[:,2,2])
    y=torch.atan2(-R[:,2,0], sy)
    z=torch.atan2(R[:,1,0],R[:,0,0])
    
    xs=torch.atan2(-R[:,1,2], R[:,1,1])
    ys=torch.atan2(-R[:,2,0], sy)
    zs=R[:,1,0]*0
        
    if use_gpu:
        out_euler=torch.autograd.Variable(torch.zeros(batch,3, device=rotation_matrices.device, dtype=rotation_matrices.dtype))
    else:
        out_euler=torch.autograd.Variable(torch.zeros(batch,3, device=rotation_matrices.device, dtype=rotation_matrices.dtype))  
    out_euler[:,0]=x*(1-singular)+xs*singular
    out_euler[:,1]=y*(1-singular)+ys*singular
    out_euler[:,2]=z*(1-singular)+zs*singular
        
    return out_euler


def get_R(x,y,z):
    ''' Get rotation matrix from three rotation angles (radians). right-handed.
    Args:
        angles: [3,]. x, y, z angles
    Returns:
        R: [3, 3]. rotation matrix.
    '''
    # x pitch
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(x), -np.sin(x)],
                   [0, np.sin(x), np.cos(x)]])
    # y yaw
    Ry = np.array([[np.cos(y), 0, np.sin(y)],
                   [0, 1, 0],
                   [-np.sin(y), 0, np.cos(y)]])
    # z roll
    Rz = np.array([[np.cos(z), -np.sin(z), 0],
                   [np.sin(z), np.cos(z), 0],
                   [0, 0, 1]])

    R = Rz.dot(Ry.dot(Rx))
    return R
