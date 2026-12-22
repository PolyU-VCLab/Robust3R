"""Extract the fixed 90-frame ScanNet benchmark sequences from .sens files."""

import struct
import zlib

import cv2
import numpy as np


SCANNET_TEST_SCENES = tuple(f"scene{index:04d}_00" for index in range(707, 807))


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"Truncated ScanNet sensor file: {stream.name}")
    return data


def read_struct(stream, fmt):
    return struct.unpack("<" + fmt, read_exact(stream, struct.calcsize("<" + fmt)))


def extract_scannet(sensor_file, rgb_dir, annotation_dir):
    rgb_dir.mkdir(parents=True)
    depth_dir = annotation_dir / "depth_90"
    depth_dir.mkdir(parents=True)
    poses = []
    with sensor_file.open("rb") as stream:
        version, name_size = read_struct(stream, "IQ")
        if version != 4:
            raise ValueError(f"Expected ScanNet .sens version 4: {sensor_file}")
        stream.seek(name_size + 4 * 16 * 4, 1)  # Skip sensor name and calibration matrices.
        color_codec, depth_codec, _, _, width, height, depth_shift, count = read_struct(stream, "iiIIIIfQ")
        if (color_codec, depth_codec, depth_shift) != (2, 1, 1000):
            raise ValueError(f"Expected ScanNet JPEG RGB and zlib-compressed millimeter depth: {sensor_file}")
        for index in range(count):
            pose = np.frombuffer(read_exact(stream, 64), dtype="<f4")
            _, _, rgb_size, depth_size = read_struct(stream, "QQQQ")
            if index % 3 or not np.isfinite(pose).all():
                stream.seek(rgb_size + depth_size, 1)
                continue
            rgb = cv2.imdecode(np.frombuffer(read_exact(stream, rgb_size), dtype=np.uint8), cv2.IMREAD_COLOR)
            depth = np.frombuffer(zlib.decompress(read_exact(stream, depth_size)), dtype="<u2").reshape(height, width)
            name = f"{len(poses):06d}"
            if rgb is None or not cv2.imwrite(str(rgb_dir / f"{name}.jpg"), rgb, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Could not extract RGB frame {index} from {sensor_file}")
            if not cv2.imwrite(str(depth_dir / f"{name}.png"), depth):
                raise OSError(f"Could not extract depth frame {index} from {sensor_file}")
            poses.append(pose)
            if len(poses) == 90:
                break
    if len(poses) != 90:
        raise ValueError(f"Expected 90 valid sampled frames from {sensor_file}, found {len(poses)}")
    np.savetxt(annotation_dir / "pose_90.txt", np.stack(poses), fmt="%.9g")
