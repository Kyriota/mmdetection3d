import argparse
import os
import json
import numpy as np
import mmengine


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('intrinsic_json', help='camera intrinsic json')
    parser.add_argument('image_path', help='image file path')
    parser.add_argument('--output', default='mono_infer_infos.pkl',
                        help='output pkl file')
    return parser.parse_args()


def ensure_4x4(mat):
    mat = np.array(mat, dtype=np.float32)
    if mat.shape == (3, 3):
        mat4 = np.eye(4, dtype=np.float32)
        mat4[:3, :3] = mat
        return mat4
    elif mat.shape == (4, 4):
        return mat
    else:
        raise ValueError('Intrinsic must be 3x3 or 4x4')


def main():
    args = parse_args()

    with open(args.intrinsic_json, 'r') as f:
        intrinsic_map = json.load(f)

    image_name = os.path.basename(args.image_path)

    images_dict = {}

    for cam_name, cam_intrinsic in intrinsic_map.items():
        cam2img = ensure_4x4(cam_intrinsic)

        lidar2cam = np.eye(4, dtype=np.float32)

        images_dict[cam_name] = {
            'img_path': image_name,
            'cam2img': cam2img.tolist(),
            'lidar2cam': lidar2cam.tolist()
        }

    data_info = {
        'images': images_dict
    }

    infos = {
        'data_list': [data_info]
    }

    mmengine.dump(infos, args.output)

    print(f'Generated infos pkl with all cameras -> {args.output}')


if __name__ == '__main__':
    main()
