#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Save the current gmapping OccupancyGrid and reject empty/broken maps."""

import argparse
import os
import subprocess
import sys

import rospy
import yaml
from nav_msgs.msg import OccupancyGrid
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(
        description='Save and validate the current TIAGo gmapping map.')
    parser.add_argument(
        '--output-dir',
        default=os.path.join(
            os.path.expanduser('~'), 'tiago_course_outputs',
            'maps', 'small_office_demo'),
        help='Directory in which map.pgm and map.yaml will be written.')
    parser.add_argument('--name', default='map', help='Map filename prefix.')
    parser.add_argument('--min-known', type=int, default=1500,
                        help='Minimum number of observed cells required.')
    parser.add_argument('--crop-margin', type=int, default=20,
                        help='Unknown-border crop margin in cells (20 = 1m).')
    return parser.parse_args(rospy.myargv(argv=sys.argv)[1:])


def crop_unknown_border(pgm_path, yaml_path, margin):
    """Crop map_saver's 100m canvas and preserve the map/world transform."""
    image = Image.open(pgm_path).convert('L')
    width, height = image.size
    # map_saver encodes unknown cells as gray 205, free as 254 and occupied as
    # 0.  getbbox() on this mask returns the observed map's pixel bounds.
    mask = image.point(lambda value: 0 if value == 205 else 255)
    bbox = mask.getbbox()
    if bbox is None:
        raise RuntimeError('saved PGM contains no observed cells')
    left = max(0, bbox[0] - margin)
    upper = max(0, bbox[1] - margin)
    right = min(width, bbox[2] + margin)
    lower = min(height, bbox[3] + margin)
    image.crop((left, upper, right, lower)).save(pgm_path)

    with open(yaml_path, 'r', encoding='utf-8') as stream:
        metadata = yaml.safe_load(stream)
    resolution = float(metadata['resolution'])
    origin = list(metadata['origin'])
    origin[0] += left * resolution
    # PGM rows start at the map's upper edge, whereas OccupancyGrid origin is
    # the lower-left corner.
    origin[1] += (height - lower) * resolution
    metadata['origin'] = origin
    metadata['image'] = os.path.basename(pgm_path)
    with open(yaml_path, 'w', encoding='utf-8') as stream:
        yaml.safe_dump(metadata, stream, default_flow_style=False,
                       sort_keys=False)
    return width, height, right - left, lower - upper


def main():
    args = parse_args()
    rospy.init_node('save_tiago_map', anonymous=True)
    rospy.loginfo('[Map Save] 等待 /map 实时栅格...')
    try:
        grid = rospy.wait_for_message('/map', OccupancyGrid, timeout=10.0)
    except rospy.ROSException as exc:
        rospy.logerr('[Map Save] 未收到 /map：%s', exc)
        return 1

    known = sum(value >= 0 for value in grid.data)
    free = sum(0 <= value <= 19 for value in grid.data)
    occupied = sum(value >= 65 for value in grid.data)
    rospy.loginfo(
        '[Map Save] 当前质量：已知=%d, 空闲=%d, 障碍=%d, 分辨率=%.3fm',
        known, free, occupied, grid.info.resolution)
    if known < args.min_known or free < 500 or occupied < 30:
        rospy.logerr(
            '[Map Save] 地图覆盖不足，拒绝保存。请继续探索后重试。')
        return 2

    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    os.makedirs(output_dir, exist_ok=True)
    prefix = os.path.join(output_dir, args.name)
    command = ['rosrun', 'map_server', 'map_saver', '-f', prefix]
    rospy.logwarn('[Map Save] 正在保存到 %s.[pgm|yaml]', prefix)
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        rospy.logerr('[Map Save] map_saver 返回码=%d', result.returncode)
        return 3

    pgm_path = prefix + '.pgm'
    yaml_path = prefix + '.yaml'
    if not (os.path.isfile(pgm_path) and os.path.getsize(pgm_path) > 1000
            and os.path.isfile(yaml_path) and os.path.getsize(yaml_path) > 20):
        rospy.logerr('[Map Save] 输出文件不存在或尺寸异常。')
        return 4

    try:
        old_w, old_h, new_w, new_h = crop_unknown_border(
            pgm_path, yaml_path, max(0, args.crop_margin))
        rospy.loginfo(
            '[Map Save] 已自动裁剪未知边界：%dx%d -> %dx%d 栅格。',
            old_w, old_h, new_w, new_h)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        rospy.logerr('[Map Save] 地图裁剪或原点修正失败：%s', exc)
        return 5

    rospy.logwarn(
        '[Map Save] 保存并校验成功：%s (%d bytes), %s (%d bytes)',
        pgm_path, os.path.getsize(pgm_path),
        yaml_path, os.path.getsize(yaml_path))
    return 0


if __name__ == '__main__':
    sys.exit(main())
