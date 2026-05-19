#!/usr/bin/env python3
"""
Register or manage the local face database used by HomeAI Vision.

Examples:
  python3 register_face.py --name 张三 --image /path/to/photo.jpg
  python3 register_face.py --list
  python3 register_face.py --delete 张三
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

DEFAULT_DB_PATH = Path("/config/homeai_faces.pkl")


def load_db(db_path: Path) -> dict:
    """Load the face embedding database."""
    if db_path.exists():
        with db_path.open("rb") as db_file:
            return pickle.load(db_file)
    return {}


def save_db(db_path: Path, db: dict) -> None:
    """Persist the face embedding database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with db_path.open("wb") as db_file:
        pickle.dump(db, db_file)
    print(f"已保存到 {db_path}")


def register(name: str, image_path: str, db_path: Path) -> None:
    """Register one face from a still image."""
    import cv2
    import insightface

    img = cv2.imread(image_path)
    if img is None:
        print(f"错误：无法读取图片 {image_path}")
        sys.exit(1)

    app = insightface.app.FaceAnalysis(
        name="buffalo_sc",
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(320, 320))

    faces = app.get(img)
    if not faces:
        print("错误：图片中未检测到清晰的人脸")
        sys.exit(1)

    face = max(
        faces, key=lambda item: (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])
    )
    db = load_db(db_path)
    db[name] = face.normed_embedding
    save_db(db_path, db)
    print(f"已注册 {name}，当前共 {len(db)} 人")


def list_members(db_path: Path) -> None:
    """Print all registered members."""
    db = load_db(db_path)
    if not db:
        print("暂无已注册成员")
        return

    print(f"已注册 {len(db)} 人:")
    for name in db:
        print(f"  - {name}")


def delete_member(name: str, db_path: Path) -> None:
    """Delete one registered member."""
    db = load_db(db_path)
    if name not in db:
        print(f"错误：{name} 不在数据库中")
        sys.exit(1)

    del db[name]
    save_db(db_path, db)
    print(f"已删除 {name}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="HomeAI Vision 人脸注册工具")
    parser.add_argument("--name", help="人员姓名")
    parser.add_argument("--image", help="照片路径")
    parser.add_argument("--list", action="store_true", help="列出所有已注册成员")
    parser.add_argument("--delete", help="删除指定成员")
    parser.add_argument(
        "--db-path",
        default=str(DEFAULT_DB_PATH),
        help="人脸数据库路径，默认写入 /config/homeai_faces.pkl",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    db_path = Path(args.db_path)

    if args.list:
        list_members(db_path)
    elif args.delete:
        delete_member(args.delete, db_path)
    elif args.name and args.image:
        register(args.name, args.image, db_path)
    else:
        print(
            "缺少参数。示例：python3 register_face.py --name 张三 --image /path/to/photo.jpg"
        )
        sys.exit(1)
