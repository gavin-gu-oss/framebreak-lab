"""Prepare three research shots from the source archives listed in SOURCES.md."""
import argparse
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def decode(archive, name, mode):
    return cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), mode)


def mesh_geometry(archive):
    lines = archive.read("OrangeJuice.obj").decode().splitlines()
    vertices = [list(map(float, s.split()[1:4])) for s in lines if s.startswith("v ")]
    faces = [[int(x.split("/")[0])-1 for x in s.split()[1:]] for s in lines if s.startswith("f ")]
    return np.asarray(vertices), faces


def projected_mask(data, vertices, faces):
    camera = np.array(data["camera"]["intrinsics"])
    pose = np.array(next(obj["pose"] for obj in data["objects"] if obj["class"] == "OrangeJuice"))
    points = (vertices @ pose[:3,:3].T + pose[:3,3]) @ camera.T
    xy = (points[:,:2] / points[:,2:]).round().astype(np.int32)
    mask = np.zeros((480,640), np.uint8)
    for indices in faces:
        cv2.fillConvexPoly(mask, xy[indices], 255)
    return mask


def read_sequence(root, name):
    if name == "product":
        with ZipFile(root / "FrameBreak-QA-HOPE-mesh.zip") as mesh:
            vertices, faces = mesh_geometry(mesh)
        with ZipFile(root / "FrameBreak-QA-HOPE-0009.zip") as archive:
            for i in range(60):
                frame = decode(archive, f"{i:04d}_rgb.jpg", cv2.IMREAD_COLOR)
                data = json.loads(archive.read(f"{i:04d}.json"))
                mask = projected_mask(data, vertices, faces)
                x,y,w,h = cv2.boundingRect(mask)
                # The shot tracks the carton, with room to cross the right frame edge.
                left = min(370, max(0, x+w-266))
                yield frame[:,left:left+270], mask[:,left:left+270]
        return
    dataset, seq = ("ViSal","cat") if name == "pet" else ("SegTrack-V2","drift")
    with ZipFile(root / f"FrameBreak-QA-{dataset}.zip") as archive:
        base = f"{dataset}/{seq}"
        names = sorted(n for n in archive.namelist() if n.startswith(base+"/Imgs/") and n.endswith(".jpg"))
        for path in names:
            frame = decode(archive, path, cv2.IMREAD_COLOR)
            ref = path.replace("/Imgs/","/ground-truth/").replace(".jpg",".png")
            mask = decode(archive, ref, cv2.IMREAD_GRAYSCALE) if ref in archive.NameToInfo else None
            if name == "pet":
                # Single shot-specific composition. Extend only the upper/lower background.
                frame = cv2.copyMakeBorder(frame[:,54:279],136,24,0,0,cv2.BORDER_REPLICATE)
                if mask is not None:
                    mask = cv2.copyMakeBorder(mask[:,54:279],136,24,0,0,cv2.BORDER_CONSTANT)
                frame = cv2.resize(frame, (450,800))
                if mask is not None:
                    mask = cv2.resize(mask, (450,800), interpolation=cv2.INTER_NEAREST)
            yield frame, mask


def prepare(root, dest, shot):
    directory = dest / shot
    directory.mkdir(parents=True)
    masks = directory / "alpha"
    masks.mkdir()
    fps = {"product":6,"pet":24,"car":24}[shot]
    process = None
    try:
        for i,(frame,mask) in enumerate(read_sequence(root,shot)):
            if process is None:
                h,w = frame.shape[:2]
                cmd = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{w}x{h}",
                       "-framerate",str(fps),"-i","pipe:0","-c:v","libx264","-crf","12","-pix_fmt","yuv420p",str(directory/"source.mp4")]
                process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            process.stdin.write(frame.tobytes())
            if mask is not None and not cv2.imwrite(str(masks/f"{i:05d}.png"),mask):
                raise OSError("Mask write failed")
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Source encode failed")
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("shot",choices=["product","pet","car"])
    args = parser.parse_args()
    prepare(args.archives,args.output,args.shot)
