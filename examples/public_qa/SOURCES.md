# 公开实拍样片与复现
运行环境需要 Python、OpenCV、NumPy、FFmpeg，白猫 CPU 推理额外需要 onnxruntime 和 IS-Net general-use ONNX。示例命令在项目根目录执行。三个 prepare 命令各生成独立的目录，请使用空输出目录开始。下载下列研究归档，按列出的本地名保存在 archives/。

|本地文件|作者或研究项目|公开来源|
|---|---|---|
|FrameBreak-QA-HOPE-0009.zip|HOPE-Video，场景 0009|https://drive.google.com/file/d/1BZbQDV0Dzm4YeVASKPNGkm6R4EMIYkYB/view|
|FrameBreak-QA-HOPE-mesh.zip|HOPE 低分辨率物体网格|https://drive.google.com/file/d/1Y6Jo7EVM0ANjcWmYOKdGy7LWpld1VWfc/view|
|FrameBreak-QA-ViSal.zip|ViSal，DAVSOD 基准提供的存档|https://drive.google.com/file/d/1q7I0srSSrlj-78aInbUpPqhHrcdxTZUt/view|
|FrameBreak-QA-SegTrack-V2.zip|SegTrack v2，DAVSOD 基准提供的存档|https://drive.google.com/file/d/1xQznG6etAtbNEjb1R2ZbjXDD4RCWTHax/view|

HOPE 衍生商品样片使用 NVIDIA 2021 数据，以 CC BY-NC-SA 4.0 提供。原始数据作者与论文见 https://github.com/swtyree/hope-dataset 。修改包括竖构图、网格投影和展台合成。其余两片限本项目内部研究，公开来源及基准信息见 https://github.com/DengPingFan/DAVSOD 和 https://web.engr.oregonstate.edu/~lif/SegTrack2/dataset.html 。各样片均为低分辨率源片放大。宠物／汽车采用实验播放帧率 24 fps，商品采用 6 fps，均使用连续原始帧。

```sh
python examples/public_qa/prepare.py archives shots product
python examples/public_qa/prepare.py archives shots pet
python examples/public_qa/prepare.py archives shots car
python -m framebreak_lab init product shots/product/source.mp4 --category product --format portrait-1080 --style studio --pop-at .3
python -m framebreak_lab import-mattes jobs/product shots/product/alpha --origin "HOPE OrangeJuice mesh projection"
python -m framebreak_lab init pet shots/pet/source.mp4 --category pet --format portrait-1080 --style letterbox --pop-at .12
python -m framebreak_lab matte-cpu jobs/pet --weights /path/to/isnet-general-use.onnx
python -m framebreak_lab init car shots/car/source.mp4 --category car --format landscape-1080 --style studio --pop-at .01
python -m framebreak_lab import-mattes jobs/car shots/car/alpha --origin "SegTrack-v2 drift annotation"
for job in product pet car; do python -m framebreak_lab render jobs/$job; done
```

白猫需要的权重 SHA256 为 60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a，模型项目 https://github.com/xuebinqin/DIS 。宠物样片的 alpha 目录只有参考标注帧，用于核对自动蒙版。汽车采用双车的前景标注。商品蒙版由橙汁盒网格及相机坐标系位姿投影而得，可能包含前方遮挡物。
