# 上游与模型来源

- 原项目 `gavin-gu-oss/naked-eye-3d-pipeline`，固定提交 `d5d3ea24843127ce6d12f22c7023801a948f4284`，代码作为参考副本保存在 `vendor/naked-eye-3d-pipeline/`，保留原始 MIT LICENSE。
- 研究模式抠图使用 `pq-yang/MatAnyone2`，源码固定 `0079197`，权重来自 `PeiqingYang/MatAnyone2`。适用 [S-Lab 1.0](https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt)。本地 `matte-cpu` 入口也限定研究任务，适用条款取决于用户提供的权重来源。
- 首帧识别与自动商业抠图使用 [ZhengPeng7/BiRefNet 固定快照](https://huggingface.co/ZhengPeng7/BiRefNet/tree/e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4)。[作者确认代码和已发布权重使用 MIT](https://github.com/ZhengPeng7/BiRefNet/issues/316)。自动路线从固定快照获取权重并逐帧推理，再用 OpenCV 光流稳定选区。
- 使用外部蒙版时，商业任务在导入时记录使用权来源。输入片源、增强底片、商标及交付范围按该镜头的授权处理。
- 多画幅合成采用独立实现。OutFrame-GG v4.16.2 的画质方案作为设计参照，本版产品质检为 FrameBreak Lab 独立实现。
- 触框保护参照 [OutFrame-GG v4.16.4](https://github.com/gavin-gu-oss/naked-eye-3d-pipeline/commit/3d8007214ffee76eb557e5e449eea77aab9c13be)。FrameBreak Lab 针对自身三种出框模式和横竖画幅独立实现连续接触段保护。
