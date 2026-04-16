# ComfyUI-SmartDeco

`ComfyUI-SmartDeco` 是一个 ComfyUI 自定义节点，用来在人物图片上智能摆放透明底装饰元素，尽量避开人脸区域，并自动做左右侧布局。

当前节点提供：

- `SmartDecoPlacement`

主要能力：

- 根据 `face_mask` 自动避让面部区域
- 自动摆放两组爱心装饰与一组线条装饰
- 根据人物左右位置自动决定线条放置方向
- 支持装饰物间距、避让边距、随机抖动和随机种子控制

## 安装

把本仓库放到你的 ComfyUI `custom_nodes` 目录下：

```text
ComfyUI/custom_nodes/ComfyUI-SmartDeco
```

然后重启 ComfyUI。

## 文件

- `__init__.py`
- `smart_deco_node.py`

## 说明

这个仓库是从本地 `ComfyUI/custom_nodes/ComfyUI-SmartDeco` 节点目录独立整理出来的，方便单独版本管理和上传到 GitHub。
