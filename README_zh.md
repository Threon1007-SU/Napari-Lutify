<div align="center">

# Napari-Lutify

**面向生命科学研究人员的 napari 荧光显微图像工作站插件**

[English](README.md) | [简体中文](README_zh.md)

[![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue.svg)](https://www.python.org/)
[![napari](https://img.shields.io/badge/napari-0.9.2-44a8b3.svg)](https://napari.org/)
[![Qt](https://img.shields.io/badge/Qt-PySide6%20%7C%20PyQt5-41cd52.svg)](https://github.com/spyder-ide/qtpy)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*集多通道显微图像浏览、实时灰度直方图、Overlay Studio 科研级画布标注与比例尺、响应式 ROI 管理、时间序列动力学分析、无损图像处理、自动分割、共定位分析、科研制图与同步视频导出、项目自动恢复及批量工作流于一体。*

</div>

---

## 简介

**Napari-Lutify** 是一款专为生命科学研究人员打造的 [napari](https://napari.org/) 荧光显微图像工作站插件。围绕 Nikon `.nd2` 与多通道 OME-TIFF 实验流程深度优化，在保持简洁高效主画布的同时，将专业图像显示、定量分析、科研制图排版与批量处理无缝整合到统一界面中。

```text
┌───────────────────────────────────────────────────────────────────────────┐
│ File  Edit  View  Layers  Project  Process  Analyze  Export  Plugins      │
├───────┬──────────────────┬────────────────────────────────────────────────┤
│ 工具  │ Layer Controls   │  Merge              │  488                     │
│  Sel  │  ⌄ 488           │                     │                          │
│  Lin  │    灰度直方图     │    多通道平铺画布     │     单通道视图            │
│  Las  │    Opacity/Gamma │                     │                          │
│  Rec  │    Colormap      │             10 µm   │             10 µm        │
│  Ell  │                  │          ━━━━━━━━   │          ━━━━━━━━        │
│  Wnd  ├──────────────────┼────────────────────────────────────────────────┤
│  Crp  │ Open Images…  ⚙  │  All   488   561   405  Compare Magnifier  Fit │
│  Ang  │ 文件与子图层树    ├────────────────────────────────────────────────┤
│  Cnt  │ ▸ Series         │  T / Z ▶ ━━━━━━━━●━━━━━━━━━━━━  120 / 600      │
│  Txt  │ ▸ ROI Manager    ├────────────────────────────────────────────────┤
│  Bsh  │ ▸ Results        │  按需展开底部分析面板（荧光曲线 / 峰值分析）       │
│  Eye  │ ▸ History        │  浮动 / 右侧停靠 Overlay Studio 标注美化面板      │
├───────┴──────────────────┴────────────────────────────────────────────────┤
│ X: 125.4 µm   Y: 81.2 µm   488: 1,240   561: 852              Zoom: 150% │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 核心功能

### 一、Overlay Studio 与全新科研级比例尺系统
统一驱动实时画布浏览、多通道平铺、论文插图导出与视频导出的全套标注美化引擎：
- **三元素独立拆分的比例尺（Bar / Value / Unit）**：线条粗细、端点样式（`Square` / `Round`）、方向（水平 / 垂直）、两端刻度线、字体/字号/字重、单位相对字号（`50–120%` 同基线对齐）、小数位数、字符间距、文字间距（精确计入 `µ` 等字符下伸部，永不重叠），以及描边、阴影和半透明圆角底框均可独立控制。
- **6 种内置结构样式 & 9 套预设**：内置 `Minimal`（默认极简）、`Classic`（经典细刻度）、`Publication`（`Bar Only` 论文仅线条）、`Compact`（紧凑行内）、`Scientific`（`0 — 5 — 10 µm` 刻度尺）与 `High Contrast`（高对比度半透明深色背景），以及 `Lutify Default`、`Presentation` 等 9 套预设；支持保存自定义预设、JSON 预设导入导出（便于实验室共享制图规范）、**设为默认**与 `Ctrl+Z` / `Ctrl+Y` 撤销重做。
- **跨设备一致显示（`Size Mode`）**：支持 `Adaptive`（按子图可见宽度平滑自适应字号、线宽、间距与边距；极小图自动切换紧凑或隐藏文字并保留悬停长度提示）、`Screen`（固定逻辑像素）、`Relative`（按图宽比例）与 `Publication (pt)`（按论文输出磅值）。
- **Auto / Fixed Length 双长度模式**：自动模式下保持舒适视觉长度并按 1-2-5 序列平滑步进；固定长度模式支持 `nm / µm / mm / cm / px`，数值严格关联真实物理标定长度，杜绝错误科研标注。
- **智能颜色系统**：支持 `White`、`Black`、`Auto Contrast`（采样局部背景亮度并内置防闪烁滞回与 `Lock Color` 锁定）、`Channel Color` 与自定义颜色，文字与线条可联动或解耦；**科研图像标注颜色完全独立于 Windows / napari 界面明暗主题**。
- **多子图管理与自由定位**：支持 `All Panels`、`Merge Only`、`Channel Panels Only`、`Selected Panels`、`None` 五种显示范围；提供图形化**九宫格定位器**，也可解锁或按住 `Alt` 直接在画布上拖动比例尺，靠近边缘/中线自动吸附并显示对齐辅助线。
- **三大无干扰设置入口**（完整保留左侧单列竖排工具栏）：
  1. **双击画布比例尺** → 直接打开 `Overlay Studio` 并定位至 `Scale Bar`。
  2. **右键画布比例尺** → 弹出专属快捷菜单（样式、位置、颜色、长度、显隐开关、保存默认、重置、隐藏）。
  3. **顶部齿轮按钮（`⚙`）** → 扩展为 `View & Measurement Settings`（也可通过顶部 `View / Analyze → Overlay Studio…` 唤出）。
- **整套画布视觉升级**：
  - **通道标签（Channel Labels）**：子图左上角默认按通道色显示（`Merge` 白、`488` 绿、`561` 红、`405` 蓝），支持图内/图外排版；**单击**快速进入该单通道视图，**双击**修改显示别名（如 `488 → GFP`）同时完整保留原始通道元数据。
  - **All 模式面板边框**：纯黑画布（`#000000`）+ 1 px 70% 白色直角细边框 + 8 px 视觉间距，支持实时自定义。
  - **悬停像素信息浮窗（Hover Pixel Inspector）**：默认关闭，按住 `Alt` 临时显示（或开启 400 ms 驻留显示）物理/像素坐标及多通道原始强度。
  - **扩展画布叠加元素**：直尺端点样式（刻度/圆点/箭头/工程标注）与 ROI 信息标签、**时间戳（Time Stamp）**、**帧计数（Frame Counter）**、**十字准线（Crosshair）**、**物理/像素网格（Grid）**与**水印（Watermark）**。
  - **沉浸式观察模式（`Ctrl+Shift+F` / `F11`）**：一键隐藏侧边栏、菜单栏与状态栏，仅保留图像与科研标注；鼠标移至画布底缘自动浮出通道切换栏与维度滑条，再次按快捷键无损恢复原布局。

### 二、专业多通道图像显示与文件管理
- **真实灰度直方图（Histogram）**：在每个通道 LUT 曲线下方实时绘制像素强度分布，支持 **Linear / Log** 纵轴切换、**Current Frame / Entire Stack / Selected ROI** 采样范围、**Percentile** 百分位自动拉伸、**Invert**、**Reset** 以及**三色饱和/过曝警告**（蓝色=低于黑点，红色=显示截断，品红色=采集器真实饱和如 12-bit `4095` / 16-bit `65535`）。
- **多文件同步对比（Link Views）**：在文件列表按住 `Ctrl` 多选文件后点击 **Compare**，并排对比不同处理组/突变体图像，支持独立勾选同步 **Zoom**、**Pan**、**LUT**、**Time**、**Z**、**Channels**、**Crosshair** 以及**按真实物理尺寸同步缩放**（兼容不同物镜与像素尺寸）。
- **局部放大镜（Magnifier）**：实时浮动放大窗口，同步展示像素坐标、物理坐标、各通道原始荧光强度与局部均值/标准差，支持固定放大区并一键 **Pin Region for Figure** 作为科研制图局部放大子图导出。
- **图像信息面板（Image Properties）**：右键主文件 → **Properties** 查看自动解析的元数据（尺寸、位深、有效位深、像素尺寸、Z 步长、时间间隔、帧数、通道、物镜、曝光、激光功率、采集日期）并标注来源；缺失参数可手动补全，并支持手动修正通道识别错误（如将误识别为 `405` 的 `488` 通道一键改回）。
- **升级文件层级与 Lutify Design System**：子图层左侧增加 2 px 颜色标识条与低对比度层级连接线、锁定图层显示线性锁图标、未保存文件显示状态圆点、悬停展示完整路径与实时缩略图、导入文件时显示加载进度条；全面统一深色/浅色/跟随系统视觉规范。

### 三、类 Adobe Illustrator 左侧单列竖排工具栏
主窗口最左侧提供独立单列竖排专业工具栏（高度不足时在工具栏内部纵向滚动并保持单列）。单击激活主工具，**长按**、点击右下角展开角标或按 `↓` 键在右侧展开子工具菜单：

| 工具 | 长按展开子工具 |
|---|---|
| **Select** | 单选、多选、框选 |
| **Line** | 直尺测长、沿线平均强度、强度分布曲线、折线测长、**Kymograph 时空图** |
| **Lasso** | 面积、区域平均强度、周长与均值、积分荧光强度 |
| **Rectangle** | 矩形、正方形、指定尺寸矩形 |
| **Ellipse** | 椭圆、圆形、指定半径圆形 |
| **Magic Wand** | 相似强度魔棒、连通区域魔棒 → 自动生成可编辑轮廓与 ROI |
| **Crop** | 单文件裁剪、跨文件批量裁剪（延迟 Dask 切片） |
| **Angle** | 三点角度测量 |
| **Counter** | 手动计数、多分类编号计数 |
| **Text** | 文字标注、箭头标注、自动编号标注 |
| **Brush** | 画笔、橡皮擦、区域填充（Labels 图层） |
| **Eyedropper** | 单像素强度采样、局部 5×5 平均强度采样 |

### 四、完整 ROI Manager 与定量测量系统
- 文件列表下方提供可折叠 **ROI Manager**：支持重命名、分组分类、独立配色、显隐开关、锁定、复制粘贴、跨文件复制、JSON 保存导入，以及 **Shapes / Labels / ROI** 三者无损互转。
- **响应式布尔与形态学运算**：支持 `Union`（合并）、`Intersection`（交集）、`Subtract`（相减，例如 $ROI_{\mathrm{NonCrystal}} = ROI_{\mathrm{Cell}} \setminus ROI_{\mathrm{Crystal}}$）、`XOR`（异或）、`Expand`（外扩）、`Shrink`（内缩）、`Ring`（指定物理宽度 µm 环形区）与 `Invert`（反选）；修改源轮廓时衍生 ROI 自动联动更新。
- **Set Measurements**：内置类 ImageJ 定量参数配置，涵盖几何（面积、周长、长度）、强度（均值、最小、最大、中位数）、统计（SD、方差、CV）、积分总量（Integrated Density）、形态（圆度、实心度、长宽比）、尺寸（Feret 直径、主/次轴）、位置（质心、质心强度中心）及多通道比值/相关系数，支持一键导出 **CSV** 或 **Excel（`.xlsx`）**。

### 五、时间序列分析、峰值动力学、实验事件与 Kymograph
- **双向联动实时荧光曲线（Time Trace）**：选中 ROI 点击 **Plot** 在画布下方展开；播放时时间游标同步移动，点击曲线峰值自动跳至对应帧；优先读取 ND2 / OME 每帧真实采集时间戳，支持**叠加 / 上下分栏**视图与 `Shift` 拖拽框选基线 $F_0$。
- **7 种荧光归一化模式**：`Raw`、`Background Corrected`（$F_{\mathrm{ROI}}(t) - F_{\mathrm{background}}(t)$）、$F/F_0$、$\Delta F/F_0$、$\Delta F$、`Z-score` 与 `Channel Ratio`。
- **自动峰值分析（Peak Analysis）**：基于 `find_peaks` 与 Savitzky-Golay 平滑自动识别振荡峰，并支持鼠标点击手动增删校正；计算峰值数、振幅、频率、周期、上升时间（10–90%）、下降时间（90–10%）、半峰宽（FWHM）、曲线下面积（AUC）、峰间间隔（IPI），以及多 ROI 之间的**相位差（Phase Difference）**与**时间延迟（Time Lag）**。
- **实验事件标记**：在时间轴右键添加换液、加药等事件（如 `Buffer Exchange`、`ATP`），自定义名称、颜色、起止时段与备注。
- **Kymograph 时空图**：沿直线或折线生成距离-时间荧光图，并支持绘制倾斜线段直接计算信号传播速度。

### 六、无损图像处理模块（`Process` 菜单）
全部处理工具遵循统一交互（`Source`、`µm / px` 物理或像素单位、`Current Frame / Entire Stack / Selected ROI`、`Live Preview`、`Create New Layer`），**默认完整保留原始数据**并生成带处理历史的子图层（右键子图层 → **Processing History…** 查看参数或修改重跑）：
- **背景扣除**：Rolling Ball 背景扣除、指定 ROI 背景扣除
- **滤波与增强**：Gaussian Blur、Median Filter、Unsharp Mask、热像素去除、CLAHE 局部对比度增强
- **投影与几何变换**：Max / Mean / Min / Median / SD / Sum 强度投影；旋转、翻转、缩放、裁剪
- **运算与校正**：图像加减乘除与通道比值、时间序列漂移校正、多通道空间配准、光漂白校正（指数/比值/直方图）、平场照明校正、Richardson–Lucy 去卷积

### 七、三阶段自动分割与目标定量
1. **传统阈值与分水岭**：支持 `Manual`、`Otsu`、`Triangle`、`Li`、`Yen`、`Local Gaussian`、`Local Sauvola`，实时在原图叠加半透明红色遮罩，支持面积过滤、孔洞填充与粘连目标分水岭分离。
2. **Analyze Particles**：自动对独立目标编号并测量所有通道强度与形态学参数，支持条件筛选及点击表格行自动定位到画布对应目标。
3. **可扩展模型分割接口**：按需惰性加载 **Cellpose**、**StarDist**、**SAM** 及自定义 **PyTorch（`.pt`）/ ONNX（`.onnx`）** 模型，并提供 `register_segmentation_backend()` 接入实验室私有分割模型。

### 八、多通道共定位分析（`Analyze` 菜单）
- 计算 Pearson 相关系数 $r$、Spearman 相关系数 $\rho$、Manders $M_1 / M_2$ 与 Costes 自动阈值。
- 提供双通道二维密度散点图（线性/对数）、共定位遮罩图层、指定 ROI 内及随时间变化的共定位曲线，并支持**散点图框选 ↔ 原图像素高亮双向联动**。

### 九、科研制图与同步视频导出（`Export` 菜单）
- **论文级多通道排版与原始像素（1:1）拼图导出（`Match Viewer`）**：同时提供 **`Original (1:1)` 原始像素排版**（PNG 与 TIFF 共用同一 RGB 画布并支持一次同时输出，按原图像素精确设置分隔线与外边距）与 **`Publication Layout` 论文排版**（**PDF / SVG** 原始分辨率栅格图配合 Adobe Illustrator 可直接编辑的矢量文字、比例尺与轮廓）。支持拖动与上下排序、独立的 **`Show Panel` 与 `In Merge`** 勾选、逐面板自定义左上角标注文字/颜色/位置/字号、无损通道伪彩与导出专属亮度/直方图/截断比例调节、各向异性 X/Y 比例尺与 Merge 几何一致性校验、可跨文件复用并自动重算标定的**拼图预设**（通用 `Channel 1/2` 确认映射），以及底部通道栏 **`Export Montage`** 一键导出按钮。
- **原始校准 OME-TIFF 导出**：逐平面流式写入，完整保留多维轴与物理标定信息，默认不叠加任何画布标注，保证定量数据纯净。
- **高速像素级时间序列视频导出（`MP4` / `MKV` / `GIF`）**：默认 **`Original (1:1)`** 原始像素输出（零隐式缩放），内置预计算 LUT、ND2 持久化联合读取、离屏 `QPainter` 静态标注缓存及有界后台流水线，支持 `Auto` **NVIDIA NVENC** 硬件加速并自动回退至 **CPU（`libx264`）**。提供 **`High Quality`**、**`Fast Preview (50%)`**、**`Publication 4:4:4`**（清晰保留红绿微细结构）、**`Lossless RGB (FFV1 MKV)`** 无损预设，支持 **`Full Image` / `Current View` / `Selected Region`** 区域导出、`Fit` / `100%` / `200%` 实时预览、**`Test Export`** 真实编码前后同位对照（含 PSNR / SSIM）、**`Full` / `Progressive`** 同步荧光曲线与实验事件标记，以及**多文件批量视频导出**。

### 十、项目持久化（`.lutify`）与崩溃恢复（`Project` 菜单）
- 轻量级 `.lutify` 项目清单默认引用原始大体积 `.nd2` / `.tif` 文件，将 Labels 和处理后衍生子图层内容去重压缩存于 `.lutify.assets/`。
- 完整保存文件引用、通道修正、LUT 参数、视图位置、标注、ROI、实验事件、操作历史、局部放大图、备注及全部 **`overlay_config`**。
- 内置定时原子自动保存、崩溃会话恢复、最近项目列表、未保存提醒、历史版本快照、源文件路径重定位以及项目打包迁移（`.zip`）。

### 十一、操作历史与断点续传批处理工作流
- 可折叠 **History** 面板支持一键 **Save as Workflow…**，通过可视化 **Workflow Editor** 开关、修改或重排步骤，使用内置 SQLite 检查点的 **Batch Runner** 批量处理整文件夹图像，支持进度条、暂停/继续、取消、失败日志、断点续跑及汇总 CSV/XLSX 导出。

---

## 常用快捷键与快捷交互

| 操作 | 触发方式 |
|---|---|
| 打开 Overlay Studio（比例尺设置） | **双击**画布比例尺，或菜单 `View → Overlay Studio…` |
| 比例尺快捷右键菜单 | **右键点击**画布比例尺 |
| 自由拖动比例尺（带边缘吸附） | 取消锁定，或按住 **`Alt` + 拖动**比例尺 |
| 单通道切换 / 修改通道显示别名 | **单击** / **双击**子图左上角通道名称 |
| 临时查看像素信息浮窗 | 鼠标悬停图像时按住 **`Alt`** |
| 切换沉浸式观察模式 | **`Ctrl + Shift + F`** 或 **`F11`** |
| Overlay Studio 撤销 / 重做 | **`Ctrl + Z`** / **`Ctrl + Y`** |
| 滑条参数恢复默认值 | **双击** Overlay Studio 中的滑条 |
| 展开工具栏子工具菜单 | **长按**工具按钮、点击右下角小三角或按 **`↓`** |

---

## 安装指南

支持 **Python 3.11+** 与 **napari 0.9.2**（完整兼容 **PySide6** 与 **PyQt5**）。

### 直接从 GitHub 安装

```bash
python -m pip install "napari[pyside6]==0.9.2"
python -m pip install git+https://github.com/Threon1007-SU/Napari-Lutify.git
```

### 从本地源码克隆安装（推荐开发使用）

```bash
git clone https://github.com/Threon1007-SU/Napari-Lutify.git
cd Napari-Lutify
python -m pip install -e .
```

### 按需安装可选扩展（MP4 视频 / 深度学习模型分割）

```bash
# MP4 视频编码支持 (FFmpeg)
python -m pip install ".[video]"

# 按需安装分割模型后端
python -m pip install ".[cellpose]"
python -m pip install ".[stardist]"
python -m pip install ".[onnx]"
```

---

## 快速开始

1. **在 napari 中启用**：打开 `napari`，点击顶部菜单 **`Plugins → napari-lutify`**。
2. **命令行直接打开实验文件**：
   ```bash
   python -m napari_lutify path/to/Experiment_01.nd2 path/to/Experiment_02.ome.tif
   ```
3. **体验内置多通道示例数据**：
   ```bash
   python -m napari_lutify --demo
   ```

---

## 开发与测试

```bash
# 校验 npe2 插件清单
python -m npe2 validate napari_lutify

# 运行全部 89 项自动化测试（回归、工作站功能、Overlay Studio 及全面审查复测）
python -m unittest discover -s tests -v
```

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
