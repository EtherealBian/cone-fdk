# ConeFDK · 从胸部锥束投影到三维体积

在 **NVIDIA DGX Spark（GB10）** 上，用 C++/CUDA 实现 [Feldkamp–Davis–Kress（FDK）重建](https://doi.org/10.1364/JOSAA.1.000612)：将一例 POPI 扫描的 644 幅胸部实测投影合为一个静态体积。原生重建只依赖 CUDA Runtime 和 cuFFT；RTK 只用于独立验证。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/popi-reconstruction-plate.png">
  <img src="assets/popi-reconstruction-plate.gif" width="1080" alt="左：POPI 胸部实测投影重建的局部肺区随视角旋转；右：锥束采集几何，以及 CUDA 线程沿 Y 轴更新 16 个体素的示意。下方是从透射强度到反投影的处理顺序。">
</picture>

左侧是同一静态重建体积的不同视角，颜色与透明度用于显示；右侧是[采集与反投影原理图（矢量版）](assets/cone-beam.svg)。

## CUDA 怎样完成重建？

- **滤波：一批最多 16 幅投影。** 对探测器像素施加锥束权重，每行从 512 点补零到 1,024 点，用同一个 cuFFT plan 做正变换、乘离散 Ram-Lak 频响、再逆变换。最后一批只有 4 幅有效投影。
- **反投影：一个线程更新 16 个体素。** 对固定的 X、Z，同一视角下沿 Y 的体素具有相同的放大率和探测器横坐标 `u`。线程只算一次这两个量，再逐体素求 `v`、做双线性插值，在线程内累加。相邻线程沿 X 写回连续内存。见[反投影 kernel](src/backproject.cu) 和[滤波实现](src/filter.cu)。

## DGX Spark 实测

| 输入（幅 × 高 × 宽） | 输出（等距体素） | GPU / CUDA | 反投影 GPU | CLI 端到端 | 相对 RTK 的全体积 L2 误差 |
|---|---|---|---:|---:|---:|
| 644 × 512 × 512 | 256³ · 1.25 mm | GB10 / 13.0.88 | 46.45 ms | 979.38 ms | 0.01761% |

Release 构建，预热 1 次、正式运行 5 次，两项耗时分别取中位数。**反投影**是 41 批 kernel 的 CUDA event 耗时之和，不含滤波；**端到端**从 CLI 启动到写完体积并退出，含初始化、文件读写与传输，不含下载、格式转换或参考重建。重复读写使用系统页缓存。

## 在 Spark 上复现

从仓库根目录执行以下命令。需要 CMake ≥ 3.24、C++17、CUDA Toolkit 和 Python ≥ 3.11。原始投影、帧表与完整体积保存在仓库外的 `CASE` 目录。

<details>
<summary>首次运行：下载这一例的投影、逐帧记录和扫描几何</summary>

```bash
set -eu
umask 077
export CASE="${CASE:-$HOME/cone-fdk-popi-case}"
mkdir -p "$CASE"
api=https://data.kitware.com/api/v1/item
for pair in projections.tgz:5be99af88d777f2179a2e144 FRAME.DBF:5be99a068d777f2179a2cf4f geometry.xml:5be99a078d777f2179a2cf5b; do
  file="$CASE/${pair%:*}"
  if [ ! -f "$file" ]; then
    curl -fsSL "$api/${pair#*:}/download" -o "$file.part"
    mv "$file.part" "$file"
  fi
done
```

</details>

```bash
set -eu
umask 077
export PATH=/usr/local/cuda/bin:$PATH
export CASE="${CASE:-$HOME/cone-fdk-popi-case}"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --parallel
python3 -m venv build/venv
build/venv/bin/python -m pip install --no-cache-dir numpy==2.5.5 itk-rtk==2.7.0.post1
build/venv/bin/python tools/prepare.py "$CASE"
build/venv/bin/python tools/verify.py ./build/cone-fdk "$CASE"
```

最后一条命令打印五次原始计时，并与读取原始 `geometry.xml` 的 **RTK CPU FDK** 比较。已准备好投影、只想生成体积时，运行 `./build/cone-fdk "$CASE/views.geom" "$CASE/views.f32" "$CASE/volume.f32"`。输出是小端 FP32，按 `[z,y,x]` 排列；Y 为转轴，首体素中心为 (−159.375, −159.375, −159.375) mm。

## 数据、验证与限制

**扫描与校正。** [RTK 官方 POPI 投影示例](https://docs.openrtk.org/en/latest/applications/rtkfourdconjugategradient/README.html)提供 Elekta HIS 透射强度、帧表和逐幅几何。[准备脚本](tools/prepare.py)核对三份文件的 SHA-256 和帧序，按 [RTK 的 Elekta 转换](https://github.com/RTKConsortium/RTK/blob/v2.7.0/include/rtkElektaSynergyRawLookupTableImageFilter.hxx)处理反码和保留码，以 65,536 为空气参考取一次负对数。探测器间距 0.8 mm，源到等中心 / 探测器分别为 1,000 / 1,536 mm；保留每幅的角度和双轴偏移，按相邻角距加权。

**怎样判定算对。** [独立验证](tools/verify.py)对齐线积分、几何、权重、未加窗 Ram-Lak 滤波、体素网格和尺度。在整个 320 mm 立方视野上计算 `‖CUDA − RTK‖₂ / ‖RTK‖₂`，不裁剪、不配准、不拟合强度。事先设定的阈值为 **0.1%**，给 FP32 滤波、插值及跨视角累加留出余量；三个轴的非中心切片还须排除反向、镜像和转置。

**适用范围。** 结果仅代表这一次静态重建。呼吸运动和探测器截断可能引入伪影；输出未经 HU 标定，不用于临床诊断。仓库仅展示局部肺区体渲染，不分发原始投影、患者帧表或完整重建体积。

数据由法国里昂 Léon Bérard Cancer Center 和 CREATIS Laboratory 提供。[使用与引用说明](https://github.com/open-vv/popi-model/blob/master/popi-model.md)：J. Vandemeulebroucke、D. Sarrut、P. Clarysse，*The POPI-model, a point-validated pixel-based breathing thorax model*，ICCR 2007。
