# GSView

浏览 3D Gaussian Splatting 模型（标准 3DGS PLY）的网页查看器。服务端用 Python 读取 PLY 并打包，浏览器端用 WebGL2 渲染。

## 显示模式
- **1 点云**：只画高斯中心点，使用深度测试。
- **2 椭球**：每个高斯画成 2σ 实心椭圆，带球面明暗和深色描边，用来看高斯的形状和朝向。可以设置不透明度下限，过滤掉低不透明度的高斯。
- **3 渲染**：标准 3DGS splatting，高斯按深度从近到远排序后做 alpha 混合。

## 操作
- `W/S` 前进/后退，`A/D` 左移/右移，`Q/E` 下降/上升，按住 `Shift` 加速
- `J/L` 左转/右转，`I/K` 抬头/低头；也可以按住鼠标拖动转向
- `1/2/3` 切换显示模式，`R` 重置视角，`H` 隐藏或显示控制面板
- 在面板里可以调整：高斯尺度、点大小、移动速度、视场角、世界上方向（停车场数据用 +Z，COLMAP 坐标系用 -Y）

## 运行
在服务器1 宿主机上运行。需要 Python 3.9 或更高版本，以及 numpy；不需要 GPU：

```bash
/usr/local/bin/python3 /home/lizongcheng/3dGS/code/GSView/server.py \
    --roots /home/lizongcheng/3dGS/output /home/lizongcheng/3dGS/data/parking --port 8890
```

在 Mac 上经服务器3 跳板转发端口，然后用浏览器打开 http://localhost:8890 ：

```bash
ssh -N -L 8890:localhost:8890 -J byd_parking_deploy@172.21.41.21:8022 -p 8022 lizongcheng@172.21.41.185
```

页面只列出 `--roots` 下的 3DGS 模型。判断方法是读 PLY 文件头，看是否带 `f_dc_*`、`opacity`、`scale_*`、`rot_*` 这些属性；LiDAR 点云、mesh、平面锚点等 PLY 不会出现在列表里。

- 列表按训练 run 分组，组名是 run 相对于 root 的路径。
- 每一项显示训练步数、高斯数、SH 阶数和文件大小；鼠标悬停可以看到完整路径，选中后完整路径显示在列表下方。
- 默认勾选"每个训练只显示最后一步"。取消勾选后，可以看到中间保存的 checkpoint。
- 选中一项后点"加载"或者双击它，就会按"最多高斯"（默认 200 万）加载。

### 读取 Mac / 本机上的 PLY
面板里的"本地文件"可以选本机（打开网页的那台电脑，比如 Mac）上的 3DGS PLY，也可以直接把 `.ply` 拖进窗口。文件在浏览器里分块解析，不上传到服务器，过滤和抽样规则与服务端相同（"最多高斯"、"采样"、"最小不透明度"同样生效）。

- 经端口转发打开服务器1 上的 GSView 时，可以直接用这个功能看 Mac 上的文件。
- 只在 Mac 上看、不连服务器时，在 Mac 上起一个静态服务即可（不需要 numpy），然后打开 http://localhost:8891 ：

  ```bash
  python3 -m http.server 8891 --directory /Users/zongcheng/project/3dGS/GSView/static
  ```

  这种方式下没有服务器列表，页面会提示 `/api/list` 不可用，用"本地文件"加载即可。页面不能双击 `index.html` 直接打开，ES module 和 Web Worker 需要 `http://`。

## 说明和限制
- 颜色用 SH0（DC）加 SH1（一阶球谐，随视角变化，按世界坐标系视线方向求值，与 gsplat 训练一致）；二阶及以上忽略。
- 本地和服务端都支持抽样：`importance` 按“不透明度 × 最大尺度”保留最显著的高斯，`random` 随机抽取。“最多高斯”为 0 时不抽样。按 WebGL 纹理尺寸预检，实际能加载的数量还取决于可用内存和显存。
- 本地和新服务端（`color=float`）保留 SH1 模型的浮点基础色，与一阶项相加后再截断。旧服务端返回的基础色已截断，兼容读取但不能恢复丢失的颜色。
- 服务端只读取 `--roots` 目录内的 `.ply` 文件，其他路径返回 403。
- 浏览器需要支持 WebGL2。按纹理和索引布局计算，每个高斯占 48+4 字节，带 SH1 时占 96+4 字节，不含行尾填充、帧缓冲与驱动开销。

## 文件
- `server.py`：HTTP 服务。提供 `/api/list` 和 `/api/splat` 接口，以及 `static/` 下的静态页面。
- `static/index.html`、`static/style.css`：页面和样式。
- `static/main.js`：WebGL2 渲染（三种显示模式）、相机和键盘控制、加载调度与分块上传。
- `static/ply-worker.js`：后台解析、过滤和打包本机 PLY；切换文件时终止旧任务。
- `static/sort-worker.js`：在 Web Worker 里按深度做 16 位计数排序。
