# 产品化决策与落地范围（PRODUCT.md）

> 本文回答两件事：**这个项目应该做成什么产品形态**，以及**当前代码离那个形态还差什么**。
> 技术规格以 `SPEC.md` 为准；本文只谈产品与落地，不覆盖规格。
> 状态标记：✅ 已实现 / 🟡 部分实现 / ⬜ 未实现；运行事实以 `README.md` 与 `python -m app.cli doctor` 为准。

---

## 1. 先认清：这个项目真正的差异化在哪

市面上「虚拟试衣」已经很多，但它们全部解决**静态一张图**的问题：给定人物照片 + 衣服图，生成一张穿好的照片。
这是扩散模型（VTON）的赛道，成熟、拥挤、且与本项目**正面竞争必输**（我们的渲染不是照片级）。

本项目唯一别人没有的东西是：**布料是可交互的物理对象，不是一张贴图。**

| 能力 | 纯 VTON 方案 | 本项目 |
|---|---|---|
| 静态换装效果图 | 照片级 | 平面着色网格（弱） |
| 拉动衣服看垂坠 | ❌ 不可能 | ✅ 实时 |
| 不同面料的软硬/回弹差异 | ❌ 不可能 | ✅ 可参数化、可辨识 |
| 任意视角连续观看 | ❌ 需重生成 | ✅ 3D 资产可转 |
| 单图 → 可仿真资产 | ❌ 不输出几何 | ✅ 输出网格+缝纫+材料先验 |

**结论：不要做「试衣间」，要做「面料与版型的可交互预览」。**
前者是消费级流量生意（拼不过大厂），后者是**供应链侧的专业工具**——买家/设计师需要判断「这块布做成这件版型会不会塌、垂、硬」。

---

## 2. 产品形态决策

### 候选形态对比

| 形态 | 分发成本 | 能力上限 | 适配本项目 | 判断 |
|---|---|---|---|---|
| **Web（浏览器）** | 最低，发链接即可 | 受 WebGL/WebRTC 限制，但本项目的重活在后端 | ★★★★★ 后端已有 Python 循环，前端只要 `<iframe>` | **首选** |
| 微信小程序 | 低，但需备案与类目审核；包体 2MB 限制 | 需把渲染搬进 WebView/自绘 | ★★★ 适合做「分享/引流」层 | **二期** |
| 原生 App（iOS/Android） | 最高，商店审核、双端开发 | 最高 | ★★ 会重复实现同一套后端能力 | 不做 |
| 桌面客户端（Win/mac） | 中，Electron/Tauri 可复用 Web | 高（可吃本地 GPU） | ★★★ 适合专业设计师 | **三期（专业版）** |
| 纯 API / SDK | 最低（面向开发者） | — | ★★★★ 电商/设计软件集成 | **并行做** |

### 决策

1. **主形态：Web 应用（SaaS）+ 可嵌入 Widget。** 当前交付是共享单会话的私有预览。对外嵌入需要另行交付用户身份和租户隔离。 [部署说明](docker/DEPLOYMENT.md)
   - 理由：所有重计算都在服务端（Python + Warp），浏览器只做视频流与状态展示；一套代码即可覆盖 PC / 手机浏览器 / 商户详情页嵌入。
   - 已落地：`python -m app.serve` 提供 MJPEG 实时流 + 状态 API + 换衣上传，见 `app/serve.py`。
2. **分发形态：微信小程序只做「体验/分享」薄壳**，用 `<web-view>` 指向 Web 版，不重复实现渲染。
3. **B2B 形态：Embeddable Widget + REST API**，电商详情页嵌一个「看面料垂感」按钮，按调用计费。
4. **专业版：Tauri 桌面端**，面向面料商/版师，可离线跑本地 GPU 模型。

### 为什么不选「试衣 App」

- 用户获取成本高（买量），而我们无法在「照片好看」这个指标上赢；
- 物理交互的价值在**决策场景**（这块布行不行），不在**娱乐场景**；
- 决策场景的付费方是商家/设计师，ARPU 高、留存稳。

---

## 3. 目标用户与场景（按优先级）

| 优先级 | 用户 | 场景 | 付费意愿 | 本项目对应的价值 |
|---|---|---|---|---|
| P0 | 面料/辅料供应商 | 客户问「这块布做衬衫会不会太硬」→ 发一个可拖动链接 | 高（替代寄样） | 材料参数 + 垂坠/回弹可交互 |
| P1 | 服装电商（中小） | 详情页嵌「拖动看垂感」组件，降低退货 | 中高 | Widget + 关键帧合成 |
| P2 | 独立设计师 / 版师 | 版型改完先看动态效果 | 中（订阅） | 桌面版 + 本地资产库 |
| P3 | 定制店 | 客户选面料时现场演示 | 中 | 门店 Web 大屏 |
| — | C 端消费者 | 自拍试穿 | 低 | 不做（VTON 赛道） |

---

## 4. MVP 范围（当前代码已能覆盖的部分）

已落地可演示：

- 单张衣服图 → 封闭双面壳体资产（G1 IoU 门禁、置信度、来源标注）
- 实时布料：抓/拉/提/滑/松手回弹，能量单调衰减，非穿透
- UV 贴图：柱面展开 + 逐面采样，**花纹/条纹能保留**
- 取景门禁：OK / PARTIAL / GUIDE / REJECT + 中文引导
- 材料状态机 + 三闸门（校准中/已校准/降级）
- Web 壳：实时流、状态面板、换衣上传、能力自检 `doctor`

MVP 明确不做：

- 照片级换装（交给 VTON 关键帧，异步、非实时）
- 任意视角环绕（离线 3D 资产渲染）
- 多人 / 复杂遮挡

---

## 5. 落地路线图与验收

| 阶段 | 内容 | 验收标准 | 状态 |
|---|---|---|---|
| **M0 可演示** | Web 壳 + 引擎栈 + UV 贴图 | `make serve` 打开即可看到带花纹的布料被人形拖动 | ✅ 已完成 |
| **M1 可交付** | 换衣上传、能力自检、错误提示 | 上传任意平铺图不崩；不支持的图明确报错 | ✅ 已完成 |
| **M2 真实几何** | 版型冷启动：measurements → panels → seams（躯干+双袖） | 袖子/缝合线来自版型而非单筒 | 🟡 **内置版型引擎已落地**；上游 GarmentCode 库未引入（非 PyPI，且未审计的第三方树不入仓），数据源接口已留 |
| **M3 真实人体** | MediaPipe（Python 3.12）+ SMPL-X 体表碰撞 | 衣服贴体表而非椭球 | ⛔ 需 3.12 环境 + SMPL-X 注册 |
| **M4 照片级** | FASHN / 本地 VTON 异步关键帧 | 稳定姿态下出照片级帧 | ⛔ 需 API key 或本地权重 |
| **M5 商业化** | 多租户、资产库、计费、埋点 | 单商户可自助上传并嵌入 | 未开始 |

---

## 6. 当前能力矩阵（诚实版）

| 层 | 可用 | 需额外条件 |
|---|---|---|
| 物理 numpy | ✅ 开箱 | — |
| 物理 Warp | ✅ 本机验证 | `pip install -e ".[engine]"` |
| 渲染 OpenCV | ✅ 本机验证 | 同上 |
| 几何 silhouette | ✅ 开箱 | — |
| 几何 pattern（版型/缝合） | ✅ 开箱 | 纯 numpy，无需权重 |
| 几何 SewFormer 等 | ❌ | 权重 + Maya/Blender 管线，未接 |
| 人体 MediaPipe | ❌ | Python 3.10–3.12 + `.[perception]` |
| 人体 SMPL-X | ❌ | 官网注册 + 模型文件 |
| VTON FASHN | ❌ | API key + `mode: real` + 联网 |
| VTON 本地 | ❌ | NC 许可权重，不可商用 |
| 材料辨识 | ✅ FD 通路 | Warp AD 需 `.[engine]` |

一条命令查看当前机器上的真实状态：

```bash
python -m app.cli doctor
# 或浏览器打开 http://127.0.0.1:8000/api/doctor
```

### 6.1 外部引擎评估（技术雷达，2026-11）

下表性能数字均为**截至 2026-11-24 的本机快照，本轮未重跑**（RTX 5060 Laptop 8GB）。Warp 步进与端到端 A/B 口径见 [README](README.md#local-benchmark-snapshot)。复现命令如下。

```sh
python scripts/bench_engines.py --out var/eval/bench.json
python scripts/bench_e2e.py --frames 300 --repeats 3
```

<a id="newton-reproduction"></a>

Newton 历史记录使用版型网格、每面板塌缩、2 次迭代、DAT 软接触、预热后计 20 步。以下命令直接测量同类网格的求解器步进，输出平均毫秒数与末步穿透计数。历史脚本和原始运行日志不可查，无法核对当时的预热细节。

```bash
PYTHONPATH=src python - <<'PY'
from statistics import mean
from app.main import load_garment_image
from tryon.config import load_config
from tryon.factory import build
from tryon.physics.newton_solver import NewtonVBDSolver

for resolution in ([12, 9], [28, 20]):
    cfg = load_config("mock")
    cfg.set("asset.geometry", "pattern")
    cfg.set("asset.mesh_resolution", resolution)
    cfg.set("physics.solver", "newton_vbd")
    components = build(cfg)
    solver = components["PhysicsSolver"]
    assert isinstance(solver, NewtonVBDSolver), components["_fallbacks"]
    image = load_garment_image("assets/samples/garment.png", cfg)
    asset = components["AssetBuilder"].build(image, timeout_s=120.0)
    state = solver.initial_state(asset)
    samples = []
    for _ in range(40):  # 20 步预热，20 步计时
        state = solver.step(state, asset, [], float(cfg.require("physics.dt")))
        samples.append(solver.last_step_ms)
    print(resolution, asset.rest_mesh.n_vertices, mean(samples[20:]), solver.last_penetration_count)
PY
```

| 方案 | 结论 | 用途 / 条件 |
|---|---|---|
| Warp XPBD（当前） | **采用** | 实时主链路；5936 顶点 5.27 ms/步，测试穿透 0 |
| OGC / Planar-DAT（无穿透截断） | **部分采用** | DAT 已作为 Newton VBD 的 `rigid_soft_enable_dat` 启用；OGC 接触模型本身未接入，核心 XPBD 接触路径未改 |
| Newton VBD（`pip install newton`，Apache-2.0） | **可选后端（实验）** | `physics.solver: newton_vbd` + `.[newton]`（Python >=3.11）；544 顶点约 4.9 ms/步、[28,20] 约 4.8 ms/步；软接触仍有少量穿透，默认仍用 XPBD |
| pyuipc / libuipc（Stiff-GIPC） | **仅离线** | IPC 非穿透 ground truth；CUDA/C++，不进实时循环 |
| MuJoCo 4.0 / Genesis World 1.0 | **不采用** | 机器人/通用仿真抽象，不是服装管线；仅作参考 |

截至本版本，Warp 与 Newton VBD 已接入（后者为可选、实验性）；pyuipc 与 MuJoCo/Genesis 未安装。`doctor` 只负责如实报告本机可用性，不会自动安装。

---

## 7. 商业模式

| 形态 | 计费 | 依据 |
|---|---|---|
| Widget 嵌入 | 按展示时长 / 调用量 | 对标 Shopify 插件定价 |
| SaaS 订阅 | 月费，按资产数/并发分档 | 面料商 3–5 席 |
| 桌面专业版 | 买断 + 年维护 | 版师个人 |
| 私有化部署 | 项目制 | 大型服装集团 |

成本结构（决定定价下限）：GPU 推理不是主要成本，**资产冷启动**（几何重建/材料先验）才是；Warp 在 5936 顶点时记录了 190 步/s（截至 2026-11-24 的本机快照，本轮未重跑，复现命令见 §6.1）。单卡多会话容量待独立压测。

---

## 8. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 单图信息不足（背面/内侧/材料） | 用户期望落差 | HUD 明确标注「AI 补全」「未校准」；不承诺照片级 |
| 几何冷启动依赖外部模型 | 交付周期 | 先用 silhouette 版型顶着，M2 再替换 |
| 素材版权/肖像 | 法务 | 不上传用户人像到第三方除非显式开启 FASHN；NC 权重一律拦截 |
| 与 VTON 产品被混为一谈 | 定位模糊 | 对外只说「面料垂感预览」，不做「试衣」营销词 |

---

## 9. 一句话总结

**做成「面料与版型的实时可交互预览」Web 服务，而不是又一个试衣 App。**
当前代码已经能演示这条价值链的核心：上传一件衣服 → 立刻拿到一个可抓、可拉、带真实花纹、物理正确的布料对象。
剩下的 M2–M4 是把「筒」变成「真版型」、把「卡通人」变成「真人」、把「着色」变成「照片」——都是可独立外包/采购的模块，不影响 MVP 交付。
