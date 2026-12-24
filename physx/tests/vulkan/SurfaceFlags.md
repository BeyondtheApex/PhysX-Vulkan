# FEM 表面标志与运行中材质更新

对应上游 PhysX 5.9.1 固定提交 `4f5f47733d72bc0966af6b1e469eb76acbae7d69`。以下结论限于 `PxDeformableSurface`。刚体和体积的运动学目标各有独立接口。

## 声明和执行路径

- `include/PxDeformableBodyFlag.h` 声明 `eKINEMATIC` 和 `eENABLE_SPECULATIVE_CCD`。`include/PxDeformableSurfaceFlag.h` 声明 `eUSE_ANISOTROPIC_MODEL` 和 `eENABLE_FLATTENING`。
- `source/gpusimulationcontroller/src/PxgFEMClothCore.cpp` 的 `updateUserData` 把这些位复制到布料对象。固定版布料求解器没有运动学目标分支，也没有独立的各向异性材料分支。Vulkan 保留读写位和原来的运动。这里不宣称实现了按方向设置刚度或新增布料目标缓冲区。
- `PxgSimulationController.cpp` 在初次建立三角对时传入展平标志。`PxgFEMCloth.cpp` 的 `computeTrianglePairConfiguration` 烘焙弯曲角度、柔度和弯曲阻尼，顶点摩擦系数由 `initialMaterialData` 计算。运行中修改这些输入的 getter 会反映新值，初始三角对和顶点摩擦系数仍然保留。移除、重插表面会重新建立初始状态。
- `CUDA/FEMClothUtil.cuh` 的膜能求解逐步读取杨氏模量、泊松比和厚度，`CUDA/FEMCloth.cu` 读取弹性阻尼。厚度改变只更新膜厚度，已经烘焙的弯曲柔度保持原值。`CUDA/deformableUtils.cuh` 的 `readCloth` 区分顶点摩擦和实时三角形材质摩擦。
- Vulkan 在创建模型时保存每个三角形的材质编号及膜求解顺序，每个三角形额外占用 4 字节主机内存。更新现有材质只改写常量区域，保留 TGS 位移历史、自适应碰撞对和包围盒。

## 原版对照

`SurfaceFlagClient.cpp` 用 `TEST_CUDA` 编译生成独占新文件，Vulkan 版本使用相同场景并接受 `--device N`。两种求解器都覆盖单表面和双表面。每个表面是含两种材质的 3×3 折叠网格，初始状态有速度和形变。各运行 8 帧，比较全部 3 个顶点字段、世界包围盒、唤醒计数与休眠状态。64 个场景共 89088 个 FP32 值，参考文件 356352 字节，绝对误差上限 1e-5。

| 用例 | 输入 | 对相应无修改对照的原版观察 |
| --- | --- | --- |
| 0–7 | 第 0、1、2 位分别选择运动学、各向异性、推测 CCD，帧 4 清除、帧 6 恢复 | 三者所有组合均正常运动，轨迹相同 |
| 8、9、14 | 帧 3 修改弯曲刚度、弯曲阻尼或展平标志 | 读回新值，轨迹相同 |
| 10–13 | 帧 3 修改厚度、杨氏模量、泊松比或弹性阻尼 | 轨迹改变 |
| 15 | 帧 3 修改阻尼、限速、去穿透速度、休眠与稳定属性 | 轨迹改变 |

### 双表面原版对照的释放顺序

在连续建立并释放两个表面、每个表面各有两种材料的实验中，逆创建顺序销毁演员时，相邻重复的 CUDA 场景会交替产生不同轨迹。完全移除所有标志和参数修改后仍可重复，PGS 最大差为 0.0271816254，TGS 为 0.027266413。这个现象与标志无关，尚未定位上游内部根因。复核时在独立副本里交换 `World` 析构中的两个演员释放顺序，将 `flags` 固定为零并停用帧 3 的 `edit`，即可观察相邻无修改场景的差异。正式测试按创建顺序释放演员，所有 64 个场景均进行数值核对。
