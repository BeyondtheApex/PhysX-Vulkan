# 布料和刚体的过滤生命周期

## 公开语义

PxFiltering.h 的 eKILL 让当前宽相重叠在分离或显式 resetFiltering 前保持无效。eSUPPRESS 允许过滤数据变化后重新评估。

固定上游 4f5f4773 的 ScFiltering.cpp 在 filterRbCollisionPairAllTests 后丢弃 eKILL，给 eSUPPRESS 留下交互标记。NpShape::setSimulationFilterData 只通过 ScShapeSimBase::onFilterDataChange 标记已有交互。NpScene::resetFiltering 经 onResetFiltering 重新插入宽相，还会唤醒普通动态刚体。这几种调用不能互换。

旧 Vulkan 在未注册 PxSimulationFilterCallback 时直接对每个刚体形状重跑着色器。布料和静态刚体单独共存时还跳过了宽相登记。这样的帧无法区分已经被 eKILL 移除和重新进入重叠的形状。修改后所有刚体形状沿用场景完成过滤后的交互及配对标志。接触检测、约束和双向冲量仍在 GPU 执行。仅一个布料、完全没有刚体或其他交互对象时仍可跳过宽相。

## 复核方法

用与 Run-Windows.ps1 的 FemSleep.cpp 相同的选项，并增加 /DTEST_FEM_FILTER_LIFETIME。CUDA 只链接未改动的正式库，使用全新文件记录。Vulkan 只读比较全部字段，阈值为绝对误差 1e-5，退出码 2 表示仍有超差。额外用 Python 检查首次运动时点、反作用方向和回调次数。

~~~powershell
& "$stock/fem_filter_lifetime.exe" "$out/fem-filter-lifetime-v1.ref"
& "$vk/fem_filter_lifetime.exe" "$out/fem-filter-lifetime-v1.ref"
python -B "$tests/FemSleep.py" "$out/fem-filter-lifetime-v1.ref" --suite lifetime
~~~

模式 0 至 7 的低三位依次表示 TGS、使用过滤回调、静态球体。其余为 PGS、仅过滤着色器、普通动态球体。每个模式按下表顺序运行 8 个场景。每场景 16 帧，每帧 1/128 秒。初始三角形在 Z=0，球心在 (1/4,1/4,-15/64)，半径 1/4。无重力，初速度为零。除首次插入即接触的用例外，布料在第 7 帧前已休眠。帧号从 0 开始。

|用例|第 7 帧|后续操作|首次接触帧|
|---|---|---|---|
|Kill|清除 eKILL 数据并唤醒|无|无|
|Suppress|清除 eSUPPRESS 数据并唤醒|无|7|
|Reset|同 Kill|第 11 帧调用 resetFiltering|11|
|Separate|同 Kill|第 9 帧移远，第 11 帧恢复|11|
|Reinsert|同 Kill|第 9 帧移除刚体，第 11 帧重新入场|11|
|Reuse|同 Kill|第 9 帧解绑形状，第 11 帧重新绑定同一形状|11|
|Initial|无|初始即允许接触|0|
|Late|首次插入球体并唤醒|无|7|

每帧 65 个 FP32 依次为两端模拟前唤醒计数和休眠标志 4 项，布料位置逆质量、速度和静息位置 36 项，世界包围盒和模拟后唤醒计数、休眠标志 8 项，刚体位姿、线速度、角速度、唤醒计数和休眠标志 15 项，累计 pairFound 和非移除 pairLost 各 1 项。共 66560 项，266240 字节。静态端速度与计数填 0，场景外刚体不读取 isSleeping。

## RTX 3070 Laptop 本机结果

未改 CUDA 参考和全刚体修正后的独立 Vulkan 导出流逐位相同。两者均通过上述公开几何检查，SHA-256 为 5f1a1901e9e3e78ad010e7489a8776eb4894ed30e574be5267468685ac67185b。旧 Vulkan 有 2640 项超差，峰值 7.9999938。仅修动态路径剩余 1594 项，全部来自静态形状。三条路径的首次接触、仅修改 eSUPPRESS 和晚插入组均通过。其余五组仅在未注册回调时出现错误。动态 PGS 的 Kill 组第 7 帧字段 6，CUDA 为 0，旧 Vulkan 为 0.013719511。显式唤醒两个对象不会让被 eKILL 的碰撞对重新生效。

用 SurfaceNetProbe 分别对 net、boxnet、hullnet、tilesnet、heightnet、masktilesnet 和 maskheightnet 取模式 0、1、86、98、110、127。修正前后的 Vulkan 轨迹共 206976 项，7 份对应文件均逐位相同。这一抽样不代替完整回归。对 m176 未改 CUDA 参考的原有超差依次为 87、137、49、579、210、0、11421。
