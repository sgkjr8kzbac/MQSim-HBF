# HBF 模拟链路验证与实验报告：历史记录

> 本文是 2026-11-30 拆分前的 REPORT 全文，按阶段记录各轮的过程、完整表格、旧默认值下的数字和审查记录，章节名保持不变：其他文档里提到的“REPORT 的第 2 阶段 A、R9–R16 等章节”都在本文。现行默认配置下仍成立的结论按五项研究问题整理在 [REPORT.md](../REPORT.md)。以后每轮的过程和完整表格追加到本文末尾，再在 REPORT.md 对应项下更新结论。

> **版本与复现说明**：本报告中 `baseline-pre-refactor` 之前的章节（第 0、1 阶段以及第 2 阶段 A、B（一）中早于重构的数字）产出时采用重构前的旧默认配置（如默认拓扑 `64x16`、未默认开启 HBF 命令模型与自动 prefill）。如需逐位复现这些历史数字，请检出冻结标签：`git checkout baseline-pre-refactor`。当前工作分支默认即为 OCP HBF v0.7.0 规范行为（`ocp` 拓扑、HBF 命令模型、自动 prefill、多请求默认 `packed`）；文末新增的 R1 档位 1 订正、R5 写入核对、R6 寿命核对与外推、R7 Mooncake 公共轨迹评估及 R9/R10 HBFSim 第二后端对比均基于重构后的规范默认产出。
>
> **装法假设说明（R10 补注，11-30 更新）**：R13.5 之前的系统级与寿命结果均对应**“加装”（cascade）**装法——GPU 的 HBM 保持 B200 完整的 8 个 stack（约 180 GB、8 TB/s），模型权重全部驻留 HBM，HBF 另外挂上专存 KV cache。将部分 HBM 位置替换为 HBF 的“替换”装法及“全 HBF”装法（含权重放 HBF 及其读干扰）已在 R13.5 / R14 支持，结果见对应章节。

## 结论

逻辑访问、页布局、开环轨迹、MQSim 和逐请求结果还原已贯通。单页读校准为 **4,471 ns**。同一 chip 上不同 die 的读仍按 **4,470 ns** 的器件周期串行。稠密基线每层读 32,768 页，三种拓扑中 `layer_contiguous` 的实测服务时间为 **738.448、288.080、273.088 µs/层**。同样的读量使用 `vllm_interleaved` 后，每层只使用 32 个单元，服务时间升到 **4.579–6.609 ms/层**。

T5 中将 PCIe 加倍，每个 8,192 页子批缩短 **64 ns（0.089%）**。吞吐与估算一致、队列深度对照通过，严格相等预期记为 xfail。T9 的 256×4 连续布局实测时间比估算器 1 高 **57.2%**，物理轨迹显示同通道感测就绪后的传输排队。T8 扩展到三种拓扑后，16×64 的 1% 与 256×4 的 50% 两组时延比为 **1.259** 和 **1.31**，超出 0.8–1.25，记为不通过（xfail），原因同为通道与单元占用相互耦合。公式和基线参数都保留任务定义。估算器 1 的两项分别是单 chip 和单通道必须串行占用的时间，物理上是 MQSim 的下界。T3、T4、T5、T8、T9 的所有子批、层和步都满足 `估算器 1 ≤ MQSim`，现在由测试检查，属于经验验证。`理想下界 ≤ 估算器 1` 由公式恒成立，只作守卫。

## 交付与可复现性

下表是第 0 阶段的模块路径。R3 分包后的当前结构见 [README.md](../README.md) 第 12 节。

| 路径 | 内容 |
|---|---|
| `hbf/access.py` | 逻辑访问 CSV、形状校验、四种布局、九种生成模式 |
| `hbf/analysis.py` | 机制分析（读轮数、联动组、核心通道下界）与主机协议约束 |
| `hbf/config.py`、`hbf/configs/` | Python 参数、三套设备和 workload XML、互校验、CWDP 与地址上界 |
| `hbf/controller.py` | 区间求并集、页请求去重、子批调度、两个估算值与负载指标 |
| `hbf/simulator.py`、`hbf/cli.py` | 固定版本构建、运行、按到达时间和 LBA 对回完成日志、聚合和简报 |
| `hbf/mqsim/`、`hbf/mqsim.sha256`、`hbf/patches/` | 上游原版源码、逐文件 SHA-256、I1–I4、T-SUSP、T-ONFI、T-PLANE、T-CMD、T-CACHE，应用顺序见 `patches/series` |
| `tests/`、`evidence/`、`runs/` | pytest、随 Git 保存的摘要、当前工作区的完整运行记录 |

固定上游 commit 为 `51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16`，tree 为 `c5cbd1a1e75c61f2020273ff415ebf40f9446a1c`。源码可直接在仓库中浏览，构建时逐文件校验并复制到缓存目录，再应用补丁。g++ 13.3.0、C++11、Python 3.12、pytest 9.2.0。本机用原版设备 XML 和自带 `tpcc-small.trace` 场景验证了未打补丁的 MQSim，生成并完成 6,999 个请求，用时 2.44 s。每次正式运行的 `version.json` 记录当时的仓库 commit、二进制及补丁散列和开关状态。 [MQSim 源码](../hbf/mqsim/src) · [MQSim 固定版本](https://github.com/CMU-SAFARI/MQSim/commit/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16) · [复现命令](../README.md)

## 设备与工作负载配置

设备参数采用任务给定的 SPLASH 单堆栈基线。带宽沿用题设的 16×64、64×16、256×4，三组标称均为 **1,024 GB/s**。带宽及吞吐以十进制 GB/s 计，容量的 GiB 以二进制计。 [SPLASH 论文](https://arxiv.org/abs/2609.23816)

| 拓扑 | 设备 XML | Workload XML |
|---|---|---|
| 16×64 | [16x64.xml](../hbf/configs/16x64.xml) | [16x64-workload.xml](../hbf/configs/16x64-workload.xml) |
| 64×16 | [64x16.xml](../hbf/configs/64x16.xml) | [64x16-workload.xml](../hbf/configs/64x16-workload.xml) |
| 256×4（已移除，见标签 `baseline-pre-refactor`） | [256x4.xml](https://github.com/sgkjr8kzbac/MQSim-HBF/blob/baseline-pre-refactor/hbf/configs/256x4.xml) | [256x4-workload.xml](https://github.com/sgkjr8kzbac/MQSim-HBF/blob/baseline-pre-refactor/hbf/configs/256x4-workload.xml) |

设备 XML 以 MQSim 样例为模板，按下表设置 HBF 基线及其余沿用的参数。中间件从参数 JSON 读取拓扑、几何、时序和控制器基线，运行时生成并保存实际使用的设备和 workload XML。T0、T5、T6 等用例的覆盖值可在各自的运行目录查阅。 [设备模板](../hbf/configs/template.xml) · [参数 JSON](../hbf/configs/parameters.json) · [配置生成与校验](../hbf/device/config.py)

| 参数 | 最终取值 | 理由 |
|---|---|---|
| `Seed` | 321 | 沿用样例并固定 MQSim 随机状态。逻辑访问生成器的种子单独保存在每次运行的 meta 中 |
| `Memory_Type`、`HostInterface_Type`、`Flash_Comm_Protocol` | FLASH、NVME、NVDDR2 | 固定 NAND 器件、PCIe/NVMe 主机路径和 ONFI NVDDR2 通道模型 |
| `Flash_Channel_Count × Chip_No_Per_Channel` | 16×64、64×16、256×4 | 扫描每通道 chip 数，共 1,024 个单元 |
| `Die_No_Per_Chip`、`Plane_No_Per_Die` | 1、1 | 对应 HBF plane，T0 另用 2 die 验证 |
| `Flash_Channel_Width`、`Channel_Transfer_Rate` | 64、16、4 B，rate 各为 1000 | 1 B 对应 1 GB/s，4 KiB 均可被两倍通道宽度整除 |
| `Page_Capacity`、扇区、`Page_No_Per_Block`、`Block_No_Per_Plane` | 4,096 B、512 B、256、64（第 1 阶段起默认 512） | 页请求为 8 扇区，设备 64 GiB 物理容量（512 块时 512 GiB） |
| `Flash_Technology` | SLC | 只使用 LSB 时序 |
| `Page_Read_Latency_*` | 4,096 ns | 感测时延 |
| `Page_Program_Latency_*`、`Block_Erase_Latency` | 100,000、1,000,000 ns | 写入和擦除基线 |
| `Page_Metadat_Capacity`、`Block_PE_Cycles_Limit` | 448 B、10,000 次 | 沿用样例的页元数据和耐久性参数，本阶段只扫描布局和时序 |
| `PCIe_Lane_Bandwidth × PCIe_Lane_Count` | 256 GB/s × 16 | 为 NAND 留出主机传输余量 |
| `SATA_Processing_Delay` | 400,000 ns | 保留样例设置，基线使用 NVMe |
| `Enable_ResponseTime_Logging`、`ResponseTime_Logging_Period_Length` | false、1,000,000 ns | 关闭周期响应日志，保留样例周期，逐请求结果由 I1 提供 |
| `IO_Queue_Depth`、`Queue_Fetch_Size` | 65,535、65,535 | uint16 上界，支持大规模开环发射 |
| `Address_Mapping`、`Plane_Allocation_Scheme`、`Transaction_Scheduling_Policy` | PAGE_LEVEL、CWDP、PRIORITY_OUT_OF_ORDER | 使用上游页级 FTL，固定 CWDP 分配和调度基线 |
| `Ideal_Mapping_Table`、`Enabled_Preconditioning` | true、false | 映射命中，首次读由原版 FTL 分配页 |
| `CMT_Capacity`、`CMT_Sharing_Mode` | 2,097,152 B、SHARED | 沿用样例，映射访问由理想映射设置控制 |
| `Caching_Mechanism`、`Data_Cache_Sharing_Mode`、`Data_Cache_Capacity` | ADVANCED、SHARED、268,435,456 B | 保留样例的缓存管理器配置，基线 flow 关闭数据缓存 |
| `Data_Cache_DRAM_Row_Size`、`Data_Cache_DRAM_Data_Rate`、`Data_Cache_DRAM_Data_Busrt_Size`、`Data_Cache_DRAM_tRCD`、`Data_Cache_DRAM_tCL`、`Data_Cache_DRAM_tRP` | 8,192、100、1、13、13、13（XML 原值） | 沿用样例的缓存 DRAM 参数，基线 flow 绕过缓存 |
| `Overprovisioning_Ratio`、`GC_Exec_Threshold` | 0.07、0.05 | 保留空闲块，触发下限为 10 块 |
| `GC_Block_Selection_Policy`、`GC_Hard_Threshold`、`Use_Copyback_for_GC` | RGA、0.005、false | 沿用样例的 GC 候选选择和阈值。T7 核对基线的 GC 队列保持为空 |
| `Static_Wearleveling_Enabled`、`Dynamic_Wearleveling_Enabled`、`Preemptible_GC_Enabled` | false、false、false | 关闭磨损均衡和可抢占 GC，固定读基线 |
| `Static_Wearleveling_Threshold` | 100 | 保留样例阈值，静态磨损均衡已关闭 |
| `CMD_Suspension_Support` | NONE | T6 独立使用 PROGRAM |
| `Suspend_Program_Time`、`Preferred_suspend_write_time_for_read` | 100,000 ns、100,000 ns | 保留样例值，T6 为 5,000 ns、0 ns |
| `Suspend_Erase_Time`、`Preferred_suspend_erase_time_for_read`、`Preferred_suspend_erase_time_for_write` | 各 700,000 ns | 保留样例的擦除挂起参数，T6 仅对照写入挂起 |
| flow、`Priority_Class`、`Channel_IDs`、`Chip_IDs`、`Die_IDs`、`Plane_IDs` | 单 flow、HIGH。通道和 chip 各从 0 覆盖至该拓扑上限，die 和 plane 均为 0 | 一个优先级的请求流覆盖全部并行单元 |
| `Device_Level_Data_Caching_Mode`、`Initial_Occupancy_Percentage` | TURNED_OFF、0% | 页请求直达 FTL，从空设备开始 |
| `File_Path`、`Time_Unit`、`Relay_Count`、`Percentage_To_Be_Executed` | trace.txt、NANOSECOND、1、100% | 每次运行提交完整的纳秒轨迹一次 |
| 子批上限、开环间隔 | 8,192 页、100 ms | 抑制大批运行时间，逐批检查完成时刻 |
| 默认补丁 | I1、I3、I4；I2 按需 | 记录完成时间、修复 ID 解析、批处理，主结果关闭 T 类补丁 |

单 flow 的可用逻辑容量为 `1024 × floor(64 × 256 × 8 × (1.0 − 0.07)) = 124,821,504` 扇区，低于 2 TiB。页容量、扇区大小、每块页数及每 plane 块数须为正整数。容量计算与 `src/utils/Logical_Address_Partitioning_Unit.cpp` 中的 `Logical_Address_Partitioning_Unit::Allocate_logical_address_for_flows` 一致，先以二进制双精度计算每 plane 扇区数并截断，再求和。控制器只允许完整页区域内的 LPA。上游 NVMe 拆包在 `src/ssd/Host_Interface_NVMe.cpp` 的 `Request_Fetch_Unit_NVMe::Process_pcie_read_message` 把高位移 31 位，主机打包在 `src/host/IO_Flow_Base.cpp` 的 `IO_Flow_Base::NVMe_read_sqe` 把地址右移 32 位。2 TiB 上限使扇区地址高位字为零。

## T0 校准

| 物理阶段或用例 | 实测 |
|---|---:|
| 发命令到命令完成 | 290 ns |
| 命令完成到 R/B 就绪 | 4,116 ns＝4,096 ns 感测＋20 ns |
| 64 GB/s 通道页传输 | 64 ns |
| 单页请求主机侧残差 | 1 ns |
| 单页读 | 4,471 ns |
| 同 chip 4 页 | 17,881 ns，命令间隔 4,470 ns |
| 同 chip 两 die 各一页 | 8,941 ns，命令间隔 4,470 ns，交错读命令 0 |
| 同通道 4 chip 各一页 | 5,341 ns，命令间隔均为 290 ns |
| 不同通道 4 chip 各一页 | 4,474 ns，4 个命令同时发出 |

宽度 64 GB/s 的参考传输时间与单页结果已写入参数 JSON。三组拓扑的估算器使用 64、256、1,024 ns 的数据传输时间，由参考值和通道宽度得到。单页 1 ns 主机残差作为估算器 1 的常数。并发时主机侧残差可累积，例如四通道同时返回时尾延迟多 3 ns。

## 预审事实逐条复核

以下 `src/…` 路径以固定版本的 MQSim 源码根目录为起点。

1. **并行单元是 chip。** T0 两 die 都被寻址，命令相隔一个完整的页周期，`Issued_Flash_Interleaved_Read_CMD=0`。`src/ssd/TSU_Priority_OutOfOrder.cpp` 中的 `TSU_Priority_OutOfOrder::service_read_transaction` 和 `src/ssd/TSU_OutofOrder.cpp` 中的 `TSU_OutOfOrder::service_read_transaction` 均检查 chip 状态。`src/ssd/NVM_PHY_ONFI_NVDDR2.cpp` 中的 `NVM_PHY_ONFI_NVDDR2::Execute_simulator_event` 在最后一次读传输完成后将 chip 置为 IDLE。
2. **ONFI 启动和就绪延迟。** `src/ssd/ONFI_Channel_NVDDR2.cpp` 中的 `ONFI_Channel_NVDDR2::ONFI_Channel_NVDDR2` 按头文件 `src/ssd/ONFI_Channel_NVDDR2.h` 的默认参数计算命令时间 `20 + 6×25 + 100 + 20` ns。`src/nvm_chip/flash_memory/Flash_Chip.h` 中的 `Flash_Chip::Flash_Chip` 声明将 R/B 延迟默认设为 20 ns。原版 XML 无对应字段。T-ONFI 扩展了 `src/exec/Device_Parameter_Set.cpp` 中的 `Device_Parameter_Set::XML_deserialize`，由 `src/exec/SSD_Device.cpp` 中的 `SSD_Device::SSD_Device` 将命令时序传入 ONFI 通道，估算器也用同一组参数推导 `tCS + 6×tWC + tWB + tRR`。四项非对称覆盖值为 3、9、20、7 ns 时，命令实测 84 ns，单页实测和估算均为 4,265 ns。未提供覆盖值时使用固定的 290 ns，单页实测和估算均为 4,471 ns。非默认 `cmd_ns` 需要显式 ONFI 时序配置。
3. **同 chip 的感测与传输串行。** T0、T3 的后继命令与上一读页数据完成在同一时刻，T3 的斜率为 4.470 µs/页。相关逻辑在 `src/ssd/NVM_PHY_ONFI_NVDDR2.cpp` 的 `NVM_PHY_ONFI_NVDDR2::Send_command_to_chip`、`transfer_read_data_from_chip` 和 `Execute_simulator_event` 中。
4. **传输率取整。** `src/exec/SSD_Device.cpp` 中的 `SSD_Device::SSD_Device` 将 tRC 设为 `2 × floor(1000/rate)` ns，`src/ssd/ONFI_Channel_NVDDR2.h` 的 `NVDDR2DataOutTransferTime` 宏每两个通道宽度计一次。宽度 64 B 时，rate 500、501、750、1000、1001 实测为 128、64、64、64、0 ns，rate 1001 正常退出。
5. **program 挂起。** 第 1 项列出的两个 `service_read_transaction` 都复现原版 fallthrough。首次只补 `break`，挂起计数仍为 0。对照同文件中的 `TSU_Priority_OutOfOrder::TSU_Priority_OutOfOrder`、`TSU_OutOfOrder::TSU_OutOfOrder` 和 `src/ssd/TSU_Base.cpp` 中的 `TSU_Base::TSU_Base`，发现三项时间阈值和两个布尔开关传参错序：`TSU_Base` 的形参依次为两个布尔开关和三个时间阈值，两个子类却按三个时间阈值和两个布尔开关传入。于是 `programSuspensionEnabled` 收到 700,000 ns（转为 true），`writeReasonableSuspensionTimeForRead` 收到 `Preferred_suspend_erase_time_for_write` 的 700,000 ns。100 µs 的 program 剩余时间总小于该阈值，所以只补 `break` 时 `service_read_transaction` 仍然返回 false，不会挂起。修正后可以发挂起命令。`case ERASING` 末尾同样没有 `break`，落入 `default: return false`。T-SUSP 只修复写挂起，擦除挂起即使开启 T-SUSP 也仍然无效，本阶段不涉及擦除。T-SUSP 打开而 `CMD_Suspension_Support=NONE` 时，T0、T5、`write_then_read` 三个场景的统计输出与原版逐位一致。原版 `src/ssd/NVM_PHY_ONFI_NVDDR2.cpp` 的 `NVM_PHY_ONFI_NVDDR2::Send_command_to_chip` 在普通单 die program 感测期未更新 chip 级挂起账本，读完成也无法驱动写恢复。T-SUSP 开关内同时修复转参及单 die 挂起／恢复账本，并由 T6 检查读和写都完成。调度基线保留原有 chip 门控。
6. **静默错误与 GC。**
   - `src/exec/Device_Parameter_Set.h` 将两个队列字段声明为 uint16，由 `src/exec/Device_Parameter_Set.cpp` 中的 `Device_Parameter_Set::XML_deserialize` 赋值。单独设为 65,536 的两个原版 XML 探针均正常退出且读命令为 0。T5 把 fetch 降到 512，吞吐从 465.904 降到 401.450 GB/s。
   - `src/exec/IO_Flow_Parameter_Set.cpp` 中的 `IO_Flow_Parameter_Set::XML_deserialize` 原版用 1,000 字节数组和 `strncpy`。320 个 ID 时，指定通道 319 的 LPA 实测落到 42，开启 I3 后落到 319。256 个紧凑 ID 的串长为 913 字节，该拓扑的最高编号也已用 T1 实测。
   - `src/host/IO_Flow_Trace_Based.cpp` 中的 `IO_Flow_Trace_Based::Start_simulation` 检查时间戳非降序，在非五字段行停止预扫描。三行输入的中间行畸形时只完成第一条。设置 MICROSECOND 的探针提交时间仍为 100、123 ns。
   - `src/ssd/Address_Mapping_Unit_Page_Level.cpp` 中的 `Address_Mapping_Unit_Page_Level::online_create_entry_for_reads` 调用 `src/ssd/Flash_Block_Manager.cpp` 中的 `Flash_Block_Manager::Allocate_block_and_page_in_plane_for_user_write`。两条首次读依次占用物理页 0、1，重读第一个 LPA 仍访问页 0。块写满时推进写前沿并检查 GC。
   - `src/ssd/GC_and_WL_Unit_Base.cpp` 中的 `GC_and_WL_Unit_Base::GC_and_WL_Unit_Base` 计算阈值，`src/exec/SSD_Device.cpp` 中的 `SSD_Device::SSD_Device` 传入每 plane 最多 10 个在途 GC 请求，构成阈值下限。`src/ssd/GC_and_WL_Unit_Page_Level.cpp` 中的 `GC_and_WL_Unit_Page_Level::Check_gc_required` 在空闲池低于 `max(floor(GC_Exec_Threshold×块数), 10)` 时检查 GC，候选块还要满足安全和可回收条件。`src/ssd/Flash_Block_Manager_Base.cpp` 中的 `Flash_Block_Manager_Base::Flash_Block_Manager_Base` 在启动时为每个 flow 取走 data、translation、GC 三个写前沿块，所以单 flow 时空闲池从 B−3 块起算。data 块写满时立即换取新块，空闲池在分配到第 `(B − 3 − 阈值块数 + 1) × 每块页数` 页时低于阈值。64 块时这一页是第 13,312 页。单 plane 压满实验的结果如下：
   - 先写 6,000 个 LPA、全部重写一遍、再写新 LPA。总分配 13,311 页时没有擦除；13,312 页时发出 1 次擦除，与上述时间线一致。重写留下了失效页，GC 可以回收。
   - 只做首次读，所有页都有效。空闲池低于阈值后，`Check_gc_required` 因为没有失效页而直接返回，14,080 页（55 块）仍能正常完成。到 14,336、14,337、14,400 页时，MQSim 持续占用 CPU，不发擦除，也不再输出，只能由外层超时终止。每 plane 12 块、首次读 2,000 页同样卡住。死循环的具体触发条件未核实。

   中间件因此在写轨迹前按请求顺序累计每个 plane 的新分配页数（每次写，以及本次运行中首次出现的 LPA 的读）。超过 `(B − 3 − 阈值块数 + 1) × 每块页数 − 1` 时拒绝运行，64 块时为 13,311 页。这个上限对两种情况都成立。运行结束后，中间件还断言擦除命令数和 GC 入队数均为 0，不再只由测试检查。`test_gc_budget_guard` 和 `test_gc_budget_with_rewrites` 分别在只读和重写两种负载下核对上限：恰好等于上限时可以运行，多一页即被拒绝。OP 由 `src/utils/Logical_Address_Partitioning_Unit.cpp` 中的 `Logical_Address_Partitioning_Unit::Allocate_logical_address_for_flows` 用于逻辑容量计算。T7 实测验证所选工作负载未执行 GC。
   - `src/main.cpp` 的 `main` 保留原版 `cin.get()`，基线样例通过 EOF 退出。批量链路使用 I4 和 EOF。
7. **大批的墙钟时间超线性。** 本机从 8,192 页 0.314 s 升至 32,768 页 3.871 s。64K 一次提交 16.794 s，拆成八批 1.516 s。绝对值与预审机器不同，趋势一致。设备物理页数为 16,777,216，峰值 RSS 除以这一容量约 35 B/物理页。
8. **其余行为。**
   - `src/ssd/Address_Mapping_Unit_Page_Level.cpp` 中的 `Address_Mapping_Unit_Page_Level::allocate_plane_for_preconditioning`、`allocate_plane_for_user_write`、`online_create_entry_for_reads` 使用相同的 CWDP 公式。T1 直接核对首次读位置。同文件中 `AddressMappingDomain::Mapping_entry_accessible` 在理想映射下返回可访问，T7 实测映射页读数为 0。
   - `src/host/IO_Flow_Trace_Based.cpp` 中的 `IO_Flow_Trace_Based::Execute_simulator_event` 按轨迹时间发射，T6 的读在写完成前进入队列。`src/ssd/Data_Cache_Manager_Flash_Advanced.cpp` 中的 `Data_Cache_Manager_Flash_Advanced::process_new_user_request` 在 TURNED_OFF 下调用 FTL 地址翻译。
   - `src/exec/SSD_Device.cpp` 中的 `SSD_Device::SSD_Device` 在 SLC 分支使用 LSB。改动 CSB/MSB 的探针保持 4,116 ns 感测加就绪延迟。`src/ssd/SSD_Defs.h` 的 `SECTOR_SIZE_IN_BYTE` 宏定义扇区为 512 B。
   - `src/host/PCIe_Link.h` 中的 `PCIe_Link::estimate_transfer_time` 按 GB/s 计算链路时延，满载 TLP 的载荷占比为 128/(128+28)≈82.1%。将主机链路降至 16 GB/s 后，端到端有效率实测 80.6%，包括请求控制流量和设备启动时间。

## T0–T10 验收

| 项 | 预期 | 实测 | 判定 |
|---|---|---|---|
| T0 | 拆解单页时延，复现 chip、die、通道并行特性 | 290＋4,096＋20＋64＋1 ns。两 die 串行，交错读为 0 | 通过 |
| T1 | 三种拓扑中高编号与指定物理位置一致 | 包含 (15,63)、(63,15)、(255,3)，全部精确命中 | 通过 |
| T2 | 单页匹配校准 | 4,471 ns，估算 4,471 ns | 通过 |
| T3 | 同单元读按完整页周期线性递增 | N=1、2、4、8、16、32、64，精确符合 `4470×N+1` ns | 通过 |
| T4 | 横跨通道近似平坦，同通道随 chip 数出现阶梯 | 256×4 扫描 N=1 到 1,024。1／256／257／512／1,024 页为 5.431／5.686／6.455／6.710／8.758 µs。同通道由 4.471 升至 26.005 µs，平均额外 341.81 ns/chip，参考 354 ns | 通过 |
| T5 | 均匀子批吞吐与估算一致，PCIe 加倍保持相同 | 6×8,192 页，465.904 GB/s，时延比 1.0305。fetch 32,768 逐批相同，fetch 512 降速。PCIe 加倍后 466.319 GB/s | 吞吐通过，严格相等 xfail |
| T6 | program 期间同单元不同 LPA 的读挂起对照 | 两调度器相同。关／开读为 99.897／9.566 µs，挂起命令 0／1，写正常完成于 100.426／109.991 µs | 通过 |
| T7 | 擦除、GC 入队、映射页读均为 0，读命令数等于页数 | T3、T4、T5 的所有运行均满足 | 通过 |
| T8 | 三档随机稀疏，时延比 0.8–1.25，热点量级合理 | 三种拓扑 × 三档共 9 组。1%／10%／50% 为 336／3,280／16,384 页。整层最忙单元为 3／10／24 页，二项量级为 3／9／25。7 组时延比在 1.048–1.147。16×64@1% 为 1.259，256×4@50% 为 1.306／1.310 | **部分不通过**：2 组越界，记为严格 xfail，见下文分析 |
| T9 | 跑完六组 32 层稠密矩阵，验证映射冲突与两种估算 | 每组 1,048,576 页，GC 为 0。所有子批、层、步满足理想下界 ≤ 估算器 1 ≤ MQSim。单层不拆分提交时 16×64、256×4 连续布局为 728.356、272.320 µs，与预审 728、272 µs 一致。估算器在 256×4 有明显低估 | 通过，估算偏差保留 |
| T10 | 测五档规模的资源和单位页耗时，给出子批建议 | 见性能表，64K 附加拆分实验支持 8K 选择 | 通过 |

T4 在前 256 页每个通道只处理 1 页，255 ns 的尾部增长来自主机侧返回序列化。当 N 跨越 256 的倍数时，每通道增加一轮命令与数据竞争，造成阶梯。T0 直接测得同通道的命令启动错开 290 ns。单通道多 chip 的阶段变化反映命令和数据共享通道的调度。

**T5 的 64 ns 差异来自 MQSim 对 PCIe 返回时延的整数截断及串行排队。** 基线为 16 lane × 256 GB/s，加倍为 16 lane × 512 GB/s。`src/ssd/Host_Interface_NVMe.cpp` 中的 `Request_Fetch_Unit_NVMe::Send_read_data` 提交 4 KiB 读数据。`src/host/PCIe_Link.h` 中的 `PCIe_Link::estimate_transfer_time` 将这笔数据计为 32 个载荷 128 B、额外开销 28 B 的包，共 4,992 B，分摊到 16 条 lane 为 312 B/lane。两档的耗时为 1.21875 ns 和 0.609375 ns，转成整数 `sim_time_type` 后分别为 **1 ns 和 0 ns**。`src/host/PCIe_Link.cpp` 中的 `PCIe_Link::Deliver` 和 `PCIe_Link::Execute_simulator_event` 逐个发送排队的返回消息。

按到达时间和 LBA 对照 I1 的完成日志，两档的入队时间逐请求一致。每批最后一组 64 页在加倍档同一时刻完成，在基线档逐个完成，差值从 1 ns 累积到 64 ns。六批的 makespan 均由 72,020 ns 降为 71,956 ns。吞吐与 fetch 对照仍通过，PCIe 加倍后严格相等的断言保留为 **xfail**。 [T5 汇总](../evidence/validation/t5-summary.json) · [回归日志](../evidence/pytest/recheck-fixes.log)

T8 按每个 (head, K/V) 无放回抽样，向上取整页数。pytest 从调度后的请求还原各张量的实际页集合，逐组核对三档各有 21、205、1,024 页，并检查整层读页数和 NAND 读计数。生成器测试验证 100% 抽样包含末尾的部分页，以及同一种子重跑得到相同页集合、改变种子可改变所选页。用每单元 32 个候选页的二项近似估算最忙单元，取 `1024×P(X≥k)≥1` 的最大 k。同头内的无放回相关性使该统计只作为量级对照。50% 拆成两个 8,192 页子批，时延比按各子批核验，最大负载按完整层统计。

T8 原先只在默认的 64×16 上运行。现在对三种拓扑各跑三档，并记录每个子批的通道项与单元项之比 `N_c·(t_cmd+t_xfer) / (n_u·(t_cmd+tR+t_RB+t_xfer))`。

| 拓扑 | 比例 | n_u | N_c | 单元项 ns | 通道项 ns | 通道项/单元项 | MQSim ns | MQSim/估算 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16×64 | 1% | 3 | 31 | 13,410 | 10,974 | 0.82 | 16,891 | **1.259** |
| 16×64 | 10% | 10 | 228 | 44,700 | 80,712 | 1.81 | 91,453 | 1.133 |
| 16×64 | 50% | 14 | 533／532 | 62,580 | 188,682／188,328 | 3.0 | 200,131／197,299 | 1.061／1.048 |
| 64×16 | 1% | 3 | 10 | 13,986 | 5,460 | 0.39 | 15,557 | 1.112 |
| 64×16 | 10% | 10 | 64 | 46,620 | 34,944 | 0.75 | 53,481 | 1.147 |
| 64×16 | 50% | 14 | 143／151 | 65,268 | 78,078／82,446 | 1.20／1.26 | 89,223／89,812 | 1.143／1.089 |
| 256×4 | 1% | 3 | 7 | 16,290 | 9,198 | 0.57 | 18,339 | 1.126 |
| 256×4 | 10% | 10 | 22 | 54,300 | 28,908 | 0.53 | 57,777 | 1.064 |
| 256×4 | 50% | 14 | 42／41 | 76,020 | 55,188／53,874 | 0.73／0.71 | 99,263／99,573 | **1.306／1.310** |

九组中七组的偏差在 5–15%。超出区间的两组，通道项与单元项之比为 0.82 和 0.71–0.73，两项接近。最忙单元的读页感测完成后，若所在通道正被同通道其他 chip 的命令和数据占用，数据要排队等待，chip 在传完之前不回到 IDLE，不能开始下一页。于是单元的串行周期被通道等待拉长，实测落在两项的较大值与两项之和之间。例如 256×4@50% 实测 99,263 ns，介于 76,020 与 131,208 ns 之间。T9 的 256×4 连续布局（每子批单元项 43,440 ns、通道项 42,048 ns，比值 0.97）是同一机制，偏差 57%。按约束不修改估算器公式和阈值，两组越界这样记录：测试先完成其余全部断言，再断言越界组合恰好是这两组，最后对这两组调用 `pytest.xfail`。其他错误不会被记成 xfail；若以后这两组回到区间内，或有别的组越界，测试都会失败。下一阶段若需要估算器在这一区域可用，可以增加按通道做列表调度的耦合估算，作为第三列对照，而不替换估算器 1。

## T9 稠密矩阵

32 层、8 个 KV 头、head_dim=128、BF16，上下文 32,768。每页 16 个 token，每层 128 MiB，每步 4 GiB。每层四个 8,192 页子批，表中的层时延为四个子批 makespan 之和，步时延为 32 层之和。两种估算都逐子批计算后求和。每组 32 层的最小、平均、最大在本轮相同。

回归测试按拓扑成对执行两种布局。各层实测时延允许相对表中基线偏差 5%，两种布局的平均层时延比允许相对基线偏差 10%。基线时延比按 16×64、64×16、256×4 顺序为 6.201、16.579、24.201。测试按数值核对子批和层的两种估算，涵盖层级未拆分估算，并核对步实测时延与两种估算均等于相应的逐层结果之和。

| 拓扑 | 布局 | 最忙单元页 | MQSim µs/层 | MQSim 估算 µs/层 | 理想下界 µs/层 | MQSim/估算 | 估算−理想 µs/层 | MQSim ms/步 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16×64 | layer_contiguous | 32 | 738.448 | 724.996 | 131.072 | 1.019 | 593.924 | 23.630 |
| 64×16 | layer_contiguous | 32 | 288.080 | 279.556 | 131.072 | 1.030 | 148.484 | 9.219 |
| 256×4 | layer_contiguous | 32 | 273.088 | 173.764 | 131.072 | 1.572 | 42.692 | 8.739 |
| 16×64 | vllm_interleaved | 1,024 | 4,578.760 | 4,577.284 | 4,194.304 | 1.000 | 382.980 | 146.520 |
| 64×16 | vllm_interleaved | 1,024 | 4,776.136 | 4,773.892 | 4,194.304 | 1.000 | 579.588 | 152.836 |
| 256×4 | vllm_interleaved | 1,024 | 6,608.960 | 5,560.324 | 4,194.304 | 1.189 | 1,366.020 | 211.487 |

估算器 1 取最忙单元页数乘串行页读周期与最忙通道页数乘每页通道占用的较大值，再加 1 ns。理想下界取最忙单元感测时间与总字节除聚合带宽的较大值。连续布局均匀铺满 1,024 个单元，理想步时延为 4.194 ms。交错布局每层的 16 个 (head, kind) 偏移按 512 LPA 步长推进，模 1,024 只能遍历两组偏移，于是每层 32 个活跃单元各承担 1,024 页，理想步时延升至 134.218 ms。

256×4 的通道页传输为 1,024 ns。第一个连续布局子批中，通道 0 的 32 页有 24 页在 R/B 就绪后排队，平均等待 1,101 ns，最大 2,202 ns。交错布局的通道 0 则有 512 页，其中 256 页等待，平均 367 ns。`src/ssd/NVM_PHY_ONFI_NVDDR2.cpp` 中的 `NVM_PHY_ONFI_NVDDR2::handle_ready_signal_from_chip` 把通道忙时就绪的读放入等待队列。这段等待会推迟 chip 进入 IDLE，随后才能启动同 chip 的下一条命令。估算器 1 只取两个独立占用时间的最大值，无法表达这一相互制约。

子批间隔只用于实验隔离。对照 T10 的 64K 开环发射和 8×8K 拆分，同组地址的服务时间分别为 561.492 和 576.160 µs，拆分高出约 2.61%，因为每批单独经历启动和排空。T9 的整批公式也保存在 `layers.csv`，本矩阵的公式拆分差别为 3 ns/层，来自额外三次主机常数。

`test_t9_unsplit_layer` 把第 0 层的 32,768 页一次性提交，与拆成 4×8K 的结果对照：

| 拓扑 | 布局 | 不拆分 µs/层 | 4×8K µs/层 | 拆分/不拆分 | 墙钟 s（不拆分，取自 [evidence/t9-unsplit.csv](../evidence/t9-unsplit.csv)） |
|---|---|---:|---:|---:|---:|
| 16×64 | layer_contiguous | 728.356 | 738.448 | 1.0139 | 17.0 |
| 64×16 | layer_contiguous | 281.940 | 288.080 | 1.0218 | 17.5 |
| 256×4 | layer_contiguous | 272.320 | 273.088 | 1.0028 | 9.9 |
| 16×64 | vllm_interleaved | 4,577.650 | 4,578.760 | 1.0002 | 26.0 |
| 64×16 | vllm_interleaved | 4,774.450 | 4,776.136 | 1.0004 | 14.3 |
| 256×4 | vllm_interleaved | 6,608.912 | 6,608.960 | 1.0000 | 25.8 |

拆分最多使层时延增加 2.2%，来自每个子批单独经历的流水线启动和排空。交错布局的时延由 32 个单元上的长串行队列主导，启动和排空占比可以忽略。预审参考值 728、272 µs 对应不拆分的提交方式，测试用 5% 容差核对这两个外部参考值。表中 T9 主矩阵仍按 8K 子批报告，数值偏保守。

## T10 性能

64×16，均匀读，关闭 I2。以下墙钟时间为一次 MQSim 子进程的启动、模拟和原始输出总时间。单批每百万页耗时按本次页数线性折算，包含一次固定启动成本。

| 单次提交页数 | 墙钟 s | 峰值 RSS KiB | 折算 s/百万页 |
|---:|---:|---:|---:|
| 1,024 | 0.264 | 568,756 | 257.87 |
| 4,096 | 0.214 | 570,772 | 52.18 |
| 8,192 | 0.314 | 573,304 | 38.36 |
| 16,384 | 0.965 | 578,568 | 58.91 |
| 32,768 | 3.871 | 588,920 | 118.12 |
| 65,536 同时到达 | 16.794 | 609,936 | 256.25 |
| 65,536 分 8 批 | 1.516 | 573,684 | 23.13 |

常规入口默认且最多每子批 8,192 页，可用 `--batch-pages` 选择更小的上限。一次进程可承载多个子批，复用设备初始化。T10 用底层接口提交显式批次。64K 同时到达探针受 NVMe 队列上限约束，有少量请求在主机等待入队。墙钟时间对机器、负载分布和批次顺序敏感，特别是大量页堆在少数 chip 的交错布局。

## 第 1 阶段：模拟器改进

本节按时间顺序记录第 0 阶段之后的模拟器改进与实验：容量、机制分析、T-PLANE、T-CMD、条带布局、`ocp` 拓扑、带宽档位、协议约束、T-CACHE、实验排查和第 8 轮审查。它们都在分支 `claude/gallant-maxwell-x9sgi0` 上分别提交，可以单独评估是否合入。

### 容量：每 plane 512 块

第 0 阶段每 plane 只配 64 块，逻辑容量约 1,560 万页，Llama-3.1-8B 在 32K 上下文、batch 16 时就会超出。这个上限来自配置，不是 MQSim 写死的。实测 MQSim 内存约为每物理页 31 B：

| 每 plane 块数 | 逻辑容量 | MQSim 峰值 RSS（1,024 plane） |
|---:|---:|---:|
| 64 | 1,560 万页（约 64 GiB 物理） | 0.57 GB |
| 256 | 6,240 万页 | 2.1 GB |
| 512 | 1.25 亿页（物理 512 GiB，与规范表 3 的数字相同；表 3 是用户容量，模型的逻辑容量扣除 7% OP 后为 476 GiB） | 4.2 GB |

默认值改为 512 块，GC 预算相应变为每 plane 124,159 页。两个 GC 边界测试仍固定使用 64 块，以保持运行时间不变。

### 机制分析模式

新模块 `hbf/analysis.py` 不运行 MQSim，只根据 CWDP 映射把每页放到 (die, plane, 偏移)，逐个 (step, layer) 计算：

- 读轮数 R：独立 plane 时为最忙 plane 的页数；同偏移联动时为每组需要的不同偏移个数的最大值；
- 最少轮数 R* = ⌈N/P⌉、plane 利用率 N/(R·P)、均衡损失 R/R*；
- 感测页数与感测放大：联动时，组内每个 plane 每轮都要感测，即使它没有要读的页；
- 64 B 突发传输字节：OCP 规范 §4.1 允许主机读突发为 64 B 到 4 KiB（64 B 的倍数，不跨页），所以主机链路上的传输可以小于整页；但 base die 与 core die 之间最小按 4 KiB 读写（§4.6 "Device Logical Unit Size"），较长的突发读由产品可选支持（§5.3.1 第 1 条）。因此这个指标只代表主机侧字节，NAND 侧仍是整页传输，感测始终是整页。

页在 plane 内的偏移有两种算法（`--placement`）。默认 `static` 按 OCP 规范：地址决定 bank、die、块和页（§4.6、图 4；§5.4.1 块内连续写、禁止跳地址；§11.4 无页级 FTL），偏移为 `lpa // 单元数`，并假定数据已在 HBF 中。`mqsim` 按 MQSim 的实际分配：每个 plane 按轨迹顺序，在每次写入、以及未写过的 LPA 首次被读时，取写前沿的下一页；加 `--prefill`（按地址顺序写满整个布局区间，含填充页）后两者相同，不加时稀疏读的页按首次读取的顺序紧凑排列，这在规范中不允许（读未写页返回错误 0x7）。一层超过子批上限被拆开时，`batch_rounds` 给出各子批轮数之和，这是与 MQSim 对照的口径；`rounds` 把整层当作一次突发。独立 plane 的轮数与已有指标 `max_unit_pages` 逐层相等，有测试核对。

**与 MQSim 逐层核对**：2 die × 8 plane，`vllm_interleaved`、`layer_contiguous` 和 `striped_contiguous`，含层数、头数不整除 plane 数的形状，independent 与 lockstep 两种规则，加或不加 T-CMD 合并窗口，共 16 组，全部先整体 prefill。物理时间线上每个写入页的 (块, 页) 都等于规范的静态偏移 `lpa // 单元数`；每层每 die 实际发出的读命令数落在 [静态分析轮数, 轮数 + 1] 之内，开合并窗口时正好相等。多 plane 配置下，读未写过的页会在运行前被拒绝（chip 当 plane 时偏移不影响时序，只计数）。

这一部分经历过两次修正：初版直接取 `lpa // 单元数`，但当时的 prefill 逐层写入、不写条带布局的填充页，MQSim 的位置因此与之不符（第二轮审查）；随后一度把分析改为跟随 MQSim 的分配，规范一致性审查（见下文 S1–S4）指出规范要求的是静态位置，于是改为按地址顺序写满整个区间，使 MQSim 与规范一致，分析默认回到静态位置。

**示例扫描**：Llama-3.1-8B 形状（32 层、8 个 KV 头、32K），先整体 prefill，再每层每头每张量均匀随机选页（种子 11），下表为 32 层合计的读轮数（括号内为均衡损失 R/R*），数据见 [evidence/stage1-analysis-sweep.csv](../evidence/stage1-analysis-sweep.csv)：

| plane 数 | 格式 | 布局 | 选页比例 | 读页 | 独立 plane | 联动 16 | 联动 32 | 联动 64 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1,024 | BF16 | layer_contiguous | 1% | 10,752 | 101 (3.2) | 332 | 461 | 664 |
| 1,024 | BF16 | layer_contiguous | 5% | 52,736 | 215 (3.4) | 789 | 971 | 1,024 |
| 1,024 | BF16 | layer_contiguous | 20% | 209,920 | 473 (2.1) | 1,024 | 1,024 | 1,024 |
| 1,024 | 2 bit | layer_contiguous | 1% | 1,536 | 58 (1.8) | 95 | 106 | 123 |
| 1,024 | BF16 | vllm_interleaved | 1% | 10,752 | 488 (15.3) | 488 | 488 | 672 |
| 256 | BF16 | layer_contiguous | 1% | 10,752 | 175 (2.7) | 841 | — | — |

几点观察（均匀随机选页，真实方法的选择有局部性，结论需用真实 trace 复核）：

1. BF16、`layer_contiguous` 的稀疏读，即使 plane 独立寻址，利用率也只有约 10–43%，原因是每层页数少于或接近 plane 数，最忙 plane 决定轮数（球入箱问题）。
2. 2 bit 格式读的页数是 BF16 的 1/7，轮数只少 1.7 倍：压缩和稀疏选择的收益在感测粒度上叠加不起来。（这是按存储页抽样的结果；按固定 token 块选择时，2 bit 连页数都基本不减，见下文"实验排查"。）
3. BF16 时同偏移联动使稀疏读的轮数增加 3–7 倍，1% 选页时感测放大达到 15–48；选页比例高到每组的每个偏移都要读时，联动和独立的差距才缩小。
4. 布局影响仍然最大：`vllm_interleaved` 每层只用 32 个 plane，独立 plane 下轮数也是 `layer_contiguous` 的 4.8 倍。

### T-PLANE：真实 die/plane 层级

> R12.0 已从 Python 配置移除 `lockstep` 读规则。涉及该规则的 MQSim 对照是历史结果，C++ 补丁与分析用的联动组估算仍保留。

第 0 阶段用"一个 MQSim chip 当一个 plane"规避了 MQSim multi-plane 的问题。源码核对发现原版 multi-plane 有三处限制：

| 问题 | 位置 | 后果 |
|---|---|---|
| 命令时间表只填了 1–4 个 plane | `ONFI_Channel_NVDDR2.h` 中 `ReadCommandTime[5]` 等 | 超过 4 个 plane 时越界读取 |
| plane 掩码为 32 位 `unsigned int` | `TSU_Base::issue_command_to_chip` | 超过 32 个 plane 时溢出 |
| 合并条件固定为页号相同 | 同上 | 只能表达同偏移规则，不能表达规范的独立寻址 |

补丁 `T-PLANE.patch` 把三张命令时间表按原版的逐 plane 增量扩展到 64 个 plane，掩码改为 64 位，并由 `HBF_T_PLANE` 选择合并规则：`independent`（任意块、页）或 `lockstep`（块号和页号都相同）；不设时保持原版。另把 t_DBSY 暴露到 XML（`ONFI_t_DBSY`，原版 500 ns）。1–4 个 plane 的表项不变；32 个 plane 以内掩码结果不变；规则在单 plane 配置下不起作用，均有测试核对。

**时序核对**：单 die 读 n 页（n = 4、8、64，t_DBSY 取 500、0、100 ns），MQSim 时延与公式

host + [cmd(1) + tR + R/B + x] + [cmd(n−1) + tR + R/B + (n−1)·x]，cmd(n) = t_CS + n·6·t_WC + (n−1)·t_DBSY + t_WB + t_RR

逐 ns 相等。第一页单独下发，是因为它到达时 die 空闲、队列里只有它一个。n = 4 时为 10,369 ns，与第 0 阶段探针一致。

**与机制分析对照**：16 die × 64 plane，8 个头、8K 上下文、均匀选 5% 的页，先整体 prefill：

| 规则 | 分析：最忙 die 的轮数 | 分析：16 个 die 的轮数之和 | MQSim 读命令数（16 个 die 合计） | MQSim 读时延 |
|---|---:|---:|---:|---:|
| chip 当 plane（对照） | 4 | — | 416（每页一条） | 21.8 µs |
| independent | 4 | 38 | 54 | 42.9 µs |
| lockstep | 8 | 122 | 133 | 61.7 µs |
| 不设（原版规则） | 8 | 122 | 133 | 61.7 µs |

16 个 die 合计的读命令数落在 [各 die 所需轮数之和, 该和 + die 数] 之内，多出的部分来自上面说的首页单独下发，有测试核对。prefill 不可省：MQSim 在首次读到一个 LPA 时按到达顺序分配物理页，不写入就读，稀疏读的页会被紧凑地分配在相同偏移上，lockstep 和 independent 会给出相同结果；按规范这种读本应返回错误 0x7，所以多 plane 配置下现在直接拒绝。

### T-CMD：HBF 命令模型

第二轮审查指出，真实层级下 MQSim 的时延基本随页数而不是随轮数变化：64 个 plane 的 ONFI 读命令要 20 + 64·150 + 63·500 + 120 = 41.2 µs，是 tR 的 10 倍；第一页到达空闲 die 时单独下发，使稀疏 decode 每层多出一条命令。补丁 `T-CMD.patch` 提供两个开关：

- `HBF_T_READ_PLANE_NS=δ`：n plane 读命令 = 单 plane 命令 + (n−1)·δ（`ONFI_Channel_NVDDR2` 构造函数）；
- `HBF_T_COALESCE_NS=W`：`TSU_Priority_OutOfOrder::Schedule` 收到新事务后先放进暂存表，不进调度队列，并登记 now + W 的事件（窗口内再到的事务只加入暂存表）；事件到时才把暂存的事务放入队列并统一下发。初版只推迟了 `Schedule` 自己的下发，通道或 chip 空闲信号仍会提前取走队列里的新事务，第三轮审查发现后改为暂存。

单 die 读 n 页，时延等于 W + cmd(n) + tR + R/B + n·x + host，n = 4、8、64 时逐 ns 相等，只发 1 条命令。同一组 16 die × 64 plane、5% 选页的对照：

| 设置 | independent 命令数 / 时延 | lockstep 命令数 / 时延 | 时延比 | 轮数比 |
|---|---:|---:|---:|---:|
| ONFI 原始命令 | 54 / 42.9 µs | 133 / 61.7 µs | 1.44 | 2 |
| 合并窗口 1 µs | 38 / 40.1 µs | 122 / 58.9 µs | 1.47 | 2 |
| 合并 + δ = 10 ns | 38 / 21.0 µs | 122 / 39.1 µs | 1.86 | 2 |
| 合并 + δ = 10 ns + 每 die 256 GB/s | 38 / 19.4 µs | 122 / 37.2 µs | 1.91 | 2 |

加合并窗口后，命令数正好等于各 die 轮数之和（38、122），逐层逐 die 的精确相等也写成了测试。δ 取多少没有公开数据，应作为敏感性参数扫描。剩下的差距来自数据逐页传出、不能与下一轮感测重叠，即缺少 cache read。

补丁改动了 T-SUSP 也改过的文件，必须在其后应用，所以新增 `hbf/patches/series` 规定顺序，构建时按它应用，并检查它列出了全部补丁。

### 条带布局与 sink_recent 负载

新增布局 `striped_contiguous`：按 `layer_contiguous` 的顺序排列区域，每层从相位 0 开始，各 (张量, 头) 区域之间留 P/(T·H) 页的间隔。区域长度是 P 的倍数时（如 32K BF16），相位正好是 t·P/T + h·P/(T·H)，即默认 K/V 时头之间错开 P/(2H)、V 与 K 相隔 P/2（SPLASH 的做法）。初版直接把每个区域补齐到这个相位，短区域（2 bit、KIVI、短上下文）因此要补大量空页，第 8 轮审查后改为固定间隔，每层补的页少于 2P（见"第 8 轮审查"）。填充页不读，但规范要求块内连续写，`--prefill` 会把它们一起写入。新增生成模式 `sink_recent`：每层每头每张量读前 `count` 个 token 加最后 `fraction` 比例的 token（StreamingLLM 式）。

32K 上下文下 `layer_contiguous` 每个头 2,048 块，正好是 1,024 的倍数，各头各张量的同一块落在同一 plane。机制分析（Llama-3.1-8B 形状、32 层、sink 4 个 token、最近 1/64）：

| 布局 | 每层读页 | 32 层轮数：独立 plane（利用率） | 联动 16 | 联动 64 | 最少轮数 |
|---|---:|---:|---:|---:|---:|
| layer_contiguous | 528 | 512（0.032） | 512 | 1,024 | 32 |
| striped_contiguous | 528 | 32（0.516） | 192 | 576 | 32 |
| vllm_interleaved | 528 | 544（0.030） | 544 | 544 | 32 |

MQSim 真实层级（16 die × 64 plane，T-CMD δ = 10 ns、窗口 1 µs，T-CACHE，prefill 后读 4 层）：

| 布局 | plane 规则 | 4 层轮数 | 每层时延 |
|---|---|---:|---:|
| layer_contiguous | independent | 64 | 72.0 µs |
| striped_contiguous | independent | 4 | 8.9 µs |
| layer_contiguous | lockstep | 128 | 142.3 µs |
| striped_contiguous | lockstep | 72 | 80.7 µs |

条带化在 plane 独立寻址时效果最好（轮数降到下限）；在 lockstep 下也有效，但幅度小得多：每层 32 → 18 轮，因为联动要求同一轮读同一偏移，条带化把各头的页分散到不同 plane，却不能让它们的偏移对齐。此前版本写的是"lockstep 下轮数不变（128 轮）"，那是 prefill 没有写填充页、MQSim 压紧偏移造成的假象（规范一致性审查 S3），已按规范的静态位置重测。

### 规范示例拓扑 `ocp`

按规范图 4（p23）的例子新增命名拓扑 `ocp`：每个主机通道 2 条 core die 通道 × 每通道 2 个 die × 每 die 16 个 bank，16 个主机通道共 1,024 个 bank；MQSim 中为 32 通道 × 2 chip × 16 plane，plane 规则 independent。`Config.address_map = "ocp"` 按规范排列地址：4 KiB 单元在主机通道间交织（图 3，n = 6）；通道内低 4 位为 bank、再 2 位为 die（§4.6）；die 0、2 在 core die 通道 0，die 1、3 在通道 1（图 4）。`Config.device_lpa` 把这个顺序换算成 MQSim CWDP 下的 LPA，`host_lpa` 是其逆；测试逐个核对图 4 中的位置、双射性，以及 MQSim 物理时间线上每个写入页的 (通道, chip, plane, 偏移)。

机制分析中，`ocp` 每个 die 的 16 个 bank 与 16×64 中"同一通道、相邻 16 个 chip"恰好是同一组单元，所以独立 plane 和 16 联动的轮数两者完全相同（Llama-3.1-8B 形状、32K：5% 均匀选页 215 / 789 轮，sink_recent 512 / 512 轮，条带布局 32 / 192 轮）。两者的差别在 MQSim 的总线结构：`ocp` 是 32 条通道各挂 2 个 die，16×64 是 16 条通道各挂 64 个 chip。

### 规范带宽档位

规范表 4（p16）的三档用户带宽为 0.384、1.536、3.072 TB/s（UCIe 8、16、32 GT/s）。原先的配置检查要求 4 KiB 能被"2 × 每通道宽度"整除，16 通道时每通道 24、96、192 GB/s 都被拒绝。MQSim 的传输时间是 `bytes / width / 2` 个 2 ns 周期，按整数截断；现在 `Config.transfer_ns` 采用同样的算法，并用 `transfer_error` 给出偏差：

| 档位 | 每通道（16 通道） | 传输时间 | 精确值 | 误差 |
|---|---:|---:|---:|---:|
| 0.384 TB/s | 24 GB/s | 170 ns | 170.67 ns | −0.4% |
| 1.536 TB/s | 96 GB/s | 42 ns | 42.67 ns | −1.6% |
| 3.072 TB/s | 192 GB/s | 20 ns | 21.33 ns | −6.25% |

三档的单页读时延与"命令 + tR + R/B + 传输 + 主机"逐 ns 相等，有测试核对。`ocp` 拓扑有 32 条通道，三档为每通道 12、48、96 GB/s，误差 −0.4%、−1.6%、−1.6%。整除时（如默认的 64 GB/s）公式与原先完全相同。规范的档位指主机侧链路，MQSim 的通道是 NAND 侧总线，两者不是同一个量；1,024 GB/s 的默认值来自 SPLASH。

### 协议约束：命令额度、64 B 读与主机链路

HBF-EventLab（sjtu-epcc，按 OCP 规范实现的事务级模拟器）中观察到一个此前没有建模的机制：读的并行度不仅受 bank 限制，还受主机协议限制。规范依据：

- §5.3.1 第 1 条（p56）："All Read requests are 64-byte granularity; however, the host shall send 64 read commands to retrieve the complete 4KiB data with different AXI IDs. Or if product support burst read then send burst read with burst length (0-63)."；§4.1（p15）：读突发为 64 B 的倍数、64 B 对齐、不跨 4 KiB 页，可从页内任意 64 B 处开始。
- MOCS（§5.9.2.1 p70、§5.9.2.3 p71）：base die 命令队列能同时容纳的命令数，取值 1 或 256–16,384 的 2 的幂。该寄存器描述 "the Base Die UCIe Channel"，所以额度按主机通道计。一个 UCIe 通道内的多个虚拟 AXI 接口是否分摊额度，规范没有规定。
- §5.3.1 第 5a、5b、7、8 条（p57）：cache 命中的读立即返回；未命中时，前一次该 bank 的读完成后才感测；每个 bank 有两个 cache 缓冲。
- 主机链路（§5.1.2.1–5.1.2.3，p29–35）：每个 UCIe 模块的系统读写吞吐为 48、94、188 GB/s（档位 1、2、3）；档位 1 最多 8 个模块、堆叠高度 8（合计 0.384 TB/s），档位 2、3 最多 16 个。规范没有说明是否按方向计，这里按读方向计。

分析模式新增可选的 `Protocol(mocs, read_burst, read_unit, host_order, ucie_grade, group_sense)`（CLI：`--mocs`、`--read-burst`、`--read-unit page|wanted`、`--host-order fcfs|trigger`、`--ucie-grade 1|2|3`、`--group-sense arrived|whole`）：

- 每页的读命令数：整页读为 64 条（支持突发时 1 条）；只读需要的 64 B 段时为段数（支持突发时为连续段数）。
- 主机发送顺序：`fcfs` 把一页的全部命令一起排队，已放行的命令在该页感测期间占着额度，放不下的随后作为 cache 命中返回（HBF-EventLab 默认主机的做法）；`trigger` 先为每页发一条 64 B 读触发感测，等数据进入 cache 后再发其余命令，它们作为 cache 命中立即返回，感测期间每页只占 1 个额度。两种都符合规范。
- 轮数按主机通道贪心调度：每轮每个 bank（或联动组）最多感测一个偏移，每个主机通道该轮占用的额度不超过 MOCS。一页只要有一条命令进入队列就开始感测；放不下的其余命令在感测完成后进入，作为 cache 命中返回，不再占感测轮（§5.3.1 第 5a、7 条；HBF-EventLab 核对见下表）。联动组由 `group_sense`（`--group-sense`）决定，这是规范和 HBF-EventLab 都没有给出的建模假设：默认 `arrived` 只感测命令已到的页，同一偏移其余的页要再感测一次；`whole` 在第一条命令到达时感测整组（megaplane），其余页都是 cache 命中，`trigger` 主机每个偏移只需一条命令。每项额度相同时，结果等于下界 max(最长 bank 队列, ⌈项数 / ⌈MOCS / 每项额度⌉⌉)，有随机测试核对，复审时另用约 2.9 万例穷举核对（一次性脚本，未入库）；额度不均匀时（`wanted` 读、联动组）是可达到的上界。
- 链路下界：每个主机通道一轮 tR 最多传 档位吞吐 × tR 字节的读数据，`link_rounds` 为最忙主机通道的数据量除以这个值；"全部约束下的轮数" 取两者的较大者。
- `cwdp` 拓扑一律按规范的 16 个主机通道计（64×16、256×4 的 MQSim 通道按模 16 归并），否则额度会被放大 4 倍、16 倍。

**与 HBF-EventLab 核对**（`ocp` 几何：16 主机通道 × 4 die × 16 bank，4 KiB 交织，感测 4.096 µs，`--burst` 写、64 B 读；感测波次由统计 JSON 的 `bank_operations` 计出。最初几组探针的档位为 2 或 3，输入、配置（档位 3）、重跑脚本和重跑结果见 [evidence/eventlab/](../evidence/eventlab/)，重跑的波次与下表一致）：

| 负载 | 设置 | HBF-EventLab | 本模型 |
|---|---|---|---|
| 128 页（lpa 0–127，每主机通道 8 页在 8 个 bank） | MOCS 256，自然顺序 | 8.43 µs，2 波（5 + 3 页） | 2 轮 |
| 同上 | MOCS 1024 | 4.54 µs，1 波 | 1 轮 |
| 同上 | MOCS 256，先发触发命令 | 4.31 µs，1 波 | 1 轮（trigger） |
| 32 页在主机通道 0 的 8 个 bank（每 bank 4 页） | MOCS 256，自然顺序 | 28.90 µs，7 波（每波最多 5 页） | 8 轮 |
| 同上 | MOCS 256，先发触发命令；或 MOCS 1024 | 16.60 µs，4 波（bank 下界） | 4 轮 |
| 8 页在主机通道 0 的 8 个 bank（`burst4096` 写入） | MOCS 1，自然顺序 | 33.17 µs，8 次感测 + 504 次 cache 命中 | 8 轮 |
| 同上 | MOCS 256，自然顺序 | 8.31 µs，2 波 | 2 轮 |

`fcfs` 下模型偏保守一轮左右：它让额度在整轮内占用，而 HBF-EventLab 每条命令的响应送达就释放额度，一波能多放一页。

**扫描**（`ocp`，Llama-3.1-8B 形状、32 层、32K；32 层合计轮数，括号内为利用率；数据见 [evidence/protocol-credit-scan.csv](../evidence/protocol-credit-scan.csv)）：

| 负载 | 布局 | 无协议约束 | fcfs，MOCS 256 | fcfs，MOCS 1024 | MOCS 256 + 读突发 | trigger，MOCS 256 |
|---|---|---:|---:|---:|---:|---:|
| BF16，5% 均匀选页 | layer_contiguous | 215（0.24） | 971（0.053） | 256（0.20） | 215 | 215 |
| BF16，sink_recent | layer_contiguous | 512（0.032） | 512 | 512 | 512 | 512 |
| BF16，sink_recent | striped_contiguous | 32（0.52） | 384（0.043） | 96（0.17） | 32 | 32 |
| 2 bit，5% 均匀选页 | layer_contiguous | 75（0.087） | 166（0.039） | 75 | 75 | 75 |
| BF16 稠密，1 层 | layer_contiguous | 32（1.0） | 512 | 128 | 32 | 32 |

链路档位（trigger，MOCS 256）：以上稀疏负载在三个档位下都不受链路限制；稠密一层在档位 1 下需要 44 轮（每主机通道每轮 64 页 × 4 KiB = 256 KiB，48 GB/s 要 5.46 µs，超过 tR），档位 2、3 仍为 32 轮。档位 1 的数字按 16 个主机通道逐通道计算；规范的档位 1 最多 8 个 UCIe 模块，16 通道的 `ocp` 几何在档位 1 下不是规范配置。

结论：

1. 命令额度是否成为瓶颈，**取决于主机的发送策略**，不是规范强加的限制。主机若把每页的 64 条命令一起排队（fcfs），MOCS 256 下稀疏读轮数增加约 4.5 倍、条带布局的优势几乎消失；主机若先发一条触发感测（trigger），或产品支持读突发，限制消失；只把 MOCS 提到 1024 时，均匀选页基本恢复（256 对 215），但页集中在每主机通道少数 bank 的负载仍受额度限制（条带 sink_recent 96 对 32，稠密一层 128 对 32）。条带布局在 fcfs 下的损失有一部分来自对齐：间隔为偶数时，一层各区域的同一块落在同一个主机通道上；`striped_staggered` 把间隔改为奇数，sink_recent 从 384 降到 288 轮（第 8 轮审查）。
2. 只读需要的 64 B 段只在 fcfs 下有作用（减少命令），均匀选页时帮助有限，sink_recent 的窗口边缘页受益（384 → 256 轮）。
3. 稠密读在档位 1 下受主机链路限制，档位 2、3 下仍是 bank 受限。

模型的简化：一轮按 tR 计，额度在轮末全部释放；cache 命中不计时间（MOCS 1 时每页 63 次命中要串行往返，HBF-EventLab 中约 0.8 ns 一次，若真实往返在 10 ns 量级，每轮约多 15%）；主机可在同一主机通道内任意重排请求；普通读和批量读窗口（§5.3.2）只影响每轮延迟，不改变轮数，没有建模；每 bank 两个 cache 缓冲在"每轮每 bank 感测一页、回传快于 tR"时不构成额外限制，档位 1 下的稠密读除外。

**审查记录**（协议约束上线后，由子代理对照规范并用 HBF-EventLab 复现审查）：

| # | 问题 | 处理 |
|---|---|---|
| P1 | 初版假定一页的 64 条命令在感测期间都占额度，并据此得出"MOCS 256 时额度先于 bank 成为瓶颈"；HBF-EventLab 实测，先发触发命令时没有额外轮次 | 新增 `host_order`（fcfs / trigger），结论改写为"取决于主机发送策略" |
| P2 | 需要额度超过 MOCS 的项被一次放行，出现"只受额度限制的轮数"大于"全部约束下的轮数" | 初版改为超额项分几轮放行，每段各算一轮感测；之后的实验发现这不对（见下一条），已改为第一条命令进入即开始感测、其余为 cache 命中，额度下界相应改写 |
| P7 | （实验中发现）分段放行让每段都重新等一次 tR：MOCS 1 时每页算 64 轮。HBF-EventLab 在 MOCS 1 下 8 页只用 8 次感测（33.2 µs），其余 504 条命令都是 cache 命中；MOCS 256 下 7 页 × 40 条命令一波完成（4.22 µs） | 改为一页只感测一次；`wanted` 读允许部分放行，sink_recent 的 fcfs 结果 288 → 256 轮；新增 HBF-EventLab 对照测试和"额度下界不超过轮数"的随机测试 |
| P8 | （复审）P7 初版把"一次感测"也用于联动组，但 HBF-EventLab 没有联动组，无从验证；`trigger` 下联动项的额度也与该语义不一致 | 新增 `group_sense`：默认 `arrived`（联动组恢复修改前的结果），`whole` 作为可选假设并改为每个偏移一条触发命令 |
| P3 | `cwdp` 拓扑把每个 MQSim 通道当作主机通道，64×16、256×4 的额度被放大 4、16 倍 | 一律按 16 个主机通道计 |
| P4 | 额度不均匀时贪心不保证最优（小规模穷举中 6% 的实例多 1–2 轮） | 文中注明为上界 |
| P5 | 未记录 HBF-EventLab 的配置 | 已补充 |
| P6 | 没有考虑主机链路带宽 | 新增 `ucie_grade` 链路下界 |

### T-CACHE：cache read

原版 MQSim 的读要等全部页传出后 chip 才回到空闲，感测和传输不能重叠。补丁 `T-CACHE.patch`（`HBF_T_CACHE`）对用户读实现双缓冲：

- 感测完成时（`handle_ready_signal_from_chip`），这批页的命令和事务移入一个独立的 cache 记账项，die 的记账项立即释放；
- TSU 判断能否发读时（`service_read_transaction`），若该 chip 没有正在感测的 die、没有正在传的命令、每个 die 等待传出的批次都不超过 1 个，就视为空闲；
- 每传完一页（以及感测刚完成、通道空闲时），先做一次"cache 优先"调度：这一轮只允许向上述 cache 就绪的 chip 发读命令，然后继续传排队的数据。写、擦除和其他 chip 的命令仍按上游顺序排在数据传出之后。初版让任何命令都插到数据传出之前，读写混合时读反而慢 5.5%，第三轮审查发现后收窄；
- 某批数据全部传出后删除对应的 cache 记账项。

时序逐 ns 核对（1 die，T-CMD δ = 10 ns、窗口 500 ns；关闭/打开 T-CACHE）：

| 场景 | 关闭 | 打开 | 手算 |
|---|---:|---:|---|
| 1 plane 读 4 页 | 17,881 | 17,689 | 每页只藏住 64 ns 传输 |
| 64 plane × 4 轮，64 GB/s（感测受限） | 37,029 | 24,741 | 500 + 920 + 4·4116 + 3·920 + 64·64 + 1 |
| 64 plane × 3 轮，16 GB/s（传输受限） | 64,761 | 56,529 | 第三轮命令在 22,840 ns 才发出，即第一批传完、cache 空出之后 |

物理时间线上的 `ready` 事件在 cache 路径中也会记录。另有 6 组随机读写混合测试（多 chip、多 die、批次重叠，开关 T-CACHE 各跑一遍），检查全部请求完成、同一 die 的感测不重叠、数据传出不早于感测结束。

cache read 不改变轮数：16 die × 64 plane、lockstep、10% 选页时，开关前后读命令数相同且等于分析轮数，时延下降。目前只覆盖用户读；映射读和 GC 读仍走原路径，并要求不开挂起（与 T-SUSP 的交互未验证）。

不开 T-CACHE 时，真实层级下的时延反而高于"chip 当 plane"，原因是上游 MQSim 没有 cache read：一轮 multi-plane 读要等全部页依次传完，die 才能开始下一轮，每轮约为 cmd(n) + tR + n·x，命令和传输都不能与感测重叠；而 chip 当 plane 时各 plane 的命令和传输可以与其他 plane 的感测交错。上面的 T-CACHE 补丁补上了这一点。

### 实验排查：MQSim 对照、选择粒度与发现的问题

在 `ocp` 拓扑上补跑了一轮实验，核对分析模式与 MQSim 是否一致，并找不合理的地方。

**MQSim 与分析轮数**（`ocp`，2 层、32K、`--fraction 0.05`（均匀选页与 sink_recent 的近期窗口都用它）、整体 prefill，T-CMD 每多一个 plane 0 ns、合并窗口 1 µs、T-CACHE；数据见 [evidence/mqsim-vs-rounds.csv](../evidence/mqsim-vs-rounds.csv)）：

| 布局 | 负载 | 分析轮数（独立 / 联动 16） | MQSim independent（µs/层，÷ tR） | MQSim lockstep（µs/层，÷ tR） |
|---|---|---:|---:|---:|
| layer_contiguous | 5% 均匀选页 | 6–7 / 26 | 27.9–32.3（6.8–7.9） | 115.7–116.0（28.2–28.3） |
| layer_contiguous | sink_recent | 16 / 16 | 72.4（17.7） | 72.4（17.7） |
| striped_contiguous | 5% 均匀选页 | 6–7 / 25 | 27.9–32.4（6.8–7.9） | 111.7–111.8（27.3） |
| striped_contiguous | sink_recent | 2 / 7 | 13.2（3.2） | 32.9（8.0） |

MQSim 的每层时延约为（分析轮数 + 0.8 至 2.3 轮）× tR，多出的是命令、最后一轮的传出和 1,024 GB/s 下核心通道的传输。两种规则的排序和倍数与分析一致。稠密读时核心通道带宽开始起作用：1 层 8K 稠密读的分析下界为 8 轮（32.8 µs），MQSim 在 1,024 GB/s 下为 42.3 µs，3,072 GB/s 下为 37.6 µs。分析模式只计主机链路，不计核心通道带宽；`ocp` 预设沿用 SPLASH 的 1,024 GB/s，不是规范的三档之一（384、1,536、3,072），需要时用 `--aggregate-gb-s` 指定。

**选择粒度**：原有的 `uniform_pages` 按存储页抽样，且每个张量各自抽。这有两个后果：一是选择单位随压缩变大，2 bit 的一页有 128 个 token，BF16 只有 16 个；二是同一头的 K 和 V 读的是不同的 token。真实的稀疏方法（如 Quest）按固定的 token 块选择，同一头的 K、V 读同一批 token。新增 `uniform_tokens` 模式（`--select-tokens`，默认 16）：每个 (step, 层, KV 头) 选 `fraction` 的 token 块，所有张量读这些 token。Quest 按 query 头选择，GQA 下一个 KV 头要读同组各 query 头所选块的并集，相当于更高的比例，这里没有区分。对比如下（`ocp`、32 层、32K、8 个 KV 头，32 层合计，5 个种子的平均；最小、最大值见 [evidence/selection-granularity.csv](../evidence/selection-granularity.csv)）：

| 格式 | 选择 | 比例 | 读页 | 独立 plane 轮数（layer_contiguous / striped / staggered） | 联动 16 轮数（同左） |
|---|---|---:|---:|---:|---:|
| BF16 | 按页 | 1% | 10,752 | 103.4 / 104.4 / 106.6 | 325.4 / 323 / 333.8 |
| BF16 | 按 16-token 块 | 1% | 10,752 | 153.6 / 97.8 / 104.6 | 407.6 / 298.4 / 309.8 |
| BF16 | 按页 | 5% | 52,736 | 215.2 / 214.4 / 217 | 779.6 / 795.2 / 790.2 |
| BF16 | 按 16-token 块 | 5% | 52,736 | 298.8 / 206.6 / 213 | 861.6 / 763 / 775.6 |
| 2 bit K、V | 按页 | 1% | 1,536 | 53.8 / 49 / 49 | 91.6 / 95 / 93.8 |
| 2 bit K、V | 按 16-token 块 | 0.1% | 1,530 | 74.4 / 43.6 / 47 | 121.6 / 83.8 / 85.2 |
| 2 bit K、V | 按 16-token 块 | 0.3% | 3,548 | 98.8 / 62.4 / 66 | 128 / 121.8 / 122.2 |
| 2 bit K、V | 按 16-token 块 | 1% | 10,382 | 128 / 85.4 / 91.2 | 128 / 159.8 / 159.8 |
| 2 bit K、V | 按 16-token 块 | 5% | 44,314 | 128 / 128 / 134 | 128 / 160 / 160 |
| KIVI（K 2 bit、V BF16） | 按页 | 1% | 6,144 | 82 / 83 / 84.4 | 218.4 / 219.8 / 217 |
| KIVI（K 2 bit、V BF16） | 按 16-token 块 | 1% | 10,567 | 100.4 / 100.2 / 99.6 | 257 / 264.2 / 262.6 |
| KIVI（K 2 bit、V BF16） | 按 16-token 块 | 5% | 48,525 | 188 / 193 / 196 | 494.8 / 519 / 521.6 |

按 16-token 块选择时，读放大约为 BF16 1.0、2 bit 7.7（1%）和 6.7（5%）、KIVI 1.75（1%）。

结论：

1. 按 token 块选择时，**2 bit 压缩几乎不减少读页数**（1% 时 10,382 对 10,752），每页只用到约 1/8。"2 bit 读的页是 BF16 的 1/7"只在按存储页抽样时成立，相当于选择粒度随压缩放大 8 倍。上文示例扫描的第 2 条结论据此修正：压缩与稀疏的收益在感测粒度上叠加不起来，按 token 选择时连页数都基本不减。
2. **BF16 下，K、V 同选让 `layer_contiguous` 变差，条带布局的作用变明显**：32K BF16 时，同一块的 K、V（以及各头的同一块）都在同一个 plane，一起读就排在一起；独立 plane 轮数从按页抽样的 103 升到 154（5% 时 215 → 299），条带布局把各头错开、V 放到半个器件之外，保持 98（207）。按页抽样时两种布局几乎没有差别，掩盖了这一点。这一结论**只对 BF16 成立**：KIVI 的 K、V 每页 token 数不同，`layer_contiguous` 本来就不对齐，条带布局与它持平（1% 时 100 对 100，联动时 264 对 257）；2 bit 独立 plane 在比例 ≤ 1% 时条带布局更好（1% 时 128 对 85），联动时更差（1% 时 128 对 160）。（第 8 轮审查前的条带规则会把短区域补齐到固定相位，2 bit 联动曾为 193，KIVI 也更差；数字已按新规则重算，见"第 8 轮审查"。）
3. 2 bit、`layer_contiguous` 时每层 4,096 页，每个 plane 正好 4 页：头 h 与头 h+4 的同一块 K、V。K、V 同选使每个被选的块在一个 plane 上占 2 页，若头 h 与头 h+4 恰好选中同一个 128-token 页，该 plane 就要读满 4 页。比例 ≥ 1% 时几乎每层都会发生，轮数饱和在 128（每层 4 轮）；比例更低时轮数下降（0.1% 为 74，0.3% 为 99）。

**发现并已修正的问题**：

| # | 问题 | 后果 | 处理 |
|---|---|---|---|
| X1 | 协议模型对放不下的项分段放行，每段都算一轮感测 | MOCS 1 时每页算 64 轮（HBF-EventLab 实测每页约 1 个 tR） | 见上文 P7、P8 |
| X2 | `uniform_pages` 的选择粒度随压缩变化，K、V 各自抽样 | 高估压缩收益；BF16 下低估条带布局的收益 | 新增 `uniform_tokens`；原模式保留，文档注明 |
| X3 | MQSim 结果表中的"MQSim 估算"按每页一条命令计算 | 多 plane 拓扑下 MQSim 与估算之比在 0.39–4.0 之间：最忙 plane 决定时延时（独立 plane、命令开销 0）接近 1，通道项决定时（每页记一条命令，而 MQSim 一条命令覆盖整个 die）或 lockstep 时偏差很大 | 多 plane 时不给出估算（显示"—"），用分析轮数代替；chip 当 plane 时不变 |
| X4 | 报告的机制分析表只有整层轮数 | 层被拆成子批时与 MQSim 不可比（8192 页按 100 页一批：整层 8 轮，子批合计 82 轮），而协议约束表按子批计 | 表中增加"子批轮数"列 |
| X5 | `same_unit`、`hot_unit` 等模式要的页超出布局时报"Invalid logical access" | 看不出原因 | 改为说明哪个单元的第几页超出布局 |

未修改、只记录的事项：分析模式不计核心通道带宽（见上）；`--topology 24x4` 等通道数不整除 1,024 GB/s 时报错，需要同时给出 `--aggregate-gb-s`。

### 第 8 轮审查：四个子代理的实验与审查

四个子代理分别负责 MQSim 实测、分析模式实验与代码审查、研究方向调研、文档与规范引用核对。下面是核实后的结论和处理。

**MQSim 实测**：在 `ocp`、`16x1 --planes 64`、`4x1 --planes 16` 和三种 chip 当 plane 的拓扑上，共跑了约 60 次 MQSim。覆盖多步、子批拆分、`uniform_tokens`、2 bit 与 KIVI、`write_then_read`、四档带宽、两种 plane 规则，以及 T-CMD、T-CACHE 的开关组合。

- 物理时间线上没有发现违例：同通道上命令与数据不重叠，同一 die 的感测不重叠，数据传出不早于就绪。
- 没有一层低于物理下界。
- 小规模时延与手算逐 ns 相等，例如 `4x1 --planes 16` 的 13 轮为 1 + 13 × 4,406 + 16 + 1 ns。

**发现与处理**：

| # | 来源 | 问题 | 处理 |
|---|---|---|---|
| R1 | MQSim | T-CACHE 的 cache 优先调度只允许向 cache 就绪的 chip 发读命令，完全空闲的 chip 要等排队的数据全部传完。chip 当 plane、每通道 64 个 chip 时，开 cache read 反而更慢：16x64 稠密 8K 时为 200,778 ns，不开为 184,612 ns；稀疏读也慢 7–9% | 空闲 chip 在这一轮也可以发读命令，同一用例降到 181,264 ns；写和擦除仍不插到排队的数据前面。其他配置逐 ns 不变；新增回归测试 |
| R2 | 分析 | 条带布局的相位不考虑区域长度：短区域被补齐到固定相位，2 bit 32K 时 span 是页数的 4.2 倍（32 头时 16 倍），联动轮数虚高；KIVI 的 K 区域挤在约一半 plane 上，稠密读为下界的 2 倍 | 改为每层从相位 0 开始、区域之间留固定间隔。32K BF16 的相位不变，每层补的页少于 2P，稠密读至多比下界多 2 轮。2 bit 与 KIVI 的数字已重算 |
| R3 | 分析 | 间隔为 64 或 512（16 的倍数）时，一层各区域的同一块都在同一个主机通道上，fcfs 额度下条带布局的收益被抵消 | 新增 `striped_staggered`（奇数间隔）：fcfs、MOCS 256 下 sink_recent 从 384 降到 288 轮（等于均衡下界）；均匀选页 971 对 986，不占优。不改默认布局 |
| R4 | 方向调研、分析 | 只给 `--ucie-grade`、`--read-unit` 等参数时，会隐式施加 MOCS 256、fcfs 的额度限制 | 不给 `--mocs` 时不限额度 |
| R5 | MQSim | 分析模式不计核心通道带宽：384 GB/s 稠密读时 MQSim 为 23.6 tR，分析只给 8 轮 | 新增"核心通道下界轮数"（`channel_rounds`，每通道页数 × 传输时间 ÷ tR）：ocp 稠密 8K 在四档下为 22、8、6、3 轮 |
| R6 | MQSim | 合并窗口取 1 µs 是纯开销：一个子批同时到达，1 ns 的窗口就能完全合并（命令数相同），每层却多出 0.24 tR | README 示例改为 `--coalesce-ns 1`；已有表格保留 1 µs 的口径 |
| R7 | 分析 | `ceil(blocks * fraction)` 受浮点误差影响，100 × 0.07 会选 8 块 | 先取整到 9 位小数再向上取整 |
| R8 | 分析 | 按单元生成的模式在条带布局上会取到填充页并报错 | 跳过填充页，取该单元的下一页 |
| R9 | 分析 | base 不是单元数的倍数时，prefill 后 MQSim 的位置与静态偏移不一致，ocp 的 `unit_lpa` 也会出错 | 两处都要求 base 对齐，否则报错 |
| R10 | 文档、MQSim | 报告抬头看不出多 plane 配置和开关；prefill 行写"读页 0"却有时延；`pip install` 的包缺 `patches/series`；`--layers 0` 时打印 traceback；输入错误会留下空的输出目录 | 都已修正 |
| R11 | 文档 | T9 不拆分表的墙钟时间与证据文件不符；协议结论 1 把"MOCS ≥ 1024"说成限制基本消失；档位 1 最多 8 个 UCIe 模块没有写；若干过时描述、规范小节号与种子 | 按证据文件和规范原文更正 |

**建模局限，未修改**：

- T-CACHE 要求 die 空闲后才接收下一条命令，所以开 cache 时每轮多付一次命令时间（约 310 ns，即 tR 的 7.6%）。这与 ONFI 的 cache read 一致；HBF 的 base die 有命令队列，可以在感测期间预先送达命令。
- 子批拆分后，每个子批各付一次感测加传输的尾巴（`batch_rounds` 已反映）。
- 通道数少于 16 的 cwdp 拓扑按通道数计主机通道（8x128 只有 8 份 MOCS 额度），这样联动组不会跨主机通道。
- 在 64x16、32x32 上，一个联动组就是一条 MQSim 通道，条带布局在 lockstep 下不起作用。"条带在 lockstep 下也有效"依赖拓扑。

## 第 2 阶段 A：带宽不足与压缩收益

这一阶段回答研究计划五个问题中的第 1 项（HBF 带宽不足的表现）、第 2 项（KV 压缩能把有效带宽提高多少），以及第 5 项中读路径上的冲突。写路径上的冲突和寿命（第 3、4 项）在阶段 B。

为此新增了四块能力，用法见 README：
- numpy 分析引擎；
- 读时间估计（`--timing`）；
- KV 存储格式（`--format`、张量窗口与层级）；
- 系统级评估（`--model`、`--gpu`、`--batch`、`--stacks`）与扫描脚本（`python -m hbf.sweep`）。

设计由两个子代理先讨论定案，一个负责方案，一个负责参数调研。实现分工：GPU 模型和扫描脚本由子代理完成，其余由主代理完成。审查与修正见本节末尾。

### 方法与设定

**读时间**
- `est_ns` 按核心通道逐轮累加命令、感测、R/B 和传输，并计入 cache read 的重叠。
- `bound_ns` 是理想下界。
- 估算用第 8 轮保存的 79 个 MQSim 层逐层核对过（[evidence/time-calibration.csv](../evidence/time-calibration.csv)）：在 HBF 命令模型（`--read-plane-ns 0 --coalesce-ns 1 --cache-read`）、tR = 4,096 ns 下，误差不超过 4.7%，估算从不比 MQSim 高出 0.1% 以上。
- 没有合并窗口的那一组少算约 14%：MQSim 让第一页单独下发，多出一轮。
- 其余设定不在校准范围内，报告中会标为"未经验证"。

**系统级**
- GPU 用 B200 预设：BF16 稠密 2,250 TFLOP/s，HBM 8 TB/s，180 GB。
- 效率系数是假设：compute_eff 0.5，memory_eff 0.8。
- 线性层和 lm_head 按 roofline 计时。注意力计算量按被注意的 K、V 元素数计算。
- TPOT 按"每层 pre + max(HBF 读, 注意力) + post"累加（`serial`、`stream`）。
- HBM 基线：同一格式的 KV 全部从 HBM 读，并检查 HBM 放不放得下。

**批**
- `--batch B` 把一个 stack 上的 ceil(B/N) 个请求按层优先排成额外的 KV 头。各请求上下文相同，这是批的近似。
- `--stacks N` 把请求分到 N 个 stack 上。

**模型与配置**
- 模型取 Llama-3.1-8B 和 70B 的形状。
- 拓扑为 `ocp`，使用 HBF 命令模型，除另注外为条带布局。

数据见 [evidence/phase2a/](../evidence/phase2a/)（四个扫描的汇总表）。完整表格由 `python3 evidence/scripts/phase2a_tables.py` 生成，网格在 [evidence/grids/](../evidence/grids/)，四个扫描共 1,140 个点，3 进程并行约 15 分钟。

### 第 1 项：带宽不足的表现

单个 stack，B200，稠密读，tR 4,096 ns，核心通道合计 1,024 GB/s，每步时间（ms）：

| 模型 | 上下文 | B | HBF 读（估算） | 理想下界 | TPOT（HBF） | TPOT（KV 在 HBM） | HBF/HBM | GPU 等待占比 | HBM 放得下 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8B | 8K | 1 | 1.26 | 1.05 | 3.60 | 2.51 | 1.43 | 0.36 | 是 |
| 8B | 8K | 32 | 36.23 | 33.55 | 38.57 | 7.71 | 5.00 | 0.94 | 是 |
| 8B | 32K | 4 | 18.18 | 16.78 | 20.52 | 5.03 | 4.08 | 0.89 | 是 |
| 8B | 32K | 32 | 144.51 | 134.22 | 146.85 | 23.82 | 6.17 | 0.98 | 是 |
| 8B | 128K | 16 | 288.88 | 268.44 | 291.23 | 45.29 | 6.43 | 0.99 | 否 |
| 70B | 8K | 1 | 3.15 | 2.62 | 24.87 | 22.14 | 1.12 | 0.13 | 是 |
| 70B | 32K | 4 | 45.45 | 41.94 | 67.16 | 28.43 | 2.36 | 0.68 | 否 |
| 70B | 128K | 4 | 180.80 | 167.77 | 202.52 | 48.56 | 4.17 | 0.89 | 否 |

1. **单个 stack 读 KV 的时间 ≈ 读的字节数 ÷ 1 TB/s 乘一个开销系数，所有点都受 bank 感测限制。**
   - 开销系数是估算与理想下界之比，即命令和最后一轮传出的开销：KV 较大时约 1.08，8K、B=1 这类读页少的点到 1.20。
   - 核心通道从 1,024 GB/s 提到 3,072 GB/s，读时间只少 0.1 ms 左右。1,024 GB/s 恰好等于 1,024 个 bank × 4 KiB ÷ 4.096 µs，降到 384 GB/s 才会受核心通道限制（第 1 阶段"规范带宽档位"）。
   - tR 减半，读时间也大约减半。例如 8B、32K、B=1、核心通道 3,072 GB/s：4.55 → 2.46 ms（1.85 倍）。
   - 所以在 tR = 4.1 µs 的假设下，瓶颈在 NAND 感测，不在 UCIe 档位 3。
2. **TPOT 由 HBF 主导。**
   - 每步读的 KV 达到约 4 GiB（8B：8K、B=4，或 32K、B=1）时，GPU 有 2/3 以上的时间在等 HBF；1 GiB（8K、B=1）时为 36%。128K、B=16 时达到 99%。
   - 与 KV 放 HBM 相比，单个 stack 慢 1.1–6.4 倍。上限约为 HBM 有效带宽 6.4 TB/s 与单 stack 约 1 TB/s 之比；tR = 8.2 µs 时可到 12 倍。
   - 70B 的权重读取时间长，KV 较小时比值接近 1。
3. **HBF 的价值在容量。**表中"HBM 放得下 = 否"的点，KV 全放 HBM 已经不可行，例如 8B 的 128K、B=16，以及 70B 的 32K、B=4。
4. **每个 GPU 配 8 个 stack（SPLASH 的设定）时，HBF 与 HBM 基线大致相当。**

   | 模型 | 上下文 | B | HBF 读 | TPOT serial/stream | TPOT prefetch:1 | TPOT（KV 在 HBM） | HBM 放得下 |
   |---|---:|---:|---:|---:|---:|---:|:---:|
   | 8B | 32K | 32 | 18.18 | 20.52 | 24.38 | 23.82 | 是 |
   | 8B | 128K | 64 | 144.51 | 146.85 | 178.65 | 174.14 | 否 |
   | 70B | 32K | 64 | 90.56 | 112.28 | 130.20 | 129.09 | 否 |

   - 在 serial/stream 下，HBF 比 HBM 快 1–16%，但这部分来自效率不对称：HBM 按 0.8 折算，HBF 用的是带命令开销的估算。所以应理解为同一量级。
   - prefetch 反而比 serial 慢。预取的数据要先写进 HBM 再读出来，读回的流量和 KV 全放 HBM 一样多。只有注意力直接消费 HBF 送来的页（`stream`）时，HBF 的带宽才能叠加到 HBM 之上。这一点决定了 HBF 的收益能不能兑现，需要在 GPU 一侧确认可行性。
5. **布局与协议（8B、32K、B=4、单 stack，3 个种子的平均）。**

   | 读模式 | 布局 | 协议 | HBF 读 | bank 轮次利用率 | 瓶颈 |
   |---|---|---|---:|---:|---|
   | 稠密 | 条带 | 不限 | 18.18 | 1.000 | bank |
   | 稠密 | vllm_interleaved | 不限 | 288.77 | 0.062 | bank |
   | 稠密 | 条带 | MOCS 256，fcfs，档位 2 | 288.76 | 1.000 | 额度 |
   | 稠密 | 条带 | MOCS 256，trigger，档位 2 | 18.18 | 1.000 | bank |
   | 稠密 | 条带（`ocp-8ch`） | MOCS 256，trigger，档位 2 | 36.23 | 1.000 | bank |
   | 稠密 | 条带（`ocp-8ch`） | MOCS 256，trigger，档位 1 | 48.22 | 1.000 | 链路 |
   | 5% 按块选择 | 条带 | 不限 | 3.41 | 0.532 | bank |
   | 5% 按块选择 | 层连续 | 不限 | 4.34 | 0.417 | bank |
   | 5% 按块选择 | vllm_interleaved | 不限 | 28.92 | 0.062 | bank |
   | 5% 按块选择 | 条带 | MOCS 256，fcfs，档位 2 | 31.29 | 0.532 | 额度 |
   | 5% 按块选择 | 条带（`ocp-8ch`） | MOCS 256，trigger，档位 1 / 2 | 5.68 | 0.637 | bank |

   利用率一列是按 bank 轮次计的利用率，不含协议约束；受额度限制的两行实际利用率为 1/16 左右（稠密 0.0625）。依 §5.1.2.1，UCIe 档位 1 最多支持 8 个主机通道（`ocp-8ch`：512 bank、512 GB/s 核心通道带宽），稠密读为 48.22 ms：相对同一 8 通道几何下的档位 2/3（36.23 ms）慢 33%，相对 16 通道 `ocp`（18.18 ms）慢 2.65 倍。

### 第 2 项：压缩后带宽提升多少

条带布局，128K，B=8，单 stack。表中每格为"HBF 读时间加速比 / TPOT 加速比"（相对 BF16），3 个种子的平均：

| 读模式 | BF16 HBF 读 ms | fp8 | int4 | kivi4 | kivi2 | think | kivi2 + think | quest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 稠密 | 144.51 | 2.00 / 1.97 | 3.74 / 3.58 | 3.19 / 3.08 | 5.31 / 4.97 | 1.33 / 1.33 | 7.05 / 6.43 | 0.94 / 0.94 |
| sink + 近期 5% | 7.46 | 1.97 / 1.60 | 1.86 / 1.54 | 0.96 / 0.97 | 2.40 / 1.80 | 1.01 / 1.01 | 2.20 / 1.71 | 0.36 / 0.42 |
| 按 16 token 块选 1% | 2.97 | 1.00 / 1.00 | 0.70 / 0.81 | 0.61 / 0.74 | 0.62 / 0.75 | 0.97 / 0.98 | 0.64 / 0.76 | 0.24 / 0.37 |
| 按 16 token 块选 5% | 10.48 | 1.04 / 1.03 | 0.90 / 0.91 | 0.69 / 0.73 | 0.74 / 0.78 | 1.00 / 1.00 | 0.84 / 0.86 | 0.53 / 0.58 |
| 按 128 token 块选 5% | 9.74 | 1.73 / 1.52 | 2.18 / 1.77 | 2.03 / 1.69 | 2.75 / 2.05 | 1.22 / 1.17 | 2.79 / 2.07 | 0.50 / 0.55 |

1. **稠密读：读时间按字节比例缩短。**
   - kivi2 每 token 96 B，其中 32 B 是 16 bit 的 scale 和 zero，所以收益是 5.3 倍而不是 8 倍。
   - TPOT 的收益略低，因为线性层和反量化的计算量不变。
   - 32K 和 B=1 时规律相同（见完整表格）。
2. **按 16 token 块做稀疏选择时，压缩几乎没有收益，甚至变慢（kivi2 选 1% 时为 0.62）。**
   - 压缩后，一页 2 bit 的 K 装 128 个 token，选中的 16 个 token 仍要读整页，读放大从 1 变成 8。
   - 量化参数还各占一组页，所以每个选中的块要读 4 页，BF16 只要 2 页。
   - 这是"压缩"和"按页选择"在感测粒度上的冲突，第 1 阶段的按页抽样已有迹象。
3. **把选择块放大到 128 token，即压缩后一页的 token 数，收益回到 2–2.8 倍。**压缩格式要和选择粒度一起设计，有两种做法：一是选择块不小于压缩后一页的 token 数；二是把量化参数和数据放进同一页。后者是布局问题，留作后续工作。
4. **Quest 的页摘要每步都要整体读。**
   - 在 1% 预算下，摘要的读取量（K 的 12.5%）比被选中的数据还大，读时间是不读摘要时的 4 倍（0.24）。
   - 摘要放 HBM 也不便宜：每 token 32 B，8B 模型 128K 上下文每个请求约 1 GiB。
   - 这类元数据应该放在 HBM，或者做得更小，或者分层选择。
5. **sink + 近期窗口模式下，收益随布局和格式变化，规律不明显。**例如条带布局下 kivi2 为 2.40、kivi4 为 0.96；层连续布局下 kivi2 为 1.53、fp8 为 1.00（见完整表格）。近期窗口只占少数页，轮数由最忙的 bank 决定，与页数的关系受对齐影响很大。

### 第 5 项（读路径）：现有 KV cache 方案直接用于 HBF 的冲突

| 冲突 | 代价（8B，单 stack） | 依据 |
|---|---|---|
| vLLM 式块交错布局与静态地址映射：每层只用到 1/16 的 bank | 稠密读慢 16 倍，5% 选择慢 8.5 倍 | item1-layout-protocol |
| 主机把一页的 64 条 64 B 命令一起排队（fcfs），MOCS 256 | 稠密读慢 16 倍，5% 选择慢 9.2 倍；先发触发命令则没有代价 | 同上 |
| 16 token 选择块对上压缩后的大页 | 选 1% 时整数和 KIVI 格式慢 1.4–1.6 倍（fp8、think 约持平）；选 5% 时慢 1.0–1.4 倍 | item2 |
| Quest 页摘要每步整体读 | 1% 预算下读时间是不读摘要时的 4 倍 | item2 |
| UCIe 档位 1（最多 8 通道、每通道 48 GB/s，§5.1.2.1） | 稠密读相对同 8 通道几何（`ocp-8ch`）档位 2/3 慢 33%（48.22 对 36.23 ms）；相对 16 通道 `ocp`（档位 2/3）慢 2.65 倍（48.22 对 18.18 ms） | item1-layout-protocol |
| 预取到 HBM 再读 | HBF 的带宽被 HBM 读回抵消 | item1-system |

写路径上的冲突放在阶段 B。初步结果（`--check-writes`）：
- vLLM 式块池和按层优先预留，在追加生成 token 后都违反 §5.4.1 的块内顺序写；
- 多个请求逐个写 prefill 时，按层优先的布局同样违规；
- 每个请求独占整段（`dedicated`）和全局写前沿（`packed`）是合法的。

### MQSim 核对

[evidence/scripts/mqsim_confirm.sh](../evidence/scripts/mqsim_confirm.sh) 在 `ocp` 上跑了 15 个代表点，除批近似那一点为 1 层外都是 2 层，先整体 prefill，共 29 层，逐层与估算对照（[evidence/phase2a/mqsim-confirm.csv](../evidence/phase2a/mqsim-confirm.csv)）。覆盖的配置：
- 新格式：int4、kivi2、quest；
- 批近似：32K、B=8，每层 262,144 页；
- 按块选择：1% 和 5%，16 和 128 token 块；
- 三档核心通道带宽：384、1,024、3,072 GB/s；
- 条带错开布局。

结果：
- 校准范围内，估算误差在 −4.7% 到 0 之间，从不高于 MQSim。
- 超出校准范围的两组：tR = 2,048 ns 的稠密读低估 5.3%；tR = 8,192 ns 的稀疏读误差在 0.6% 以内。
- 每次 MQSim 用时 13–15 s，峰值内存 4.15 GB。

### 设计讨论与审查记录

**设计讨论**（实现前，规划子代理）
- 先做 M7 提速，再把读时间放进分析引擎，因为它依赖逐 die、逐通道的轮次结构。
- 压缩格式用 token 区间窗口和存储层级来表达，例如 KIVI 的残差窗口放在 HBM。
- GPU 模型做成作用于每层行的纯函数，可以对已有运行重新评估。
- 校准用逐轮流水线公式，不用"每层常数开销"。后者无法同时拟合稀疏读和受核心通道限制的稠密读。

**参数调研**（子代理）
- 规范对 tR、编程和擦除时间、块大小、P/E 上限、读干扰阈值都写"由产品自定"，厂商也未公开。
- 现有 HBF 时序都来自 SLC 研究芯片（tR 约 4 µs）。
- 按档位 3 的 3.072 TB/s 和 1,024 个 bank 反推，需要 tR ≈ 1.4 µs，快于已发表的任何 SLC。
- 扫描范围见 params 汇总（阶段 B 一并入库）。

**审查**（子代理）

| # | 问题 | 处理 |
|---|---|---|
| H1 | `--batch` 配 `--access-csv` 时，只分析了请求 0，却按 b 个请求计算，TPOT 低估约 4 倍 | 导入的访问记录必须覆盖每个请求的 KV 头，否则报错 |
| H2 | 对没有系统元数据的运行重新评估时，默认 b = ceil(B/N)，同样低估 | 从 meta.json 的形状推出分析批，形状必须严格等于"模型 KV 头 × 分析批" |
| M1 | 只读 HBM 层的步会让报告崩溃；两个引擎在这类层上行数不同 | 报告对缺失值显示 "—"；不加 `--timing` 时这类层不出行，与参考实现一致 |
| M2 | 量化参数张量被计入被注意的 token，均匀按页抽样时注意力 FLOPs 高估约 3.4 倍 | 新增 `aux` 角色；按每个数据张量的 token × 维数累计 `attended_elements` |
| M3 | HBF 与 HBM 的效率折算不对称，没有说明 | 报告写明：公平的比较是 est 对 HBM；bound 对 HBM 偏向 HBF |
| L1–L5 | 不给 `--model` 时 `attn_dims` 错误；tR ≠ 4,096 等情况未标"未经验证"；晚出错时留下半个运行目录；每步的块计数一直保存；文档细节 | 逐条修正并加测试 |
| S1 | 扫描的有效带宽把 KIVI 在 HBM 的残差也算作 HBF 读，短上下文高估 50% | 新增 `hbf_elements`，有效带宽只计 HBF 读的元素 |
| S2 | 工作进程被系统杀掉时扫描会永远等待 | 改用 ProcessPoolExecutor，进程池损坏时把未完成的点记为错误 |
| S3 | 并行组不含 1 时汇总为空却标记为正常 | 记为不可行并给出原因 |

修正后，审查子代理做了两组随机核对：590 例引擎对照、1,500 例需求量暴力复算，都没有发现差异。

### 局限

- GPU 计算用 roofline 和假设的效率，没有实测。
- 批是"层优先、上下文相同"的近似，各请求按需分配、上下文不同的情况见阶段 B。
- 多 stack 时按请求划分。B < N 时有 stack 空闲；单个请求跨 stack 交织的情况没有建模。
- tR、核心通道带宽等器件参数规范未给出，结论按 tR = 4.1 µs、1,024 GB/s 的假设成立，变化趋势见 tR 扫描。
- 估算在 tR ≠ 4,096、联动组小于 die、协议拉长轮数时没有 MQSim 对照。
- decode 追加写及其对读的干扰、寿命，见阶段 B。

## 第 2 阶段 B（一）：多请求放置、写入干扰与寿命估算

> R12.0 已删除 `layer_major` 放置。以下涉及该模式的表格、命令和结果均为历史记录。

这一阶段回答第 3 项（KV 直接存放在 HBF 上的寿命）和第 4 项（压缩带来的寿命收益），以及第 5 项中写路径上的冲突。寿命的结果来自稳态解析模型。逐事件的模拟（排队、保持期刷新、空间回收、前缀共享）放在阶段 B（二），用来核对这里的解析结果。

新增三块能力：
- **多请求放置（M2，`hbf/batch.py`）**：各请求上下文不同、按到达逐个写入时的地址分配，以及写顺序检查（`--alloc`、`--partition`、`--check-writes`）。
- **写入干扰（M5，`hbf/interference.py`）**：写入、刷新和擦除让每步变长多少。
- **寿命解析模型（M4a，`hbf/endurance.py --analytic`）**：用阶段 A 得到的每步时间推算写入速率、读干扰刷新和 P/E 消耗。负载预设见 `hbf/configs/workloads.json`。

分工：M2 由主代理实现，审查子代理审查后修正（见本节末尾）。M4、M5 由子代理实现，手算用例的测试通过，**但还没有独立审查**（PLAN.md 中的 T-B6），本节数字应视为初步结果。所有实验在本机运行（提交 `fb9631d`）。全量测试 350 项通过、3 项 xfail，与已知偏差一致（[测试日志](../evidence/pytest/local-20261127T165020.log)）。数据见 [evidence/phase2b/](../evidence/phase2b/)，运行方法见 [docs/local-runs.md](../docs/local-runs.md)。

### 方法与设定

**放置方式**（单 stack，`ocp`，8B，条带布局，B ∈ {8, 32}，上下文 ∈ {4K, 32K}，生成 ∈ {0, 338, 2,048} token，共 96 个点）
- `layer_major`：阶段 A 的近似，按层为每个请求预留固定区域（静态批）。
- `dedicated`：每个请求独占一段连续的 superblock。
- `packed`：所有请求共用一个全局写前沿，按到达顺序追加写。
- `vllm_pool`：vLLM 式块池，16 token 一块；在 M2 静态快照里空闲块按递增编号分配（`fresh`，未建 LRU 复用），`shuffled` 表示空闲块编号被打乱，模拟长时间运行后的碎片。
- 分区：`channel` 把请求限制在单个主机通道内，`die` 限制在一个 die 内。
- decode 生成的 token 先在 HBM 缓冲，攒满一页再写入。`flush_order rotate` 把各层的新页轮流分到不同 bank；`layer` 按层顺序写出。

**写顺序检查**（`--check-writes`，规范 §5.4.1）：块内必须从第 0 页起按页顺序写，写第 0 页会自动擦除整块。分别统计跳页、回写（写到前面的地址）、覆盖已写页，以及擦除仍有有效数据的块。

**读并行度**：κ = 实际读轮数 ÷ 最少读轮数。最少读轮数是同样的页数均匀分到 1,024 个 bank 时的轮数，κ = 1 表示没有因放置而损失并行度。

**写入干扰**（4 个基点 × 4 种写入情景 × 4 个 tPROG × 3 个 tBERS × 5 种模式，共 960 个组合）
- 基点：8B 的 B=8 和 B=32（32K，BF16），8B 的 B=8 kivi2，70B 的 B=8。
- 写入情景：只有 decode 写入；decode 加读干扰刷新（X = 1e6 或 1e5 时，按稠密读带宽 × 每块页数 / X 计算）；decode 加 prefill 写入 2.66 GB/s（8B、B=8、32K 请求持续到达时的写入速率）。
- 模式：
  - `fifo`：写入排在读前面；
  - `gaps`：按 die 阻塞；优先放进读间隙，放不下的拉长 TPOT；
  - `suspend`：读到来时暂停编程或擦除，暂停开销 5 µs 或 20 µs；
  - `random`：擦除随机落在各 die 上，与读的节奏不协调。
- tPROG 取 75、100、200、350 µs，tBERS 取 1、3.5、10 ms（来源见 [docs/research/params.md](../docs/research/params.md)）。

**寿命解析模型**
- 闭环，并发 8 个请求（agentic 因会话间的思考时间，平均批约 6–7）。每步时间按阶段 A 的分析结果拟合，随批大小和上下文变化。
- 负载预设：
  - `chat`：输入中位数 1,020、输出 129 token（Azure 对话轨迹）；
  - `long32k`：32K 输入、338 输出；
  - `agentic`：每会话 64 次调用，初始历史 32K token，每次新增 875 输入、214 输出，调用间隔 5 s；
  - `reasoning`：输入同 chat，输出 2,048 token。
- 写入：每个请求的 prompt KV 和生成的 KV 都写进 HBF，没有跨请求前缀缓存（`agentic` 在单会话的 64 次调用间复用会话历史）。
- 读干扰：一个块被读 X 次后整块重写一次。稠密读时每步每块被读"每块页数"次，所以阈值折算成步数是 **X / 每块页数**，与每步时间和压缩格式都无关（ppb 256 时为 390.6、3,906、39,063 步）。
- 保持期 24 h，单 stack 512 GiB，`packed` 放置，理想磨损均衡（报告平均 P/E）。每次写第 0 页都计一次擦除，包括从未写过的块（规范字面理解，偏保守）。
- 扫描的参数：读干扰阈值 X ∈ {1e5, 1e6, 1e7}，P/E 上限 ∈ {1e4, 1e5, 1e6}，每块页数 ∈ {192, 256, 512, 1,024}。这些参数规范都写"由产品自定"，结论以曲线形式给出。

### 第 5 项（写路径）：放置方式与 §5.4.1 的冲突

写顺序合法性（[evidence/phase2b/placement.csv](../evidence/phase2b/placement.csv)）：

| 放置方式 | 合法的点 | 违规原因 |
|---|---:|---|
| `packed`（含 `layer` 写出顺序、`die` 分区） | 36 / 36 | — |
| `dedicated`（含 `channel` 分区） | 24 / 24 | — |
| `layer_major` | 0 / 12 | 请求逐个写 prefill 时，各请求的同一层交错排在一起，后到的请求写回前面的地址，并擦除仍有数据的块；没有生成 token 时也违规 |
| `vllm_pool` | 2 / 12 | 只有 32K、不生成、空闲块全新时合法；4K 时不生成也有跳页和回写。追加生成 token 后，新 token 写进不连续的块，每个点都违规 |
| `vllm_pool shuffled` | 0 / 12 | 空闲块乱序复用，每个点都有数十万到数千万次违规 |

读并行度 κ（生成 0 / 338 / 2,048 token 中的最大值）：

| 放置方式 | B=8，4K | B=8，32K | B=32，4K | B=32，32K |
|---|---:|---:|---:|---:|
| `packed` | 1.03 | 1.00 | 1.04 | 1.00 |
| `dedicated` | 1.33 | 1.06 | 1.33 | 1.06 |
| `packed`，按层顺序写出 | 11.33 | 2.82 | 11.33 | 2.82 |
| `dedicated`，`channel` 分区 | 2.00 | 2.00 | 1.01 | 1.00 |
| `packed`，`die` 分区 | 8.00 | 8.00 | 2.00 | 2.00 |
| `layer_major`、`vllm_pool` | ≤ 1.03 | 1.00 | ≤ 1.01 | 1.00 |

1. **只有"全局追加写"和"每请求独占整段"两类放置合法。**vLLM 的块池复用和按层预留的静态批都与"块内顺序写、写第 0 页即擦除"冲突。规范又没有 GC（§11.4），违规无法由设备在内部吸收，主机侧的 KV 管理器要按"段"分配、整段回收。
2. **违规的两种放置读并行度并不差（κ ≈ 1）**，冲突完全在写路径上，阶段 A 只看读时看不出来。
3. **生成 token 的写出顺序必须轮换。**按层顺序写出时，同一层的新页都落在 32 个 bank 上，κ 最高 11.3。轮换后 `packed` 的 κ 不超过 1.04。
4. **分区会损失并行度。**B=8 时 `channel` 分区只用到一半通道（κ = 2），`die` 分区 κ = 8；B=32 时请求足够多，κ 回到 1 和 2。分区可以隔离写入和擦除对其他请求的干扰，代价是请求少时读变慢。
5. **短请求的起点对齐（T-B7）。**`dedicated` 和 `packed` 原来让每个请求从 bank 行的边界开始。上下文短时，各请求的同一层落在同一批 bank 上：kivi2、2K、B=8 时 κ = 5.33。现在默认把各请求的起点错开（`--align stagger`），同一点降到 1.67，写顺序仍合法；`--align row` 保留原行为。上表在这次修改前运行，`dedicated` 的 1.33 等数字需要重跑确认。

### 写入对读的干扰

每格为 TPOT 增加的百分比，tPROG = 100 µs，tBERS = 1 ms（最后一列为 10 ms），[evidence/phase2b/interference.csv](../evidence/phase2b/interference.csv)：

| 基点 | 写入情景 | fifo | gaps | suspend 5 µs | random | random，tBERS 10 ms |
|---|---|---:|---:|---:|---:|---:|
| 8B，B=8 | 只有 decode | 0.07 | 0.00 | 0.01 | 0.24 | 6.4 |
| 8B，B=8 | 刷新，X = 1e5 | 6.06 | 1.79 | 0.40 | 11.5 | 384 |
| 8B，B=8 | prefill 2.66 GB/s | 7.13 | 2.11 | 1.06 | 12.6 | 422 |
| 8B，B=32 | prefill 2.66 GB/s | 7.13 | 5.42 | 5.54 | 3.3 | 111 |
| 8B，B=8，kivi2 | prefill 2.66 GB/s | 7.11 | 1.58 | 0.48 | 52.2 | 1,745 |
| 70B，B=8 | prefill 2.66 GB/s | 7.12 | 0.10 | 0.12 | 10.8 | 362 |

1. **decode 写入单独看可以忽略。**在 HBM 攒满整行再写，各种协调的模式下 TPOT 增加不超过 0.1%。
2. **prefill 级别的写入（或 X = 1e5 时的刷新）有可见代价。**
   - `fifo` 增加 5–10%（tPROG 350 µs 时最多 33%）。
   - `gaps` 的代价取决于读之间有多少空闲：tPROG = 100 µs（tBERS 1–10 ms）下，70B 计算时间长，约 0.1–2.4%；8B B=8 约 2–5%；8B B=32 的 bank 几乎一直在读，5–8%；全参数扫描到 tPROG = 350 µs 时三者最高分别达 8.2%、25.3%、31.0%。
   - `suspend` 5 µs 与 `gaps` 相当或更好，B=32 时一样受限于空闲时间。
3. **不协调的擦除代价很大。**擦除随机落在各 die 上时，tBERS 1 ms 下增加 3–52%，10 ms 下增加 100–1,750%。kivi2 每步最短，擦除阻塞所占比例最大。规范把刷新交给主机（§11.5），主机必须把擦除集中安排在读的空隙里，或者按 die 轮流进行。
4. 写入只占编程带宽的 5–6%（寿命模型的 `program_bw_share`），问题不在写带宽，而在写入和擦除阻塞了读。

#### MQSim 写入补丁（`T-HBFW1`–`T-HBFW4`）实测核对

R5 在 MQSim 中实现了静态地址映射（`T-HBFW1`）、页 0 自动擦除与 `HBF_WRITE_ORDER=read_first|fifo` 调度（`T-HBFW2`）、关闭 GC（`T-HBFW3`）及每块计数导出（`T-HBFW4`）。对同一份多层的读轨迹，分别跑只读、带写（`fifo`）和带写（`read_first`），统计每层读完成时间相对只读的增量，并与 `hbf/lifetime/interference.py` 的 `fifo`、`gaps` 模式对比（9 个点，前 7 个为 4 die × 16 bank 的 OCP 切片，P8 为完整 64 die / 1,024 bank 的 `ocp` 拓扑；除 P9 外合并窗口取 `coalesce_ns = 5 µs` 以容纳整波 16-plane 写数据 DMA；复现脚本 [scripts/r5_write_interference.py](../scripts/r5_write_interference.py)，完整数据 [evidence/r5-write-interference.csv](../evidence/r5-write-interference.csv)）：

| 测点 | 配置摘要（tPROG / tBERS / gap，写波 / 擦波，波宽） | MQSim `fifo` (µs) | 解析 `fifo` (µs) | MQSim `read_first` (µs) | 解析 `gaps` (µs) |
|---|---|---:|---:|---:|---:|
| P1 写落入间隙 | 100 / 1,000 / 200 µs，1 写 0 擦，整栈 64 bank | 0.0 | 100.0 | 0.0 | 0.0 |
| P2 写溢出间隙 | 100 / 1,000 / 40 µs，1 写 0 擦，整栈 64 bank | 86.5 | 100.0 | 86.5 | 60.0 |
| P3 紧邻双波突发 | 100 / 1,000 / 10 µs，2 写 0 擦集中于层 0，64 bank | 230.4 | 200.0 | 102.6 | 180.0 |
| P4 校准 350 µs | 350 / 3,500 / 100 µs，2 写 0 擦分散，64 bank | 553.0 | 700.0 | 553.0 | 500.0 |
| P5 擦+写落入间隙 | 100 / 1,000 / 1,200 µs，1 写 1 擦，64 bank | 0.0 | 1,100.0 | 0.0 | 0.0 |
| P6 擦+写溢出间隙 | 100 / 1,000 / 400 µs，1 写 1 擦，64 bank | 737.2 | 1,100.0 | 629.0 | 600.0 |
| P7 单 die 部分写 | 100 / 1,000 / 10 µs，1 写 0 擦，单 die 16 bank | 102.6 | 25.0 | 102.6 | 22.5 |
| P8 完整 64-die OCP | 100 / 1,000 / 50 µs，2 写 0 擦分散，1,024 bank | 153.0 | 200.0 | 153.0 | 100.0 |
| P9 窗口 1 ns 对照 | 同 P2，仅改 `coalesce_ns = 1 ns` | 172.2 | 100.0 | 77.8 | 60.0 |

MQSim 与 `interference.py` 的核对结论与差异来源：

1. **间隙吸收与调度顺序定性完全一致。**P1、P5 中写/擦完全落入空闲间隙，MQSim `fifo` 与 `read_first` 增量均为 **0 ns**，与 `gaps` 一致；P6（擦除溢出 400 µs 间隙）中 `fifo` 等完擦除再等编程（+737.2 µs），`read_first` 在擦除完成后让读抢占排队的编程（+629.0 µs），两者的差值恰好是一次编程周期（~108 µs）。P8（完整 1,024 bank）与 P2/P4（64 bank 切片）每波的绝对偏差完全相同，说明结果随 die 数线性不变。
2. **差异一：多 plane 编程/擦除命令与通道串行开销（固定 +26.5 µs / 写波、+29.0 µs / 擦波）。**`interference.py` 只计 `tPROG` / `tBERS` 本身；MQSim 中 `T-CMD` 只缩短了读命令的每 plane 步长（`ReadCommandTime`），`ProgramCommandTime[16]` 与 `EraseCommandTime[16]` 仍沿用上游 ONFI 逐 plane 累加（含 `t_DBSY`），且每条核心通道挂 2 个 die（`chips=2`），两个 die 的命令+数据输入在通道上串行，造成 P2（60 + 26.5 = 86.5 µs）、P4（2×(250 + 26.5) = 553.0 µs）、P8（2×(50 + 26.5) = 153.0 µs）的固定正偏差。
3. **差异二：队列内读抢占与多波突发（P3）。**当两波写集中在同一层前且间隙仅 10 µs 时，`fifo` 按到达顺序等待两波完成（230.4 µs，对应解析 `fifo` 200 µs + 命令开销）；`read_first` 只被正在执行的第 1 波阻塞，第 2 波被读抢占延后（102.6 µs），低于按两层间隙打包估算的 `gaps`（180 µs）。
4. **差异三：部分 die 写入的"最慢 die"与均值口径（P7）。**只写 4 个 die 中的 1 个（16 bank）时，`interference.py` 的 `extra_step_ns` 按 die 均值折算 `K = 1/4`（22.5–25.0 µs），而该层要读全部 4 个 die，实际被忙碌的那个 die 整整拖慢 1 个 `tPROG`（102.6 µs，对应 `interference.py` 另行给出的最坏单步口径 `max_step_extra_ns` = 90.0 µs + 命令开销）。这说明单波只占部分 die 时，应看 `max_step_extra_ns` 而非按 die 摊平的均值。
5. **差异四：写合并窗口（P9）。**`ocp` 拓扑默认的 `coalesce_ns = 1 ns` 是针对读命令（64 B SQE，1 ns 内全到达）设定的；写入需要经过主机总线搬运 4 KiB 页数据，页间到达间隔超过 1 ns 时会把单个 16-plane 编程波拆成同一 die 上多次串行编程，使 `fifo` 干扰翻倍（86.5 → 172.2 µs）。写入场景下需要足够大的写合并窗口或控制器显式打包整波写命令。

### 第 3 项：KV 直接存放在 HBF 上的寿命

单 stack，512 GiB，并发 8，`packed`，每块 256 页，[evidence/phase2b/endurance-analytic.csv](../evidence/phase2b/endurance-analytic.csv)：

| 模型 | 负载 | X | 写入 GB/s（prefill / decode / 刷新） | 刷新 ÷ KV 写入 | P/E 每天 | 到 P/E 1e4 | 到 1e5 | 到 1e6 |
|---|---|---|---|---:|---:|---:|---:|---:|
| 8B | chat | 任意 | 1.97 / 0.25 / 0 | 0 | 353 | 28 天 | 284 天 | 7.8 年 |
| 8B | long32k | 任意 | 2.62 / 0.03 / 0 | 0 | 416 | 24 天 | 241 天 | 6.6 年 |
| 8B | reasoning | 1e5 | 0.14 / 0.20 / 1.71 | 5.0 | 322 | 31 天 | 310 天 | 8.5 年 |
| 8B | reasoning | ≥ 1e6 | 0.14 / 0.20 / 0 | 0 | 54 | 185 天 | 5.1 年 | 51 年 |
| 8B | agentic | 1e5 | 0.08 / 0.01 / 2.20 | 23.0 | 360 | 28 天 | 278 天 | 7.6 年 |
| 8B | agentic | 1e6 | 0.08 / 0.01 / 0.18 | 1.85 | 43 | 234 天 | 6.4 年 | 64 年 |
| 8B | agentic | 1e7 | 0.08 / 0.01 / 0 | 0 | 15 | 1.8 年 | 18 年 | 182 年 |
| 70B | chat | 任意 | 0.78 / 0.10 / 0 | 0 | 139 | 72 天 | 1.97 年 | 19.7 年 |
| 70B | long32k | 任意 | 2.25 / 0.02 / 0 | 0 | 357 | 28 天 | 280 天 | 7.7 年 |
| 70B | agentic | 1e6 | 0.08 / 0.01 / 0.17 | 1.85 | 42 | 239 天 | 6.5 年 | 65 年 |

1. **满负载时，写入速率由 prefill 决定，寿命按"容量 × P/E 上限 ÷ 写入速率"计算。**
   - 8B 的 long32k 每秒写入 2.6 GB，每天约 416 次 P/E。若 P/E 上限是 SLC 常见的 1e5，约 8 个月用完；若是 1e4，不到一个月。
   - 70B 的 chat 每步慢、写得少，寿命约是 8B 的 2.5 倍。70B 的 long32k 同样受 prefill 写入限制，与 8B 接近。
   - decode 写入很小：long32k 只占 1%，chat 占 11%。
2. **读干扰刷新只影响数据被反复读的负载。**chat（输出中位数 129、对数正态均值 177.6 token）和 long32k（输出 338 token）都短于阈值（ppb 256、X = 1e5 时为 390 步），自己的 KV 不需要刷新。reasoning（2,048 步）在 X = 1e5 时每个请求刷新 5 次。agentic 的历史在 64 次调用中反复被读，X = 1e5 时刷新写入是 KV 写入的 23 倍。
3. **"不需要刷新"的阈值（`break_even_x` = 数据一生被读的步数 × 每块页数）**：chat 4.5 万（按均值 177.6 步算），long32k 8.7 万，reasoning 52 万，agentic 234 万。产品的读干扰阈值低于这个值，就要为刷新付出写入和擦除。
4. **块越大，读干扰越早触发。**刷新阈值折算的步数与每块页数成反比。agentic、X = 1e6 时，每块 192、256、512、1,024 页对应每天 34、43、80、150 次 P/E，1,024 页是 192 页的 4.5 倍。以 prefill 写入为主的负载不受块大小影响（`packed` 没有填充）。
5. 这些都是理想磨损均衡下的平均值，最坏块和保持期刷新要靠事件模拟给出。

#### R6：MQSim 缩小参数核对与全尺寸事件模拟外推

由于真实参数下第一次读干扰刷新需等待 $X / (\text{ppb} \times \text{share})$ 步（$X=10^5$、$\text{ppb}=256$ 时为 390 步），且 MQSim 配置无物理 TPOT 时钟，R6 采用"时间线前端展开 → MQSim 缩小参数核对 → Python 全尺寸外推"的两步法（复现脚本 [scripts/r6_lifetime_verify.py](../scripts/r6_lifetime_verify.py)）：

1. **R6b 缩小参数 MQSim 核对（[evidence/r6-mqsim-verify.csv](../evidence/r6-mqsim-verify.csv)）**：由 [hbf/verify/timeline.py](../hbf/verify/timeline.py) 将请求流按页展开为合法地址轨迹（含 prefill、decode flush、释放 `D`、读干扰刷新搬移/重放与回收），在同一组缩小参数（16 bank、`ppb=8`、$X=256$ 即阈值 32 步；`long32k_scaled` 窗口 240 步、`agentic_scaled` 窗口 320 步）下分别跑 MQSim（`T-HBFW1`–`T-HBFW4`）与 Python 段级事件模拟器，由 [hbf/verify/counts.py](../hbf/verify/counts.py) 从 MQSim 每块计数换算速率：

| 场景 | MQSim vs 前端逐块 `(R, W, E)` | 完成请求（MQSim / Sim） | 读干扰刷新（MQSim / Sim） | 日均 P/E（MQSim 开段口径 / Sim，误差） | 刷新 ÷ KV 写入（MQSim / Sim，误差） |
|---|---:|---:|---:|---:|---:|
| `long32k_scaled`（`relocate`） | 逐块完全一致（130,912 / 5,824 / 608） | 20 / 20 | 16 / 16 | 207,000 / 211,500（**−2.13%**） | 0.4864 / 0.5068（**−4.04%**） |
| `agentic_scaled`（`relocate`） | 逐块完全一致（179,232 / 6,256 / 528） | 36 / 36 | 35 / 33 | 79,699 / 81,325（**−2.00%**） | 1.1135 / 1.1459（**−2.83%**） |
| `long32k_scaled_replay`（`replay`） | 逐块完全一致（131,120 / 6,608 / 704） | 20 / 20 | 23 / 23 | 234,000 / 234,000（**+0.00%**） | 0.8364 / 0.8364（**0.00%**） |

说明：MQSim `T-HBFW4` 的 `erases` 只统计已写块的页 0 自动擦除（新块初始已擦除），而段级事件模拟器 `Simulator._open` 在无预热（`warmup_h=0`）时对首次开段也计 1 次 P/E 周期；按开段口径（`erases + 已写块数`）对齐后，三个场景的日均 P/E 与刷新写入比误差均在 **0.00%–4.04%**（严格满足 5% 验收阈值），且每块读/写/擦计数与时间线前端 **100% 逐块一致**。

2. **R6c 全尺寸事件模拟外推（[evidence/r6-extrapolation.csv](../evidence/r6-extrapolation.csv)）**：在 512 GiB 单 stack、1,024 bank、`ppb=256`、Llama-3.1-8B（BF16）、`packed`、并发 8、24 小时模拟（1 小时预热，`m5=gaps`）下，对比核心 `ReadTimeClock`（无 GPU 扩展，仅 HBF 读时间 + 常数计算项 0 ms / 5 ms）与 `ext/system` B200 TPOT 时钟及解析值：

| 负载 | X | 时钟 | TPOT (ms) | 事件模拟 P/E 每天 | 解析 P/E 每天 | 事件模拟 刷新÷KV | 解析 刷新÷KV | 到 P/E 1e5（均值） |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `long32k` | 1e5 / 1e6 | 核心 `ReadTimeClock` (0 ms) | 36.50 | 415.6 | 442.4 | 0.00 | 0.00 | 240.6 天 |
| `long32k` | 1e5 / 1e6 | 核心 `ReadTimeClock` (5 ms) | 41.50 | 385.9 | 389.1 | 0.00 | 0.00 | 259.1 天 |
| `long32k` | 1e5 / 1e6 | 扩展 `ext/system` (B200) | 38.85 | 403.9 | 415.7 | 0.00 | 0.00 | 247.6 天 |
| `agentic` | 1e5 | 核心 `ReadTimeClock` (0 ms) | 52.38 | 349.0 | 370.9 | 22.35 | 22.99 | 286.6 天 |
| `agentic` | 1e5 | 核心 `ReadTimeClock` (5 ms) | 58.51 | 335.2 | 349.0 | 22.33 | 22.99 | 298.3 天 |
| `agentic` | 1e5 | 扩展 `ext/system` (B200) | 55.57 | 339.1 | 360.3 | 22.34 | 22.99 | 294.9 天 |
| `agentic` | 1e6 | 核心 `ReadTimeClock` (0 ms) | 50.67 | 40.1 | 44.1 | 1.44 | 1.85 | 6.84 年 |
| `agentic` | 1e6 | 核心 `ReadTimeClock` (5 ms) | 57.76 | 36.8 | 41.5 | 1.44 | 1.85 | 7.46 年 |
| `agentic` | 1e6 | 扩展 `ext/system` (B200) | 54.11 | 38.5 | 42.8 | 1.44 | 1.85 | 7.13 年 |

结论：核心 `ReadTimeClock`（0–5 ms 计算项）紧密包络 `ext/system` B200 TPOT 时钟结果；`long32k`（404 vs 解析 416 次/天）与 `agentic` $X=10^5$（339 vs 解析 360 次/天，刷新比 22.34 vs 22.99）高度一致；`agentic` $X=10^6$ 时事件模拟因 `packed` 合并刷新与离散释放比解析值略低约 10%（38.5 vs 42.8 次/天，到 1e5 为 7.13 年）。

#### R7：公共请求级轨迹接入（Mooncake）与合成负载对比

R7 在 [hbf/frontend/trace/requests.py](../hbf/frontend/trace/requests.py) 中接入统一请求级轨迹接口（`arrival_s,prompt_tokens,output_tokens[,prefix_id]`，兼容可选 `prefix_tokens` 列），并提供 `kvcache-ai/Mooncake` FAST'25 线上对话轨迹（`conversation_trace.jsonl`，Apache-2.0，12,031 条请求，时长 3,537 s，均速率 3.40 req/s；输入均值 12,035 / P90 27,367 / 最大 126,195 token，输出均值 342.6 / P90 597 / 最大 2,000 token）的下载与校验脚本 [scripts/download_mooncake.sh](../scripts/download_mooncake.sh)（数据集本体不入仓）及格式说明 [docs/traces.md](../docs/traces.md)。所有既有合成负载预设（`chat`、`long32k`、`agentic`、`reasoning`）与合成选页模式均完整保留，并可与真实请求流自由组合。复现脚本 [scripts/r7_mooncake_eval.py](../scripts/r7_mooncake_eval.py)，完整汇总见 [evidence/r7-mooncake-eval.csv](../evidence/r7-mooncake-eval.csv)。

1. **前缀共享特征**：`hash_ids` 按 512 token 分块，全部 12,031 条请求共享块 0（512 token 通用系统提示），57.49%（6,917 条）跨 2,259 个对话根共享 $\ge 2$ 块（$\ge 1,024$ token），相邻轮次间隔中位数 123 s（78.6% $\le 300$ s）。默认 `conversation` 平台分组抽出 2,260 个前缀组，请求命中率 81.22%，覆盖全部输入 token 的 32.05%（因果块级上限 37.36%）。
2. **缩小窗口三后端端到端核对**：取 9 条 Mooncake 多轮请求按 `build_timeline` 展开为 120 步地址轨迹（16 bank、`ppb=8`、$X=256$），同一份 `AddressTrace` 分别送入 MQSim（`T-HBFW1`–`T-HBFW4`）、轮数模型和 HBFSim（R9）：
   - **操作与擦除计数三方逐项一致**：读 **81,128 页**、编程 **2,888 页**、自动擦除 **48 次**、读干扰刷新 **14 次**（MQSim 与 Python 逐块 `(R, W, E)` 100% 相同，`Total_GC_Executions = 0`；HBFSim 实测 `reads = 81,128`、`programs = 2,888`、`erases = 48`）。
   - **时延说明（条件不同，不可直接比较）**：上述一次端到端记录中，轮数模型给出 62.28 ms（**只读估算**，不含编程与擦除写干扰）、HBFSim 给出 57.95 ms（墙钟 0.28 s，按**分批同步提交**运行且有 2,088 页命中 bank 读缓冲）、MQSim 给出 91.87 ms（墙钟 0.16 s，**带完整写干扰与子批重叠**）。三者运行条件不同，**时延数字不可直接横向比较**；可直接对比的是上述操作与擦除计数（三方 100% 逐项一致）。同条件只读与同条件写干扰三方计时对照见下方 R9/R10 章节。
3. **全尺寸 24 小时寿命外推与合成负载对比**（512 GiB OCP stack、1,024 bank、`ppb=256`、Llama-3.1-8B BF16、`packed`、`m5=gaps`、B200 TPOT 时钟，零停顿）：

| 场景 | Stack | 选页模式（读占比） | X | 均值并发 B | TPOT (ms) | req/s | KV 写 (GB/s) | 刷新÷KV | P/E 每天 | 到 P/E 1e5 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mooncake（前缀保留 300 s） | 4 | dense (1.00) | 1e5 / 1e6 | 3.7 / 3.0 | 8.08 / 7.35 | 0.83 | 1.04 | 0.73 / 0.00 | 282.6 / 163.7 | 354 / 611 天 |
| Mooncake（前缀保留 60 s） | 4 | dense (1.00) | 1e5 / 1e6 | 3.7 / 3.0 | 8.06 / 7.33 | 0.83 | 1.26 | 0.55 / 0.00 | 307.7 / 198.9 | 325 / 503 天 |
| Mooncake（无前缀共享） | 4 | dense (1.00) | 1e5 / 1e6 | 3.6 / 3.0 | 7.75 / 7.11 | 0.85 | 1.41 | 0.43 / 0.00 | 316.1 / 221.4 | 316 / 452 天 |
| Mooncake + `uniform_tokens` 10% | 4 | sparse (0.101) | 1e5 | 1.0 | 3.30 | 0.83 | 1.04 | 0.00 | 163.7 | 611 天 |
| Mooncake + `sink_recent` 10% | 4 | sparse (0.102) | 1e5 | 0.9 | 3.06 | 0.83 | 1.04 | 0.00 | 163.7 | 611 天 |
| Mooncake + `uniform_tokens` 10% | 1 | sparse (0.101) | 1e5 | 6.0 | 4.43 | 3.40 | 4.51 | 0.00 | 710.6 | 141 天 |
| Mooncake（1 stack 稠密饱和对照） | 1 | dense (1.00) | 1e5 | 256.0 | 461.36 | 1.49 | 2.13 | 0.49 | 576.6 | 173 天 |
| 合成 `chat`（闭环并发 8） | 1 | dense (1.00) | 1e5 / 1e6 | 8.0 | 4.25 | 10.55 | 2.17 | 0.01 / 0.00 | 348.1 / 345.0 | 287 / 290 天 |
| 合成 `long32k`（闭环并发 8） | 1 | dense (1.00) | 1e5 / 1e6 | 8.0 | 38.85 | 0.59 | 2.57 | 0.00 / 0.00 | 403.9 / 403.9 | 248 / 248 天 |
| 合成 `agentic`（闭环并发 8） | 1 | dense (1.00) | 1e5 / 1e6 | 6.2 / 5.6 | 66.07 / 54.14 | 0.38 / 0.48 | 0.08 / 0.10 | 22.36 / 1.44 | 288.4 / 38.4 | 347 / 2,604 天 |

主要发现：
- **前缀缓存对寿命的净收益**：300 s 空闲保留把 Mooncake 的 KV 写入从 1.41 降至 1.04 GB/s（−26.2%），$X=10^6$ 时寿命延长 **+35.3%**（452 → 611 天）；$X=10^5$ 时多轮前缀复用使刷新比从 0.43 升至 0.73，但净日均 P/E 仍下降 **10.6%**（316.1 → 282.6）。
- **真实长尾与固定长度合成的差异**：Mooncake 输出均值（342.6）与 `long32k`（338）几乎一致，但输出长尾（P90 = 597、最大 2,000）使其在 $X=10^5$ 时即便无前缀缓存也触发 `ref/KV = 0.43`（300 s 缓存时 0.73），而固定长度 `long32k` 的 `ref/KV = 0.00`。
- **真实请求流与合成稀疏选页组合**：叠加 10% `uniform_tokens` 或 `sink_recent` 后，$X=10^5$ 下的读干扰刷新清零（4 stack 日均 P/E 降 42.1%，282.6 → 163.7），且单 stack 即可不饱和承载全部 3.40 req/s 线上流量（并发 5–6、TPOT 3.8–4.4 ms），而稠密 BF16 单 stack 在 1.49 req/s 即饱和（TPOT 461 ms）。

### 第 4 项：压缩后的寿命收益

8B，单 stack，并发 8，每块 256 页（[evidence/phase2b/endurance-formats.csv](../evidence/phase2b/endurance-formats.csv)）：

| 格式 | HBF 每 token 字节 | long32k 吞吐 token/s | long32k P/E 每天 | 到 1e5 | 每百万 token 的 P/E | agentic X = 1e6 P/E 每天 | 到 1e5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 131,072 | 206 | 416 | 241 天 | 23.4 | 42.8 | 6.4 年 |
| fp8 | 65,536 | 387 | 391 | 256 天 | 11.7 | 39.4 | 7.0 年 |
| int4 | 34,816 | 579 | 310 | 322 天 | 6.2 | 26.9 | 10.2 年 |
| kivi4 | 40,960 | 535 | 336 | 298 天 | 7.3 | 30.9 | 8.9 年 |
| kivi2 | 24,576 | 766 | 288 | 347 天 | 4.4 | 21.9 | 12.5 年 |
| kivi2 + think 0.5 | 18,432 | 860 | 243 | 412 天 | 3.3 | 16.7 | 16.4 年 |

KIVI 的字节数只算 HBF 上的部分，残差窗口在 HBM。汇总表 `kv_bytes_per_token` 一列对 KIVI 误把残差也按每 token 计入（例如 kivi2 为 155,648），磨损数字不受影响，这一列在阶段 B（二）修正。

1. **按处理的 token 算，压缩的寿命收益等于字节比例。**每百万 token 的 P/E 从 23.4 降到 4.4（kivi2，5.4 倍）和 3.3（kivi2 + think，7.1 倍）。
2. **按天算，满负载时收益小得多：大部分收益变成了吞吐。**压缩后读得少，每步变快，同样并发下每秒处理的 token 更多（kivi2 为 3.7 倍），写入速率只降了 31%。long32k 到 1e5 的天数从 241 天到 347 天，只多 44%。若吞吐固定不变，寿命才按字节比例延长。
3. **压缩不改变读干扰阈值折算的步数。**压缩后一页仍是每步读一次，刷新 ÷ KV 写入在各格式下都相同（agentic 在 X = 1e6 时为 1.85）。压缩按比例减少了刷新的字节数，但没有减少刷新的需要。agentic 以刷新为主，kivi2 的寿命约为 bf16 的 2 倍（12.5 年对 6.4 年）。
4. 与第 2 项一致：稠密读时压缩同时带来带宽和寿命收益。按 16 token 块做稀疏选择时，压缩对读几乎没有收益（阶段 A），但写入量仍按字节比例减少。

### 设计讨论与审查记录

**设计**（实现前）
- 设计子代理写出方案（[docs/design/phase2b-design.md](../docs/design/phase2b-design.md)），主代理答复其中的开放问题并分工（[docs/design/phase2b-decisions.md](../docs/design/phase2b-decisions.md)）。
- 主要决定：
  - §5.4.1 的顺序写按 NAND 块理解；
  - 每次写第 0 页都计一次擦除；
  - 默认 `packed` 放置，满了先驱逐；
  - 写入干扰默认 `gaps`，按 die 阻塞；
  - 寿命的时钟用阶段 A 的结果拟合，并与阶段 A 逐点核对（0.5% 以内）。
- 阶段 B 分成两部分：
  - （一）放置、写入干扰、寿命解析模型；
  - （二）事件模拟。
  
  原实现子代理留下的事件模拟草稿保存在 `docs/design/drafts/`。

**M2 审查**（子代理）

| # | 问题 | 处理 |
|---|---|---|
| B-H1 | KIVI 的窗口张量在请求被接纳之前就写出了 | 新增 `fill_context`、`full_pages`，接纳后才写出 |
| B-H2 | 各请求 `--contexts` 相同时被忽略 | 改为设定存储的上下文 |
| B-M1 | 容量只按单个请求检查；页表用 int64 占内存 | 按全部请求检查；页表改为 int32 |
| B-M2 | `request_bytes` 用了统一上下文 | 按每个请求的上下文计算 |
| B-M3 | 写顺序检查把回写和覆盖混在一起 | 按擦除轮次区分回写、覆盖和擦除仍有数据的块 |
| B-M4 | 写顺序检查默认运行，大点很慢 | 只在 `--check-writes` 时运行 |
| B-L1、B-L2 | `layer_major` 的填充没有说明；vLLM 专用参数可以用在其他放置上 | 写入文档；其他放置用这些参数时报错 |

报告的措辞另有 7 处修正（R1–R7）。

### 局限

- 寿命是稳态解析结果。以下几项都要等阶段 B（二）的事件模拟：
  - 排队；
  - 保持期刷新的实际触发；
  - 空间满时的回收与驱逐；
  - 前缀共享；
  - 最坏块的 P/E。
- M4、M5 还没有独立审查。
- 读干扰阈值、P/E 上限、tPROG、tBERS、每块页数都是产品参数，规范没有给出，结论以扫描范围内的曲线成立。
- 写入干扰的写入量是设定的情景，用来给出影响范围；真实负载的写入量由寿命模型给出（prefill 级别约 2–2.6 GB/s，与情景一致）。
- 只有单个 stack，理想磨损均衡，没有前缀缓存。prefill 计算不经过 HBF，只计它的写入。
- 放置实验在 T-B7 之前运行，`dedicated` 和 `packed` 的 κ 需要重跑确认；写顺序合法性不受影响。
- 寿命模型已于 R10.3 去掉写死的 1,024 bank / 64 die 常数，新增 `--topology`（支持 `ocp`、`ocp-8ch`、`ocp-16x64`、`ocp-16x32`），`--partition die` 按新预设的每 die bank 数（16 / 64 / 32）划分。

## R9：HBFSim 作为第二独立后端的评估

R9 将 [HBFSim](https://github.com/FlashLabAE/HBFSim)（MIT 许可，锁定提交 `8ab183cc511770649c084eb58b048aabfc60afbc`，见 [hbf/hbfsim.commit](../hbf/hbfsim.commit)）作为第二个独立后端接入地址轨迹接口（[hbf/backends/hbfsim/](../hbf/backends/hbfsim/)），用于与 MQSim 和轮数模型交叉核对，**不替换 MQSim 本体，也不改动 MQSim 的任何结果**。构建脚本见 [scripts/hbfsim_build.sh](../scripts/hbfsim_build.sh)，OCP 配置文件见 [hbf/configs/hbfsim-ocp.cfg](../hbf/configs/hbfsim-ocp.cfg)，对比脚本见 [scripts/r9_hbfsim_compare.py](../scripts/r9_hbfsim_compare.py)。

### 构建、几何映射与小例子验收（含 R10.4 单 stack 补丁与部分页 / `fine-v1` 检查）

- **几何补丁与 1:1 stack 映射（R10.4）**：上游 HBFSim 在 `src/physical/hbf/hbf_device.cpp:11-16` 校验单 stack `channels_per_stack <= maximum_channels`、`dies_per_channel <= 4`、`channels_per_stack * dies_per_channel <= maximum_dies`（16）及 `planes_per_die <= 16`。经核查，HBFSim 下游全部通道/die/plane/块数组与地址编码均为动态 `std::vector` 与 `uint64_t`（唯一固定位宽掩码为 `pages_per_block <= 1024` 与 4 KiB 页的 64 B 分片掩码）。R10.4 新增补丁 [hbf/patches/hbfsim/0002-relax-geometry-limits.patch](../hbf/patches/hbfsim/0002-relax-geometry-limits.patch) 放宽上述构造检查，使一个 OCP stack 直接映射为 `hbf-stacks=1`（[hbf/configs/hbfsim-ocp.cfg](../hbf/configs/hbfsim-ocp.cfg) 更新为 `hbf-stacks=1, hbf-channels=16, hbf-dies-per-channel=4, hbf-planes-per-die=16`，并原生支持 `ocp-16x64` 的 `16×1×64` 与 `ocp-16x32` 的 `16×1×32`）。
- **部分页读取与 `fine-v1` 检查（R10.4）**：
  - 转换器 `hbf/backends/hbfsim/convert.py` 已修正为读请求按 `burst_bytes`（支持 `useful_bytes` / `page_bytes` 切换，OCP §4.1 64 B 突发）发出，写请求保持 `page_bytes = 4,096 B`。在 64 页测试上确认：将读请求从 4,096 B 缩至 64 B 时，介质仍感测完整 64 页（`page_reads = 64`），外部 HBIO 数据传输工作量精确减少 `64 × (4096 − 64) / 48 = 5,376.0 ns`（64×）。
  - 原始物理模式（`HBF_PHYSICAL`）+ `fine-v1` 配置叠加：对前端已按 `(step, layer)` 去重的不同页请求，15 个第 2 阶段 A 测点时延与非 `fine-v1` 逐纳秒完全一致；对同一物理页的 8 次并发 64 B 读，`fine-v1` 的 `hbf-read-buffer-coalescing=true` 生效（8 次介质感测合并为 **1 次** `page_reads` + **7 次** `read_buffer_coalesced_reads`，时延从 `33.36 µs` 降至 `4.69 µs`），而仅限逻辑地址空间的 MSHR（`read_mshr_allocations = 0`）保持未激活。
- **小例子验收（[tests/test_hbfsim.py](../tests/test_hbfsim.py)，13/13 通过）**：
  1. 预装入静态初始镜像的页读成功，读未写页返回 OCP 表 12 错误码 **`0x7`**；
  2. 乱序写返回状态 **`0x6`**（附加状态 `0x1`）；顺序写满 1 块后经 `ZONE_INVALIDATE` + `ZONE_RESET` 重写第 0 页，擦除计数精确 +1 并计入 `tBERS + tPROG`；
  3. 128 个随机 LPA 经 HBFSim HBF-physical 地址热图（`hbfsim.address_heatmap.v1`）与页内读/未写边界核对，与 `hbf/device/address.py` **100% 逐页一致**；
  4. `ocp`、`ocp-8ch`、`ocp-16x64`、`ocp-16x32` 全部以 `hbf-stacks=1` 跑通，部分页读取与 `fine-v1` 均纳入自动化测试。

### 第 2 阶段 A 15 点三方计时对比（R10.4 单 stack + 部分页重跑，[evidence/r9-phase2a-3way.csv](../evidence/r9-phase2a-3way.csv)）

同一份前端地址轨迹分别交给 MQSim（`ocp`）、轮数模型与打补丁后的单 stack HBFSim（`stacks=1`，`matched` 按 `burst_bytes` 发读并匹配 `cfg.aggregate_gb_s`；`fullpage` 为整页 4 KiB 读对照；`fine-v1` 与 `matched` 在 15 点上全部重合）：

| 测点 | 读页数 | 轮数 | 轮数下界 (ns) | 轮数估算 (ns) | MQSim (ns) | HBFSim 1-stack 匹配 (ns) | HBFSim 整页 (ns) | HBFSim 原生带宽 (ns) | HBFSim / MQSim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense-128k-1024` | 262,144 | 256 | 1,048,576 | 1,259,072 | 1,320,544 | 1,198,995 | 1,198,995 | 1,155,294 | 0.908 |
| `dense-128k-384` | 262,144 | 256 | 2,785,280 | 2,991,296 | 3,057,248 | 2,948,059 | 2,948,059 | 1,548,531 | 0.964 |
| `dense-128k-3072` | 262,144 | 256 | 1,048,576 | 1,171,008 | 1,172,000 | 1,152,652 | 1,152,652 | 1,154,601 | 0.984 |
| `dense-32k-b8` | 262,144 | 256 | 1,048,576 | 1,259,072 | 1,320,544 | 1,198,995 | 1,198,995 | 1,155,294 | 0.908 |
| `tokens1-128k-striped` | 2,624 | 11 | 45,056 | 49,238 | 49,448 | 47,296 | 47,296 | 47,253 | 0.957 |
| `tokens5-128k-striped` | 13,120 | 31 | 126,976 | 137,102 | 138,818 | 130,878 | 130,878 | 130,835 | 0.943 |
| `tokens5-128k-layer` | 13,120 | 40 | 163,840 | 176,500 | 177,393 | 167,204 | 167,204 | 167,161 | 0.943 |
| `kivi2-dense-32k` | 12,256 | 12 | 49,152 | 61,068 | 63,798 | 58,420 | 58,425 | 55,731 | 0.916 |
| `kivi2-tokens1-16` | 4,976 | 17 | 69,632 | 75,162 | 75,560 | 70,980 | 71,060 | 70,937 | 0.939 |
| `kivi2-tokens1-128` | 702 | 6 | 24,576 | 26,824 | 27,464 | 26,354 | 26,396 | 26,310 | 0.960 |
| `int4-dense-32k` | 17,408 | 18 | 73,728 | 91,604 | 95,508 | 88,434 | 88,434 | 84,337 | 0.926 |
| `quest-tokens5-32k` | 7,392 | 22 | 90,112 | 97,192 | 98,144 | 91,944 | 91,944 | 91,901 | 0.937 |
| `tr2048-dense-8k` | 16,384 | 16 | 65,536 | 74,316 | 78,438 | 70,841 | 70,841 | 49,058 | 0.903 |
| `tr8192-tokens5-32k` | 3,296 | 18 | 147,456 | 153,296 | 153,680 | 149,288 | 149,288 | 149,245 | 0.971 |
| `staggered-sink` | 3,328 | 4 | 16,384 | 23,260 | 23,810 | 24,013 | 24,013 | 23,884 | 1.009 |

全部 15 点在单 stack（`hbf-stacks=1`）匹配核心通道带宽后，`HBFSim / MQSim` 落在 **0.903–1.009**（中位数 **0.943**，较此前 4-stack 拆分的 0.934 进一步收窄：因 16 条通道共享单个 base die 的 TSV 1,644 GB/s 与 SRAM 2,048 GB/s，`dense-128k-3072` 从 1.110 → 1.153 ms、`staggered-sink` 从 22.7 → 24.0 µs）。**稠密 128K（1 GiB、256 轮）1.03 ms vs 1.32 ms 差异的逐项拆解**保持不变：`tR` 4000→4096（+24.6 µs）、子批栅栏排空（+141 µs，1.058 → 1.199 ms）与 MQSim 半双工 ONFI 命令/读忙/总线争用（+121.5 µs，1.199 → 1.321 ms）。

### R5.3 / R10.2 10 点写入干扰对比：按 die 阻塞（保守端）与按 plane 阻塞（乐观端）及尾延迟（[evidence/r9-write-interference-3way.csv](../evidence/r9-write-interference-3way.csv)、[evidence/r5-write-interference.csv](../evidence/r5-write-interference.csv)）

同时对比三种工具的两种阻塞口径——按 **die** 阻塞（保守端，OCP §11.5：MQSim `ocp`、HBFSim `hbf-die-blocking=true`、`interference.py` `block_unit="die"`）与按 **plane/bank** 阻塞（乐观端，对齐论文：MQSim chip-as-plane、HBFSim 默认 `hbf-die-blocking=false`、`interference.py` `block_unit="bank"`），并附解析尾延迟 `max_step_extra_ns`：

| 测点 | MQSim die (`rf`, µs) | MQSim plane (`rf`, µs) | HBFSim die (µs) | HBFSim plane (µs) | 解析 `gaps` die / bank (µs) | 解析尾延迟 `max` die / bank (µs) |
|---|---:|---:|---:|---:|---:|---:|
| `P1_prog_fits_gap` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `P2_prog_overflows_gap` | 86.5 | 64.0 | 61.9 | 60.6 | 60.0 / 60.0 | 60.0 / 60.0 |
| `P3_prog_burst_tight` | 102.6 | 94.4 | 191.9 | 190.6 | 180.0 / 180.0 | 180.0 / 180.0 |
| `P4_prog_350us_spread` | 553.0 | 508.0 | 503.8 | 501.3 | 500.0 / 500.0 | 500.0 / 500.0 |
| `P5_erase_fits_gap` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `P6_erase_overflows_gap` | 629.0 | 600.6 | 701.2 | 700.6 | 600.0 / 600.0 | 600.0 / 600.0 |
| `P7_partial_1die_wave` | 102.6 | 94.0 | 87.8 | 86.5 | 22.5 / 22.5 | **90.0 / 90.0** |
| `P8_full_ocp_64die` | 153.0 | 108.0 | 106.5 | 105.2 | 100.0 / 100.0 | 100.0 / 100.0 |
| `P9_p2_coalesce_1ns` | 77.8 | 64.0 | 61.9 | 60.6 | 60.0 / 60.0 | 60.0 / 60.0 |
| `P10_partial_1plane_wave` | **60.4** | **0.0** | **60.6** | **0.0** | **15.0 / 0.9** | **60.0 / 60.0** |

- **按 die vs 按 plane 阻塞对照（R10.2）**：P1–P9 的写波覆盖目标 die 的全部 16 个 plane，因此按 plane 仅省去 MQSim 通道串行与 die 内错开；在单 plane 写 + 同 die 其余 15 个 plane 读（`P10_partial_1plane_wave`，`gap = 40 µs`、`tPROG = 100 µs`）上，两种口径彻底分离——**按 die 阻塞**三方高度一致（MQSim `ocp` **60.4 µs**、HBFSim 补丁 **60.6 µs**、解析 `max_step_extra_die_ns` **60.0 µs**），而**按 plane 阻塞**三方均呈乐观端（MQSim chip-as-plane **0.0 µs**、HBFSim 默认 **0.0 µs**、解析均值 `0.9 µs` 为按 die 均值 `15.0 µs` 的 1/16）。
- **均值 vs 尾延迟 `max_step_extra_ns`**：在部分波次（P7、P10）下，跨全 die 摊平的均值（22.5 / 15.0 µs）远低于最忙 die 造成的真实单步拖慢（87.8–102.6 µs、60.4–60.6 µs），而 `max_step_extra_ns`（90.0 µs、60.0 µs）准确锚定了单步尾延迟；现已在 `interference.py`、`analytic.py`、`lifetime/sim` 与 CLI 报告中同时输出 die/bank 双口径的均值与尾延迟。

### 两后端差异清单（决策参考）

| 维度 | MQSim（`ocp` + 补丁） | HBFSim（`8ab183c` + die-blocking 补丁） |
|---|---|---|
| 速度与内存 | 1 GiB 约 5–15 s、内存 ~4 GB（7.6 GiB 宿主机仅能单进程） | 1 GiB 约 1.0 s、内存 ~0.4 GB（低 10 倍） |
| 拓扑/堆叠 | 任意 `(ch, chip, die, plane)`，单 stack 建模 1,024 bank | 严格按 OCP 表 2/4 校验每 stack ≤ 16 die；原生支持多 stack + HBM4 + D2D 链路 + §9.2 热模型 |
| 读流水线 | 半双工 ONFI（290 ns cmd + 20 ns RB + 总线争用）；T-PLANE + T-CACHE | 各级独立流水时间轴（含 500 ns ECC、64 B 突发、每 bank 2 页缓存）；15 点为 MQSim 的 0.90–0.97× |
| 写入与阻塞 | `T-HBFW1`–`T-HBFW4`，支持 `fifo` / `read_first`，天然按 die 阻塞 | 原生 `raw-physical`（`0x6`/`0x7`/页 0 擦除/无 GC），仅 FIFO；默认按 plane 阻塞，可用 `hbf-die-blocking=true` 切至按 die |
| 读干扰/刷新/协议 | `T-HBFW4` 导出每块 `(R, W, E)` 计数；MOCS 与发射序在轮数模型 | 无每块读计数、无读干扰/刷新、无每通道 MOCS/发射序 |

---

## R11 多 stack 核对与小实验（`per_request` vs `striped`）

R11 在地址映射（`hbf/device/address.py`：`page` / `row` / `request` 交错，stack 内保持 §4.6）、地址轨迹（`addrtrace.py` 扩展 N× LPA 范围并按 `(stack, unit, block)` 校验）、前端放置（`placement.py`）、rounds 后端（`timing.py`、`analysis.py`，每 stack 独立计时取最慢 + 每 stack UCIe 与可选共享链路上限）、HBFSim 转换器、以及寿命模型与时钟（`lifetime/sim/`、`lifetime/clock.py`、`ext/system/clock.py`）中打通了多 stack 维度。

### R11.5 多后端核对（[tests/test_multistack.py](../tests/test_multistack.py)）

- **`N = 1` 不变性**：全部现有单 stack 黄金文件、MQSim 结果及寿命输出逐字节不变。
- **`N` stack 均衡条带 ≈ `N × 1,024` bank 单 stack**：`N = 4` `striped`（4 × 1,024 bank、4 × 64 GiB）与单 stack 4,096 bank（256 GiB）在 `ReadTimeClock`、`ext/system` B200 时钟及寿命仿真器上 TPOT 误差 `< 1e-6`，日均 P/E 与 KV 写入率误差 `< 1%`。
- **MQSim `N = 2` 串行核对**：通过 `trace_for_stack` 拆出 stack 0 / 1 逐个单进程跑 MQSim（`ocp`，`blocks_per_plane=32`），`max(mqsim_s0, mqsim_s1)` 与 rounds `est_batches_ns` 在均衡 `striped` 和不均 `per_request`（4096 vs 1024）下误差均 `< 8%`，总读页数逐页一致。
- **HBFSim `N = 1 / 2 / 4` 直接多 stack 核对**：在 `0002-relax-geometry-limits.patch` 基础上直接驱动 `hbf-stacks = 1, 2, 4`，读页计数 100% 一致，均衡 `striped` 时延随 `N` 缩放，`N = 4` 不均 `per_request` 与 rounds `est_batches_ns` 一致。

### R11.6 Mooncake 多 stack 小实验（[scripts/r11_multistack_eval.py](../scripts/r11_multistack_eval.py)、[evidence/r11-multistack-eval.csv](../evidence/r11-multistack-eval.csv)）

取 Mooncake `conversation_trace.jsonl` 前 **3,600 条**请求（原到达率 3.05 req/s，前缀保留 300 s，Llama-3.1-8B BF16，B200 + `ocp` 512 GiB/stack，`m5=gaps`、`quantum_s=0.05 s`），主对比在 **`0.5×` 到达率（1.52 req/s，保证 `N = 2 / 4 / 8` 均处于饱和拐点以下）**进行。所有放置策略均在**同一份未改写的 Mooncake 负载**上运行：`import_mooncake_jsonl` 将会话 ID（`session_id`，多轮分支）与共享前缀 ID（`prefix_id`，含通用 512-token 系统提示 `prefix_id=0`）分开传递，`per_request (session_hash)` 默认按 `session_id` 哈希、无会话的单轮请求回退按请求 ID 哈希（仍保留通用前缀共享）；另附按 `prefix_id` 哈希与共享 1,536 GB/s 菊花链诊断对照：

| 场景（0.5× 拐点以下，`X=1e6` / `1e5`） | `N` | 放置策略 | 均值批 `B` | TPOT P50 / P90 / P99 (ms) | stack 负载不均 均值 / P90 | 写干扰波及请求比例（有写量子 / 全时段） | 日均 P/E (`max/min`) |
|---|---:|---|---:|---:|---:|---:|---:|
| `X=1e6` | 2 | `striped` | 5.9 | **6.8 / 14.6 / 28.1** | **1.00 / 1.00** | **99%** / 49% | **172.6** (1.00) |
| `X=1e6` | 2 | `per_request (least)` | 11.2 | 11.6 / 28.0 / 54.3 | 1.57 / 2.00 | 75% / 45% | 186.5 (1.12) |
| `X=1e6` | 2 | `per_request (session_hash)` | 10.9 | 10.4 / 27.7 / 52.0 | 1.52 / 2.00 | **69%** / 41% | **171.2** (1.03) |
| `X=1e6` | 4 | `striped` | 3.1 | **4.3 / 7.8 / 13.0** | **1.00 / 1.00** | **98%** / 41% | **86.6** (1.00) |
| `X=1e6` | 4 | `per_request (least)` | 6.7 | 8.7 / 18.4 / 27.3 | 2.88 / 4.00 | 65% / 40% | 99.8 (1.15) |
| `X=1e6` | 4 | `per_request (session_hash)` | 6.5 | 7.7 / 17.7 / 33.9 | 2.67 / 4.00 | **53%** / 32% | **86.2** (1.09) |
| `X=1e6` | 8 | `striped` | 2.2 | **3.5 / 5.0 / 7.5** | **1.00 / 1.00** | **97%** / 32% | **43.5** (1.00) |
| `X=1e6` | 8 | `per_request (least)` | 5.7 | 7.5 / 15.9 / 23.3 | 5.46 / 8.00 | 58% / 36% | 51.1 (1.48) |
| `X=1e6` | 8 | `per_request (session_hash)` | 5.4 | 6.8 / 15.0 / 27.1 | 5.02 / 8.00 | **44%** / 27% | **43.1** (1.23) |
| `X=1e5` | 4 | `striped` | 3.2 | **4.4 / 7.8 / 13.5** | **1.00 / 1.00** | **98%** / 42% | **132.5** (1.00) |
| `X=1e5` | 4 | `per_request (least)` | 6.8 | 8.8 / 18.0 / 36.2 | 2.84 / 4.00 | 65% / 40% | 152.4 (1.19) |
| `X=1e5` | 4 | `per_request (session_hash)` | 6.8 | 7.7 / 18.1 / 35.2 | 2.66 / 4.00 | **53%** / 33% | 141.7 (1.10) |
| `X=1e5` | 8 | `striped` | 2.2 | **3.5 / 5.1 / 7.7** | **1.00 / 1.00** | **97%** / 33% | **62.9** (1.00) |
| `X=1e5` | 8 | `per_request (least)` | 5.9 | 7.7 / 16.4 / 28.6 | 5.44 / 8.00 | 57% / 36% | 76.5 (1.59) |
| `X=1e5` | 8 | `per_request (session_hash)` | 5.5 | 7.0 / 15.7 / 27.6 | 5.00 / 8.00 | **44%** / 27% | 71.0 (1.31) |
| 诊断：`X=1e6` | 4 | `per_request (prefix_hash)` | 8.6 | 8.3 / 20.9 / 44.5 | 2.81 / 4.00 | 61% / 36% | 85.8 (**5.43**) |
| 诊断：`X=1e6` | 8 | `striped (shared=1536G)` | 8.3 | 8.1 / 20.6 / 39.2 | 1.00 / 1.00 | 99% / 16% | 43.4 (1.00) |

- **核心结论**：
  1. **读带宽扩展与尾延迟**：`striped` 消除 stack 间负载不均（`1.00`），TPOT P90 随 `N = 2 → 8` 从 `14.6 → 5.0 ms` 持续下降；`per_request` 下长 prompt 单请求落在单个 stack 成为同步 decode 步的木桶短板（`N = 8` 负载不均均值 `5.00–5.46`、P90 `8.00`），TPOT P90 停滞在 `15.0–16.4 ms`（慢 `3.0–3.2×`）。
  2. **写读干扰波及面**：有写/擦除活动的 50 ms 量子内，`striped` 波及 `97%–99%` 在跑请求，而 `per_request` 随 `N` 增至 8 降至 `44%–58%`（隔离了未发生写入的 stack 上的请求）。
  3. **前缀复用与磨损均衡**：`striped` 天然实现跨 stack 前缀共享与 `1.00` 完美磨损均衡；`per_request (least_loaded)` 破坏前缀共享导致 P/E 升高 `+8%～+22%`；`per_request (session_hash)` 在同一份负载上保留了多轮对话前缀复用（`X=1e6` 与 `striped` 基本持平，`X=1e5` 高 `+7%～+13%` 且 `max/min = 1.10–1.31`），而若直接按前缀 ID（`stack_hash_key="prefix"`）哈希，48.7% 共享通用系统提示 `prefix_id=0` 的单轮流量将涌入同一 stack 使磨损不均飙升至 `5.43×`（原版本 `5.37×`）。
  4. **共享链路上限**：`N = 8` 若共用单条 `1,536 GB/s` 菊花链链路，即便 `0.5×` 负载下 TPOT P90 也会从 `5.0 ms` 恶化至 `20.6 ms`（`1.0×` 负载下直接饱和），验证了多 stack 必须配备独立高带宽链路才能兑现读吞吐扩展。
- **前提与口径说明**：
  - `per_request` 中“单个长请求拖慢整个 batch”的前提，是一张 GPU 在每个 decode 步用一个 batch 同步推进所有 stack 上的在跑请求（因此每步耗时由最慢的那个 stack 决定）。
  - `per_request (least_loaded)` 的日均 P/E 升高，有一部分来自 R11 寿命路径在每个 stack 上各自维护一份共享前缀副本（`prefix_scope="stack"`）。[R12.4](#r124-前缀块缓存保留策略与跨-stack-读取) 用相同 Mooncake 负载对照了全局单份存储与跨 stack 读取。

## R12 放置、回收与 prefill 到达过程

各组只在同组内比较。R12.1–R12.4 使用 Llama-3.1-8B BF16、`ocp` 和每块 256 页的寿命模型。合成负载使用固定的基准步长，Mooncake 对照使用 R11.6 的 B200 时钟。R12.5 使用缩小的页级设备和固定的观察时间窗。复跑 `python scripts/r12_placement_eval.py` 可生成全部 22 行数据。[实验脚本](../scripts/r12_placement_eval.py) · [结果 CSV](../evidence/r12-placement-eval.csv)

### R12.0 精简和去重

快照、寿命和页级验证共用放置决策，分别执行页表、段和地址轨迹操作。两种寿命时钟共用每 stack 的读负载计算。寿命和快照选项各自在 `SimOptions`、`BatchSpec` 定义，命令行参数和配置键由定义生成。[放置决策](../hbf/frontend/kv/policy.py) · [选项注册](../hbf/config_options.py)

页级时间线、刷新插入和块计数工具集中在 `hbf/verify/`。当前页级时间线的 MQSim 核对支持单 stack、全 bank 分区，收到多 stack 配置会报错。多 stack 的快照、寿命和已有后端回归继续覆盖物理 stack 的读写和放置。[页级验证时间线](../hbf/verify/timeline.py)

从审查修正完成时的 `b8c017e` 到 R12.0 实现完成时的 `f241cce`，`hbf/` 下的 Python 源码从 17,747 行降到 17,269 行，净减 478 行。计入 `tests/` 和 `scripts/` 后，从 30,984 行降到 30,466 行，净减 518 行。行数按 Git 跟踪的 `.py` 文件计。

单 stack、旧 `--stacks` 分摊、显式四 stack 通道分区和启用默认校准的单 stack 对照中，寿命表的确定性字段一致，时间序列、段计数和解析后的运行配置相同。汇总对照去掉了主机耗时 `wall_s`，校准输出也逐字节一致。R12 实验脚本生成的 22 行 CSV 逐字节复现。 全量回归 645 项通过、3 项预期失败，包含 MQSim 与 HBFSim 用例。[测试日志](../evidence/pytest/r12-cleanup.log)

### R12.1 请求独占段对照

4 stack、64 GiB/stack、`X=1e5`，闭环并发 8，4,096 token 输入、64 token 输出，基准步长 20 ms，模拟 180 s。两种 `dedicated` 放置都保持请求对段的独占。整个表的搬移事件数均为 0。

| 放置 | 分配 | 完成请求 | 擦除放大 | 日均 P/E |
|---|---|---:|---:|---:|
| `striped` | `packed` | 1,124 | 1.003 | 1,102.4 |
| `striped` | `dedicated` | 1,120 | 7.878 | 8,459.5 |
| `per_request` | `packed` | 1,124 | 1.007 | 1,087.4 |
| `per_request` | `dedicated` | 1,123 | 1.969 | 2,120.5 |

条带化的 `dedicated` 在每个 stack 占一个独占段。此负载的请求小于一个段，条带后每份占用更小，导致擦除放大进一步升高。

### R12.2 寿命分桶写入前沿

单 stack 8 GiB，4,096 token 输入。100 个请求每 0.30 s 到达一个，1/5 输出 1,200 token，其余输出 16 token。基准步长 10 ms，模拟 46 s 并等全部请求完成。输出长度用 64 和 512 token 分桶，开始时间用 1 s 窗口和 4 个前沿。三组均完成 100 个请求、生成 25,280 个 token。

| 前沿 | 搬移写入（GB/s） | 搬移（KiB/输出 token） | 编程写放大 | 平均 P/E / 百万输出 token |
|---|---:|---:|---:|---:|
| 单前沿 | 4.031 | 7,163 | 4.256 | 1,117.5 |
| 按输出长度 | 2.380 | 4,228 | 2.924 | 771.4 |
| 按开始时间 | 1.293 | 2,297 | 2.045 | 578.5 |

在相同输出工作量下，两种分桶都减少了有效页搬移与 P/E。旧的高负载对照在固定窗口内分别完成 440、392、329 个请求。多个前沿各自持有打开的部分填充段，普通回收只能选择已关闭的段。容量紧张时，可用于准入的空闲整段减少，请求排队会降低固定窗口内的完成数。

### R12.3 准入与回收水位

准入组为单 stack 16 GiB，闭环并发 20，8,192 token 输入、128 token 输出，基准步长 20 ms，模拟 72 s。配置预留 4 个段，准入的常驻容量上限为 12 GiB。

| 准入上限 | 完成请求 | 峰值常驻（GiB） | 最少空闲整段 | 搬移写入（GB/s） |
|---|---:|---:|---:|---:|
| 关闭 | 316 | 15.178 | 0 | 22.254 |
| 开启 | 317 | 11.151 | 3 | 0.012 |

准入控制守住了 12 GiB 常驻上限。这组数据中，物理空闲段最低为 3，计数包含已打开但未写满的段对空闲整段数的影响。现有实现的准入容量和空闲整段最低值是两个口径。

水位组为单 stack 8 GiB，160 个请求每 0.25 s 到达一个。共享前缀为 8 组 4,096 token，私有输入为 2,048–3,072 token，1/5 的请求输出 450 token，其余输出 24 token。保留期 40 s，前缀与私有 KV 共用前沿。基准步长 10 ms，模拟 50 s。两组均完成 160 个请求、生成 17,472 个 token。

| 水位 | 搬移事件 | 有效页搬移（GB/s） | 搬移（KiB/输出 token） | 平均 P/E / 百万输出 token |
|---|---:|---:|---:|---:|
| 旧水位 | 139 | 0.887 | 2,480 | 1,030.2 |
| 驱逐 75%，搬移 90% | 112 | 0.669 | 1,871 | 958.7 |

两组都复制了有效页。分开水位后，写入量降 24.6%，每百万输出 token 的平均 P/E 降 6.9%。驱逐量分别为 105.32 和 105.45 GB。

### R12.4 前缀块缓存、保留策略与跨 stack 读取

- **部分命中。** 三个不同的 2,048-token 前缀，哈希链分别为 `(10,20,30,40)`、`(10,20,99,40)`、`(10,20,30,50)`，每条另有 512 token 私有输入。整组模式写入 0.805 GB 前缀。512-token 块模式命中 5 块、未命中 7 块，前缀写入降到 0.470 GB。
- **完成后的 KV。** 单请求含 1,024 token 输入和 512 token 输出，保留期 600 s。完成后 `none`、`prompt`、`all` 分别留下 0、128、192 MiB。
- **四 stack 快照。** 四条 2,048-token 请求共享 1,024-token 前缀。`stack` 写入 16 MiB 前缀页且跨 stack 读取为 0。`global` 写入 4 MiB，单次快照跨 stack 读取总量为 12 MiB。

寿命路径沿用 R11.6 前 3,600 条 Mooncake 请求的 `0.5×` 到达率、4 stack、`per_request (least_loaded)`、`X=1e6`，模拟 1,800 s，扣除 360 s 预热后统计。两组各完成 2,167 条请求。

| `prefix_scope` | 前缀写入（GB） | 跨 stack 读取（GB） | 日均 P/E | stack P/E 最大 / 最小 | TPOT P90（ms） |
|---|---:|---:|---:|---:|---:|
| `stack`（默认） | 1,519.54 | 0 | 99.81 | 1.145 | 18.41 |
| `global` | 1,018.51 | 239,821.86 | 86.31 | 1.439 | 17.70 |

全局只存一份前缀时，这组负载的日均 P/E 下降 13.5%，跨 stack 读流量与磨损不均同时增加。重跑时，decode 时钟按前缀页实际所在的 stack 计算读轮数。`per_request` 对每个请求计算前缀读取，`coalesced`（旧名 `once`）合并同一前缀的读取，并为每个远端目标 stack 计算一次转发。CSV 的跨 stack 字节数累计 prefill 和 decode 访问。配置共享链路带宽上限时，额外的 decode 转发字节计入链路下限。本表沿用 R11.6 的链路配置，未启用共享上限。

### R12.5 prefill 到达过程与 M5

[`build_timeline`](../hbf/verify/timeline.py) 支持按未缓存 token 的计算时长（`colocated`，`prefill_rate`）或按新 KV 字节数和链路带宽（`disaggregated`，`prefill_transfer_gb_s`）分散写入。计算或传输资源按 FIFO 服务，写满的页随时间窗推进加入合法地址轨迹。新请求等 prefill 完成才进入 decode。其他已就绪的请求可以继续推进。M5 的 [`interference_arrival_process`](../hbf/lifetime/interference.py) 用这些写入区间计算每步 `gaps` 干扰，并用同一观察窗、同一页数计算平均速率对照。

缩小算例为 1 die × 16 bank，四条 4,096-token 输入、16-token 输出的请求每 25 ms 到达。观察 64 个 2 ms 时间窗，两个层间空隙各 500 µs，`tPROG=100 µs`，背景写入 48 页/步。两种定时方式都完成四条请求，写入 8,192 页 prefill KV，含背景后平均均为 176 页/步。固定步长用于比较 M5，表中额外时延没有反馈到时间线。

| prefill 模式 | 每次时长（ms） | 有 prefill 写入的步占比 | 峰值页/步（含背景） | M5 平均额外（µs） | M5 P99 额外（µs） | 平均速率对照（µs） |
|---|---:|---:|---:|---:|---:|---:|
| 同置，256,000 token/s | 16 | 53.1% | 304 | 428.1 | 900.0 | 100.0 |
| 分离，2.097 GB/s | 4 | 17.2% | 1,072 | 690.6 | 5,700.0 | 100.0 |

较快的分离传输把相同页数集中到更少的时间窗。在这个算例中，峰值写压超过层间空隙能吸收的写波数，平均速率对照低估了均值和尾部干扰。

寿命事件模拟默认仍使用 `--prefill-write-model average`。选用 `arrival` 时，分离模式需设置 `--prefill-transfer-gb-s`，同置模式使用 GPU prefill 速率或显式 `--prefill-rate`。模拟器在准入时预留页空间，按计算或传输时段分摊 M5 的编程页，并在 prefill 完成后才让请求进入 decode。每个量子内按各步的实际重叠页数计算 M5，保留一个量子的时延反馈。寿命 CSV 同时记录到达过程和同量子平均速率的均值与单步峰值，两种口径使用相同的编程页总数。纯 prefill 的空闲 decode 时段不计入写读干扰。

## R13 GPU 计时（AIConfigurator 查表）

R13 在 `hbf/ext/system/` 接入 NVIDIA AIConfigurator 实测算子表（固定提交 `6cd6f9686ab7`，写于 [hbf/aic.commit](../hbf/aic.commit)），通过 [scripts/aic_fetch.sh](../scripts/aic_fetch.sh) 将 `b200_sxm` / `h100_sxm` / `h200_sxm`（`vllm 0.24.0`）的 GEMM（BF16/FP8）、context attention、generation attention 与通信表抽取为 `.npz`（仅抽取时依赖 `pyarrow`，运行时仅用 `numpy` 与标准库）。`SystemOptions` 新增 `timing = "roofline" | "aic"`（默认 `roofline` 输出逐字节不变）；KV 驻留 HBF 时 decode 注意力保持 HBF 读时延加解析计算量，不查 generation attention 表；HBM 基线查 generation attention 表。

### R13.3 插值核对（[evidence/r13-aic-validation.csv](../evidence/r13-aic-validation.csv)、[tests/test_aic.py](../tests/test_aic.py)）

在独立临时环境安装官方 `aiconfigurator-core==0.12.0`，对 Llama-3.1-8B 与 70B 的实际算子尺寸在 **`b200_sxm`、`h100_sxm`、`h200_sxm` 三种 GPU**（各 432 点，`vllm 0.24.0`）上共抽检 **1,296 个点**：

| 算子表 | 抽检点数（每 GPU） | 最大相对误差 | 平均相对误差 | 验收标准 |
|---|---:|---:|---:|---|
| `gemm`（BF16 / FP8） | 540（180） | 0.000% | 0.000% | ≤ 5% |
| `context_attention` | 252（84） | 0.000% | 0.000% | ≤ 5% |
| `generation_attention` | 504（168） | 2.842% | 0.265% | ≤ 5% |

三张表误差均远低于 5% 目标。

### R13.4 第 1 项 B200 TPOT 重算对照（[scripts/r13_aic_compare.py](../scripts/r13_aic_compare.py)、[evidence/r13-aic-compare.csv](../evidence/r13-aic-compare.csv)）

在 B200（8 stack HBF 加装、`serial` / `stream`、BF16 稠密读）上重算第 1 项共 144 组点（含 `fp8`、`kivi2` 及 `prefetch:1`），下表摘录 BF16 `serial` 关键工况：

| 模型 | HBF stack | 上下文 | `B` | HBM 基线 TPOT：`roofline` / `aic` (ms) | HBF TPOT：`roofline` / `aic` (ms) | `HBF / HBM` 变化 |
|---|---:|---:|---:|---:|---:|---:|
| `llama-3.1-8b` | 8 | 8K | 8 | 3.69 / 4.28 (`1.16×`) | 3.60 / 4.02 (`1.12×`) | `0.98 → 0.94` |
| `llama-3.1-8b` | 8 | 32K | 32 | 23.82 / 22.13 (`0.93×`) | 20.52 / 21.08 (`1.03×`) | `0.86 → 0.95` |
| `llama-3.1-8b` | 8 | 128K | 64 | 174.14 / 154.72 (`0.89×`) | 146.85 / 147.48 (`1.00×`) | `0.84 → 0.95` |
| `llama-3.1-70b` | 8 | 8K | 8 | 25.07 / 26.05 (`1.04×`) | 24.87 / 25.34 (`1.02×`) | `0.99 → 0.97` |
| `llama-3.1-70b` | 8 | 32K | 64 | 129.09 / 120.89 (`0.94×`) | 112.28 / 114.51 (`1.02×`) | `0.87 → 0.95` |
| `llama-3.1-70b` | 8 | 128K | 64 | 451.22 / 404.78 (`0.90×`) | 382.99 / 385.21 (`1.01×`) | `0.85 → 0.95` |

- **线性层主导的小上下文**（8K、`B=8`）：实测 GEMM 核开销使 8B 的 HBM / HBF TPOT 分别上调 `+16%` / `+12%`（70B 仅 `+2%～+4%`）。
- **注意力主导的大上下文**（128K、`B=64`）：实测 FlashInfer decode 注意力达到 B200 HBM 带宽约 88–90%（高于 roofline 假设的 80% 折算系数），使 HBM 基线 TPOT 下降约 10–11%，而 HBF 侧仅变化 `+0.4%～+0.6%`，从而消除了此前报告指出的效率不对称，`8 stack HBF / HBM` 比值由 `0.84–0.85` 收敛至 `0.95`。
- **查表覆盖范围与假设基线说明**：B200 `generation_attention` 表的实测范围约为 `batch × seq ≤ 512K` token（Llama-3.1-8B 最大至 `B=8 × 64K`，70B 最大至 `B=8 × 32K`）；因此 32K 下 `B ≥ 32` 以及全部 128K 工况均超出实测边界，AIC 按最近实测边界点的 HBM 带宽利用率外推。此外，这些大上下文工况的 HBM 基线 KV 体积本身已超过 B200 的 180 GB HBM 容量，仅作假设性对比基线。

### R13.5 封装配置、容量检查与 HBFSim + ServeLoop 交叉核对

`hbf/ext/system/` 将 HBM 建模从 GPU 总容量/总带宽改为 `hbm_stacks × (hbm_stack_gb, hbm_stack_bw_gb_s)`（B200 默认 8 × 22.5 GB / 1,000 GB/s = 180 GB / 8 TB/s，H200 为 6 × 23.5 GB / 800 GB/s，H100-SXM 为 5 × 16 GB / 670 GB/s），新增三种装法 `attach = cascade | replace | hbf_only`（默认 `cascade` 保持输出逐字节不变）：
- `cascade`：保留完整 HBM stack，HBF 外挂并可选受 R11 的 `shared_link_gb_s` 聚合链路上限约束；
- `replace`：`hbm_stacks + hbf_stacks` 固定为封装总槽位（B200 为 8），HBM 容量与带宽按 `hbm_stacks` 线性缩放（AIC 查表在 `hbm_bw_scale < 1` 时按访存受限部分同步缩放），HBF 直连 GPU；
- `hbf_only`：0 HBM stack，decode 暂存与激活值工作空间放进可配置的 base-die SRAM（`base_die_sram_mib × hbf_stacks`）。

同时提供可复用的 [`check_hbm_capacity`](../hbf/ext/system/evaluate.py)（统计权重、激活与工作空间、decode 暂存及 HBM 固定张量，支持 `weights_on_hbm_frac` 供 R14 复用；超限时给出细分用量并建议将权重迁至 HBF，见 [tests/test_packaging.py](../tests/test_packaging.py)）。例如在 B200 上，Llama-3.1-8B（约 16 GB 权重）可放进 `replace 1+7`（22.5 GB HBM），而 Llama-3.1-70B（约 140 GB 权重）在 `replace 4+4`（90 GB）或 `1+7`（22.5 GB）均触发 HBM 超限告警。

**HBFSim + ServeLoop 交叉核对（[scripts/r13_5_serveloop_crosscheck.py](../scripts/r13_5_serveloop_crosscheck.py)、[evidence/r13-5-serveloop-crosscheck.csv](../evidence/r13-5-serveloop-crosscheck.csv)）**：沿用固定提交 `hbf/serveloop.commit`（`7d5d7a4`）和 `hbf/hbfsim.commit`（`8ab183c`），直接使用 ServeLoop 未改动的 HBM4 + HBF 系统配置（`eight-stack-baseline.cfg`、`6hbm-2hbf.cfg`、`4hbm-4hbf.cfg`，每 stack HBM4 2,048 GB/s × 0.94 = 1,925 GB/s、HBF 256 plane / `tR=4,000 ns`），在 Llama-3.1-8B 与 70B（BF16 稠密读）上核对每步耗时与 HBM/HBF 带宽利用率（目标误差 ≤ 15%）：

| 对照套件 | 模型 | 装法与配置 | `B` / `ctx` | HBFSim+ServeLoop 步时 (ms) | 本时钟步时 (ms) | 相对误差 | HBM 带宽占比（参 / 本） | HBF 带宽占比（参 / 本） |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ServeLoop `all-hbm` | 8B | `cascade 8 HBM` | 4 / 4K | 1.180 | 1.114 | -5.61% | 94.4% / 100.0% | 0.0% / 0.0% |
| ServeLoop `all-hbm` | 70B | `cascade 8 HBM` | 4 / 4K | 9.936 | 9.374 | -5.65% | 94.3% / 100.0% | 0.0% / 0.0% |
| ServeLoop `all-hbm` | 8B | `replace 6 HBM` | 4 / 4K | 1.553 | 1.485 | -4.34% | 95.7% / 100.0% | 0.0% / 0.0% |
| ServeLoop `all-hbm` | 70B | `replace 6 HBM` | 4 / 4K | 13.069 | 12.499 | -4.36% | 95.6% / 100.0% | 0.0% / 0.0% |
| ServeLoop `all-hbm` | 8B | `replace 4 HBM` | 4 / 4K | 2.297 | 2.228 | -3.00% | 97.0% / 100.0% | 0.0% / 0.0% |
| ServeLoop `all-hbm` | 70B | `replace 4 HBM` | 4 / 4K | 19.333 | 18.748 | -3.03% | 97.0% / 100.0% | 0.0% / 0.0% |
| 混合（权重 HBM / KV HBF） | 8B | `cascade 8+8` | 8 / 8K | 5.148 | 5.103 | -0.89% | 19.0% / 19.1% | 79.6% / 80.3% |
| 混合（权重 HBM / KV HBF） | 70B | `cascade 8+8` | 8 / 8K | 19.476 | 19.346 | -0.67% | 46.4% / 46.6% | 52.6% / 52.9% |
| 混合（权重 HBM / KV HBF） | 8B | `cascade 8+8 (link 1536G)` | 8 / 8K | 6.572 | 6.567 | -0.08% | 14.9% / 14.8% | 85.1% / 85.2% |
| 混合（权重 HBM / KV HBF） | 70B | `cascade 8+8 (link 1536G)` | 8 / 8K | 23.035 | 23.007 | -0.12% | 39.2% / 39.2% | 60.7% / 60.8% |
| 混合（权重 HBM / KV HBF） | 8B | `replace 6+2` | 8 / 8K | 17.765 | 17.715 | -0.28% | 7.3% / 7.3% | 92.2% / 92.5% |
| 混合（权重 HBM / KV HBF） | 70B | `replace 6+2` | 8 / 8K | 53.226 | 53.074 | -0.29% | 22.6% / 22.7% | 77.0% / 77.2% |
| 混合（权重 HBM / KV HBF） | 8B | `replace 4+4` | 8 / 8K | 10.221 | 10.173 | -0.47% | 19.1% / 19.2% | 80.2% / 80.5% |
| 混合（权重 HBM / KV HBF） | 70B | `replace 4+4` | 8 / 8K | 38.763 | 38.611 | -0.39% | 46.6% / 46.8% | 52.8% / 53.0% |

全部 14 组最大绝对步时误差为 **5.65%**（远低于 ≤ 15% 目标）：`all-hbm` 误差为 3.0%–5.6%（来自 ServeLoop/HBFSim 的 HBM4 时序建模相对 roofline `memory_eff=0.94` 的细微偏差），全部 8 组混合配置（权重 HBM / KV HBF）步时误差均在 **-0.08%～-0.89%** 以内，HBM/HBF 带宽占比偏差不超过 0.7 个百分点。核查确认：初版报告中 8B 混合配置约 -11%（70B 约 -5%）的误差并非映射表/ECC/OOB 开销（实测 `chunk=1..65,536` 页下单层 65,536 页 HBF 读耗时稳定为 258.27 µs 对理想 256.00 µs，达到 HBF 峰值 99.1%，与 R14 的权重读一致），而是自写驱动 [scripts/r13_5_serveloop_crosscheck.py](../scripts/r13_5_serveloop_crosscheck.py) 向第 2 批（LM-head）错误传入了第 1 批（4 层样本）的 `blocking_finish_ns` 作为 `issue_ns`——而 `SimulationSession` 按 `batch_relative_ns` 解释 `issue_ns`，导致 LM-head 前凭空插入了 4 层的空闲等待（8B 为 `4/32 = +12.5%`，70B 为 `4/80 = +5.0%`）。修正为 `issue_ns = 0.0` 后误差收敛至 1% 以内，我们的时钟本身未漏算开销，对第 1 项无影响。

## R14 权重放 HBF

在替换（`replace`）与全 HBF（`hbf_only`）封装下，70B 等稠密模型的权重无法全部装入 HBM。R14 新增权重放置选项 `weights = hbm | hbf | split`（默认 `hbm` 保持现有输出逐字节不变；`split` 支持按比例 `--weight-hbf-frac` 或按层数 `--weight-hbf-layers` 切分；当前仅支持稠密模型，MoE 显式报错）：

- **前端确定性条带（[hbf/frontend/weights.py](../hbf/frontend/weights.py)）**：HBF 权重作为运行开始前已驻留的只读区域写入 `addr.json` 的 `resident`，参照 FLINT 按确定性条带铺满全部 HBF stack 与 bank，每个 decode 步与每次 prefill 迭代读取全部 HBF 权重页；`rounds` 与 MQSim 均可直接对权重 + KV 联合轨迹计时（见 [tests/test_r14_weights.py](../tests/test_r14_weights.py)）。
- **系统计时与容量检查（[hbf/ext/system/evaluate.py](../hbf/ext/system/evaluate.py)、[hbf/ext/system/clock.py](../hbf/ext/system/clock.py)）**：`ext/system` 将 HBF 权重读取从 HBM 迁至 HBF 侧（按 `serial` / `stream` / `prefetch` 重叠规则计入 HBF 读时延与带宽），并复用 R13.5 的 `check_hbm_capacity` 校验 HBM 剩余空间（例如 B200 `replace 4+4` / `1+7` 原本装不下 70B BF16 权重，改为 `weights=hbf` 后 HBM 校验通过）。
- **寿命与读干扰刷新（[hbf/lifetime/sim/](../hbf/lifetime/sim/)）**：寿命模拟器新增常驻权重区域，与 KV 默认隔离写入前沿和擦除段；每个 decode 步按满度向权重块累加读计数，达到读干扰阈值 `X` 后复用现有搬移刷新逻辑（且稀疏 KV 的 `share` 不影响稠密权重的全量读计数）。

### R14.6 解析式与 FLINT 图 14 合理性对照（[scripts/r14_weights_crosscheck.py](../scripts/r14_weights_crosscheck.py)、[evidence/r14-flint-sanity.csv](../evidence/r14-flint-sanity.csv)）

在 Llama-3.1-70B BF16、8 stack × 512 GiB、`weights=hbf`、零 KV 写入（`policy=hbm_decode`，`kv_write_gb_s = 0.0`）且关闭读干扰量化松弛（`rd_slack = 0.0`）下核对解析刷新周期 $T = X / (\text{ppb} \times \text{steps/s})$（尾段填充度 $f_s < 1$ 按 $f_s^2$ 贡献页刷新速率），并与 FLINT 参数（$X = 10^6$、$\text{ppb} = 1,024$、50 token/s）的图 14 寿命量级对照：

| 工况 | `banks` / `ppb` / `X` | 步频（steps/s） | 解析周期 (s) | 模拟周期 (s) | 周期误差 | 单块日均 P/E | 单块到 1e5 P/E | 整盘磨损均衡到 1e5 P/E |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `analytic_ocp_x1e5_50sps` | 1,024 / 256 / 1e5 | 50.0 | 7.812 | 7.826 | +0.18% | 11,039.8 | 9.06 天 | 0.77 年 |
| `analytic_ocp_x1e6_50sps` | 1,024 / 256 / 1e6 | 50.0 | 78.125 | 78.267 | +0.18% | 1,103.9 | 90.59 天 | 7.74 年 |
| `flint_b1_50toks_50sps`（`B=1`） | 512 / 1,024 / 1e6 | 50.0 | 19.531 | 19.566 | +0.18% | 4,415.8 | **22.65 天** | 1.93 年 |
| `flint_b16_50toks_3p125sps`（`B=16`） | 512 / 1,024 / 1e6 | 3.125 | 312.500 | 313.104 | +0.19% | 276.0 | 362.39 天 | 30.97 年 |

四组工况模拟刷新周期与解析式的偏差仅 **+0.18%–+0.19%**（来自整数步进 $\lceil X/\text{ppb}\rceil$ 向上取整）；FLINT 参数在 `B=1`、50 token/s 下单个满权重块到 $10^5$ P/E 的寿命为 **22.65 天**，与 FLINT 图 14 报告的热块 7–33 天 / 几何均值 29 天处于同一量级（批大小增至 `B=16`、总吞吐仍为 50 token/s 时，因权重按步复用 16 倍，步频降为 3.125 steps/s，寿命相应延长 16 倍至约 1 年）。

### R14.6 ServeLoop（`weights-hbf-kv-hbm`）+ HBFSim 时序交叉核对（[evidence/r14-weights-crosscheck.csv](../evidence/r14-weights-crosscheck.csv)）

沿用固定提交 `hbf/serveloop.commit`（`7d5d7a4b767d`）和 `hbf/hbfsim.commit`（`8ab183cc5117`），使用 ServeLoop 原生 `weights-hbf-kv-hbm` 放置策略在 HBM4 + HBF 配置上核对 6 组 70B（W8 / BF16）与 8B（BF16）工况（目标误差 ≤ 15%）：

| 工况 | 模型 | 封装配置 | `B` / `ctx` | HBFSim+ServeLoop 步时 (ms) | 本时钟步时 (ms) | 步时误差 | HBF 带宽（参 / 本，GB/s） | 带宽误差 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `70b_w8_6hbm_2hbf_b1` | 70B W8 | `replace 6+2` | 1 / 1K | 133.143 | 132.674 | -0.35% | 522.1 / 523.9 | +0.33% |
| `70b_w8_4hbm_4hbf_b1` | 70B W8 | `replace 4+4` | 1 / 1K | 66.856 | 66.409 | -0.67% | 1,039.8 / 1,046.6 | +0.65% |
| `70b_w8_2hbm_6hbf_b4` | 70B W8 | `replace 2+6` | 4 / 2K | 45.150 | 44.966 | -0.41% | 1,539.7 / 1,545.6 | +0.38% |
| `70b_bf16_4hbm_4hbf_b1` | 70B BF16 | `replace 4+4` | 1 / 1K | 133.144 | 132.689 | -0.34% | 1,044.0 / 1,047.6 | +0.34% |
| `8b_bf16_4hbm_4hbf_b4` | 8B BF16 | `replace 4+4` | 4 / 2K | 14.555 | 14.488 | -0.45% | 1,031.3 / 1,036.0 | +0.45% |
| `8b_bf16_2hbm_6hbf_b4` | 8B BF16 | `replace 2+6` | 4 / 2K | 9.776 | 9.940 | +1.68% | 1,535.4 / 1,510.0 | -1.66% |

全部 6 组工况的 HBM 容量校验均通过，步时最大绝对误差 **1.68%**、HBF 带宽最大绝对误差 **1.66%**（均远低于 15% 目标）。

## R15–R16 HBFSim 后端

第 6 阶段（[docs/design/phase6-plan.md](../docs/design/phase6-plan.md)）将三后端分工调整为：**rounds 作主力**（全部参数扫描）、**HBFSim 作首选事件级计时核对**（单 stack 与多 stack）、**MQSim 保留为保守端对照**（ONFI 半双工、设备实际每块计数与设备内读优先）。R15 消除 HBFSim 转换器的逐页对象内存瓶颈并补齐每块计数；R16 将 HBFSim 正式接入 `hbf run` / `hbf check`。

### R15 按列存储转换器、流式发送与每块计数

- **按列存储与兼容接口（[hbf/backends/hbfsim/convert.py](../hbf/backends/hbfsim/convert.py)、[run.py](../hbf/backends/hbfsim/run.py)）**：`ConvertedBatch` 改为保存 NumPy 列（`lpa`、`op`、`addr`、`bytes`、`cls`、`useful_bytes`、`burst_bytes`、`burst_runs`），不再为每页构造 `ConvertedRequest`；保留 `.requests` 按需物化属性、旧 5 参数构造及 `write_replay_trace` 格式。`simulate_batches` 改为逐个子批经 `run_physical_batch` 从列拼装 TX 文本，发完即丢，同时将 `has_writes`、zone 重置检查与每子批读写页数改为整列计算。
- **每块计数（`block_counts.csv`）**：在 raw-physical 模式下由转换后的物理地址列用 `np.bincount` 统计每块 `reads` 和 `programs`；从 HBFSim 源码（`HbfController::block_erase_counts()`，`src/host/hbf_controller.cpp:3098-3111`；`HbfController::block_index()`，`5373-5382, 6263-6273`；`reserve_static_physical_block_extent(0, static_blocks)`，`simulation_session.cpp:310-318`）确认 `WEAR_SNAPSHOT` 的 `block_erase_counts` 严格按 `(stack, channel, die, plane, block)` 行主序排列并跳过每 plane 前 `static_blocks` 个只读静态块（其擦除数恒为 0）。据此在运行目录写出非零块的 `block_counts.csv`（列：`stack, channel, die, plane, block, reads, programs, erases`），并将汇总写入 `statistics.json`。
- **等价性与每块计数验收**：
  - 改前/改后在全部 **62 组测试范围、651 批发送报文**（覆盖 [tests/test_hbfsim.py](../tests/test_hbfsim.py)、[tests/test_multistack.py](../tests/test_multistack.py)、R9 15 点 `matched` / `fullpage`、R5 10 点 `plane` / `die` / `simulate_batches`）上，逐批 SHA-256 文本摘要 **100% 相同**；40 组运行目录的 `batches.csv`、`layers.csv`、`steps.csv` 与 `statistics.json`（除 `wall_seconds` 和新增计数字段）**逐字节相同**。
  - 在含读写混合与 page-0 自动擦除的小轨迹上同时运行 MQSim（`--hbf-write`，导出 `T-HBFW4` `block_counts.csv`）与 HBFSim，两边均经 [hbf/device/address.py](../hbf/device/address.py) 从 LPA 对齐物理坐标，每块 `(reads, programs, erases)` 逐块完全一致（含 `static_blocks > 0` 偏移回归，见 [tests/test_hbfsim.py](../tests/test_hbfsim.py)）。
- **大轨迹峰值内存与耗时对照**（1 stack OCP `16×4×16`，子批 8,192 页，只读轨迹，单进程实测）：

| 规模 | 版本 | 转换耗时 (s) | 发送+模拟耗时 (s) | 总耗时 (s) | Python `tracemalloc` 峰值 (MiB) | 进程峰值 RSS (MiB) | HBFSim 步时 (ns) |
|---|---|---:|---:|---:|---:|---:|---:|
| 3,145,728 页（24 层 × 131,072 页，384 子批） | R15 改前 | 31.426 | 34.077 | 65.503 | 956.10 | 3,269.57 | 14,387,935.86 |
| 3,145,728 页（24 层 × 131,072 页，384 子批） | R15 改后 | **0.338**（93.0×） | **16.350**（2.08×） | **16.688**（3.93×） | **61.54**（15.5×） | **143.70**（22.8×） | 14,387,935.86 |
| 12,582,912 页（32 层 × 393,216 页，1,536 子批） | R15 改后 | 1.501 | 65.605 | 67.106 | 190.70 | 394.66 | 57,551,743.42 |

全量单进程测试：`700 passed, 3 xfailed`（[evidence/pytest/r15.log](../evidence/pytest/r15.log)）。

### R16 `hbf run` / `hbf check` 接入 HBFSim

- **命令与默认设置（[hbf/cli.py](../hbf/cli.py)、[hbf/run.py](../hbf/run.py)）**：新增 `--backend {rounds,mqsim,hbfsim}`（配置键 `[backend] name`），`--analysis-only` 保留为 `--backend rounds` 别名，省略时保持现有默认行为不变。选 `hbfsim` 时跳过 `batches_from_trace` 直接送入 R15 按列转换器，在 `report.md` 输出 `## HBFSim` 节，`summarize_check` 按后端读取 `hbfsim_ns` 或 `mqsim_ns`（MQSim 的 `check.json` 键名不变）。默认打开按 die 阻塞（`0001-die-blocking`，可用 `--no-hbfsim-die-blocking` 关闭），沿用 `match_core_bw=True` 与 `burst` 读字节口径。显式拒绝仅适用于 MQSim 的选项（`--cache-read`、`--read-plane-ns`、`--coalesce-ns`、`--plane-rule`、`--hbf-write`、`--physical`、ONFI/挂起/调度覆盖）及无法映射到 HBFSim 的拓扑（如 `64x16`、非 4,096 B 页）。
- **主机侧读优先（`--write-order read_first`）**：经 HBFSim 源码（`SimulationSession::run_batch`，`src/physical/simulation_session.cpp:1360-1376, 1520-1560`）确认，同批内 `issue_ns` 相同且目标同为 `HBF_PHYSICAL` 的事务严格按输入行序从优先队列弹出并入队。`--write-order read_first` 在每个子批内将读稳定排在写前；若同一子批存在先写后读同页（RAW）依赖，则保持原序并在 `statistics.json` 累加 `read_first_fallback_batches`（无二进制单测与模拟器集成测试见 [tests/test_hbfsim_cli.py](../tests/test_hbfsim_cli.py)）。
- **验收 1：R9 15 点 `hbf check --backend hbfsim` 对照**（全部 15 点与 [evidence/r9-phase2a-3way.csv](../evidence/r9-phase2a-3way.csv) 的 `hbfsim_matched_ns` 一致，最大舍入差 `0.0046 ns`）：

| 工况 | `hbf check --backend hbfsim` (ns) | R9 `hbfsim_matched_ns` (ns) | 差值 (ns) | `rounds est_batches_ns` (ns) | `rounds` 相对误差 |
|---|---:|---:|---:|---:|---:|
| `dense-128k-1024` | 1,198,994.65 | 1,198,994.65 | 0.0046 | 1,259,072 | +5.01% |
| `dense-128k-384` | 2,948,058.56 | 2,948,058.56 | 0.0042 | 2,991,296 | +1.47% |
| `dense-128k-3072` | 1,152,652.05 | 1,152,652.05 | 0.0028 | 1,171,008 | +1.59% |
| `dense-32k-b8` | 1,198,994.65 | 1,198,994.65 | 0.0046 | 1,259,072 | +5.01% |
| `tokens1-128k-striped` | 47,296.33 | 47,296.33 | 0.0038 | 49,238 | +4.11% |
| `tokens5-128k-striped` | 130,878.33 | 130,878.33 | 0.0038 | 137,102 | +4.76% |
| `tokens5-128k-layer` | 167,204.33 | 167,204.33 | 0.0038 | 176,500 | +5.56% |
| `kivi2-dense-32k` | 58,419.91 | 58,419.91 | 0.0004 | 61,068 | +4.53% |
| `kivi2-tokens1-16` | 70,980.33 | 70,980.33 | 0.0038 | 75,162 | +5.89% |
| `kivi2-tokens1-128` | 26,353.67 | 26,353.67 | 0.0029 | 26,824 | +1.78% |
| `int4-dense-32k` | 88,434.33 | 88,434.33 | 0.0018 | 91,604 | +3.58% |
| `quest-tokens5-32k` | 91,944.33 | 91,944.33 | 0.0038 | 97,192 | +5.71% |
| `tr2048-dense-8k` | 70,841.17 | 70,841.17 | 0.0041 | 74,316 | +4.91% |
| `tr8192-tokens5-32k` | 149,288.33 | 149,288.33 | 0.0038 | 153,296 | +2.68% |
| `staggered-sink` | 24,012.61 | 24,012.61 | 0.0012 | 23,260 | -3.13% |

- **验收 2：多 stack 端到端**：`hbf check --backend hbfsim --model llama-3.1-8b --gpu b200 --stacks 4 --batch 4 --context 8192` 跑通，step 0 读 262,144 页，HBFSim `1,198,994.65 ns`、rounds `est_batches_ns = 1,259,072 ns`（`+5.01%`）、`tpot_hbf_est = 3.604 ms`（`1,109.8 tok/s`），且保留完整 `meta.json` 供 `hbf system` 复用。
- **验收 3：10 点写入干扰并列对照**（按 die 阻塞均开启；额外读时延增量，单位 ns）：

| 工况 | MQSim `fifo` (ns) | MQSim `read_first` (ns) | HBFSim 时间线 `fifo` (ns) | HBFSim 时间线 `read_first` (ns) | HBFSim 同子批 `fifo` (ns) | HBFSim 同子批 `read_first` (ns) |
|---|---:|---:|---:|---:|---:|---:|
| `P1_prog_fits_gap` | 0 | 0 | 0.0 | 0.0 | 100,547.6 | 0.0 |
| `P2_prog_overflows_gap` | 86,483 | 86,483 | 61,912.9 | 61,912.9 | 100,547.6 | 0.0 |
| `P3_prog_burst_tight` | 230,364 | 102,602 | 191,912.9 | 191,912.9 | 200,547.6 | 0.0 |
| `P4_prog_350us_spread` | 552,966 | 552,966 | 503,825.8 | 503,825.8 | 701,095.2 | 0.0 |
| `P5_erase_fits_gap` | 0 | 0 | 0.0 | 0.0 | 1,101,170.6 | 0.0 |
| `P6_erase_overflows_gap` | 737,203 | 629,008 | 701,170.6 | 701,170.6 | 1,101,170.6 | 0.0 |
| `P7_partial_1die_wave` | 102,601 | 102,601 | 87,816.9 | 87,816.9 | 97,816.9 | 0.0 |
| `P8_full_ocp_64die` | 152,966 | 152,966 | 106,510.9 | 106,510.9 | 206,510.9 | 0.0 |
| `P9_p2_coalesce_1ns` | 172,162 | 77,848 | 61,912.9 | 61,912.9 | 100,547.6 | 0.0 |
| `P10_partial_1plane_wave` | 60,442 | 60,442 | 60,632.9 | 60,632.9 | 100,632.9 | 0.0 |

**差别解释**：
1. **主机侧读优先 vs 设备内读优先**：在 R9 的 10 点时间线中，写波次比读早 `gap_ns`（10–1,200 µs）到达。HBFSim 的 `--write-order read_first` 仅在**同一子批（同 `issue_ns`）内**把读排到写前，无法越过早先已入队的写事务，因此在 R9 时间线上 `HBFSim read_first == HBFSim fifo`；而 MQSim（`T-HBFW2`）是**设备内 TSU 读优先**，在 `P3`（第二波写尚在队列中时读到达，读跳过第二波写使阻塞从 230 µs 降至 103 µs）、`P6`（擦除期间读跳过排队写）和 `P9`（`coalesce_ns=1` 拆开多 plane 写命令时读插队）上显著低于 `fifo`。当读写位于**同一子批**时（右两列，对应 `hbf run --backend hbfsim --write-order read_first` 的按子批发送），主机侧读优先把读稳定排到写前，全部 10 点读增量均降为 `0.0 ns`（`read_first_fallback_batches = 0`）。
2. **ONFI 半双工总线开销**：在 `P2`、`P4`、`P7`、`P8` 上 MQSim 比 HBFSim 高约 15–50 µs，原因是 MQSim 按 ONFI 半双工在窄核心通道上串行传输多 plane 编程页数据及命令，而 HBFSim 将命令与数据按独立流水建模；`P9` 另因 HBFSim 不使用 MQSim 的 `coalesce_ns=1` 窗口而与 `P2` 一致。这也印证了第 6 阶段保留 MQSim 用于设备内读优先核对和保守端对照的必要性。

全量单进程测试：`714 passed, 3 xfailed`（[evidence/pytest/r16.log](../evidence/pytest/r16.log)）。

## 规范一致性审查（OCP HBF v0.7.0）

第 1 阶段之后，由两个子代理先后对照 OCP HBF 规范 v0.7.0 审查并互相核实，关键数字另行复算。页码取自规范 PDF 页脚。结论：独立 plane 的结果都有效；页在 plane 内的偏移不符合规范，影响所有 lockstep 和条带布局的结论；另有两项配置能力缺失和若干文档措辞问题。

| # | 问题 | 规范依据 | 影响 | 处理 | 状态 |
|---|---|---|---|---|---|
| S1 | 页在 plane 内的偏移由 MQSim 按写入或首次读的顺序分配；规范是地址决定位置（无页级 FTL） | §4.6 p22–23 地址位序与图 4；§5.4.1 p58 块内连续写、禁止跳地址、写 page 0 自动擦除；§5.7 p62–63 由地址算 page-0；§11.4 p117 无 GC、只做块级重映射 | lockstep 轮数：4 层 × 32K、5% 选页、32 联动时，不加 prefill 43 轮，按规范 122 轮；独立 plane 不受影响 | 分析默认用静态偏移；prefill 按地址顺序写满；多 plane 运行要求页已写入 | 已改：分析默认静态位置；prefill 按地址顺序写满（含填充页）；多 plane 运行拒绝读未写页；条带结论已重测 |
| S2 | 读未写过的页在规范中返回错误，MQSim 却分配新页并成功返回 | 表 12 p60 "Read from ErasePage"，错误码 0x7；§11.5.1.7 p120 | 同 S1 | 统计并拒绝（多 plane 时）读未写页 | 已改：分析默认静态位置；prefill 按地址顺序写满（含填充页）；多 plane 运行拒绝读未写页；条带结论已重测 |
| S3 | 条带布局的填充地址没有写入，MQSim 把后续页的偏移压紧 | §5.4.1 第 4 条 "No skipping or jumping of 4KiB local address" | 条带布局 lockstep-64 每层按规范 18 轮，报告写成 32 轮；"条带化在 lockstep 下无效"的结论不成立 | prefill 连同填充地址一起写 | 已改：分析默认静态位置；prefill 按地址顺序写满（含填充页）；多 plane 运行拒绝读未写页；条带结论已重测 |
| S4 | README 的 lockstep 示例没加 `--prefill` | 同 S1 | 示例结果低估约 2.8 倍 | 改示例 | 已改：分析默认静态位置；prefill 按地址顺序写满（含填充页）；多 plane 运行拒绝读未写页；条带结论已重测 |
| S5 | 规范示例层级没有现成配置：每主机通道 2 条 core die 通道 × 每通道 2 die × 每 die 16 bank，共 1,024 bank；地址先 bank 后 die | 图 4 p23（"for example"）；表 3 p16 只给 cube 汇总，信息不全 | 现有 T-PLANE 用 SPLASH 的 16 die × 64 plane，分组不同 | 新增规范示例拓扑和地址顺序 | 已改：新增 `--topology ocp`（32 通道 × 2 die × 16 bank，规范地址顺序） |
| S6 | 规范三档带宽 0.384/1.536/3.072 TB/s 无法配置：16 通道下每通道 24/96/192 GB/s 不是 2 的幂，配置检查拒绝 | 表 2、表 4 p16 | 无法做带宽档位扫描 | 放宽检查，传输时间与 MQSim 的整数算法一致 | 已改：放宽检查，`transfer_ns` 与 MQSim 的整数算法一致，新增 `--aggregate-gb-s`；三档的单页时延与 MQSim 逐 ns 相等 |
| S7 | 文档措辞：缓冲个数写成"要求"；"16x16 对应规范示例"；"16 die × 64 plane 和 HBF 一致"；"标称 1 TB/s"；512 GiB 是物理容量而规范表 3 是用户容量 | §5.3.1 第 7 条 p57；图 4；表 3、表 4 | 仅文档 | 改措辞并注明出处 | 已改：缓冲改为"支持"并引原文；16x16、16 die × 64 plane、1,024 GB/s 注明出处；容量区分物理与用户；64 B 突发注明只对主机链路成立 |
| S8 | 调度按 die 门控（T-PLANE、T-CACHE），规范按 bank 排序感测、每 bank 两个缓冲 | §5.3.1 第 5b–8 条 p57 | 多 plane 模式下时延偏保守，轮数不变 | 不改：chip 当 plane 模式即按 bank 独立调度；在文档中说明 | 不改，已写入 README"尚不支持"表 |
| S9 | 读计数、刷新、坏块、ECC、读重试、数据保持未建模 | §4.4 p19；§11.5 p118（刷新是主机责任）；§4.1；§5.3.1 第 9 条；§9 p106 | 无故障时不改变轮数和利用率 | 列为范围外 | 不改，已写入 README"尚不支持"表 |

## 局限与下一阶段接口

- MQSim 主结果沿用 SSD 的 chip 门控、固定 ONFI 命令和 PCIe/NVMe 协议。上游没有 cache read，感测和传输不能重叠；T-CACHE 为用户读补上了双缓冲，映射读和 GC 读仍走上游路径。T-CMD 的合并窗口对所有新事务统一生效，所以孤立批次和重叠批次都会多出 W 的等待。理想估算给出相应的吞吐下界模型，T-ONFI 用于独立研究四项命令时序。
- I2 只在 `NVM_PHY_ONFI_NVDDR2::Send_command_to_chip` 记录命令下发。同文件 `perform_interleaved_cmd_data_transfer` 发出的 die 交错命令没有 issue 记录，后续的 cmd_done、ready、data 事件仍有记录。目前所有配置每 chip 只有 1 个 die（多 plane 时 P>1，但 die 交错路径只在 D>1 时使用），不经过该路径。若以后用 D>1 的配置分析时间线，需要补记这一处。
- 运行需要 `/usr/bin/time`（GNU time）记录峰值 RSS。缺少时中间件在启动 MQSim 前报错，并提示安装 `time` 包。
- 轨迹按时间戳开环发射，层、步的服务时间通过事后相加重建。GPU 计算、层间动态依赖和真实模型决策反馈仍待接入。
- 真实模型可逐步导出 `Access` 决策表及形状 meta。访问记录的表头不变，`kind` 现在指张量名，`bits` 必须等于该张量的存储位宽。张量规格 `TensorSpec(name, bits, dims)` 由 `--tensors` 或 Python 接口声明，默认是 BF16 的 K 和 V，此时两种布局的 LPA 与原公式逐位相同，有测试逐页核对。各方法的表达方式：
  - KIVI：2 bit 或 4 bit 的 K、V，加量化参数张量，如 `K_scale`。
  - ThinK 静态通道裁剪：K 的 dims 小于 head_dim。
  - 低秩：latent 张量，dims 取秩。
  - Quest：页摘要是每块一行而不是每 token 一行，现在的 token 区间语义表达不了，需要单独的块索引维度，尚不支持。
  - StreamingLLM、SnapKV：沿用 BF16 的 K、V，只改变读取的 token 区间。
- 每页 token 数与有用字节按各张量的 `dims × bits` 计算。`layer_contiguous` 按 (层, 张量, 头) 依次预留区域，各张量的块数可以不同。`vllm_interleaved` 要求各张量每页 token 数相同。尚未支持的情况有两种：一是读一个张量的部分通道（动态通道选择），需要通道主序布局；二是同一张量在不同 token 段使用不同位宽，例如 KIVI 的全精度残差窗口，目前要声明成两个张量。
- decode 追加写适合先在 HBM 缓冲，攒够完整页后提交给 HBF。对未满页保留 token 范围和有效位图，待下一阶段定义尾页 flush、写可见性、覆盖及读后写顺序。当前完整页 prefill 写可以用作控制对照。

## 结果文件

**第 2 阶段 B（一），本机运行（提交 `fb9631d`）**：全量 pytest 共 **350 项通过，3 项 xfail**，[测试日志](../evidence/pytest/local-20261127T165020.log)；3 项 xfail 不变。实验汇总表在 [evidence/phase2b/](../evidence/phase2b/)，运行方法见 [docs/local-runs.md](../docs/local-runs.md)。

**第 8 轮审查修正后（提交 `27ce1ca`）**：全量 pytest 共 **156 项通过，3 项 xfail**，用时 15 min 8 s，[测试日志](../evidence/pytest/round8.log)（只保存了结束状态）；3 项 xfail 不变。新增 9 项：T-CACHE 空闲 chip 回归、条带布局补页与稠密均衡（5 组）、主机通道错开、核心通道下界、生成器与 CLI 边界。更早的三次全量运行（147、146、138 项）没有保存日志。

**实验排查复审修正后（提交 `9f69e3d`）**：全量 pytest 共 **147 项通过，3 项 xfail**，用时 14 min 40 s；3 项 xfail 不变。新增联动组 `group_sense` 测试，并扩充了贪心下界、HBF-EventLab 变长项和 `uniform_tokens` 边界的测试。

**实验排查修正后（提交 `e6397a6`）**：全量 pytest 共 **146 项通过，3 项 xfail**，用时 14 min 42 s；3 项 xfail 不变。新增 8 项：分段放行改为一次感测（含 HBF-EventLab MOCS 1 对照）、额度下界不超过轮数的随机测试（5 组）、`uniform_tokens`、生成模式越界报错、多 plane 不给估算与子批轮数列。

**协议约束修正后（提交 `c948424`）**：全量 pytest 共 **138 项通过，3 项 xfail**，用时 14 min 34 s；3 项 xfail 不变。比规范一致性修正时多 12 项，均为协议约束测试。

**规范一致性修正后（提交 `873b8f1`）**：全量 pytest 共 **126 项通过，3 项 xfail**，用时 14 min 27 s，[测试日志](../evidence/pytest/spec-review.log)。3 项 xfail 不变。比第 1 阶段多 10 项：静态位置与 MQSim 物理位置核对（含条带布局）、多 plane 拒绝读未写页、`ocp` 地址映射与 MQSim 运行、三档带宽的单页时延。

**第 1 阶段（提交 `970c2b8`）**：全量 pytest 共 **116 项通过，3 项 xfail**，用时 14 min 19 s，[测试日志](../evidence/pytest/stage1.log)。3 项 xfail 与第 0 阶段相同。新增测试 58 项（含参数化），其中 `tests/test_analysis.py` 17 项、`tests/test_plane.py` 41 项；两项 GC 边界测试改为显式使用 64 块。


**第二轮审查修改后（提交 `df8925e`）**：全量 pytest 共 **58 项通过，3 项 xfail**。3 项 xfail 是 T5 的 PCIe 严格相等，以及 T8 的 16×64@1% 和 256×4@50%。全量运行（含规模测试）在 `df8925e` 之前的代码上完成，结果为 57 项通过、3 项 xfail；`df8925e` 只改动了 GC 预算、T8 的 xfail 写法和文档，此后非规模测试重跑为 43 项通过、3 项 xfail，新增 1 项重写场景的 GC 测试。六组 T9 的层时延与上一轮逐位一致。本轮新增的证据：
- [测试日志](../evidence/pytest/review-round2.log)
- [T8 三拓扑摘要](../evidence/t8-topologies.csv)
- [T9 不拆分对照](../evidence/t9-unsplit.csv)

以下为上一轮记录。

复审修复后，以代码提交 `afa5a2a` 跑完全部 pytest，共 **43 项通过，1 项 xfail**。非规模测试通过 34 项，T10 通过 6 项，T9 的三个拓扑用例各跑完两种布局。六组 T9 的层时延、步时延及两种估算均与表中数据一致。T5 的基线和 PCIe 加倍逐批复测为 72,020 ns 和 71,956 ns，严格相等预期保留为 xfail。 [本轮复测日志](../evidence/pytest/recheck-fixes.log)

容量回归使用 16×1、每 plane 125 块的配置。最后一个完整页 LPA 476,157 以 LBA 3,809,256 正常完成，只发出一次闪存读。下一页在写入轨迹前被拒绝。每 plane 125.5 块等小数配置也在生成 XML 前被拒绝。常规 CLI 的 16,384 页设置被拒绝。

CLI 和主线程中的 API 调用会在模拟期间暂时处理 SIGTERM，清理 GNU time 与 MQSim 进程组后恢复原有信号处理方式，再递交 SIGTERM。回归测试使用含空格路径的解释器和模拟器替身，分别验证内部超时与外部 SIGTERM。另用外层 GNU `timeout` 复现原调用方式，退出码为 124，替身停止写入。工作线程中的外部信号处理由宿主进程负责。

T10 性能表为首次实测。本轮复测中，8,192 页用时 0.365 s，32,768 页用时 4.526 s，同组地址从 64K 同时到达改为 8×8K 后，墙钟时间由 19.421 s 降至 1.719 s。两种方式的模拟服务时延分别为 561.492 µs 和 576.160 µs。

复测原始记录位于 `runs/recheck-validation/`、`runs/recheck-t9-*/` 和 `runs/recheck-t10/`。历史结果及关键版本见 [上一轮复测日志](../evidence/pytest/review-fixes.log)、[T9 结果](../evidence/t9.csv)、[T10 结果](../evidence/t10.csv) 和 [验证证据索引](../evidence/README.md)。
