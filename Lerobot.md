# Lerobot

## 1. 项目概述：基于 LeRobot SO-101 的数据采集与 ACT 策略训练实践

本项目基于 Hugging Face LeRobot 框架和 SO-101 主从机械臂，完成了从环境配置、机械臂标定、主从遥操作、视觉数据采集，到 ACT（Action Chunking with Transformers）策略训练的完整流程。

项目使用一台 SO-101 Leader 机械臂控制一台 SO-101 Follower 机械臂，并通过手眼摄像机+外接摄像头采集机器人操作过程中的视觉数据。录制的数据随后用于训练 ACT 模型，使机器人能够根据摄像头图像自主生成动作。

项目参考文档：
《LeRobot SO-ARM101机械臂使用文档-v0.4.3、v0.5.1》

由于该项目只是用于跑通训练流程，实现快速上手，实验任务设定较简单，主要为：

> 抓取桌面的娃娃，移动并放置到目标位置

项目流程如下：

```mermaid
flowchart LR
    A[环境配置] --> B[机械臂连接与标定]
    B --> C[主从遥操作测试]
    C --> D[摄像头配置]
    D --> E[示范数据录制]
    E --> F[数据集检查]
    F --> G[ACT策略训练]
    G --> H[模型推理与真实机器人测试]
```

---

## 2. 实验环境

### 2.1 硬件环境

| 设备          | 配置                                 |
| ----------- | ---------------------------------- |
| 操作系统        | Ubuntu 22.04                       |
| GPU         | NVIDIA GeForce RTX 5070 Laptop GPU |
| Leader机械臂   | LeRobot SO-101 Leader              |
| Follower机械臂 | LeRobot SO-101 Follower            |
| 摄像头数量       | 2（手眼相机+环境相机）               |
| 机械臂连接方式     | USB串口                              |

#### 机械臂组装
单臂安装顺序：先底部后末端。
- 底座 --> 肩部旋转部件 --> 大臂 --> 小臂 --> 腕部 --> 夹爪

Leader臂和Follower臂舵机采用不同齿比及电压，安装时需注意加以区分。
||Leader臂| Follower臂|
|--|--|--|
|舵机电压|7.4V|12V|
|减速比|1:147|1:345|

注意点：
- 腕部舵机方向涉及物理限位及夹爪朝向
- 安装夹爪舵机前预埋M3螺母，方便后续安装手眼相机支架

### 2.2 软件环境

主要软件环境如下：

| 软件          | 版本                 |
| ----------- | ------------------ |
| Python      | 3.10               |
| PyTorch     | 2.7.1+cu126        |
| CUDA Driver | CUDA 13.0          |
| Conda环境名    | `lerobot`          |

GPU检查结果：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

输出：

```text
True
```

进一步检查GPU型号：

```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

输出：

```text
NVIDIA GeForce RTX 5070 Laptop GPU
```

---

## 3. Conda与LeRobot环境配置

安装Miniconda
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
sh Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc
```

创建独立Python环境：

```bash
conda create -n lerobot python=3.10
conda activate lerobot
```

每次重新打开终端后，需要进入LeRobot环境：

```bash
conda activate lerobot
```

克隆代码库（路径不能含有中文）：

```bash
git clone https://github.com/JoyandAI/lerobot.git
git pull
```
进入lerobot目录，安装lerobot的依赖包，指定添加飞特舵机相关驱动

```bash
cd lerobot
pip install -e ".[feetech]"
```

安装ffmpeg：
```bash
conda install -c conda-forge ffmpeg=7.1.1
```


---

## 4. 机械臂串口识别与舵机编号

### 4.1 查找串口设备

连接Leader和Follower机械臂后，执行：

```bash
lerobot-find-port
```

按照终端指令（拔掉其中一个驱动板）可以分别得到主臂和从臂的端口号。
Linux下，需要增加串口设备文件的读写权限
```bash
sudo chmod +666 /dev/ttyACM0 /dev/ttyACM1
```

不过，`ttyACM0` 和 `ttyACM1` 并不是固定的。为了避免设备顺序变化，使用以下命令查看稳定设备路径：

```bash
ls -l /dev/serial/by-id/
```

得到类似结果（端口号可能改变，id始终不变）：

```text
usb-1a86_USB_Single_Serial_5B3E089707-if00 -> ../../ttyACM1
usb-1a86_USB_Single_Serial_5B61034719-if00 -> ../../ttyACM0
```

后续脚本中建议始终使用完整的 `/dev/serial/by-id/...` 路径。

### 4.2 舵机编号
所有舵机出厂时编号均为1，因此最开始安装时不要全部串联在一起。从末端电机开始按照终端要求逐个连接并编号。

运行编号脚本，此处我的从臂端口号为`ttyACM1`，如果端口号为`ttyACM0`需替换
```bash
lerobot-setup-motors --robot.type=so101_follower --robot.port=/dev/ttyACM1
```
如果是对主臂舵机编号，使用以下命令：
```bash
lerobot-setup-motors --teleop.type=so101_leader --teleop.port=/dev/ttyACM0
```
脚本执行后，从6（夹爪）-5（腕部）-4（小臂）-3（大臂）-2（肩部旋转）-1（底部）的顺序逐个编号，编号时，驱动板**仅连接**当前关节的舵机。
编号完成后，连接所有舵机。

---

## 5. 手动标定

机械臂首次使用前需要进行标定。Leader机械臂的标定命令为（id可以自定义，此处为我的自定义id）：

```bash
lerobot-calibrate \
  --teleop.type=so101_leader \
  --teleop.port="/dev/ttyACM0" \
  --teleop.id=RLeader
```

Follower机械臂的标定命令为：

```bash
lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port="/dev/ttyACM1" \
  --robot.id=Rfollower
```

命令运行后出现下列信息

```text
Move robot to the middle of its range of motion and press ENTER...
```

需要按照终端提示移动机械臂，包括：

1. 将机械臂放置在中间姿态（Middle Position），其中夹爪的动爪在上，固定爪在下；
2. 将机械臂移动到各关节运动范围的极限位置（最大最小限位），直到MIN，MAX数值不再变化；
3. 按下Enter保存标定结果。

需要注意，`RLeader` 和 `Rfollower` 是LeRobot配置中的设备标识，不等同于Linux中的串口名称。

---

## 6. 主从遥操作测试

完成标定后，断电Follower臂一次。示教前确保主从臂姿态一致（最好均rest位，否则从臂可能自然落下导致结构件损伤）

示教命令：

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port="/dev/ttyACM1" \
  --robot.id=Rfollower \
  --teleop.type=so101_leader \
  --teleop.port="/dev/ttyACM0" \
  --teleop.id=RLeader \
  --display_data=true
```

加入摄像头后的命令示例（注意camera的index_or_path需要在后期确认摄像头编号后按实际情况填入，此处为2）：

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port="/dev/ttyACM1" \
  --robot.id=Rfollower \
  --robot.cameras='{
    "handeye": {
      "type": "opencv",
      "index_or_path": 2,
      "width": 640,
      "height": 480,
      "fps": 30
    }
  }' \
  --teleop.type=so101_leader \
  --teleop.port="/dev/ttyACM0" \
  --teleop.id=RLeader \
  --display_data=true
```

成功运行后，应检查：

* Leader关节运动是否能实时映射到Follower；
* Follower运动方向是否正确；
* 是否存在明显抖动或延迟；
* 夹爪开合是否正常；
* 摄像头画面是否正常；
* 图像分辨率和帧率是否稳定。

---

## 7. 摄像头配置

本项目使用OpenCV接口读取摄像头。

查看当前有的摄像头：

```bash
lerobot-find-cameras
```
输出类似于（注意此处摄像头编号以id处为主，并非Camera #的数字）：
```text
...
--- Detected Cameras ---
Camera #0:
  Name: OpenCV Camera @ /dev/video0
  Type: OpenCV
  Id: /dev/video0
  Backend api: V4L2
  Default stream profile:
    Format: 0.0
    Fourcc: YUYV
    Width: 640
    Height: 480
    Fps: 30.0
...
```

在`lerobot/output/captured_images`目录下确认finalizing image，确认手眼相机配置及编号：

```json
{
  "handeye": {
    "type": "opencv",
    "index_or_path": 2,
    "width": 640,
    "height": 480,
    "fps": 30
  }
}
```
摄像头编号也可能在重启或重新插拔后发生变化。每次重新接线后最好先确认编号。

---

## 8. 示范数据录制

### 8.1 数据集设计

本项目通过Leader控制Follower执行任务，同时录制：

* 摄像头图像；
* Follower机械臂关节状态；
* Leader产生的动作指令；
* 时间戳；
* Episode信息；
* 任务描述。

一个数据集通常对应一个主要任务，例如：

```text
Grab the toy
```

`single_task` 表示该数据集中所有Episode共享的自然语言任务描述。

为了保证模型能够学习稳定行为，同一数据集中的：

* 物体类型；
* 操作目标；
* 场景布置；
* 成功条件；

应保持基本一致。

如果多个任务差别较大，建议分别建立不同数据集，或者使用明确的多任务标注，而不是简单混合录制。

### 8.2 录制脚本

为了避免每次手动输入完整命令，创建了 `record.sh` 脚本。

```bash
#!/bin/bash

HF_USER="【按实际设定填写】"
DATASET_NAME=$1

lerobot-record \
  --robot.type=so101_follower \
  --robot.port="/dev/ttyACM1" \
  --robot.id=Rfollower \
  --robot.cameras='{
    "handeye": {
      "type": "opencv",
      "index_or_path": 2,
      "width": 640,
      "height": 480,
      "fps": 30
    }
  }' \
  --teleop.type=so101_leader \
  --teleop.port="/dev/ttyACM0" \
  --teleop.id=RLeader \
  --dataset.repo_id="${HF_USER}/${DATASET_NAME}" \
  --dataset.single_task="${DATASET_NAME}" \
  --dataset.num_episodes=10 \
  --dataset.episode_time_s=20 \
  --dataset.fps=30 \
  --dataset.video=true \
  --dataset.vcodec=libsvtav1 \
  --dataset.push_to_hub=false \
  --display_data=true
```

首次运行前，为脚本添加执行权限：

```bash
chmod +x record.sh
```

运行脚本：

```bash
./record.sh test
```

其中，`test` 会同时用于：

```text
数据集名称：<HF_USER>/test
任务描述：test
```

### 8.3 当前录制参数

| 参数                 | 当前设置                |
| ------------------ | ------------------- |
| Episode数量          | 10                  |
| 每个Episode时长        | 20秒                 |
| 录制帧率               | 30 FPS              |
| 图像分辨率              | 640 × 480或640 × 360 |
| 视频编码               | `libsvtav1`         |
| 上传Hugging Face Hub | `false`或按需设置        |
| 图像写入线程             | 每个摄像头4个线程           |


---

## 9. 数据集存储

LeRobot数据集通常会保存在Hugging Face缓存目录中，而不一定保存在当前项目文件夹。

可能的本地位置包括：

```bash
~/.cache/huggingface/lerobot/
```

或者：

```bash
~/.cache/huggingface/hub/
```

可以使用以下命令搜索数据集：

```bash
find ~/.cache/huggingface -iname "*数据集名称*"
```

例如：

```bash
find ~/.cache/huggingface -iname "*test*"
```
---

## 10. ACT策略训练

### 10.1 训练命令

本项目使用ACT策略进行训练，命令如下：

```bash
lerobot-train \
  --dataset.repo_id="【Hugging Face用户名】/test" \
  --policy.type=act \
  --output_dir=outputs/train/act_so101_test \
  --job_name=act_so101_test \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --wandb.enable=false
```

当前主要训练配置包括：

| 参数                   | 设置          |
| -------------------- | ----------- |
| Policy               | ACT         |
| Backbone             | ResNet-18   |
| Batch size           | 8           |
| Training steps       | 100000      |
| Observation steps    | 1           |
| Action steps         | 100         |
| VAE                  | Enabled     |
| Device               | CUDA        |
| Save frequency       | 20000 steps |
| Log frequency        | 200 steps   |
| Evaluation frequency | 20000 steps |
| Weights & Biases     | Disabled    |

训练开始时，终端依次显示：

```text
Creating dataset
Creating policy
Creating optimizer
Creating scheduler
Logs will be saved locally
```

这说明数据集、模型、优化器和学习率调度器已经成功初始化，但不能仅根据这些信息判断完整训练已经成功结束。

判断训练是否完成，需要进一步确认：

* 训练是否运行到目标steps；
* Loss是否正常下降；
* 是否出现CUDA Out of Memory；
* 输出目录是否生成checkpoint；
* 是否生成最终模型文件；
* 训练进程是否正常退出。

模型输出目录为：

```bash
outputs/train/act_so101_test
```

检查输出文件：

```bash
ls -lh outputs/train/act_so101_test
```

---

## 11. GPU兼容性问题

训练过程中出现了类似警告：

```text
NVIDIA GeForce RTX 5070 Laptop GPU with CUDA capability sm_120
is not compatible with the current PyTorch installation.
```

当前PyTorch信息为：

```text
PyTorch: 2.7.1+cu126
CUDA available: True
GPU: NVIDIA GeForce RTX 5070 Laptop GPU
```

PyTorch当前编译支持的架构为：

```text
sm_50
sm_60
sm_70
sm_75
sm_80
sm_86
sm_90
```

但RTX 5070 Laptop GPU对应的新架构`sm_120`没有包含在当前PyTorch二进制包的架构列表中。

即使：

```python
torch.cuda.is_available()
```

返回：

```text
True
```

也只说明PyTorch能够检测到CUDA设备，不代表当前PyTorch版本完整支持该GPU架构。

该问题可能导致：

* 部分CUDA算子无法运行；
* 训练在某一步骤报错；
* 运算回退或性能异常；
* 无法充分利用GPU；
* 出现 `no kernel image is available` 等错误。

后续需要根据新GPU架构，升级到支持该架构的PyTorch版本，或者使用官方提供的Nightly版本。

实际解决方案：

```text
pytorch版本：2.7.1+cu128
```

---

## 12. 模型测试
### 12.1 测试

测试命令如下
```bash
lerobot-record  \
  --robot.type=so101_follower --robot.port=/dev/ttyACM1 --robot.id=Rfollower \
  --teleop.type=so101_leader --teleop.port=/dev/ttyACM0 --teleop.id=RLeader \
  --robot.disable_torque_on_disconnect=true \
  --robot.cameras="{'wrist': {'type': 'opencv', 'index_or_path': 2, 'width': 640, 'height': 480, 'fps': 30}, 'front': {'type': 'opencv', 'index_or_path': 3, 'width': 640, 'height': 480, 'fps': 30}}" \
  --display_data=true \
  --dataset.single_task="Grab the toy" \
  --policy.path=outputs/pretrained_model \
  --policy.device=cuda \
  --dataset.repo_id=${HF_USER}/eval_so101 --dataset.push_to_hub=false
```
### 12.2 报错信息
测试过程中曾反复出现：

```text
No policy or teleoperator provided, skipping action generation.
This is likely to happen when resetting the environment without a teleop device.
The robot won't be at its rest position at the start of the next episode.
```
该提示出现在Episode结束后的环境重置阶段，表示程序准备重置机械臂时，没有可用于自动生成复位动作的策略或遥操作设备，因此无法自动将机器人移动到预设的rest position。

如果正式录制阶段能够正常通过Leader控制Follower，且数据中的动作、状态和图像均被正确保存，这条信息不一定表示本次Episode录制失败。但它会带来一个问题：下一个Episode开始时，机械臂可能仍停留在上一个Episode结束的位置。

因此，每个Episode之间应手动完成以下操作：
1. 将Follower恢复到统一的初始姿态；
2. 将操作物体放回初始位置；
3. 检查摄像头视野；
4. 确认Leader和Follower姿态没有明显偏差；
5. 再开始下一个Episode。

如果每个Episode的初始状态差异过大，会增加模型的学习难度甚至导致学习失败。

---

## 13. 遇到的主要问题

### 13.1 串口名称会交换

问题：

```text
Leader和Follower在ttyACM0、ttyACM1之间交换
```

解决方法：

```text
使用 /dev/serial/by-id/ 稳定识别设备
```

### 13.2 串口权限不足

问题：

```text
Permission denied: /dev/ttyACM0
```

临时解决：

```bash
sudo chmod 666 /dev/ttyACM0
```

长期解决：

```bash
sudo usermod -aG dialout $USER
```

### 13.3 脚本无法执行

问题：

```text
Permission denied: ./record.sh
```

解决：

```bash
chmod +x record.sh
```

### 13.4 Episode之间没有自动复位

问题：

```text
No policy or teleoperator provided, skipping action generation
```

影响：

```text
下一个Episode可能从上一个Episode的结束姿态开始
```

当前处理方法：

```text
在每个Episode之间手动恢复机械臂和物体的初始状态
```
---

## 14. 数据质量改进建议

相比单纯增加Episode数量，示范数据的一致性和质量通常更加重要。

后续采集应重点保证：

1. 每个Episode从相近的机械臂初始姿态开始；
2. 目标物体的初始位置分布合理；
3. 操作动作平滑，避免突然抖动；
4. 不将明显失败的示范混入训练集；
5. 摄像头位置保持固定；
6. 场景光照保持基本稳定；
7. 每个Episode完整覆盖任务开始到任务完成；
8. 任务完成后不要录入过多无意义静止帧；
9. 适当加入位置变化，提高模型泛化能力；
10. 单次只改变少量环境因素，便于分析模型性能。

对于一个简单抓取任务，可以先录制约10个高质量Episode，验证整个训练和推理流程，再逐步扩大数据集（50个左右）。

---

## 15. 后续工作

当前已经基本完成：

```text
✓ Conda和LeRobot环境配置
✓ Leader与Follower连接
✓ 机械臂标定
✓ 主从遥操作
✓ 摄像头读取
✓ 数据录制脚本
✓ ACT训练命令测试
```

仍可继续推进：
```text
□ 检查并可视化训练Loss
□ 加载Checkpoint执行推理
□ 在真实机械臂上测试模型
□ 统计任务成功率
□ 分析失败案例
□ 增加高质量示范数据
□ 对比不同Episode数量的训练效果
```
---

## 16. 总结

本项目打通了SO-101主从机械臂在LeRobot框架下的从遥操作示范到策略训练的主要流程。包括设备识别、机械臂标定、主从遥操作、摄像头配置、示范数据录制和ACT策略训练。