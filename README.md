# 轮式移动双臂机器人室内自主导航与作业

> 课程：机器人操作系统
> 组号：11
> 成员：王继权、李杰、朱浩然、黄晓腾
> 平台：TIAGo Dual / ROS Noetic / Gazebo 11

## 1. 项目功能

本项目在 PAL Robotics TIAGo Dual 仿真平台上实现三个相互衔接的任务：

1. **激光SLAM建图**：融合二维激光雷达与轮式里程计，使用 GMapping 构建室内占据栅格地图，并保存为 PGM/YAML。
2. **自主导航、视觉抓取与跨桌搬运**：在已有地图上通过 AMCL 定位、GlobalPlanner 与 TEB 导航；使用 RGB-D、HSV颜色分割和深度反投影定位绿色物块；使用 MoveIt 和PAL两指夹爪完成抓取、搬运、放置及验证。
3. **ArUco动态目标跟随**：识别移动推车上的 ArUco 150，控制头部主动凝视，并以视觉相对位姿和激光安全距离驱动底盘持续跟随；支持自主推车和WASD遥控推车。

系统输入包括激光、里程计、RGB-D图像、TF和键盘指令；输出包括地图文件、导航轨迹、机械臂轨迹、跟随速度、RViz/Gazebo可视化和终端统计。

![系统架构](docs/figures/system_architecture.png)

## 2. 仓库目录

```text
.
├── README.md                         # 本运行说明（主入口）
├── src/tiago_course_project/         # 本组Catkin功能包
│   ├── launch/                       # 三个任务的启动文件
│   ├── scripts/                      # 建图、抓取搬运、动态跟随源码
│   ├── config/task2_recording.rviz   # 录像专用RViz配置
│   ├── models/                       # 绿色物块、ArUco推车和标签模型
│   ├── CMakeLists.txt
│   └── package.xml
├── maps/warmup_smoke_test/           # 示例地图输出；正式地图运行后生成
├── docs/
│   ├── report.pdf                    # 两页课程报告
│   ├── report.docx                   # 可编辑报告
│   ├── presentation.pptx             # 答辩PPT（去除重复内嵌视频）
│   └── figures/                      # README和报告插图
└── media/demo.mp4                    # 压缩后的完整展示视频
```

主要程序入口：

- 任务一：`launch/task1_mapping.launch`、`scripts/tiago_mapping_warmup.py`、`scripts/save_tiago_map.py`
- 任务二：`scripts/tiago_gripper_transport.py`
- 任务三：`launch/task3_aruco_follow.launch`、`scripts/tiago_aruco_follow.py`

用户通常只需修改launch参数或命令行参数；`build/`、`devel/`、`logs/`和正式地图由程序自动生成，不提交到Git。

## 3. 已验证运行环境

| 项目 | 版本/配置 |
|---|---|
| 宿主操作系统 | Ubuntu 20.04 LTS 64-bit |
| 容器镜像 | `palroboticssl/tiago_dual_tutorials:noetic` |
| ROS | ROS 1 Noetic |
| Gazebo | Gazebo 11 |
| Python | Python 3.8 |
| 机器人 | TIAGo Dual，差速底盘，左PAL平行夹爪，右Hey5 |
| 可视化/规划 | RViz、MoveIt、move_base、GMapping、AMCL、TEB |
| 推荐硬件 | NVIDIA独立显卡；无真实机器人硬件要求 |

本项目以Docker镜像为标准运行环境，不支持直接在ROS 2或Ubuntu 22.04中运行。

## 4. 环境与依赖安装

### 4.1 宿主机安装Docker和Rocker

```bash
sudo apt-get update
sudo apt-get install -y docker.io python3-pip git
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
python3 -m pip install --user rocker
```

首次加入`docker`组后需要注销并重新登录。然后拉取官方镜像：

```bash
docker pull palroboticssl/tiago_dual_tutorials:noetic
```

镜像已经包含本项目所需ROS、OpenCV、MoveIt、aruco_ros、NumPy、PyYAML和Pillow依赖，不需要额外执行`pip install`。

### 4.2 获取并编译本仓库

```bash
cd "$HOME"
git clone https://github.com/1343644489/tiago-dual-ros-course-project.git
cd tiago-dual-ros-course-project
```

使用NVIDIA显卡启动容器：

```bash
rocker --home --user --nvidia --x11 --privileged \
  palroboticssl/tiago_dual_tutorials:noetic
```

在进入的容器终端中编译：

```bash
cd "$HOME/tiago-dual-ros-course-project"
source /tiago_dual_public_ws/devel/setup.bash
catkin config --extend /tiago_dual_public_ws/devel
catkin build tiago_course_project
source devel/setup.bash
```

若没有NVIDIA显卡，删除rocker命令中的`--nvidia`。所有后续容器终端都必须依次source公共工作空间和本仓库工作空间。

宿主机只有一个TIAGo容器时，可在新终端设置：

```bash
export TIAGO_CONTAINER="$(docker ps -q | head -n 1)"
```

若运行了多个容器，请通过`docker ps`确认并手动填写正确容器ID。

## 5. 运行前配置

1. 三个任务应分别运行；切换任务前按`Ctrl-C`关闭所有相关节点并重启Gazebo，避免重复模型和多个`map -> odom`发布者。
2. 任务二必须使用`end_effector_left:=pal-gripper`，不能使用Hey5版机器人配置。
3. 任务二默认开启演示稳定模式：视觉检测链路正常运行，最终抓取坐标使用Gazebo真值校准，并在几何捕获成立后启用仿真抓取约束。该辅助仅用于仿真重复性。
4. 任务三使用ID 150、尺寸0.26 m的ArUco；启动跟随节点前必须确认`/head_controller/point_head_action`已经存在。
5. 地图默认输出到`~/tiago_course_outputs/maps/small_office_demo`，也可通过`--output-dir`修改。

## 6. 完整运行流程

以下命令默认仓库位于`~/tiago-dual-ros-course-project`，且已经完成编译。

### 6.1 任务一：GMapping自主建图与保存

**终端1（容器内）：启动Gazebo、RViz和GMapping**

```bash
cd "$HOME/tiago-dual-ros-course-project"
source /tiago_dual_public_ws/devel/setup.bash
source devel/setup.bash
roslaunch tiago_course_project task1_mapping.launch
```

等待Gazebo完全加载且RViz出现灰色未知地图后，再运行终端2。

**终端2（宿主机）：执行360°初始扫描**

```bash
docker exec -it "$TIAGO_CONTAINER" bash -lc '
source /tiago_dual_public_ws/devel/setup.bash
source "$HOME/tiago-dual-ros-course-project/devel/setup.bash"
rosrun tiago_course_project tiago_mapping_warmup.py'
```

**终端3（宿主机）：键盘低速探索**

```bash
docker exec -it "$TIAGO_CONTAINER" bash -lc '
source /tiago_dual_public_ws/devel/setup.bash
source "$HOME/tiago-dual-ros-course-project/devel/setup.bash"
rosrun key_teleop key_teleop.py \
  _forward_rate:=0.22 _backward_rate:=0.15 _rotation_rate:=0.45'
```

方向键控制移动，`q`退出。完成办公室探索并尽量回到起点附近后保存地图。

**终端4（宿主机）：保存并校验地图**

```bash
docker exec -it "$TIAGO_CONTAINER" bash -lc '
source /tiago_dual_public_ws/devel/setup.bash
source "$HOME/tiago-dual-ros-course-project/devel/setup.bash"
rosrun tiago_course_project save_tiago_map.py'
```

输出位于：

```text
~/tiago_course_outputs/maps/small_office_demo/map.pgm
~/tiago_course_outputs/maps/small_office_demo/map.yaml
```

![建图结果](docs/figures/task1_mapping.png)

### 6.2 任务二：自主导航、视觉抓取与跨桌搬运

**终端1（容器内）：启动已有地图导航、Gazebo和RViz**

```bash
cd "$HOME/tiago-dual-ros-course-project"
source /tiago_dual_public_ws/devel/setup.bash
source devel/setup.bash
roslaunch tiago_course_project task2_navigation.launch
```

等待终端出现机器人控制器和导航模块启动完成信息后继续。

**终端2（宿主机）：生成绿色长方体**

```bash
docker exec -it "$TIAGO_CONTAINER" bash -lc '
source /tiago_dual_public_ws/devel/setup.bash
source "$HOME/tiago-dual-ros-course-project/devel/setup.bash"
roslaunch tiago_course_project task2_spawn_target.launch'
```

**终端3（宿主机）：执行抓取、运输和放置状态机**

```bash
docker exec -it "$TIAGO_CONTAINER" bash -lc '
source /tiago_dual_public_ws/devel/setup.bash
source "$HOME/tiago-dual-ros-course-project/devel/setup.bash"
cd "$(rospack find tiago_course_project)/scripts"
python3 -u tiago_gripper_transport.py'
```

录像时可令终端1使用`rviz:=false`，再运行：

```bash
roslaunch tiago_course_project task2_recording_rviz.launch
```

![抓取搬运](docs/figures/task2_transport.png)

### 6.3 任务三：ArUco动态目标主动跟随

**终端1（容器内）：启动独立Gazebo场景**

```bash
cd "$HOME/tiago-dual-ros-course-project"
source /tiago_dual_public_ws/devel/setup.bash
source devel/setup.bash
roslaunch tiago_course_project task3_gazebo.launch
```

等待机器人完成初始化且头部控制器可用。

**终端2（宿主机）：生成推车并启动ArUco检测和RViz**

自主推车模式：

```bash
docker exec -it "$TIAGO_CONTAINER" bash -lc '
source /tiago_dual_public_ws/devel/setup.bash
source "$HOME/tiago-dual-ros-course-project/devel/setup.bash"
roslaunch tiago_course_project task3_aruco_follow.launch teleop:=false'
```

若需要WASD手动控制推车，将`teleop:=false`改为`teleop:=true`。

**终端3（宿主机）：启动机器人持续跟随状态机**

```bash
docker exec -it "$TIAGO_CONTAINER" bash -lc '
source /tiago_dual_public_ws/devel/setup.bash
source "$HOME/tiago-dual-ros-course-project/devel/setup.bash"
rosrun tiago_course_project tiago_aruco_follow.py'
```

**终端4（仅手动推车模式）：启动WASD遥控**

```bash
docker exec -it "$TIAGO_CONTAINER" bash -lc '
source /tiago_dual_public_ws/devel/setup.bash
source "$HOME/tiago-dual-ros-course-project/devel/setup.bash"
rosrun tiago_course_project teleop_cart.py'
```

键位：`W`前进、`S`后退、`A`左移、`D`右移、空格触发跟随、`Ctrl-C`退出。机器人默认持续跟随，直到操作者按`Ctrl-C`。

![动态跟随](docs/figures/task3_follow.jpg)

## 7. 输入说明

| 输入 | 类型/话题 | 任务 | 说明 |
|---|---|---|---|
| 二维激光 | `sensor_msgs/LaserScan`：`/scan` | 1/2/3 | 建图、局部避障和跟随急停 |
| 轮式里程计 | `nav_msgs/Odometry`：`/mobile_base_controller/odom` | 1/2 | GMapping和AMCL运动预测 |
| RGB图像 | `/xtion/rgb/image_raw`或`image_rect_color` | 2/3 | HSV物块分割、ArUco识别 |
| 配准深度 | `/xtion/depth_registered/image_raw` | 2 | 物块三维反投影 |
| 已有地图 | PGM + YAML | 2 | AMCL定位与全局路径规划 |
| 键盘 | 方向键或WASD | 1/3 | 建图探索或推车遥控 |

主要可调参数通过ROS私有参数传入，例如：

```bash
rosrun tiago_course_project tiago_aruco_follow.py \
  _desired_distance:=1.20 _safety_distance:=0.48
```

## 8. 输出说明

| 输出 | 位置/格式 | 是否覆盖 |
|---|---|---|
| 建图结果 | `~/tiago_course_outputs/maps/small_office_demo/map.pgm/.yaml` | 同名文件会覆盖 |
| 导航、抓取、跟随状态 | 终端ROS日志 | 不生成独立文件 |
| 仿真结果 | Gazebo、RViz窗口 | 实时显示 |
| 跟随统计 | 终端3退出时输出平均/最大距离误差、角度误差、丢标和急停次数 | 每次重新统计 |
| 示例成果 | `docs/figures/`、`media/demo.mp4` | 仓库内固定材料 |

## 9. 成功判断标准与停止方式

### 任务一

- RViz中的黑白占据栅格随探索逐步扩展。
- 终端出现`[Mapping Warmup] 360° 初始扫描完成`。
- 保存时出现`[Map Save] 保存并校验成功`，并生成非空PGM/YAML。

### 任务二

- 机器人自主到达取物桌，识别绿色物块并抓起。
- 携物状态下导航到第二张桌子，完成释放和安全收臂。
- 终端出现`[Transport Task] 自主抓取、跨桌运输与放置全部成功！`。

### 任务三

- 状态依次进入`SEARCHING → LOCKING → PRE_FOLLOW → FOLLOWING`。
- 跟随日志持续显示`continuous follow active`。
- 推车转弯时机器人头部保持凝视，遮挡解除后能够重新捕获，激光过近时进入`SAFETY_STOP`。

所有任务按终端启动顺序的逆序使用`Ctrl-C`停止。任务三在跟随终端按`Ctrl-C`后会先发布零速度，再输出统计。

## 10. 常见问题

### 10.1 Gazebo/RViz窗口未显示

确认使用rocker的`--x11`参数；NVIDIA显卡还需`--nvidia`。不要使用普通`docker run`替代带GUI配置的rocker命令。

### 10.2 `docker exec`连接了错误容器

运行`docker ps`查看镜像和容器ID，再重新设置`TIAGO_CONTAINER`。不要在存在多个容器时直接依赖`docker ps -q`的全部输出。

### 10.3 找不到`tiago_course_project`

每个新终端都需要执行：

```bash
source /tiago_dual_public_ws/devel/setup.bash
source "$HOME/tiago-dual-ros-course-project/devel/setup.bash"
```

若仍找不到，回到仓库根目录重新运行`catkin build tiago_course_project`。

### 10.4 任务二提示缺少`gripper_left`

机器人启动时没有使用PAL平行夹爪。停止仿真并重新通过`task2_navigation.launch`启动，不能沿用Hey5配置。

### 10.5 推车或绿色物块同名、重复生成

说明上一次仿真没有清理。最稳妥的方法是关闭相关终端并重新启动Gazebo；也可通过`/gazebo/delete_model`服务删除同名模型。

### 10.6 任务三找不到PointHead控制器

Gazebo尚未完全初始化。确认终端1没有启动错误，并等待`/head_controller/point_head_action`出现后，再启动终端2和终端3。

### 10.7 ArUco暂时丢失或底盘停止

短暂丢标会进入`REACQUIRING`，前方激光距离不足会进入`SAFETY_STOP`，二者都是正常保护逻辑。清除遮挡或障碍后会自动恢复。

## 11. 材料索引

- [两页课程报告](docs/report.pdf)
- [答辩PPT](docs/presentation.pptx)
- [完整展示视频](media/demo.mp4)
- [示例建图](maps/warmup_smoke_test/map.yaml)

演示视频与报告仅用于课程验收；TIAGo、ROS及PAL Robotics相关依赖遵循其各自开源许可证。
