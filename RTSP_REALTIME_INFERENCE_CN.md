# RTSP 视频流实时推理完整指南

## 🎯 核心问题

**用户提问：一个摄像头的RTSP数据怎么拆成向量？每帧都分析然后每帧都输出动作吗？**

**简短回答：**
1. **RTSP流读取** → 使用OpenCV/FFmpeg读取视频流
2. **帧缓冲管理** → 维护滑动窗口保存最近的帧
3. **不是每帧都推理** → 通常以固定频率（如10Hz）推理
4. **输出动作序列** → 每次推理输出16步动作，执行第一步，然后重新推理

---

## 📊 完整实时推理架构

```
┌─────────────────────────────────────────────────────────────┐
│                    实时推理Pipeline                          │
└─────────────────────────────────────────────────────────────┘

RTSP摄像头流 (30 FPS)
    ↓
┌──────────────────────┐
│  视频流读取线程       │  → 持续读取帧，30 FPS
│  (OpenCV/FFmpeg)    │
└──────────┬───────────┘
           │
           ↓ 写入
┌──────────────────────┐
│   帧缓冲队列          │  → 保存最近N帧 (如30帧 = 1秒历史)
│   deque[Frame]       │     [t-29, t-28, ..., t-1, t]
└──────────┬───────────┘
           │
           ↓ 定时读取 (10 Hz)
┌──────────────────────┐
│  推理线程             │
│  1. 采样历史帧        │  → 根据observation_indices采样
│     (如 t-12, t-6, t) │     [-12, -6, 0] → 3帧
│  2. 预处理            │  → resize, normalize
│  3. 模型推理          │  → GR00T前向传播
│  4. 输出动作序列      │  → [16步动作]
└──────────┬───────────┘
           │
           ↓
┌──────────────────────┐
│  动作缓冲队列         │  → 存储预测的动作序列
│  deque[Action]       │     [a0, a1, ..., a15]
└──────────┬───────────┘
           │
           ↓ 100 Hz
┌──────────────────────┐
│  机器人控制线程       │  → 高频率执行动作
│  - 取出第一个动作     │
│  - 发送给机器人       │
│  - 等待下次更新       │
└──────────────────────┘
```

---

## 💻 完整代码实现

### 1. RTSP视频流读取器

```python
import cv2
import numpy as np
from collections import deque
from threading import Thread, Lock
import time

class RTSPStreamReader:
    """
    RTSP视频流读取器，持续读取并维护帧缓冲
    """
    def __init__(
        self,
        rtsp_url: str,
        buffer_size: int = 30,  # 缓冲30帧 (1秒@30fps)
        target_fps: int = 30,
        resize: tuple = (640, 480)
    ):
        self.rtsp_url = rtsp_url
        self.buffer_size = buffer_size
        self.target_fps = target_fps
        self.resize = resize

        # 帧缓冲 (线程安全)
        self.frame_buffer = deque(maxlen=buffer_size)
        self.buffer_lock = Lock()

        # 时间戳缓冲
        self.timestamp_buffer = deque(maxlen=buffer_size)

        # 控制标志
        self.is_running = False
        self.thread = None

        # 统计信息
        self.frame_count = 0
        self.dropped_frames = 0
        self.last_fps_check = time.time()
        self.actual_fps = 0.0

    def start(self):
        """启动视频流读取线程"""
        if self.is_running:
            print("Stream reader already running")
            return

        self.is_running = True
        self.thread = Thread(target=self._read_loop, daemon=True)
        self.thread.start()
        print(f"Started RTSP stream reader: {self.rtsp_url}")

    def stop(self):
        """停止视频流读取"""
        self.is_running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        print("Stopped RTSP stream reader")

    def _read_loop(self):
        """视频流读取循环 (在独立线程中运行)"""
        # 打开RTSP流
        cap = cv2.VideoCapture(self.rtsp_url)

        # 设置缓冲区大小 (减少延迟)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            print(f"Failed to open RTSP stream: {self.rtsp_url}")
            return

        # 获取实际分辨率
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Stream resolution: {original_width}x{original_height}")

        frame_interval = 1.0 / self.target_fps if self.target_fps > 0 else 0
        last_read_time = time.time()

        while self.is_running:
            # 控制读取频率
            current_time = time.time()
            if frame_interval > 0:
                elapsed = current_time - last_read_time
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
                    continue

            # 读取帧
            ret, frame = cap.read()

            if not ret:
                print("Failed to read frame, reconnecting...")
                cap.release()
                time.sleep(1.0)
                cap = cv2.VideoCapture(self.rtsp_url)
                continue

            # Resize
            if self.resize is not None:
                frame = cv2.resize(frame, self.resize)

            # 转换颜色空间 BGR -> RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 获取时间戳
            timestamp = time.time()

            # 写入缓冲 (线程安全)
            with self.buffer_lock:
                self.frame_buffer.append(frame)
                self.timestamp_buffer.append(timestamp)

            # 更新统计
            self.frame_count += 1
            last_read_time = current_time

            # 计算实际FPS
            if current_time - self.last_fps_check >= 1.0:
                self.actual_fps = self.frame_count
                self.frame_count = 0
                self.last_fps_check = current_time

        cap.release()

    def get_latest_frame(self) -> tuple[np.ndarray, float]:
        """
        获取最新一帧

        Returns:
            frame: [H, W, C] RGB图像
            timestamp: 时间戳
        """
        with self.buffer_lock:
            if len(self.frame_buffer) == 0:
                return None, None
            return self.frame_buffer[-1].copy(), self.timestamp_buffer[-1]

    def get_frame_sequence(
        self,
        indices: list[int],
        reference_index: int = -1
    ) -> tuple[np.ndarray, list[float]]:
        """
        获取指定索引的帧序列

        Args:
            indices: 相对索引列表，例如 [-12, -6, 0] 表示倒数第13、7、1帧
            reference_index: 参考索引，默认-1表示最新帧

        Returns:
            frames: [T, H, W, C] 帧序列
            timestamps: 时间戳列表
        """
        with self.buffer_lock:
            if len(self.frame_buffer) == 0:
                return None, None

            # 计算绝对索引
            ref_idx = reference_index if reference_index >= 0 else len(self.frame_buffer) + reference_index
            absolute_indices = [ref_idx + idx for idx in indices]

            # 检查越界
            for abs_idx in absolute_indices:
                if abs_idx < 0 or abs_idx >= len(self.frame_buffer):
                    print(f"Warning: index {abs_idx} out of bounds [0, {len(self.frame_buffer)})")
                    return None, None

            # 提取帧
            frames = [self.frame_buffer[idx].copy() for idx in absolute_indices]
            timestamps = [self.timestamp_buffer[idx] for idx in absolute_indices]

            return np.stack(frames), timestamps

    def get_buffer_info(self) -> dict:
        """获取缓冲区状态信息"""
        with self.buffer_lock:
            return {
                "buffer_size": len(self.frame_buffer),
                "max_buffer_size": self.buffer_size,
                "actual_fps": self.actual_fps,
                "total_frames": self.frame_count,
                "dropped_frames": self.dropped_frames
            }


# 使用示例
if __name__ == "__main__":
    # RTSP URL
    rtsp_url = "rtsp://username:password@192.168.1.100:554/stream1"

    # 创建读取器
    reader = RTSPStreamReader(
        rtsp_url=rtsp_url,
        buffer_size=30,
        target_fps=30,
        resize=(640, 480)
    )

    # 启动
    reader.start()

    # 等待缓冲填充
    time.sleep(1.0)

    # 获取帧序列 (过去3帧)
    frames, timestamps = reader.get_frame_sequence(indices=[-12, -6, 0])
    print(f"Frames shape: {frames.shape}")  # (3, 480, 640, 3)
    print(f"Timestamps: {timestamps}")

    # 运行一段时间
    try:
        while True:
            info = reader.get_buffer_info()
            print(f"Buffer: {info['buffer_size']}/{info['max_buffer_size']}, FPS: {info['actual_fps']:.1f}")
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass

    # 停止
    reader.stop()
```

---

### 2. 多摄像头同步读取器

```python
class MultiCameraReader:
    """
    多摄像头同步读取器
    支持多个RTSP流同步
    """
    def __init__(
        self,
        camera_configs: dict[str, dict],
        sync_threshold: float = 0.1  # 同步阈值 (秒)
    ):
        """
        Args:
            camera_configs: {
                "ego_view": {"rtsp_url": "rtsp://...", "resize": (640, 480)},
                "wrist_view": {"rtsp_url": "rtsp://...", "resize": (640, 480)}
            }
        """
        self.camera_configs = camera_configs
        self.sync_threshold = sync_threshold

        # 为每个摄像头创建读取器
        self.readers = {}
        for cam_name, config in camera_configs.items():
            self.readers[cam_name] = RTSPStreamReader(
                rtsp_url=config["rtsp_url"],
                buffer_size=config.get("buffer_size", 30),
                target_fps=config.get("target_fps", 30),
                resize=config.get("resize")
            )

    def start(self):
        """启动所有摄像头"""
        for cam_name, reader in self.readers.items():
            reader.start()
            print(f"Started camera: {cam_name}")

    def stop(self):
        """停止所有摄像头"""
        for reader in self.readers.values():
            reader.stop()

    def get_synchronized_frames(
        self,
        indices: list[int]
    ) -> dict[str, np.ndarray]:
        """
        获取所有摄像头的同步帧

        Args:
            indices: 时间索引，如 [-12, -6, 0]

        Returns:
            {
                "ego_view": [T, H, W, C],
                "wrist_view": [T, H, W, C]
            }
        """
        all_frames = {}
        all_timestamps = {}

        # 从每个摄像头获取帧
        for cam_name, reader in self.readers.items():
            frames, timestamps = reader.get_frame_sequence(indices)
            if frames is None:
                return None
            all_frames[cam_name] = frames
            all_timestamps[cam_name] = timestamps

        # 检查同步性
        if not self._check_sync(all_timestamps):
            print("Warning: cameras not synchronized")

        return all_frames

    def _check_sync(self, all_timestamps: dict[str, list[float]]) -> bool:
        """检查多摄像头时间戳是否同步"""
        if len(all_timestamps) <= 1:
            return True

        # 检查每个时间点
        T = len(next(iter(all_timestamps.values())))
        for t in range(T):
            timestamps_at_t = [ts[t] for ts in all_timestamps.values()]
            max_diff = max(timestamps_at_t) - min(timestamps_at_t)
            if max_diff > self.sync_threshold:
                return False
        return True


# 使用示例
if __name__ == "__main__":
    camera_configs = {
        "ego_view": {
            "rtsp_url": "rtsp://192.168.1.100:554/stream1",
            "resize": (640, 480)
        },
        "wrist_view": {
            "rtsp_url": "rtsp://192.168.1.101:554/stream1",
            "resize": (640, 480)
        }
    }

    multi_reader = MultiCameraReader(camera_configs)
    multi_reader.start()

    time.sleep(2.0)  # 等待缓冲填充

    # 获取同步帧
    frames_dict = multi_reader.get_synchronized_frames(indices=[-12, -6, 0])
    print(f"ego_view: {frames_dict['ego_view'].shape}")    # (3, 480, 640, 3)
    print(f"wrist_view: {frames_dict['wrist_view'].shape}")  # (3, 480, 640, 3)
```

---

### 3. GR00T实时推理引擎

```python
import torch
from gr00t.model.policy import Gr00tPolicy
from gr00t.data.embodiment_tags import EmbodimentTag
from threading import Thread, Event
import queue

class GR00TRealtimeInference:
    """
    GR00T实时推理引擎

    设计:
    - 输入: 视频流 (30 FPS)
    - 推理频率: 10 Hz (每100ms推理一次)
    - 输出: 动作序列 (16步, 每步100ms)
    - 执行频率: 100 Hz (每10ms发送一个动作)
    """
    def __init__(
        self,
        model_path: str,
        embodiment_tag: str,
        data_config,
        camera_reader: MultiCameraReader,
        inference_frequency: float = 10.0,  # Hz
        control_frequency: float = 100.0,   # Hz
        device: str = "cuda"
    ):
        self.camera_reader = camera_reader
        self.inference_frequency = inference_frequency
        self.control_frequency = control_frequency
        self.device = device

        # 加载GR00T策略
        print(f"Loading GR00T model from {model_path}...")
        self.policy = Gr00tPolicy(
            model_path=model_path,
            embodiment_tag=embodiment_tag,
            modality_config=data_config.modality_config(),
            modality_transform=data_config.transform(),
            denoising_steps=8
        )
        self.policy.model.to(device)
        self.policy.model.eval()
        print("Model loaded successfully")

        # 数据配置
        self.data_config = data_config
        self.observation_indices = data_config.observation_indices
        self.video_keys = data_config.video_keys
        self.state_keys = data_config.state_keys

        # 动作缓冲队列
        self.action_queue = queue.Queue(maxsize=100)

        # 控制标志
        self.is_running = False
        self.inference_thread = None

        # 统计信息
        self.inference_count = 0
        self.inference_times = []

    def start(self):
        """启动推理引擎"""
        if self.is_running:
            return

        self.is_running = True
        self.inference_thread = Thread(target=self._inference_loop, daemon=True)
        self.inference_thread.start()
        print("Started GR00T inference engine")

    def stop(self):
        """停止推理引擎"""
        self.is_running = False
        if self.inference_thread is not None:
            self.inference_thread.join(timeout=2.0)
        print("Stopped GR00T inference engine")

    def _inference_loop(self):
        """推理循环 (在独立线程中运行)"""
        inference_interval = 1.0 / self.inference_frequency
        last_inference_time = time.time()

        while self.is_running:
            # 控制推理频率
            current_time = time.time()
            elapsed = current_time - last_inference_time
            if elapsed < inference_interval:
                time.sleep(inference_interval - elapsed)
                continue

            # 准备输入
            observations = self._prepare_observations()
            if observations is None:
                time.sleep(0.01)
                continue

            # 推理
            start_time = time.time()
            action_output = self._run_inference(observations)
            inference_time = time.time() - start_time

            # 统计
            self.inference_count += 1
            self.inference_times.append(inference_time)
            if len(self.inference_times) > 100:
                self.inference_times.pop(0)

            # 将动作序列放入队列
            if action_output is not None:
                actions = action_output["action"]  # [action_horizon, action_dim]
                for action in actions:
                    try:
                        self.action_queue.put_nowait(action.cpu().numpy())
                    except queue.Full:
                        # 队列满，丢弃旧动作
                        try:
                            self.action_queue.get_nowait()
                            self.action_queue.put_nowait(action.cpu().numpy())
                        except:
                            pass

            last_inference_time = current_time

            # 打印统计
            if self.inference_count % 10 == 0:
                avg_time = np.mean(self.inference_times)
                print(f"Inference #{self.inference_count}: "
                      f"avg_time={avg_time*1000:.1f}ms, "
                      f"action_queue_size={self.action_queue.qsize()}")

    def _prepare_observations(self) -> dict:
        """
        从视频流准备模型输入

        Returns:
            observations: {
                "video.ego_view": [T, H, W, C],
                "video.wrist_view": [T, H, W, C],
                "state.joint_pos": [T, D],
                "annotation.human.action.task_description": str
            }
        """
        # 获取视频帧
        frames_dict = self.camera_reader.get_synchronized_frames(
            indices=self.observation_indices
        )
        if frames_dict is None:
            return None

        # 构建观察字典
        observations = {}

        # 添加视频
        for video_key in self.video_keys:
            # 从 video.ego_view 提取 ego_view
            cam_name = video_key.split(".")[-1]
            if cam_name in frames_dict:
                observations[video_key] = frames_dict[cam_name]

        # 添加状态 (需要从机器人获取)
        # 这里假设有一个函数get_robot_state()
        for state_key in self.state_keys:
            # 简化: 使用dummy状态
            observations[state_key] = np.zeros((len(self.observation_indices), 26))
            # 实际应用中应该从机器人读取真实状态
            # observations[state_key] = get_robot_state_history(indices=self.observation_indices)

        # 添加任务描述
        observations["annotation.human.action.task_description"] = self.get_task_description()

        return observations

    def _run_inference(self, observations: dict) -> dict:
        """
        运行模型推理

        Args:
            observations: 观察字典

        Returns:
            action_output: {"action": Tensor[action_horizon, action_dim]}
        """
        try:
            with torch.inference_mode():
                action_output = self.policy.get_action(observations)
            return action_output
        except Exception as e:
            print(f"Inference error: {e}")
            return None

    def get_task_description(self) -> str:
        """
        获取当前任务描述

        实际应用中可以:
        - 从语音识别获取
        - 从GUI获取
        - 从任务规划器获取
        """
        return "pick up the object in front of you"

    def get_next_action(self, timeout: float = 0.1) -> np.ndarray:
        """
        获取下一个要执行的动作

        Args:
            timeout: 超时时间 (秒)

        Returns:
            action: [action_dim] numpy array
        """
        try:
            action = self.action_queue.get(timeout=timeout)
            return action
        except queue.Empty:
            return None

    def get_stats(self) -> dict:
        """获取推理统计信息"""
        return {
            "inference_count": self.inference_count,
            "avg_inference_time": np.mean(self.inference_times) if self.inference_times else 0,
            "action_queue_size": self.action_queue.qsize()
        }
```

---

### 4. 完整的机器人控制循环

```python
class RobotController:
    """
    机器人控制器
    高频率执行动作
    """
    def __init__(
        self,
        inference_engine: GR00TRealtimeInference,
        control_frequency: float = 100.0  # Hz
    ):
        self.inference_engine = inference_engine
        self.control_frequency = control_frequency
        self.is_running = False
        self.control_thread = None

    def start(self):
        """启动控制循环"""
        if self.is_running:
            return

        self.is_running = True
        self.control_thread = Thread(target=self._control_loop, daemon=True)
        self.control_thread.start()
        print("Started robot controller")

    def stop(self):
        """停止控制循环"""
        self.is_running = False
        if self.control_thread is not None:
            self.control_thread.join(timeout=2.0)
        print("Stopped robot controller")

    def _control_loop(self):
        """控制循环 (100 Hz)"""
        control_interval = 1.0 / self.control_frequency
        last_control_time = time.time()

        while self.is_running:
            # 控制频率
            current_time = time.time()
            elapsed = current_time - last_control_time
            if elapsed < control_interval:
                time.sleep(control_interval - elapsed)
                continue

            # 获取动作
            action = self.inference_engine.get_next_action(timeout=0.05)

            if action is not None:
                # 执行动作
                self._execute_action(action)
            else:
                # 没有新动作，保持当前姿态或执行默认动作
                print("Warning: No action available, holding position")

            last_control_time = current_time

    def _execute_action(self, action: np.ndarray):
        """
        执行动作

        Args:
            action: [action_dim] numpy array

        实际应用中需要:
        1. 反归一化动作
        2. 发送到机器人
        3. 检查安全约束
        """
        # 这里是placeholder
        # 实际代码应该调用机器人API
        # robot.set_joint_positions(action)
        pass


# 完整使用示例
def main():
    # 1. 配置摄像头
    camera_configs = {
        "ego_view": {
            "rtsp_url": "rtsp://192.168.1.100:554/stream1",
            "resize": (224, 224)
        },
        "wrist_view": {
            "rtsp_url": "rtsp://192.168.1.101:554/stream1",
            "resize": (224, 224)
        }
    }

    # 2. 创建多摄像头读取器
    camera_reader = MultiCameraReader(camera_configs)
    camera_reader.start()

    # 等待缓冲填充
    print("Warming up camera buffers...")
    time.sleep(2.0)

    # 3. 加载数据配置
    from gr00t.experiment.data_config import DATA_CONFIG_MAP
    data_config = DATA_CONFIG_MAP["fourier_gr1_arms_only"]

    # 4. 创建推理引擎
    inference_engine = GR00TRealtimeInference(
        model_path="nvidia/GR00T-N1.5-3B",
        embodiment_tag="gr1",
        data_config=data_config,
        camera_reader=camera_reader,
        inference_frequency=10.0,  # 10 Hz
        control_frequency=100.0,   # 100 Hz (未使用，由RobotController控制)
        device="cuda"
    )
    inference_engine.start()

    # 5. 创建机器人控制器
    robot_controller = RobotController(
        inference_engine=inference_engine,
        control_frequency=100.0  # 100 Hz
    )
    robot_controller.start()

    # 6. 运行
    print("\n" + "="*60)
    print("Real-time inference system started!")
    print("="*60)
    print(f"Camera FPS: 30")
    print(f"Inference frequency: 10 Hz")
    print(f"Control frequency: 100 Hz")
    print(f"Observation history: {data_config.observation_indices}")
    print(f"Action horizon: {len(data_config.action_indices)}")
    print("="*60 + "\n")

    try:
        while True:
            # 打印统计信息
            stats = inference_engine.get_stats()
            cam_info = camera_reader.readers["ego_view"].get_buffer_info()

            print(f"\rInference: {stats['inference_count']:4d} | "
                  f"Avg time: {stats['avg_inference_time']*1000:5.1f}ms | "
                  f"Action queue: {stats['action_queue_size']:3d} | "
                  f"Camera FPS: {cam_info['actual_fps']:4.1f}",
                  end="", flush=True)

            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n\nShutting down...")

    finally:
        # 7. 清理
        robot_controller.stop()
        inference_engine.stop()
        camera_reader.stop()
        print("System stopped")


if __name__ == "__main__":
    main()
```

---

## 🔍 关键设计决策详解

### 1. 为什么不是每帧都推理？

**原因：**

a) **计算限制**
```python
VLM + DiT 推理时间: 约50-100ms
如果30 FPS → 每帧33ms → 无法实时
```

b) **不必要**
```python
机器人动作变化缓慢，10Hz足够
高频推理 = 重复计算 + 浪费资源
```

c) **动作序列重用**
```python
每次推理输出16步动作（1.6秒@10Hz）
执行完前几步后，重新推理
减少推理频率，保持控制流畅
```

### 2. 推理频率 vs 控制频率

```
推理频率 (10 Hz):
├─ 每100ms推理一次
├─ 输出16步动作序列
└─ 放入动作队列

控制频率 (100 Hz):
├─ 每10ms执行一个动作
├─ 从动作队列取动作
└─ 发送给机器人
```

**为什么分离？**
- ✅ **解耦推理和控制** - 推理慢不影响控制频率
- ✅ **平滑执行** - 高频控制保证运动流畅
- ✅ **缓冲机制** - 队列防止推理延迟导致的停顿

### 3. 帧缓冲设计

```python
observation_indices = [-12, -6, 0]  # 采样 t-400ms, t-200ms, t

帧缓冲大小 = 30帧 (1秒@30fps)

为什么需要缓冲？
- 支持历史帧采样
- 处理时间同步
- 应对网络抖动
```

### 4. 多摄像头同步

```python
# 问题: 多个RTSP流可能不同步
ego_view    timestamp: [1.000, 1.033, 1.066]
wrist_view  timestamp: [1.005, 1.038, 1.071]  # 延迟5ms

# 解决: 容忍阈值
sync_threshold = 0.1秒  # 100ms
if max(timestamps) - min(timestamps) > 0.1:
    警告: 摄像头不同步
```

---

## 📊 性能分析

### 时间预算分配

```
总周期: 100ms (10 Hz推理)

┌─────────────────────────────────────┐
│  视频读取: 5ms                       │  ← 后台线程并行
├─────────────────────────────────────┤
│  帧采样 & 预处理: 5ms                │
├─────────────────────────────────────┤
│  VLM推理: 40-60ms                    │  ← 主要瓶颈
├─────────────────────────────────────┤
│  DiT推理: 20-30ms                    │
├─────────────────────────────────────┤
│  后处理: 5ms                         │
└─────────────────────────────────────┘
总计: 75-105ms

结论: 在性能边界，需要优化
```

### 优化策略

```python
# 1. 降低扩散步数
denoising_steps = 4  # 从8降到4 → 节省约10ms

# 2. 使用TensorRT
# 预期加速: 2-3x
# VLM: 40ms → 15ms
# DiT: 25ms → 10ms

# 3. 降低视频分辨率
resize = (128, 128)  # 从224x224降低 → 节省约5ms

# 4. 减少历史帧数
observation_indices = [-6, 0]  # 从3帧减到2帧 → 节省约10ms

# 5. 批量推理 (如果多个机器人)
batch_size = 4  # 同时推理4个机器人
```

---

## 🛠️ 实用工具

### 1. 延迟测量工具

```python
class LatencyMonitor:
    """监控端到端延迟"""
    def __init__(self):
        self.timestamps = {}

    def mark(self, event: str):
        """标记事件"""
        self.timestamps[event] = time.time()

    def report(self):
        """报告延迟"""
        if "camera_capture" not in self.timestamps:
            return

        capture_time = self.timestamps["camera_capture"]
        inference_done = self.timestamps.get("inference_done", capture_time)
        action_executed = self.timestamps.get("action_executed", inference_done)

        print(f"Latency Report:")
        print(f"  Capture → Inference: {(inference_done - capture_time)*1000:.1f}ms")
        print(f"  Inference → Execution: {(action_executed - inference_done)*1000:.1f}ms")
        print(f"  Total (Capture → Execution): {(action_executed - capture_time)*1000:.1f}ms")

# 使用
latency = LatencyMonitor()
latency.mark("camera_capture")
# ... 推理 ...
latency.mark("inference_done")
# ... 执行动作 ...
latency.mark("action_executed")
latency.report()
```

### 2. 视频录制工具

```python
class VideoRecorder:
    """录制RTSP流用于调试"""
    def __init__(self, output_path: str, fps: int = 30):
        self.output_path = output_path
        self.fps = fps
        self.writer = None

    def start(self, frame_shape: tuple):
        """开始录制"""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(
            self.output_path, fourcc, self.fps,
            (frame_shape[1], frame_shape[0])
        )

    def write(self, frame: np.ndarray):
        """写入帧"""
        if self.writer is not None:
            # RGB → BGR
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            self.writer.write(frame_bgr)

    def stop(self):
        """停止录制"""
        if self.writer is not None:
            self.writer.release()
```

### 3. 性能分析器

```python
import cProfile
import pstats

def profile_inference():
    """分析推理性能"""
    profiler = cProfile.Profile()
    profiler.enable()

    # 运行推理
    for _ in range(100):
        action = policy.get_action(observations)

    profiler.disable()

    # 打印统计
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(20)  # 打印top 20
```

---

## ❓ 常见问题

### Q1: RTSP延迟太高怎么办？

**A:** 优化策略：
```python
# 1. 减少缓冲
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# 2. 使用UDP传输 (更低延迟，但可能丢包)
rtsp_url = "rtsp://...?tcp=0"

# 3. 降低分辨率
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# 4. 使用本地视频编码器 (如H.264硬件编码)
```

### Q2: 多个摄像头不同步怎么办？

**A:**
```python
# 方案1: 使用硬件同步 (GenLock)
# - 需要支持外部触发的工业相机

# 方案2: 软件插值
def interpolate_frame(frame1, frame2, alpha):
    """在两帧之间插值"""
    return (1 - alpha) * frame1 + alpha * frame2

# 方案3: 接受一定的不同步
# - 如果<100ms，通常不影响性能
```

### Q3: 推理跟不上怎么办？

**A:** 分级优化：
```python
# Level 1: 软件优化 (简单)
- 减少扩散步数: 8 → 4
- 降低分辨率: 224 → 128
- 减少历史帧: 3 → 2

# Level 2: 硬件优化 (中等)
- 使用TensorRT
- 使用更快的GPU (A100, H100)

# Level 3: 架构优化 (复杂)
- 使用更小的backbone (Eagle 7B → Eagle 3B)
- 知识蒸馏 (训练小模型)
- 异步推理 (牺牲一些精度)
```

### Q4: 如何处理网络中断？

**A:**
```python
class RobustRTSPReader:
    def _read_loop(self):
        max_retries = 5
        retry_count = 0

        while self.is_running:
            try:
                ret, frame = cap.read()
                if not ret:
                    raise ConnectionError("Failed to read frame")
                retry_count = 0  # 重置计数
            except:
                retry_count += 1
                if retry_count > max_retries:
                    print("Max retries reached, giving up")
                    break

                print(f"Connection lost, retrying {retry_count}/{max_retries}...")
                cap.release()
                time.sleep(1.0 * retry_count)  # 指数退避
                cap = cv2.VideoCapture(self.rtsp_url)
```

### Q5: 如何记录数据用于训练？

**A:**
```python
class DataLogger:
    """记录推理数据用于微调"""
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.episode_count = 0

    def start_episode(self):
        """开始新episode"""
        self.current_episode = {
            "observations": [],
            "actions": [],
            "timestamps": []
        }

    def log_step(self, observation, action, timestamp):
        """记录一步"""
        self.current_episode["observations"].append(observation)
        self.current_episode["actions"].append(action)
        self.current_episode["timestamps"].append(timestamp)

    def end_episode(self, success: bool):
        """结束episode"""
        episode_path = os.path.join(
            self.output_dir,
            f"episode_{self.episode_count:06d}.pkl"
        )
        with open(episode_path, "wb") as f:
            pickle.dump({
                **self.current_episode,
                "success": success
            }, f)
        self.episode_count += 1
```

---

## 🎓 总结

### 核心流程

```
RTSP流 (30 FPS)
    ↓ 持续读取
帧缓冲 (最近30帧)
    ↓ 定时采样 (10 Hz)
采样历史帧 (如 t-12, t-6, t)
    ↓ 预处理
模型输入 [3, V, H, W, C]
    ↓ GR00T推理
动作序列 [16, action_dim]
    ↓ 放入队列
控制循环 (100 Hz) 逐个执行
```

### 关键要点

1. **不是每帧推理** - 10Hz推理，100Hz控制
2. **帧缓冲机制** - 保存历史用于采样
3. **异步架构** - 读取/推理/控制三个独立线程
4. **动作队列** - 解耦推理和执行
5. **性能优化** - TensorRT、降低分辨率、减少步数

### 典型配置

| 参数 | 值 | 说明 |
|------|-----|------|
| 视频FPS | 30 | 摄像头帧率 |
| 推理频率 | 10 Hz | 每100ms推理一次 |
| 控制频率 | 100 Hz | 每10ms发送动作 |
| 动作horizon | 16步 | 预测1.6秒 |
| 历史帧数 | 3帧 | t-12, t-6, t |
| 缓冲大小 | 30帧 | 1秒历史 |

### 延迟预算

```
相机捕获 → 推理开始: 50ms (缓冲延迟)
推理时间: 75-105ms (VLM + DiT)
推理结束 → 动作执行: 10ms (队列延迟)
─────────────────────────────────────
总延迟: 135-165ms
```

对于机器人操作任务，这个延迟通常是可接受的。
