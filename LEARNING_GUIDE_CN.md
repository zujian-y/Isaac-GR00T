# Isaac GR00T N1.5 推理框架学习指南

## 📚 框架概述

Isaac GR00T N1.5 是 NVIDIA 开发的**人形机器人通用推理框架**,采用**双脑架构**:

```
输入观察 (视频+状态+语言指令)
    ↓
【脑1: Eagle VLM】理解场景和指令
    ↓
【脑2: DiT扩散模型】生成机器人动作
    ↓
输出动作序列
```

### 核心特点

- ✅ **多体具身支持**: 单个模型支持32种不同机器人
- ✅ **冻结视觉语言模型**: 保持强大的语言理解能力
- ✅ **流匹配扩散**: 高效的动作生成
- ✅ **可逆数据管道**: 统一的训练和推理流程
- ✅ **零样本/少样本泛化**: 得益于大规模预训练

---

## 🎯 学习路径

### 第1阶段: 基础理解 (1-2天)

#### 1.1 阅读核心文档
- [ ] `README.md` - 了解项目概况
- [ ] `getting_started/LeRobot_compatible_data_schema.md` - 理解数据格式
- [ ] `getting_started/4_deeper_understanding.md` - 深入理解核心概念

#### 1.2 运行示例代码
```bash
# 1. 加载数据集
python scripts/load_dataset.py --dataset-path ./demo_data/robot_sim.PickNPlace

# 2. 运行推理服务
python scripts/inference_service.py --model-path nvidia/GR00T-N1.5-3B --server

# 在另一个终端
python scripts/inference_service.py --client
```

#### 1.3 关键概念理解

**具身标签 (EmbodimentTag)**
```python
# 定义: 机器人的"身份证"
EmbodimentTag.GR1           # 人形机器人(全身关节控制)
EmbodimentTag.OXE_DROID     # 单臂机器人(末端执行器控制)
EmbodimentTag.AGIBOT_GENIE1 # 人形机器人(带夹爪)
EmbodimentTag.NEW_EMBODIMENT # 新机器人(需微调)
```

**模态配置 (ModalityConfig)**
```python
# 定义: 如何采样时序数据
ModalityConfig(
    delta_indices=[-4, -2, 0],  # 采样 t-4, t-2, t 三个时刻
    modality_keys=["video.ego_view", "video.wrist_view"]  # 采样哪些数据
)
```

---

### 第2阶段: 数据处理 (2-3天)

#### 2.1 理解LeRobot数据格式

**目录结构**
```
my_dataset/
├── meta/
│   ├── info.json          # 基本信息
│   ├── stats.safetensors  # 统计数据 (mean, std, min, max, q01, q99)
│   ├── modality.json      # 模态配置(GR00T扩展)
│   └── tasks.jsonl        # 任务描述
├── videos/
│   └── chunk-000/
│       ├── observation.images.ego_view/
│       │   └── episode_000000.mp4
│       └── observation.images.wrist_view/
│           └── episode_000000.mp4
└── data/
    └── chunk-000/
        └── episode_000000.parquet  # 包含 state, action, timestamp
```

**modality.json 示例**
```json
{
  "state": {
    "observation.state.joint_pos": {
      "shape": [26],
      "names": ["left_shoulder_pitch", "left_shoulder_roll", ...]
    }
  },
  "action": {
    "action.joint_pos": {
      "shape": [26],
      "names": ["left_shoulder_pitch", "left_shoulder_roll", ...]
    }
  },
  "video": {
    "observation.images.ego_view": {
      "shape": [480, 640, 3]
    }
  }
}
```

#### 2.2 实践: 加载数据集

**交互式教程**
```bash
# 打开 Jupyter notebook
jupyter notebook getting_started/0_load_dataset.ipynb
```

**核心代码**
```python
from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.experiment.data_config import DATA_CONFIG_MAP

# 加载数据配置
data_config = DATA_CONFIG_MAP["fourier_gr1_arms_only"]

# 创建数据集
dataset = LeRobotSingleDataset(
    dataset_path="demo_data/robot_sim.PickNPlace",
    modality_configs=data_config.modality_config(),
    transforms=data_config.transform(),
    embodiment_tag=EmbodimentTag.GR1
)

# 查看单个样本
sample = dataset[5]
print(sample.keys())
# ['video', 'state', 'action', 'annotation.human.action.task_description']
```

#### 2.3 实践: 数据转换管道

**关键文件**: `gr00t/data/transform/`

```python
from gr00t.data.transform import ComposedModalityTransform
from gr00t.data.transform import (
    VideoToTensor, VideoCrop, VideoResize,
    StateActionToTensor, StateActionTransform,
    ConcatTransform, GR00TTransform
)

# 构建转换管道
transforms = ComposedModalityTransform(transforms=[
    # 1. 视频处理
    VideoToTensor(apply_to=["video.ego_view", "video.wrist_view"]),
    VideoCrop(apply_to=["video.ego_view"], scale=0.95),
    VideoResize(apply_to=["video.ego_view"], height=224, width=224),

    # 2. 状态归一化
    StateActionToTensor(apply_to=["state.joint_pos"]),
    StateActionTransform(
        apply_to=["state.joint_pos"],
        normalization_modes={"state.joint_pos": "min_max"}  # [-1, 1]
    ),

    # 3. 动作归一化
    StateActionToTensor(apply_to=["action.joint_pos"]),
    StateActionTransform(
        apply_to=["action.joint_pos"],
        normalization_modes={"action.joint_pos": "q99"}  # 使用99%分位数
    ),

    # 4. 连接多模态
    ConcatTransform(
        video_concat_order=["video.ego_view", "video.wrist_view"],
        state_concat_order=["state.joint_pos"],
        action_concat_order=["action.joint_pos"]
    ),

    # 5. GR00T特定处理 (VLM处理 + 填充)
    GR00TTransform(
        max_state_dim=256,
        max_action_dim=256,
        state_horizon=1,
        action_horizon=16,
        embodiment_tag=EmbodimentTag.GR1
    )
])

# 应用转换
transformed_data = transforms.apply(sample)

# 推理后撤销转换
original_action = transforms.unapply({"action": predicted_action})
```

**归一化模式详解**
```python
normalization_modes = {
    "q99": "[-1, 1] 使用1%和99%分位数(鲁棒)",
    "min_max": "[-1, 1] 使用最小最大值",
    "mean_std": "标准化到均值0方差1",
    "binary": "[0, 1] 二进制数据",
    "scale": "[0, 1] 绝对值缩放"
}
```

---

### 第3阶段: 模型架构 (3-4天)

#### 3.1 双脑架构详解

**核心文件**: `gr00t/model/gr00t_n1.py`

```python
class GR00T_N1_5(PreTrainedModel):
    def __init__(self, config):
        # 脑1: Eagle 2.5 VLM (冻结)
        self.backbone = EagleBackbone(
            tune_llm=False,      # 不微调语言模型
            tune_visual=False,   # 不微调视觉编码器
            project_to_dim=1536  # 投影到统一维度
        )

        # 脑2: 扩散动作头 (可训练)
        self.action_head = FlowmatchingActionHead(
            state_dim=256,
            action_dim=256,
            action_horizon=16,
            num_diffusion_steps=8
        )

    def forward(self, inputs):
        # 阶段1: VLM理解
        backbone_outputs = self.backbone(inputs)
        # 输出: backbone_features (B, T_context, 1536)

        # 阶段2: 扩散生成
        action_outputs = self.action_head(
            backbone_outputs,
            inputs["state"],
            inputs["action"]  # 仅训练时需要
        )
        return action_outputs
```

#### 3.2 Eagle VLM 详解

**核心文件**: `gr00t/model/backbone/eagle_backbone.py`

```python
class EagleBackbone(nn.Module):
    """
    架构:
    ┌─────────────────┐
    │   视频帧 (多视图)  │
    │   [B,T,V,H,W,C]  │
    └────────┬─────────┘
             │
             ↓
    ┌─────────────────┐      ┌─────────────────┐
    │   Vision Encoder │ ←───│  Text Encoder   │
    │   (ViT/CNN)     │      │  (LLM)         │
    └────────┬─────────┘      └────────┬────────┘
             │                         │
             └──────────┬──────────────┘
                        ↓
             ┌─────────────────────┐
             │  Cross Attention    │
             │  Fusion             │
             └──────────┬──────────┘
                        │
                        ↓
             ┌─────────────────────┐
             │  MLP Projection     │
             │  2048 -> 1536       │
             └──────────┬──────────┘
                        │
                        ↓
              backbone_features
              [B, T', 1536]
    """

    def forward_eagle(self, vl_input):
        """
        vl_input:
        - eagle_input_ids: 文本token [B, L]
        - eagle_pixel_values: 图像 [B, num_patches, C, H, W]
        - eagle_attention_mask: [B, L]

        输出:
        - eagle_features: [B, T', 1536]
        - eagle_mask: [B, T']
        """
        # 1. 多模态编码
        eagle_output = self.eagle_model(
            input_ids=vl_input["eagle_input_ids"],
            pixel_values=vl_input["eagle_pixel_values"],
            attention_mask=vl_input["eagle_attention_mask"],
            output_hidden_states=True
        )

        # 2. 提取最后一层特征
        eagle_features = eagle_output.hidden_states[-1]

        # 3. 投影到1536维
        eagle_features = self.eagle_linear(eagle_features)

        return eagle_features, eagle_mask
```

**Eagle处理器使用**
```python
from transformers import AutoProcessor

# 初始化处理器
processor = AutoProcessor.from_pretrained("NVEagle/Eagle2.5-Chat-7B")

# 准备输入
images = [...]  # List of PIL Images or numpy arrays
text = "pick up the red cube and place it in the box"

# 处理
vl_input = processor(
    images=images,
    text=text,
    return_tensors="pt",
    padding=True
)

# 输出:
# vl_input = {
#     "input_ids": Tensor[B, L],
#     "pixel_values": Tensor[B, num_images, C, H, W],
#     "attention_mask": Tensor[B, L]
# }
```

#### 3.3 扩散动作头详解

**核心文件**: `gr00t/model/action_head/flow_matching_action_head.py`

```python
class FlowmatchingActionHead(nn.Module):
    """
    流匹配扩散模型架构

    训练:
        t ~ Beta(α, β)                    # 采样时间步
        noise ~ N(0, I)                   # 采样噪声
        x_t = (1-t)*noise + t*x_0         # 流匹配插值
        v_θ = DiT(x_t, context, t)        # 预测速度
        loss = MSE(v_θ, x_0 - noise)      # 速度匹配损失

    推理:
        x_0 = noise ~ N(0, I)             # 从噪声开始
        for t in [0, 1/N, 2/N, ..., 1]:
            v_t = DiT(x_t, context, t)    # 预测速度
            x_{t+dt} = x_t + dt * v_t     # 欧拉积分
        return x_1                         # 最终动作
    """

    def __init__(self, config):
        # 状态编码器 (多体MLP)
        self.state_encoder = CategorySpecificMLP(
            num_categories=32,  # 32个机器人
            input_dim=256,
            hidden_dim=512,
            output_dim=1536
        )

        # 动作编码器 (时间条件化)
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=256,
            hidden_size=1536,
            num_embodiments=32
        )

        # 核心DiT网络
        self.model = DiT(
            num_layers=12,
            num_attention_heads=8,
            cross_attention_dim=1536,
            output_dim=256
        )

        # 动作解码器 (多体MLP)
        self.action_decoder = CategorySpecificMLP(
            num_categories=32,
            input_dim=1536,
            output_dim=256
        )

    def forward(self, backbone_output, action_input):
        """训练前向传播"""
        # 1. 准备输入
        state = action_input["state"]           # (B, T_state, D_state)
        actions = action_input["action"]        # (B, T_action, D_action)
        embodiment_id = action_input["embodiment_id"]  # (B,)

        # 2. 编码状态
        state_emb = self.state_encoder(state, embodiment_id)  # (B, T_state, 1536)

        # 3. 采样时间步 (Beta分布)
        t = self.sample_time(batch_size, device)  # (B,)

        # 4. 流匹配插值
        noise = torch.randn_like(actions)
        noisy_actions = (1 - t.view(-1, 1, 1)) * noise + t.view(-1, 1, 1) * actions

        # 5. 编码动作 (时间条件化)
        action_emb = self.action_encoder(noisy_actions, t, embodiment_id)

        # 6. 创建DiT输入 (state + future + action)
        future_tokens = self.learnable_future_tokens.repeat(batch_size, 1, 1)
        dit_input = torch.cat([state_emb, future_tokens, action_emb], dim=1)

        # 7. DiT前向传播
        pred_velocity = self.model(
            hidden_states=dit_input,
            encoder_hidden_states=backbone_output["backbone_features"],
            timestep=t,
            encoder_attention_mask=backbone_output.get("backbone_mask")
        )

        # 8. 提取动作预测
        pred_velocity = pred_velocity[:, -T_action:, :]  # 取最后T_action个token

        # 9. 解码
        pred_velocity = self.action_decoder(pred_velocity, embodiment_id)

        # 10. 计算损失
        target_velocity = actions - noise
        loss = F.mse_loss(pred_velocity, target_velocity)

        return loss

    @torch.no_grad()
    def get_action(self, backbone_output, action_input):
        """推理前向传播"""
        # 1. 准备输入
        state = action_input["state"]
        embodiment_id = action_input["embodiment_id"]

        # 2. 编码状态
        state_emb = self.state_encoder(state, embodiment_id)

        # 3. 初始化噪声
        batch_size = state.shape[0]
        actions = torch.randn(
            batch_size, self.action_horizon, self.action_dim,
            device=state.device, dtype=state.dtype
        )

        # 4. 迭代去噪
        num_steps = self.num_inference_timesteps  # 默认8
        dt = 1.0 / num_steps

        for step_idx in range(num_steps):
            # 当前时间
            t_continuous = step_idx / num_steps
            t_discrete = int(t_continuous * 1000)  # [0, 1000]
            t_batch = torch.full((batch_size,), t_discrete, device=state.device)

            # 编码动作
            action_emb = self.action_encoder(actions, t_batch, embodiment_id)

            # 准备DiT输入
            future_tokens = self.learnable_future_tokens.repeat(batch_size, 1, 1)
            dit_input = torch.cat([state_emb, future_tokens, action_emb], dim=1)

            # 预测速度
            pred_velocity = self.model(
                hidden_states=dit_input,
                encoder_hidden_states=backbone_output["backbone_features"],
                timestep=t_batch,
                encoder_attention_mask=backbone_output.get("backbone_mask")
            )

            # 提取并解码
            pred_velocity = pred_velocity[:, -self.action_horizon:, :]
            pred_velocity = self.action_decoder(pred_velocity, embodiment_id)

            # 欧拉积分更新
            actions = actions + dt * pred_velocity

        return {"action": actions}
```

#### 3.4 多体MLP详解

**核心文件**: `gr00t/model/modules/category_specific_mlp.py`

```python
class CategorySpecificLinear(nn.Module):
    """
    为每个具身体维护独立的权重矩阵

    传统Linear: y = xW + b
    多体Linear: y_i = x_i * W[cat_id[i]] + b[cat_id[i]]
    """

    def __init__(self, num_categories, input_dim, output_dim):
        # 为32个具身体各准备一套权重
        self.W = nn.Parameter(
            torch.randn(num_categories, input_dim, output_dim)
        )
        self.b = nn.Parameter(
            torch.zeros(num_categories, output_dim)
        )

    def forward(self, x, cat_ids):
        """
        x: (B, ..., input_dim)
        cat_ids: (B,) 具身体索引 [0, 31]

        返回: (B, ..., output_dim)
        """
        # 1. 选择对应的权重
        selected_W = self.W[cat_ids]  # (B, input_dim, output_dim)
        selected_b = self.b[cat_ids]  # (B, output_dim)

        # 2. 批量矩阵乘法
        # x: (B, T, input_dim)
        # selected_W: (B, input_dim, output_dim)
        # 结果: (B, T, output_dim)
        output = torch.bmm(x, selected_W)
        output = output + selected_b.unsqueeze(1)

        return output

class CategorySpecificMLP(nn.Module):
    """3层多体MLP"""
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, hidden_dim)
        self.layer3 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        x = F.relu(self.layer1(x, cat_ids))
        x = F.relu(self.layer2(x, cat_ids))
        x = self.layer3(x, cat_ids)
        return x
```

**为什么需要多体MLP?**

不同机器人的动作空间差异巨大:
- GR1 (人形): 26维关节角度
- OXE_DROID (单臂): 7维末端执行器位姿
- AGIBOT_GENIE1 (人形+夹爪): 50维控制

通过为每个具身体维护独立的编码器/解码器,模型可以:
1. 学习具身体特定的动作先验
2. 适应不同的控制空间
3. 共享中间的扩散模型权重(泛化知识)

---

### 第4阶段: 推理实践 (2-3天)

#### 4.1 快速推理示例

**文件**: `scripts/inference_service.py`

```python
from gr00t.model.policy import Gr00tPolicy
from gr00t.data.embodiment_tags import EmbodimentTag

# 1. 加载策略
policy = Gr00tPolicy(
    model_path="nvidia/GR00T-N1.5-3B",
    embodiment_tag=EmbodimentTag.GR1,
    modality_config=config.modality_config(),
    modality_transform=config.transform(),
    denoising_steps=8  # 可选: 覆盖默认步数
)

# 2. 准备观察
observations = {
    "video.ego_view": ego_video,       # (T, H, W, C) or (B, T, H, W, C)
    "video.wrist_view": wrist_video,
    "state.joint_pos": joint_positions,  # (T, 26) or (B, T, 26)
    "annotation.human.action.task_description": "pick up the red cube"
}

# 3. 推理
action = policy.get_action(observations)
# 返回: {"action": Tensor[T_action, 26]} or {"action": Tensor[B, T_action, 26]}

# 4. 执行动作 (示例)
for step_idx in range(action["action"].shape[0]):
    robot.set_joint_positions(action["action"][step_idx].cpu().numpy())
    time.sleep(0.1)  # 10 Hz控制频率
```

#### 4.2 客户端-服务器模式

**服务器端** (在GPU机器上)
```bash
python scripts/inference_service.py \
    --model-path nvidia/GR00T-N1.5-3B \
    --embodiment-tag gr1 \
    --server \
    --host 0.0.0.0 \
    --port 8000
```

**客户端** (在机器人控制器上)
```python
import requests
import numpy as np
import pickle

# 准备数据
observations = {
    "video.ego_view": np.random.rand(3, 224, 224, 3),
    "state.joint_pos": np.random.rand(3, 26),
    "annotation.human.action.task_description": "pick up the cube"
}

# 发送请求
response = requests.post(
    "http://gpu-server:8000/predict",
    data=pickle.dumps(observations)
)

# 解析响应
action = pickle.loads(response.content)
print(action["action"].shape)  # (16, 26)
```

#### 4.3 批量推理优化

```python
# 批量处理多个样本 (提高吞吐量)
observations_batch = {
    "video.ego_view": torch.stack([obs1["video.ego_view"],
                                     obs2["video.ego_view"]]),  # (B, T, H, W, C)
    "state.joint_pos": torch.stack([obs1["state.joint_pos"],
                                      obs2["state.joint_pos"]]),  # (B, T, D)
    "annotation.human.action.task_description": [
        "pick up the red cube",
        "open the drawer"
    ]
}

actions = policy.get_action(observations_batch)
# 返回: {"action": Tensor[B, T_action, D_action]}
```

---

### 第5阶段: 微调 (3-5天)

#### 5.1 准备数据

**数据收集**
```bash
# 假设你已经有了演示数据: (video, state, action) 序列
# 转换为LeRobot格式

python scripts/convert_to_lerobot.py \
    --input-dir raw_demos/ \
    --output-dir demo_data/my_robot.task \
    --embodiment-tag new_embodiment \
    --fps 30
```

**计算统计数据**
```python
from gr00t.data.utils import compute_dataset_statistics

stats = compute_dataset_statistics(
    dataset_path="demo_data/my_robot.task",
    modality_config=config.modality_config()
)

# 保存到 meta/stats.safetensors
```

#### 5.2 配置微调

**创建数据配置**: `my_data_config.py`
```python
from gr00t.experiment.data_config import BaseDataConfig
from gr00t.data.embodiment_tags import EmbodimentTag

class MyRobotDataConfig(BaseDataConfig):
    """自定义机器人的数据配置"""

    # 定义视频键
    video_keys = ["video.camera1", "video.camera2"]

    # 定义状态键
    state_keys = [
        "state.joint_pos",      # 关节位置
        "state.joint_vel",      # 关节速度
        "state.gripper_pos"     # 夹爪位置
    ]

    # 定义动作键
    action_keys = [
        "action.joint_pos",
        "action.gripper_pos"
    ]

    # 观察采样 (过去3帧)
    observation_indices = [-4, -2, 0]

    # 动作预测 (未来16步)
    action_indices = list(range(16))

    # 具身标签
    embodiment_tag = EmbodimentTag.NEW_EMBODIMENT

    # 归一化模式
    normalization_modes = {
        # 状态
        "state.joint_pos": "min_max",
        "state.joint_vel": "mean_std",
        "state.gripper_pos": "binary",

        # 动作
        "action.joint_pos": "q99",
        "action.gripper_pos": "binary"
    }

# 注册配置
from gr00t.experiment.data_config import DATA_CONFIG_MAP
DATA_CONFIG_MAP["my_robot"] = MyRobotDataConfig
```

#### 5.3 微调脚本

**基础微调** (微调action head)
```bash
python scripts/gr00t_finetune.py \
    --dataset-path demo_data/my_robot.task \
    --data-config my_robot \
    --embodiment-tag new_embodiment \
    --num-gpus 1 \
    --batch-size 32 \
    --num-steps 20000 \
    --learning-rate 1e-4 \
    --output-dir checkpoints/my_robot_finetune
```

**LoRA微调** (低资源设备)
```bash
python scripts/gr00t_finetune.py \
    --dataset-path demo_data/my_robot.task \
    --data-config my_robot \
    --embodiment-tag new_embodiment \
    --num-gpus 1 \
    --batch-size 16 \
    --lora-rank 64 \
    --lora-alpha 128 \
    --num-steps 20000 \
    --output-dir checkpoints/my_robot_lora
```

**多数据集微调**
```bash
python scripts/gr00t_finetune.py \
    --dataset-path \
        demo_data/my_robot.task1 \
        demo_data/my_robot.task2 \
        demo_data/my_robot.task3 \
    --data-config my_robot \
    --num-gpus 2 \
    --batch-size 64
```

#### 5.4 评估

**离线评估**
```bash
python scripts/eval_policy.py \
    --model-path checkpoints/my_robot_finetune/final \
    --dataset-path demo_data/my_robot.task_test \
    --embodiment-tag new_embodiment \
    --data-config my_robot \
    --plot
```

**在线评估** (真实机器人/仿真)
```python
from gr00t.model.policy import Gr00tPolicy
import gym

# 加载微调后的模型
policy = Gr00tPolicy(
    model_path="checkpoints/my_robot_finetune/final",
    embodiment_tag="new_embodiment",
    modality_config=config.modality_config(),
    modality_transform=config.transform()
)

# 评估
env = gym.make("MyRobot-v0")
success_count = 0

for episode in range(100):
    obs = env.reset()
    done = False

    while not done:
        action = policy.get_action(obs)
        obs, reward, done, info = env.step(action["action"][0])  # 执行第一步

    if info["success"]:
        success_count += 1

print(f"Success rate: {success_count / 100 * 100}%")
```

---

### 第6阶段: 高级主题 (按需学习)

#### 6.1 TensorRT部署

**文件**: `deployment_scripts/README.md`

```bash
# 1. 导出ONNX
python deployment_scripts/export_onnx.py \
    --model-path nvidia/GR00T-N1.5-3B \
    --output-dir onnx_models/

# 2. 转换TensorRT
python deployment_scripts/build_tensorrt.py \
    --onnx-dir onnx_models/ \
    --output-dir trt_engines/ \
    --precision fp16

# 3. 推理
python deployment_scripts/inference_trt.py \
    --engine-dir trt_engines/ \
    --embodiment-tag gr1
```

#### 6.2 Jetson部署

参考 `deployment_scripts/README.md` 中的Jetson专用指南

#### 6.3 自定义扩散调度器

```python
from gr00t.model.action_head.flow_matching_action_head import FlowmatchingActionHead

# 修改扩散步数
action_head = FlowmatchingActionHead(config)
action_head.set_timesteps(num_inference_timesteps=4)  # 更快推理

# 修改时间采样分布
action_head.time_sampler = torch.distributions.Beta(
    concentration0=5.0,  # 更关注早期时间步
    concentration1=1.0
)
```

---

## 📖 推荐阅读顺序

### 核心文件 (必读)

1. **模型架构**
   - `gr00t/model/gr00t_n1.py` - 主模型
   - `gr00t/model/policy.py` - 推理包装器
   - `gr00t/model/backbone/eagle_backbone.py` - VLM
   - `gr00t/model/action_head/flow_matching_action_head.py` - 扩散模型

2. **数据处理**
   - `gr00t/data/dataset.py` - 数据加载
   - `gr00t/data/embodiment_tags.py` - 具身体系统
   - `gr00t/data/transform/base.py` - 转换基类
   - `gr00t/data/transform/concat.py` - 连接转换
   - `gr00t/data/transform/state_action.py` - 归一化

3. **训练**
   - `gr00t/experiment/trainer.py` - 训练循环
   - `gr00t/experiment/data_config.py` - 数据配置

### 辅助文件 (选读)

4. **工具脚本**
   - `scripts/inference_service.py` - 推理服务
   - `scripts/gr00t_finetune.py` - 微调脚本
   - `scripts/eval_policy.py` - 评估脚本

5. **示例**
   - `examples/SimplerEnv/` - SimplerEnv基准测试
   - `getting_started/*.ipynb` - 交互式教程

---

## 🛠️ 实用工具

### 调试技巧

```python
# 1. 查看模型输入/输出形状
from gr00t.model.gr00t_n1 import GR00T_N1_5

model = GR00T_N1_5.from_pretrained("nvidia/GR00T-N1.5-3B")

# 打印所有模块
for name, module in model.named_modules():
    print(f"{name}: {module.__class__.__name__}")

# 2. 跟踪数据流
def debug_forward_hook(module, input, output):
    print(f"{module.__class__.__name__}")
    print(f"  Input: {[x.shape if hasattr(x, 'shape') else type(x) for x in input]}")
    print(f"  Output: {output.shape if hasattr(output, 'shape') else type(output)}")

model.backbone.register_forward_hook(debug_forward_hook)
model.action_head.register_forward_hook(debug_forward_hook)

# 3. 可视化注意力
from gr00t.utils.visualization import visualize_attention

attn_weights = model.action_head.model.transformer_blocks[0].attn1.get_attention_weights()
visualize_attention(attn_weights, save_path="attention.png")
```

### 性能分析

```python
# 1. 测量推理延迟
import time

num_runs = 100
latencies = []

for _ in range(num_runs):
    start = time.time()
    action = policy.get_action(observations)
    latencies.append(time.time() - start)

print(f"平均延迟: {np.mean(latencies) * 1000:.2f} ms")
print(f"P50: {np.percentile(latencies, 50) * 1000:.2f} ms")
print(f"P95: {np.percentile(latencies, 95) * 1000:.2f} ms")

# 2. GPU内存使用
import torch

torch.cuda.reset_peak_memory_stats()
action = policy.get_action(observations)
peak_memory = torch.cuda.max_memory_allocated() / 1024**3
print(f"峰值GPU内存: {peak_memory:.2f} GB")
```

---

## ❓ 常见问题

### Q1: 如何支持新的机器人?

**A:** 使用 `EmbodimentTag.NEW_EMBODIMENT` 并微调:
```python
# 1. 准备数据 (LeRobot格式)
# 2. 创建数据配置 (定义state/action键)
# 3. 微调action head
python scripts/gr00t_finetune.py \
    --dataset-path demo_data/new_robot \
    --embodiment-tag new_embodiment \
    --data-config my_config
```

### Q2: 推理太慢怎么办?

**A:** 优化策略:
1. 减少扩散步数: `denoising_steps=4` (默认8)
2. 使用TensorRT: 见 `deployment_scripts/`
3. 批量推理: 一次处理多个样本
4. 降低视频分辨率: 224x224 → 128x128

### Q3: 如何处理不同的动作空间?

**A:** 通过归一化和填充:
- 模型内部使用固定维度 (max_action_dim=256)
- 实际动作通过mask标记有效维度
- 归一化到 [-1, 1] 或其他范围
- 推理后通过 `unapply_transforms` 恢复

### Q4: 可以只使用RGB而不用语言吗?

**A:** 可以,传入空字符串:
```python
observations = {
    "video.ego_view": video,
    "state.joint_pos": state,
    "annotation.human.action.task_description": ""  # 空指令
}
```

### Q5: 训练需要多少数据?

**A:** 取决于任务复杂度:
- 简单任务 (如抓取固定物体): 100-500 episodes
- 中等任务 (如开抽屉): 500-2000 episodes
- 复杂任务 (如做菜): 2000+ episodes

得益于预训练,GR00T在少样本场景下表现优异。

---

## 🔬 进阶研究方向

1. **多任务学习**: 在单个模型中学习多个任务
2. **在线微调**: 在部署时持续学习
3. **分层控制**: 结合高级规划器和GR00T
4. **模拟到真实**: 使用仿真数据微调,迁移到真实机器人
5. **混合专家**: 为不同任务训练多个action head

---

## 📚 相关资源

- **论文**: [GR00T N1 ArXiv](https://arxiv.org/abs/2503.14734)
- **博客**: [NVIDIA Research Blog](https://research.nvidia.com/labs/gear/gr00t-n1_5/)
- **数据集**: [HuggingFace Dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim)
- **模型**: [HuggingFace Model](https://huggingface.co/nvidia/GR00T-N1.5-3B)
- **社区**: [GitHub Issues](https://github.com/NVIDIA/Isaac-GR00T/issues)

---

## 🎓 学习检查清单

- [ ] 理解双脑架构 (VLM + Diffusion)
- [ ] 掌握LeRobot数据格式
- [ ] 能够加载和处理数据集
- [ ] 理解模态配置系统
- [ ] 理解具身标签系统
- [ ] 能够运行推理
- [ ] 理解数据转换管道
- [ ] 能够创建自定义数据配置
- [ ] 能够微调模型
- [ ] 能够评估模型性能
- [ ] (进阶) 能够部署到TensorRT
- [ ] (进阶) 能够部署到Jetson

---

**祝学习愉快!** 如有问题,欢迎在 GitHub Issues 中提问。
