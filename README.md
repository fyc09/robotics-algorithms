# Robotics Algorithms

机器人规划算法的 Python / NumPy 论文复现。每个目录包含核心实现、可运行的二维网格演示、测试，以及公式与代码的对应说明。

## 算法索引

| 算法 | 问题与演示 | 可视化 |
| --- | --- | --- |
| [Dec-MCTS](dec-mcts/README.md) | 三台机器人在有障碍的二维网格中协同探索。各自运行 D-UCT，通过交换候选路径分布协调行动。 | [轨迹与覆盖量](dec-mcts/output/exploration.png) · [搜索树与路径概率](dec-mcts/output/planning.png) |
| [POMCP](pomcp/README.md) | 单机器人在部分可观测的网格中寻找隐藏信标，用带噪声的监听更新粒子信念，并按动作—观测历史规划。 | [轨迹与信念演化](pomcp/output/episode.png) · [历史树与后验分布](pomcp/output/planning.png) |

## 运行

需要 Python 3.10+。从仓库根目录进入相应算法的目录，例如 `pomcp`：

```sh
cd pomcp
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py
```

演示将图像保存到各自的 `output/` 目录。

## 许可证

[MIT License](LICENSE)
