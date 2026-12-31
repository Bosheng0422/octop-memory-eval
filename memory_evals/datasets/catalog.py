"""Dataset profiles used by preparation, replay and independent scoring."""

from dataclasses import dataclass
from typing import Callable

from . import (
    beam,
    experience,
    halumem,
    locomo,
    longmemeval,
    pal,
    personamem,
    tasks,
    timlmembench,
)


@dataclass(frozen=True)
class Profile:
    source: str
    subset: str
    mode: str
    load: Callable
    boundary: str
    note: str
    raw_load: Callable | None = None

    def accepts_mode(self, mode):
        # V1 replays prepared before MCQ scoring used the context-only schema.
        return mode == self.mode or (self.mode == "mcq" and mode == "context")


PROFILES = {
    "halumem": Profile(
        "HaluMem",
        "Medium",
        "fact",
        halumem.load,
        "每场结束",
        "非干扰记忆点与问答证据分开评，裁判需要上游固定提示词",
        raw_load=halumem.raw_users,
    ),
    "locomo": Profile(
        "LoCoMo",
        "locomo10",
        "turn",
        locomo.load,
        "整组对话末",
        "按 dia_id 追溯来源，排除对抗题及无效证据，双人按姓名前缀标识",
        raw_load=locomo.raw_users,
    ),
    "longmemeval-s": Profile(
        "LongMemEval-S",
        "S cleaned",
        "session",
        longmemeval.longmemeval,
        "每题独立历史",
        "按 answer_session_ids 判分，原 ID 替换为无标签序号，拒答单列",
    ),
    "personamem": Profile(
        "PersonaMem",
        "32k",
        "mcq",
        personamem.personamem,
        "每题独立前缀",
        "按 end_index 截断。主指标为四选一准确率，基础资料只给回答模型，上下文充分率用于诊断",
    ),
    "personamem-v2": Profile(
        "PersonaMem-v2",
        "text 32k",
        "context",
        personamem.personamem_v2,
        "每题指定聊天文件",
        "仅文本，不写入 persona、偏好或干扰答案",
    ),
    "beam": Profile(
        "BEAM",
        "100K",
        "turn",
        beam.beam,
        "每段完整历史末",
        "按 source_chat_ids 评分，保留题型并单列无证据题",
    ),
    "timlmembench": Profile(
        "TimlMemBench",
        "zh canonical",
        "turn",
        timlmembench.timl,
        "每题指定起止窗口",
        "按 turn_id 评分，不写入记忆账本或结构化提示",
    ),
    "pal-bench": Profile(
        "PAL-Bench",
        "中文 input",
        "context",
        pal.pal,
        "每个查询前的历史",
        "历史日志及对话，提问只用 user_query，离线检查需求支持度",
    ),
    "longmemeval-v2": Profile(
        "LongMemEval-V2",
        "small text",
        "context",
        longmemeval.longmemeval_v2,
        "每题指定轨迹",
        "仅无图问题，使用目标、动作与无障碍树，缺轨迹截图，不报原生分",
    ),
    "state-bench": Profile(
        "STATE-Bench",
        "3 domains train/test",
        "trace",
        experience.state,
        "仅训练轨迹入库",
        "仅记录测试开场召回；任务成功需用户模拟器和领域环境",
    ),
    "swe-contextbench": Profile(
        "SWE-ContextBench",
        "Lite",
        "turn",
        experience.swe,
        "历史 issue 库",
        "仅相关 issue 诊断，排除测试 ID，不含补丁，不衡量修复成功率",
    ),
    "evoagentbench": Profile(
        "EvoAgentBench",
        "4 splits",
        "task",
        tasks.evoagent,
        "按域隔离训练和测试",
        "需训练轨迹及执行器，研究和推理域只准备划分 ID，另两域带目标文本",
    ),
    "evomembench": Profile(
        "EvoMemBench",
        "CL-bench",
        "task",
        tasks.evomem,
        "按 context_id 分组",
        "需跨回合执行器产出真实历史，再按 rubric 评分",
    ),
    "memoryarena": Profile(
        "MemoryArena",
        "5 domains",
        "task",
        tasks.arena,
        "组间清空，组内顺序",
        "需各域环境与前序动作结果，问题序列不能作历史",
    ),
    "evo-memory": Profile(
        "Evo-Memory",
        "AIME 2024 sample",
        "task",
        tasks.evo_memory,
        "按原顺序",
        "需执行序列并记录真实反馈，随仓样本不代表论文总分",
    ),
    "tau2-bench": Profile(
        "tau2-bench",
        "retail",
        "task",
        tasks.tau,
        "独立任务",
        "需划分、用户模拟器和领域工具，场景说明仅供模拟器",
    ),
    "clawwork": Profile(
        "ClawWork",
        "GDPval",
        "task",
        tasks.claw,
        "工作区按任务隔离",
        "需职业任务执行与成品裁判，不写入参考成品",
    ),
}
