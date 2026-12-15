"""
Part 3: CM-FRIM (Context-Modulated Fuzzy Rule Inference Machine) 模型模块。

子模块:
    config      — 超参数与模型配置 (退火调度, 有界 sigmoid 参数化等)
    predicates  — 固定特征原子模糊谓词 (AtomicFuzzyPredicate, PredicateBank)
    rules       — 符号规则模板 (RuleTemplate, RuleBank, STE gate)
    context     — 上下文模块 (ContextLSTM, GatedModeUpdater, LinearRuleSelector)
    model       — 顶层 CMFRIM 模型
    train       — 训练循环 (TBPTT + STE + 自适应 λ 调度)
    prune       — 物理删除式后训练剪枝 + 删除曲线
"""
